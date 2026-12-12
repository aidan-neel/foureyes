"""Photorealistic COCO cloth-drape adversarial patch trainer for FNI and FPI."""

from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import cast

import numpy as np
import torch
import torch.nn.functional as F

from yolo_patch_forge.attacks.losses import Box, compute_nps_loss, compute_tv_loss
from yolo_patch_forge.attacks.patch_io import (
    load_patch_tensor,
    patch_to_image,
    save_patch_pngs,
    save_tiled_letter_pdf,
)
from yolo_patch_forge.attacks.pyramid import PatchParameterization, init_patch
from yolo_patch_forge.config import ForgeSettings, ParamStyle, PrinterConfig
from yolo_patch_forge.models.yolo_adapter import YOLOEnsemble
from yolo_patch_forge.photoreal.board_size import board_size_metadata
from yolo_patch_forge.photoreal.coco_photos import PreparedFniPhoto, PreparedFpiPhoto
from yolo_patch_forge.photoreal.compositor import composite_fni_batch, composite_fpi_batch
from yolo_patch_forge.photoreal.config import CompositeConfig, PhotorealTrainConfig
from yolo_patch_forge.photoreal.drape_render import BakedDrape
from yolo_patch_forge.photoreal.frame_loss import forward_clean_probs
from yolo_patch_forge.photoreal.frozen import sha256_file
from yolo_patch_forge.photoreal.guard_weight import guard_size_weight
from yolo_patch_forge.photoreal.objectives import (
    _fni_training_eot,
    _objective_terms,
    compute_ink_budget_loss,
    compute_ink_coverage,
    epson_paper_white_ref,
)
from yolo_patch_forge.sim3d.epson_matte import compute_epson_gamut_loss, epson_soft_proof_srgb
from yolo_patch_forge.sim3d.isp import apply_printer_model

PreparedPhoto = PreparedFniPhoto | PreparedFpiPhoto


@dataclass(frozen=True)
class _PhotoBatch:
    frames: torch.Tensor
    masks: torch.Tensor
    target_boxes: list[Box] | None
    clean: torch.Tensor | None = None
    board_side_cm: torch.Tensor | None = None


@dataclass(frozen=True)
class _TrainContext:
    cfg: PhotorealTrainConfig
    train_photos: list[PreparedPhoto]
    val_photos: list[PreparedPhoto]
    drapes: list[BakedDrape]
    ensemble: YOLOEnsemble
    printer: PrinterConfig
    paper_white: torch.Tensor
    np_rng: np.random.Generator
    torch_rng: torch.Generator
    device: torch.device
    use_amp: bool
    started: float
    history: list[dict[str, object]]


def _cosine_lr(step: int, total: int, peak: float, warmup: int, min_ratio: float) -> float:
    if step < warmup:
        return peak * float(step + 1) / float(max(warmup, 1))
    frac = float(step - warmup) / float(max(total - warmup, 1))
    return peak * (min_ratio + (1.0 - min_ratio) * 0.5 * (1.0 + math.cos(math.pi * frac)))


def _sample_photo_indices(
    count: int,
    batch_size: int,
    rng: np.random.Generator,
    photo_peak_ema: np.ndarray,
    hard_frac: float,
) -> list[int]:
    n_hard = int(round(batch_size * max(min(hard_frac, 0.75), 0.0)))
    picked = [int(i) for i in rng.integers(count, size=batch_size - n_hard)]
    if n_hard <= 0:
        return picked
    weights = np.power(np.clip(photo_peak_ema, 0.0, 1.0) + 0.04, 2.5)
    draws = rng.choice(count, size=n_hard, replace=n_hard > count, p=weights / weights.sum())
    return picked + [int(i) for i in draws]


def _active_model_indices(
    step: int, n_models: int, core_count: int, aux_per_step: int
) -> list[int]:
    core = list(range(min(core_count, n_models)))
    aux_pool = list(range(len(core), n_models))
    if not aux_pool or aux_per_step <= 0 or aux_per_step >= len(aux_pool):
        return list(range(n_models))
    start = (step * aux_per_step) % len(aux_pool)
    return core + [aux_pool[(start + i) % len(aux_pool)] for i in range(aux_per_step)]


def _composite_batch(
    patch: torch.Tensor,
    photos: list[PreparedPhoto],
    drapes: list[BakedDrape],
    printer: PrinterConfig,
    cfg: CompositeConfig,
    rng: torch.Generator | None,
    objective: str,
) -> _PhotoBatch:
    if objective == "fpi":
        frames, masks, _ = composite_fpi_batch(
            patch, cast(list[PreparedFpiPhoto], photos), drapes, printer, cfg, rng
        )
        return _PhotoBatch(frames, masks, None)

    fni_photos = cast(list[PreparedFniPhoto], photos)
    no_flip = cfg.model_copy(update={"hflip_prob": 0.0})
    sides_cm: list[float] = []
    frames, masks = composite_fni_batch(
        patch, fni_photos, drapes, printer, no_flip, rng, board_side_cm_out=sides_cm
    )
    target_boxes = [photo.gt_person_box for photo in fni_photos]
    board_side_cm = torch.tensor(sides_cm, dtype=torch.float32) if sides_cm else None
    if cfg.deterministic:
        return _PhotoBatch(frames, masks, target_boxes, board_side_cm=board_side_cm)

    clean = torch.stack([p.image_srgb.to(frames.device).float() for p in fni_photos])
    if cfg.hflip_prob > 0.0:
        flips = torch.rand((len(photos),), generator=rng) < cfg.hflip_prob
        flip_mask = flips.view(-1, 1, 1, 1).to(frames.device)
        frames = torch.where(flip_mask, torch.flip(frames, dims=(3,)), frames)
        masks = torch.where(flip_mask, torch.flip(masks, dims=(3,)), masks)
        clean = torch.where(flip_mask, torch.flip(clean, dims=(3,)), clean)
        width = float(frames.shape[-1])
        target_boxes = [
            (width - x2, y1, width - x1, y2) if flip else (x1, y1, x2, y2)
            for (x1, y1, x2, y2), flip in zip(target_boxes, flips.tolist(), strict=True)
        ]
    frames = _fni_training_eot(frames, masks, clean, cfg, rng)
    return _PhotoBatch(frames, masks, target_boxes, clean, board_side_cm)


def _forward_ensemble_step(
    ensemble: YOLOEnsemble,
    batch: _PhotoBatch,
    cfg: PhotorealTrainConfig,
    use_amp: bool,
    step: int,
    model_peak_ema: np.ndarray,
) -> tuple[torch.Tensor, float, dict[str, float], np.ndarray]:
    frames_det = batch.frames.detach().requires_grad_(True)
    active = _active_model_indices(
        step, len(ensemble.models), cfg.core_models_count, cfg.aux_models_per_step
    )
    weights = np.array(
        [cfg.aux_loss_boost if idx >= cfg.core_models_count else 1.0 for idx in active],
        dtype=np.float64,
    )
    weights /= weights.sum()
    if cfg.worst_model_weight > 0.0 and len(active) > 1:
        peaks = np.array([model_peak_ema[idx] for idx in active], dtype=np.float64)
        hard = np.power(np.clip(peaks, 0.0, 1.0) + 0.04, 2.0)
        weights += cfg.worst_model_weight * (hard / hard.sum() - weights)

    losses: list[float] = []
    peaks: dict[str, float] = {}
    image_peak_sum = np.zeros((batch.frames.shape[0],), dtype=np.float64)
    side_cm_ref = cfg.board_side_cm_range[1] if cfg.board_side_cm_range is not None else None
    guard_weight = guard_size_weight(
        batch.board_side_cm, side_cm_ref, cfg.guard_size_power, cfg.guard_size_knee_cm
    )
    for idx, weight in zip(active, weights.tolist(), strict=True):
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            boxes, probs = ensemble.models[idx].forward_raw(frames_det)
        clean_probs = forward_clean_probs(
            ensemble.models[idx],
            batch.clean,
            probs,
            use_amp=use_amp,
            enabled=cfg.lambda_new > 0.0,
        )
        loss, failure = _objective_terms(
            probs.float(),
            boxes.float(),
            batch.masks,
            batch.target_boxes,
            cfg,
            clean_probs,
            guard_weight,
        )
        (loss * (weight * cfg.attack_weight)).backward()
        losses.append(float(loss.detach().item()))
        img_peaks = failure.cpu().numpy()
        image_peak_sum += img_peaks
        mean_peak = float(img_peaks.mean())
        model_peak_ema[idx] = 0.85 * model_peak_ema[idx] + 0.15 * mean_peak
        peaks[cfg.models[idx]] = mean_peak

    assert frames_det.grad is not None
    return frames_det.grad, float(np.mean(losses)), peaks, image_peak_sum / len(active)


def _regularization_loss(
    patch: torch.Tensor,
    cfg: PhotorealTrainConfig,
    printer: PrinterConfig,
    paper_white: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, float, float]:
    tv, nps = compute_tv_loss(patch), compute_nps_loss(patch)
    gamut = compute_epson_gamut_loss(patch)
    printed = apply_printer_model(patch, printer, None, deterministic=True)
    ink_loss, ink_cmyk, ink_luma = compute_ink_budget_loss(
        printed,
        cfg.ink_budget,
        cfg.ink_budget_weight,
        metric=cfg.ink_metric,
        paper_white=paper_white,
    )
    tv_term = (
        cfg.tv_weight * F.relu(tv - cfg.tv_ceiling) + 0.02 * tv
        if cfg.tv_ceiling is not None
        else cfg.tv_weight * tv
    )
    nps_term = (
        cfg.nps_weight * F.relu(nps - cfg.nps_ceiling) + 0.01 * nps
        if cfg.nps_ceiling is not None
        else cfg.nps_weight * nps
    )
    total = tv_term + nps_term + cfg.gamut_weight * gamut + ink_loss
    return total, tv, nps, gamut, ink_cmyk, ink_luma


def _validation_score(ctx: _TrainContext, patch: torch.Tensor) -> float:
    det_cfg = ctx.cfg.composite.model_copy(update={"deterministic": True})
    total, count = 0.0, 0
    with torch.no_grad():
        for start in range(0, len(ctx.val_photos), ctx.cfg.batch_size):
            photos = ctx.val_photos[start : start + ctx.cfg.batch_size]
            drapes = [ctx.drapes[(start + i) % len(ctx.drapes)] for i in range(len(photos))]
            batch = _composite_batch(
                patch, photos, drapes, ctx.printer, det_cfg, None, ctx.cfg.objective
            )
            for model in ctx.ensemble.models:
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=ctx.use_amp):
                    boxes, probs = model.forward_raw(batch.frames)
                _, failure = _objective_terms(
                    probs.float(), boxes.float(), batch.masks, batch.target_boxes, ctx.cfg
                )
                total += float(failure.sum().item())
                count += int(failure.numel())
    return total / max(count, 1)


def _run_stage(
    stage_name: str,
    init: torch.Tensor,
    param_style: ParamStyle,
    steps: int,
    peak_lr: float,
    weight_decay: float,
    ctx: _TrainContext,
    log_every: int,
) -> torch.Tensor:
    param = PatchParameterization(init, param_style=param_style).to(ctx.device)
    optimizer = torch.optim.AdamW(param.parameters(), lr=peak_lr, weight_decay=weight_decay)
    ema = param.render().detach().clone()
    best_patch, best_val = ema.clone(), float("inf")
    ema_start = max(steps // 10, 1)
    photo_ema = np.full((len(ctx.train_photos),), 0.5, dtype=np.float64)
    model_ema = np.full((len(ctx.ensemble.models),), 0.3, dtype=np.float64)
    cfg = ctx.cfg

    for step in range(steps):
        lr = _cosine_lr(step, steps, peak_lr, min(cfg.warmup_steps, ema_start), cfg.min_lr_ratio)
        for group in optimizer.param_groups:
            group["lr"] = lr
        indices = _sample_photo_indices(
            len(ctx.train_photos), cfg.batch_size, ctx.np_rng, photo_ema, cfg.hard_photo_mining_frac
        )
        photos = [ctx.train_photos[i] for i in indices]
        drapes = [ctx.drapes[int(ctx.np_rng.integers(len(ctx.drapes)))] for _ in indices]

        optimizer.zero_grad(set_to_none=True)
        batch = _composite_batch(
            param.render(), photos, drapes, ctx.printer, cfg.composite, ctx.torch_rng, cfg.objective
        )
        grad, attack, peaks, image_peaks = _forward_ensemble_step(
            ctx.ensemble, batch, cfg, ctx.use_amp, step, model_ema
        )
        batch.frames.backward(grad)
        for photo_idx, peak in zip(indices, image_peaks, strict=True):
            photo_ema[photo_idx] = 0.70 * photo_ema[photo_idx] + 0.30 * float(peak)

        reg_loss, tv, nps, gamut, ink_cmyk, ink_luma = _regularization_loss(
            param.render(), cfg, ctx.printer, ctx.paper_white
        )
        reg_loss.backward()
        torch.nn.utils.clip_grad_norm_(param.parameters(), max_norm=2.5)
        optimizer.step()
        param.clamp_if_raw()
        with torch.no_grad():
            current = param.render().detach()
            if step <= ema_start:
                ema.copy_(current)
            else:
                ema.mul_(cfg.ema_decay).add_(current, alpha=1.0 - cfg.ema_decay)

        if step % max(log_every, 1) == 0 or step == steps - 1:
            rec: dict[str, object] = {
                "stage": stage_name,
                "step": step,
                "lr": round(lr, 6),
                "attack": round(attack, 5),
                "mean_peak": round(float(np.mean(list(peaks.values()))), 5),
                "peaks": {k: round(v, 4) for k, v in peaks.items()},
                "tv": round(float(tv.detach().item()), 5),
                "nps": round(float(nps.detach().item()), 5),
                "gamut": round(float(gamut.detach().item()), 5),
                "ink_coverage_cmyk": round(ink_cmyk, 5),
                "ink_coverage_luma": round(ink_luma, 5),
                "ink_budget": cfg.ink_budget,
                "init_mode": cfg.init_mode,
                "elapsed_s": round(time.perf_counter() - ctx.started, 1),
            }
            ctx.history.append(rec)
            peak_str = " ".join(f"{k.replace('.pt', '')}={v:.3f}" for k, v in peaks.items())
            print(
                f"[{stage_name} {cfg.name}] step {step:4d}/{steps} | atk={attack:.3f} "
                f"{peak_str} | tv={rec['tv']:.3f} nps={rec['nps']:.3f} "
                f"gamut={rec['gamut']:.3f} inkc={ink_cmyk:.3f} inkl={ink_luma:.3f} "
                f"budget={cfg.ink_budget} init={cfg.init_mode} t={rec['elapsed_s']:.0f}s",
                flush=True,
            )

        if step == steps - 1 or (step >= ema_start and step % 100 == 0):
            val_peak = _validation_score(ctx, ema.clamp(0.0, 1.0))
            if val_peak < best_val:
                best_val, best_patch = val_peak, ema.detach().clone()
            ctx.history.append(
                {"stage": stage_name, "step": step, "val_mean_peak": round(val_peak, 5)}
            )
            print(
                f"  [ema-val {stage_name} {step:4d}] mean_peak={val_peak:.3f} "
                f"(best={best_val:.3f})",
                flush=True,
            )

    return best_patch.detach().clamp(0.0, 1.0)


def _keep_refined(keep: bool, stage1_val: float, stage2_val: float) -> bool:
    """Whether the raw-refine patch replaces the first stage, judged on the val split."""
    return keep or stage2_val < stage1_val


_REPO_ROOT = Path(__file__).resolve().parents[3]


def _init_patch_provenance(init_patch_path: Path | None, root: Path) -> dict[str, str] | None:
    """Path and sha256 of the image a run starts from, so a freeze can name its parent."""
    if init_patch_path is None:
        return None
    resolved = init_patch_path.resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"--init-patch {init_patch_path} is not a file")
    repo = root.resolve()
    inside = resolved.is_relative_to(repo)
    path = resolved.relative_to(repo).as_posix() if inside else resolved.as_posix()

    return {"path": path, "sha256": sha256_file(resolved)}


def _initial_patch(
    cfg: PhotorealTrainConfig, device: torch.device, init_patch_path: Path | None
) -> torch.Tensor:
    if init_patch_path is not None:
        return load_patch_tensor(init_patch_path, cfg.patch_resolution, device)
    if cfg.init_mode == "pyramid_random":
        return init_patch(cfg.patch_resolution, "spectral_noise", cfg.seed, device)

    rng = torch.Generator().manual_seed(cfg.seed)
    size = (1, 3, cfg.patch_resolution, cfg.patch_resolution)
    noise = torch.randn(size, generator=rng)
    return (cfg.init_white_level + cfg.init_noise_std * noise).clamp(0.80, 0.995).to(device)


def train_photoreal_patch(
    cfg: PhotorealTrainConfig,
    train_photos: list[PreparedPhoto],
    val_photos: list[PreparedPhoto],
    drapes: list[BakedDrape],
    output_dir: Path,
    settings: ForgeSettings,
    *,
    init_patch_path: Path | None = None,
    log_every: int = 100,
) -> dict[str, object]:
    """Train an Epson-printable FNI or FPI patch on real COCO photo composites."""
    expected = PreparedFniPhoto if cfg.objective == "fni" else PreparedFpiPhoto
    if not train_photos or not val_photos or not drapes:
        raise ValueError("train_photos, val_photos, and drapes must be non-empty")
    if not all(isinstance(photo, expected) for photo in (*train_photos, *val_photos)):
        raise TypeError(f"{cfg.objective} training requires {expected.__name__} records")

    output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(settings.device)
    torch.manual_seed(cfg.seed)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    w_cm = cfg.physical_width_cm or cfg.physical_side_cm
    h_cm = cfg.physical_height_cm or cfg.physical_side_cm
    composite = cfg.composite.model_copy(
        update={
            "media": cfg.media,
            "fni_physical_side_cm": max(w_cm, h_cm),
            "fni_board_side_cm_range": cfg.board_side_cm_range,
            "fni_synthetic_arm_occlude_prob": cfg.fni_synthetic_arm_occlude_prob,
            "fpi_physical_side_cm": max(w_cm, h_cm),
            "fpi_size_range_cm": cfg.fpi_size_range_cm or cfg.composite.fpi_size_range_cm,
        }
    )
    cfg = cfg.model_copy(update={"composite": composite})
    board_size_meta = board_size_metadata(train_photos, cfg)
    printer = PrinterConfig(
        profile="epson_enhanced_matte",
        physical_width_cm=w_cm,
        physical_height_cm=h_cm,
        print_dpi=300,
    )
    paper_white = epson_paper_white_ref(printer, device)
    ensemble = YOLOEnsemble(list(cfg.models), weights_dir=settings.weights_dir, device=str(device))
    init_provenance = _init_patch_provenance(init_patch_path, _REPO_ROOT)
    init = _initial_patch(cfg, device, init_patch_path)
    ctx = _TrainContext(
        cfg,
        train_photos,
        val_photos,
        drapes,
        ensemble,
        printer,
        paper_white,
        np.random.default_rng(cfg.seed),
        torch.Generator(device="cpu").manual_seed(cfg.seed),
        device,
        cfg.use_bf16 and device.type == "cuda",
        time.perf_counter(),
        [],
    )
    stage1 = (
        _run_stage("pyramid", init, "pyramid", cfg.steps, cfg.lr, cfg.weight_decay, ctx, log_every)
        if cfg.steps > 0
        else init.detach().clamp(0.0, 1.0)
    )
    stage1_val = _validation_score(ctx, stage1)
    print(f"  [stage-select] stage1 mean_peak={stage1_val:.3f}", flush=True)
    final_patch = stage1
    if cfg.raw_refine_steps > 0:
        stage2 = _run_stage(
            "raw_refine",
            stage1,
            "raw",
            cfg.raw_refine_steps,
            cfg.raw_refine_lr,
            0.0,
            ctx,
            log_every,
        )
        stage2_val = _validation_score(ctx, stage2)
        keep_stage2 = _keep_refined(cfg.keep_raw_refine, stage1_val, stage2_val)
        print(
            f"  [stage-select] raw_refine mean_peak={stage2_val:.3f} keep={keep_stage2}",
            flush=True,
        )
        if keep_stage2:
            final_patch = stage2

    raw_path = output_dir / "patch_raw.png"
    print_path = output_dir / "patch_print_ready.png"
    soft_path = output_dir / "patch_epson_softproof.png"
    pdf_side_cm = max(w_cm, h_cm)
    pdf_grid = 1
    while pdf_side_cm / pdf_grid + 1.6 > 19.0:
        pdf_grid += 1
    pdf_grid = max(2, pdf_grid)
    pdf_path = output_dir / f"patch_print_sheet_letter_{pdf_grid}x{pdf_grid}.pdf"
    save_patch_pngs(final_patch, raw_path, print_path, printer)
    save_tiled_letter_pdf(final_patch, pdf_path, side_cm=pdf_side_cm)
    patch_to_image(epson_soft_proof_srgb(final_patch)).save(soft_path)
    final_printed = apply_printer_model(final_patch, printer, None, deterministic=True)
    final_ink_cmyk, final_ink_luma = compute_ink_coverage(final_printed, paper_white)

    elapsed = round(time.perf_counter() - ctx.started, 1)
    summary: dict[str, object] = {
        "config": cfg.model_dump(mode="json"),
        "media": cfg.media,
        "fni_mode": cfg.composite.fni_mode,
        "fpi_mode": cfg.composite.fpi_mode,
        "physical_side_cm": pdf_side_cm,
        "physical_width_cm": w_cm,
        "physical_height_cm": h_cm,
        **board_size_meta,
        "train_photos_count": len(train_photos),
        "val_photos_count": len(val_photos),
        "drapes_count": len(drapes),
        "elapsed_s": elapsed,
        "steps_per_sec": round((cfg.steps + cfg.raw_refine_steps) / max(elapsed, 0.1), 2),
        "peak_vram_mb": (
            round(float(torch.cuda.max_memory_allocated(device)) / 1e6, 1)
            if device.type == "cuda"
            else 0.0
        ),
        "raw_path": str(raw_path),
        "print_ready_path": str(print_path),
        "soft_proof_path": str(soft_path),
        "print_pdf_path": str(pdf_path),
        "final_tv": round(float(compute_tv_loss(final_patch).item()), 5),
        "final_nps": round(float(compute_nps_loss(final_patch).item()), 5),
        "final_gamut": round(float(compute_epson_gamut_loss(final_patch).item()), 5),
        "ink_coverage_cmyk": round(float(final_ink_cmyk.item()), 5),
        "ink_coverage_luma": round(float(final_ink_luma.item()), 5),
        "ink_budget": cfg.ink_budget,
        "init_mode": cfg.init_mode,
        "provenance": {"init_patch": init_provenance},
        "history": ctx.history,
    }
    (output_dir / "train_metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
