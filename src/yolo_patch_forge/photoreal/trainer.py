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

from yolo_patch_forge.attacks.losses import compute_nps_loss, compute_tv_loss
from yolo_patch_forge.attacks.patch_io import (
    patch_to_image,
    save_patch_pngs,
    save_tiled_letter_pdf,
)
from yolo_patch_forge.attacks.pyramid import (
    PatchParameterization,
    PatchParamStyle,
    patch_coarse_sizes,
)
from yolo_patch_forge.config import ForgeSettings, PrinterConfig
from yolo_patch_forge.models.yolo_adapter import YOLOEnsemble
from yolo_patch_forge.photoreal.batch_ops import (
    PreparedPhoto,
    composite_batch,
    forward_ensemble_step,
)
from yolo_patch_forge.photoreal.board_size import board_size_metadata
from yolo_patch_forge.photoreal.coco_photos import PreparedFniPhoto, PreparedFpiPhoto
from yolo_patch_forge.photoreal.config import CompositeConfig, EotConfig, PhotorealTrainConfig
from yolo_patch_forge.photoreal.drape_render import BakedDrape
from yolo_patch_forge.photoreal.feature_disrupt import CleanNeckCache, NeckFeatureCapture
from yolo_patch_forge.photoreal.frame_loss import CleanProbsCache
from yolo_patch_forge.photoreal.objectives import (
    _objective_terms,
    compute_ink_budget_loss,
    compute_ink_coverage,
    epson_paper_white_ref,
)
from yolo_patch_forge.photoreal.train_init import REPO_ROOT, init_patch_provenance, initial_patch
from yolo_patch_forge.photoreal.train_schedule import (
    cosine_lr,
    curriculum_eot,
    curriculum_size_range,
    keep_refined,
    sample_photo_indices,
)
from yolo_patch_forge.sim3d.epson_matte import compute_epson_gamut_loss, epson_soft_proof_srgb
from yolo_patch_forge.sim3d.isp import apply_printer_model
from yolo_patch_forge.sim3d.physical_optics import defocus_motion_blur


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
    clean_cache: CleanProbsCache | None = None
    neck_capture: NeckFeatureCapture | None = None
    clean_neck_cache: CleanNeckCache | None = None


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


def _validation_composites(cfg: PhotorealTrainConfig) -> list[CompositeConfig]:
    """Deterministic validation configs: the range midpoint, or lo/mid/hi with val_multi_size."""
    det_cfg = cfg.composite.model_copy(update={"deterministic": True})
    side_range = cfg.board_side_cm_range if cfg.objective == "fni" else cfg.fpi_size_range_cm
    if side_range is None:
        return [det_cfg]
    lo, hi = side_range
    mid = math.sqrt(lo * hi)
    sizes = (lo, mid, hi) if cfg.val_multi_size else (mid,)
    key = "fni_physical_side_cm" if cfg.objective == "fni" else "fpi_physical_side_cm"

    return [det_cfg.model_copy(update={key: size}) for size in sizes]


def _validation_blur(frames: torch.Tensor, sigma: float) -> torch.Tensor:
    batch = frames.shape[0]
    sigmas = torch.full((batch,), sigma, device=frames.device, dtype=torch.float32)
    zeros = torch.zeros_like(sigmas)
    blurred = defocus_motion_blur(frames.float(), sigmas, zeros, zeros).clamp(0.0, 1.0)

    return blurred.to(frames.dtype)


def _validation_score(ctx: _TrainContext, patch: torch.Tensor) -> float:
    composites = _validation_composites(ctx.cfg)
    blur_sigmas: tuple[float | None, ...] = (None,)
    if ctx.cfg.val_multi_size and ctx.cfg.blur_eot_prob > 0.0:
        blur_sigmas = (None, 1.8)
    total, count = 0.0, 0
    with torch.no_grad():
        for det_cfg in composites:
            for start in range(0, len(ctx.val_photos), ctx.cfg.batch_size):
                photos = ctx.val_photos[start : start + ctx.cfg.batch_size]
                drapes = [ctx.drapes[(start + i) % len(ctx.drapes)] for i in range(len(photos))]
                batch = composite_batch(
                    patch, photos, drapes, ctx.printer, det_cfg, None, ctx.cfg.objective
                )
                variants = [
                    batch.frames if sigma is None else _validation_blur(batch.frames, sigma)
                    for sigma in blur_sigmas
                ]
                for frames in variants:
                    for model in ctx.ensemble.models:
                        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=ctx.use_amp):
                            boxes, probs = model.forward_raw(frames)
                        _, failure = _objective_terms(
                            probs.float(), boxes.float(), batch.masks, batch.target_boxes, ctx.cfg
                        )
                        total += float(failure.sum().item())
                        count += int(failure.numel())

    return total / max(count, 1)


def _step_composite(cfg: PhotorealTrainConfig, step: int, steps: int) -> CompositeConfig:
    frac = cfg.size_curriculum_frac
    if frac <= 0.0:
        return cfg.composite
    updates: dict[str, object] = {}
    if cfg.objective == "fni":
        base_range = cfg.board_side_cm_range or cfg.composite.fni_board_side_cm_range
        updates["fni_board_side_cm_range"] = curriculum_size_range(base_range, step, steps, frac)
    else:
        base_range = cfg.fpi_size_range_cm or cfg.composite.fpi_size_range_cm
        updates["fpi_size_range_cm"] = curriculum_size_range(base_range, step, steps, frac)

    return cfg.composite.model_copy(update=updates)


def _run_stage(
    stage_name: str,
    init: torch.Tensor,
    param_style: PatchParamStyle,
    steps: int,
    peak_lr: float,
    weight_decay: float,
    ctx: _TrainContext,
    log_every: int,
) -> torch.Tensor:
    param = PatchParameterization(
        init,
        param_style=param_style,
        coarse_sizes=patch_coarse_sizes(ctx.cfg.pyramid_include_8px),
    ).to(ctx.device)
    optimizer = torch.optim.AdamW(
        param.parameters(), lr=peak_lr, betas=(ctx.cfg.adam_beta1, 0.999), weight_decay=weight_decay
    )
    ema = param.render().detach().clone()
    best_patch, best_val = ema.clone(), float("inf")
    ema_start = max(steps // 10, 1)
    photo_ema = np.full((len(ctx.train_photos),), 0.5, dtype=np.float64)
    model_ema = np.full((len(ctx.ensemble.models),), 0.3, dtype=np.float64)
    cfg = ctx.cfg
    base_eot = EotConfig.from_train_config(cfg)
    curriculum_frac = 0.0 if stage_name == "raw_refine" else cfg.eot_curriculum_frac

    for step in range(steps):
        lr = cosine_lr(step, steps, peak_lr, min(cfg.warmup_steps, ema_start), cfg.min_lr_ratio)
        step_eot, zoom_prob = curriculum_eot(
            base_eot, cfg.distance_zoom_prob, step, steps, curriculum_frac
        )
        for group in optimizer.param_groups:
            group["lr"] = lr
        indices = sample_photo_indices(
            len(ctx.train_photos), cfg.batch_size, ctx.np_rng, photo_ema, cfg.hard_photo_mining_frac
        )
        photos = [ctx.train_photos[i] for i in indices]
        drapes = [ctx.drapes[int(ctx.np_rng.integers(len(ctx.drapes)))] for _ in indices]

        optimizer.zero_grad(set_to_none=True)
        patch_now = param.render()
        batch = composite_batch(
            patch_now,
            photos,
            drapes,
            ctx.printer,
            _step_composite(cfg, step, steps),
            ctx.torch_rng,
            cfg.objective,
            zoom_min=cfg.distance_zoom_min,
            zoom_prob=zoom_prob,
            eot=step_eot,
            zoom_antialias=cfg.distance_zoom_antialias,
        )
        grad, attack, peaks, image_peaks = forward_ensemble_step(
            ctx.ensemble,
            batch,
            cfg,
            ctx.use_amp,
            step,
            model_ema,
            ctx.clean_cache,
            ctx.neck_capture,
            ctx.clean_neck_cache,
        )
        reg_loss, tv, nps, gamut, ink_cmyk, ink_luma = _regularization_loss(
            patch_now, cfg, ctx.printer, ctx.paper_white
        )
        torch.autograd.backward((batch.frames, reg_loss), (grad, None))
        for photo_idx, peak in zip(indices, image_peaks, strict=True):
            photo_ema[photo_idx] = 0.70 * photo_ema[photo_idx] + 0.30 * float(peak)
        torch.nn.utils.clip_grad_norm_(param.parameters(), max_norm=cfg.grad_clip_norm)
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


def _prepare_runtime(
    cfg: PhotorealTrainConfig, ensemble: YOLOEnsemble, device: torch.device
) -> CleanProbsCache | None:
    """Seed the clean-probability cache and switch frozen detectors to channels-last pixels."""
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")
        torch.backends.cudnn.benchmark = True
        if cfg.channels_last:
            for model in ensemble.models:
                model.net.to(memory_format=torch.channels_last)  # ty: ignore[no-matching-overload]
    if not cfg.clean_cache_enabled:
        return None

    return CleanProbsCache(max_entries=cfg.clean_cache_max_entries)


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
    board_size_meta = board_size_metadata(cast(list[PreparedFniPhoto], train_photos), cfg)
    printer = PrinterConfig(
        profile="epson_enhanced_matte",
        physical_width_cm=w_cm,
        physical_height_cm=h_cm,
        print_dpi=300,
    )
    paper_white = epson_paper_white_ref(printer, device)
    ensemble = YOLOEnsemble(list(cfg.models), weights_dir=settings.weights_dir, device=str(device))
    clean_cache = _prepare_runtime(cfg, ensemble, device)
    feat_disrupt = cfg.objective == "fni" and cfg.fni_feat_disrupt_weight > 0.0
    neck_capture = NeckFeatureCapture(ensemble) if feat_disrupt else None
    clean_neck_cache = (
        CleanNeckCache(max_entries=cfg.clean_cache_max_entries)
        if feat_disrupt and cfg.clean_cache_enabled
        else None
    )
    init_provenance = init_patch_provenance(init_patch_path, REPO_ROOT)
    init = initial_patch(cfg, device, init_patch_path)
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
        clean_cache,
        neck_capture,
        clean_neck_cache,
    )
    try:
        stage1 = (
            _run_stage(
                cfg.param_style,
                init,
                cfg.param_style,
                cfg.steps,
                cfg.lr,
                cfg.weight_decay,
                ctx,
                log_every,
            )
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
            keep_stage2 = keep_refined(cfg.keep_raw_refine, stage1_val, stage2_val)
            print(
                f"  [stage-select] raw_refine mean_peak={stage2_val:.3f} keep={keep_stage2}",
                flush=True,
            )
            if keep_stage2:
                final_patch = stage2
    finally:
        if neck_capture is not None:
            neck_capture.remove()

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
        "clean_cache_entries": len(clean_cache) if clean_cache is not None else 0,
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
