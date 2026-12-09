"""High-throughput batched GPU Dust II Person-FNI trainer over baked 3D OptiX G-buffers."""

from __future__ import annotations

import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import torch
import torch.nn.functional as F

from yolo_patch_forge.attacks.gbuffer_objectives import (
    compute_all_anchor_fni_loss,
    compute_region_fpi_loss,
    fni_failure_scores,
    fpi_failure_scores,
)
from yolo_patch_forge.attacks.losses import compute_nps_loss, compute_tv_loss
from yolo_patch_forge.attacks.patch_io import (
    load_patch_tensor,
    patch_to_image,
    save_patch_pngs,
    save_tiled_letter_pdf,
)
from yolo_patch_forge.attacks.pyramid import PatchParameterization, init_patch
from yolo_patch_forge.config import (
    ForgeSettings,
    InitMode,
    ParamStyle,
    PrinterConfig,
)
from yolo_patch_forge.models.yolo_adapter import YOLOEnsemble
from yolo_patch_forge.sim3d.dust2_gbuffer import (
    Dust2GBufferEoT,
    Dust2GBufferView,
    composite_gbuffer_batch_masked,
)
from yolo_patch_forge.sim3d.epson_matte import compute_epson_gamut_loss, epson_soft_proof_srgb


@dataclass(frozen=True)
class Dust2GBufferTrainConfig:
    """Batched 3D G-buffer Dust II optimization config for FNI (hide) or FPI (hallucinate)."""

    name: str = "dust2_fni_gbuffer"
    objective: Literal["fni", "fpi"] = "fni"
    physical_side_cm: float = 34.0
    fpi_topk: int = 8
    fpi_class_margin: float = 0.1
    models: tuple[str, ...] = (
        "yolo11n.pt",
        "yolov8n.pt",
        "yolo11s.pt",
        "yolov8s.pt",
        "yolov8m.pt",
        "yolo11l.pt",
    )
    core_models_count: int = 2
    aux_models_per_step: int = 2
    target_class_id: int = 0
    steps: int = 600
    raw_refine_steps: int = 600
    raw_refine_lr: float = 0.025
    batch_size: int = 12
    patch_resolution: int = 256
    param_style: ParamStyle = "pyramid"
    init_mode: InitMode = "spectral_noise"
    init_patch_path: str | None = None
    lr: float = 0.08
    weight_decay: float = 0.015
    min_lr_ratio: float = 0.04
    warmup_steps: int = 30
    ema_decay: float = 0.985
    attack_weight: float = 1.0
    tv_weight: float = 0.22
    tv_ceiling: float | None = None
    nps_weight: float = 0.05
    nps_ceiling: float | None = None
    gamut_weight: float = 0.08
    lse_beta: float = 8.0
    topk_anchors: int = 32
    fni_margin: float = 0.0
    decoy_class_id: int | None = None
    decoy_weight: float = 0.0
    adaptive_agent_sampling: bool = True
    hard_view_mining_frac: float = 0.5
    aux_loss_boost: float = 1.25
    worst_model_weight: float = 0.0
    use_bf16: bool = True
    seed: int = 42
    eot: Dust2GBufferEoT = Dust2GBufferEoT()


def _cosine_lr(step: int, total: int, peak: float, warmup: int, min_ratio: float) -> float:
    if step < warmup:
        return peak * float(step + 1) / float(max(warmup, 1))
    frac = float(step - warmup) / float(max(total - warmup, 1))

    return peak * (min_ratio + (1.0 - min_ratio) * 0.5 * (1.0 + math.cos(math.pi * frac)))


def _sample_hard_and_stratified(
    by_agent: dict[str, list[int]],
    batch_size: int,
    rng: np.random.Generator,
    view_peak_ema: np.ndarray,
    hard_frac: float,
) -> list[int]:
    """Mix stratified baseline coverage with online per-view hard-example mining."""
    agents = list(by_agent.keys())
    n_hard = int(round(batch_size * max(min(hard_frac, 0.75), 0.0)))
    n_base = batch_size - n_hard
    picked: list[int] = []

    for i in range(n_base):
        pool = by_agent[agents[i % len(agents)]]
        picked.append(pool[int(rng.integers(len(pool)))])

    if n_hard > 0:
        weights = np.power(np.clip(view_peak_ema, 0.0, 1.0) + 0.04, 2.5)
        probs = weights / weights.sum()
        draws = rng.choice(len(view_peak_ema), size=n_hard, replace=False, p=probs)
        picked.extend(int(idx) for idx in draws)

    return picked


GBufferBatch = tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]


def _stack_batch(views: list[Dust2GBufferView], indices: list[int]) -> GBufferBatch:
    l_black = torch.stack([views[i].l_black for i in indices], dim=0)
    e_irrad = torch.stack([views[i].e_irrad for i in indices], dim=0)
    uv_grid = torch.stack([views[i].uv_grid for i in indices], dim=0)
    view_masks = [m for i in indices if (m := views[i].mask) is not None]
    masks = torch.stack(view_masks, dim=0) if len(view_masks) == len(indices) else None

    return l_black, e_irrad, uv_grid, masks


def _objective_terms(
    probs: torch.Tensor,
    boxes: torch.Tensor,
    masks: torch.Tensor | None,
    cfg: Dust2GBufferTrainConfig,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return `(loss, per-image failure score)` for the configured attack objective."""
    if cfg.objective == "fpi":
        if masks is None:
            raise ValueError("FPI objective needs G-buffer views baked with patch masks")
        loss = compute_region_fpi_loss(
            probs,
            boxes,
            masks,
            cfg.target_class_id,
            topk=cfg.fpi_topk,
            class_margin=cfg.fpi_class_margin,
        )
        return loss, fpi_failure_scores(probs, boxes, masks, cfg.target_class_id)

    loss = compute_all_anchor_fni_loss(
        probs,
        cfg.target_class_id,
        lse_beta=cfg.lse_beta,
        topk=cfg.topk_anchors,
        fni_margin=cfg.fni_margin,
        decoy_class_id=cfg.decoy_class_id,
        decoy_weight=cfg.decoy_weight,
    )
    return loss, fni_failure_scores(probs, cfg.target_class_id)


def _active_model_indices(
    step: int, n_models: int, core_count: int, aux_per_step: int
) -> list[int]:
    """Include core models plus a deterministic rotating slice of auxiliary transfer models."""
    core = list(range(min(core_count, n_models)))
    aux_pool = list(range(len(core), n_models))
    if not aux_pool or aux_per_step <= 0 or aux_per_step >= len(aux_pool):
        return list(range(n_models))

    start = (step * aux_per_step) % len(aux_pool)
    aux = [aux_pool[(start + i) % len(aux_pool)] for i in range(aux_per_step)]

    return core + aux


def _forward_ensemble_step(
    ensemble: YOLOEnsemble,
    frames: torch.Tensor,
    masks: torch.Tensor | None,
    cfg: Dust2GBufferTrainConfig,
    use_amp: bool,
    step: int,
    model_peak_ema: np.ndarray,
) -> tuple[torch.Tensor, float, dict[str, float], np.ndarray]:
    """Accumulate `dL/dframes` across active ensemble models with optional worst-model balance."""
    frames_det = frames.detach().requires_grad_(True)
    active_ids = _active_model_indices(
        step, len(ensemble.models), cfg.core_models_count, cfg.aux_models_per_step
    )
    base_w = np.array(
        [cfg.aux_loss_boost if idx >= cfg.core_models_count else 1.0 for idx in active_ids],
        dtype=np.float64,
    )
    base_w /= base_w.sum()
    if cfg.worst_model_weight > 0.0 and len(active_ids) > 1:
        peaks_active = np.array([model_peak_ema[idx] for idx in active_ids], dtype=np.float64)
        hard_w = np.power(np.clip(peaks_active, 0.0, 1.0) + 0.04, 2.0)
        hard_w /= hard_w.sum()
        weights = (1.0 - cfg.worst_model_weight) * base_w + cfg.worst_model_weight * hard_w
    else:
        weights = base_w

    per_model_losses: list[float] = []
    per_model_peaks: dict[str, float] = {}
    per_img_peak_sum = np.zeros((frames.shape[0],), dtype=np.float64)

    for idx, w in zip(active_ids, weights.tolist(), strict=True):
        model = ensemble.models[idx]
        name = cfg.models[idx]
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            boxes, probs = model.forward_raw(frames_det)
        loss_m, fail = _objective_terms(probs.float(), boxes.float(), masks, cfg)
        (loss_m * (w * cfg.attack_weight)).backward()
        per_model_losses.append(float(loss_m.detach().item()))
        img_peaks = fail.cpu().numpy()
        per_img_peak_sum += img_peaks
        mean_pk = float(img_peaks.mean())
        model_peak_ema[idx] = 0.85 * model_peak_ema[idx] + 0.15 * mean_pk
        per_model_peaks[name] = mean_pk

    assert frames_det.grad is not None
    mean_loss = float(np.mean(per_model_losses))

    return frames_det.grad, mean_loss, per_model_peaks, per_img_peak_sum / float(len(active_ids))


def _run_stage(
    stage_name: str,
    init: torch.Tensor,
    param_style: ParamStyle,
    steps: int,
    peak_lr: float,
    weight_decay: float,
    cfg: Dust2GBufferTrainConfig,
    views: list[Dust2GBufferView],
    by_agent: dict[str, list[int]],
    val_batch: GBufferBatch,
    ensemble: YOLOEnsemble,
    printer: PrinterConfig,
    np_rng: np.random.Generator,
    torch_rng: torch.Generator,
    device: torch.device,
    use_amp: bool,
    started: float,
    log_every: int,
    history: list[dict[str, object]],
) -> torch.Tensor:
    """Run one optimization stage (`pyramid` or `raw`) and return the best EMA patch."""
    param = PatchParameterization(init, param_style=param_style).to(device)
    optimizer = torch.optim.AdamW(param.parameters(), lr=peak_lr, weight_decay=weight_decay)
    ema = param.render().detach().clone()
    best_patch = ema.clone()
    best_val_peak = float("inf")
    ema_start = max(steps // 10, 1)
    det_eot = Dust2GBufferEoT(deterministic=True)
    val_black, val_irrad, val_uv, val_masks = val_batch
    view_peak_ema = np.full((len(views),), 0.5, dtype=np.float64)
    model_peak_ema = np.full((len(ensemble.models),), 0.3, dtype=np.float64)

    for step in range(steps):
        lr = _cosine_lr(
            step, steps, peak_lr, min(cfg.warmup_steps, max(steps // 10, 1)), cfg.min_lr_ratio
        )
        for group in optimizer.param_groups:
            group["lr"] = lr

        hard_frac = (
            cfg.hard_view_mining_frac if (cfg.adaptive_agent_sampling and step >= 30) else 0.0
        )
        indices = _sample_hard_and_stratified(
            by_agent, cfg.batch_size, np_rng, view_peak_ema, hard_frac
        )
        l_black, e_irrad, uv_grid, masks = _stack_batch(views, indices)

        optimizer.zero_grad(set_to_none=True)
        patch = param.render()
        frames, frame_masks = composite_gbuffer_batch_masked(
            patch, l_black, e_irrad, uv_grid, masks, printer, cfg.eot, torch_rng
        )
        grad_frames, atk_loss, peaks, img_peaks = _forward_ensemble_step(
            ensemble, frames, frame_masks, cfg, use_amp, step, model_peak_ema
        )
        frames.backward(grad_frames)

        for v_idx, pk in zip(indices, img_peaks, strict=True):
            view_peak_ema[v_idx] = 0.70 * view_peak_ema[v_idx] + 0.30 * float(pk)

        patch_reg = param.render()
        tv = compute_tv_loss(patch_reg)
        nps = compute_nps_loss(patch_reg)
        gamut = compute_epson_gamut_loss(patch_reg)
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
        reg_loss = tv_term + nps_term + cfg.gamut_weight * gamut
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
            mean_peak = float(np.mean(list(peaks.values())))
            rec: dict[str, object] = {
                "stage": stage_name,
                "step": step,
                "lr": round(lr, 5),
                "atk": round(atk_loss, 4),
                "mean_peak": round(mean_peak, 4),
                "peaks": {k: round(v, 3) for k, v in peaks.items()},
                "tv": round(float(tv.detach().item()), 4),
                "nps": round(float(nps.detach().item()), 4),
                "gamut": round(float(gamut.detach().item()), 4),
                "elapsed_s": round(time.perf_counter() - started, 1),
            }
            history.append(rec)
            peak_str = " ".join(f"{k.replace('.pt', '')}={v:.3f}" for k, v in peaks.items())
            print(
                f"[{stage_name} {cfg.name}] step {step:4d}/{steps} | atk={atk_loss:.3f} "
                f"{peak_str} | tv={rec['tv']:.3f} nps={rec['nps']:.3f} t={rec['elapsed_s']:.0f}s",
                flush=True,
            )

        if step >= ema_start and (step % 200 == 0 or step == steps - 1):
            with torch.no_grad():
                val_peaks: list[float] = []
                for v_start in range(0, val_black.shape[0], 12):
                    v_end = min(v_start + 12, val_black.shape[0])
                    val_frames, val_fmasks = composite_gbuffer_batch_masked(
                        ema.clamp(0.0, 1.0),
                        val_black[v_start:v_end],
                        val_irrad[v_start:v_end],
                        val_uv[v_start:v_end],
                        None if val_masks is None else val_masks[v_start:v_end],
                        printer,
                        det_eot,
                    )
                    for model in ensemble.models:
                        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                            vboxes, vprobs = model.forward_raw(val_frames)
                        with torch.no_grad():
                            _, vfail = _objective_terms(
                                vprobs.float(), vboxes.float(), val_fmasks, cfg
                            )
                        val_peaks.append(float(vfail.mean().item()))
                val_mean = float(np.mean(val_peaks))
                if val_mean < best_val_peak:
                    best_val_peak = val_mean
                    best_patch = ema.detach().clone()
                print(
                    f"  [ema-val {stage_name} {step:4d}] mean_peak={val_mean:.3f} "
                    f"(best={best_val_peak:.3f})",
                    flush=True,
                )

    return best_patch.detach().clamp(0.0, 1.0)


def train_dust2_gbuffer_patch(
    cfg: Dust2GBufferTrainConfig,
    views: list[Dust2GBufferView],
    output_dir: Path,
    settings: ForgeSettings,
    *,
    log_every: int = 100,
) -> dict[str, object]:
    """Train a CS2 agent T-shirt Person-FNI patch at high throughput on baked 3D G-buffers."""
    if not views:
        raise ValueError("views must be non-empty")

    output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(settings.device)
    torch.manual_seed(cfg.seed)
    np_rng = np.random.default_rng(cfg.seed)
    torch_rng = torch.Generator(device="cpu").manual_seed(cfg.seed)

    printer = PrinterConfig(
        profile="epson_enhanced_matte",
        physical_width_cm=cfg.physical_side_cm,
        physical_height_cm=cfg.physical_side_cm,
        print_dpi=300,
    )
    ensemble = YOLOEnsemble(list(cfg.models), weights_dir=settings.weights_dir, device=str(device))

    if cfg.init_patch_path is not None:
        init = load_patch_tensor(Path(cfg.init_patch_path), cfg.patch_resolution, str(device))
    else:
        init = init_patch(cfg.patch_resolution, cfg.init_mode, cfg.seed, device)

    by_agent: dict[str, list[int]] = {}
    for i, view in enumerate(views):
        by_agent.setdefault(view.agent_id, []).append(i)

    seen_vp: set[tuple[str, float, float]] = set()
    val_indices: list[int] = []
    for i, view in enumerate(views):
        key = (view.agent_id, view.distance_m, view.azimuth_deg)
        if key not in seen_vp:
            seen_vp.add(key)
            val_indices.append(i)
    val_batch = _stack_batch(views, val_indices)

    use_amp = cfg.use_bf16 and device.type == "cuda"
    history: list[dict[str, object]] = []
    started = time.perf_counter()

    shared = (
        cfg,
        views,
        by_agent,
        val_batch,
        ensemble,
        printer,
        np_rng,
        torch_rng,
        device,
        use_amp,
        started,
        log_every,
        history,
    )
    stage1_patch = (
        _run_stage(
            cfg.param_style, init, cfg.param_style, cfg.steps, cfg.lr, cfg.weight_decay, *shared
        )
        if cfg.steps > 0
        else init.detach().clamp(0.0, 1.0)
    )
    final_patch = (
        _run_stage(
            "raw_refine", stage1_patch, "raw", cfg.raw_refine_steps, cfg.raw_refine_lr, 0.0, *shared
        )
        if cfg.raw_refine_steps > 0
        else stage1_patch
    )

    raw_path = output_dir / "patch_raw.png"
    print_path = output_dir / "patch_print_ready.png"
    soft_path = output_dir / "patch_epson_softproof.png"
    tiled_pdf = output_dir / "patch_print_sheet_letter_2x2.pdf"
    save_patch_pngs(final_patch, raw_path, print_path, printer)
    save_tiled_letter_pdf(final_patch, tiled_pdf, side_cm=printer.physical_width_cm)
    patch_to_image(epson_soft_proof_srgb(final_patch)).save(soft_path)

    total_steps = cfg.steps + cfg.raw_refine_steps
    elapsed = round(time.perf_counter() - started, 1)
    summary: dict[str, object] = {
        "config": asdict(cfg),
        "views_count": len(views),
        "elapsed_s": elapsed,
        "steps_per_sec": round(total_steps / max(elapsed, 0.1), 2),
        "raw_path": str(raw_path),
        "print_ready_path": str(print_path),
        "soft_proof_path": str(soft_path),
        "final_tv": round(float(compute_tv_loss(final_patch).item()), 4),
        "final_nps": round(float(compute_nps_loss(final_patch).item()), 4),
        "final_gamut": round(float(compute_epson_gamut_loss(final_patch).item()), 4),
        "history": history,
    }
    (output_dir / "train_metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    return summary
