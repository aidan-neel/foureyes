"""Pure scheduling and sampling helpers for the photoreal trainer loop."""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
import torch

from yolo_patch_forge.photoreal.config import CompositeConfig, EotConfig, PhotorealTrainConfig


def cosine_lr(step: int, total: int, peak: float, warmup: int, min_ratio: float) -> float:
    """Warm up linearly, then decay the learning rate on a cosine to `min_ratio * peak`."""
    if step < warmup:
        return peak * float(step + 1) / float(max(warmup, 1))
    frac = float(step - warmup) / float(max(total - warmup, 1))

    return peak * (min_ratio + (1.0 - min_ratio) * 0.5 * (1.0 + math.cos(math.pi * frac)))


def sample_photo_indices(
    count: int,
    batch_size: int,
    rng: np.random.Generator,
    photo_peak_ema: np.ndarray,
    hard_frac: float,
) -> list[int]:
    """Draw a batch of photo indices, weighting the tail toward previously hard photos."""
    n_hard = int(round(batch_size * max(min(hard_frac, 0.75), 0.0)))
    picked = [int(i) for i in rng.integers(count, size=batch_size - n_hard)]
    if n_hard <= 0:
        return picked
    weights = np.power(np.clip(photo_peak_ema, 0.0, 1.0) + 0.04, 2.5)
    draws = rng.choice(count, size=n_hard, replace=n_hard > count, p=weights / weights.sum())

    return picked + [int(i) for i in draws]


def active_model_indices(step: int, n_models: int, core_count: int, aux_per_step: int) -> list[int]:
    """Rotate the auxiliary detectors through each step while the core models stay active."""
    core = list(range(min(core_count, n_models)))
    aux_pool = list(range(len(core), n_models))
    if not aux_pool or aux_per_step <= 0 or aux_per_step >= len(aux_pool):
        return list(range(n_models))
    start = (step * aux_per_step) % len(aux_pool)

    return core + [aux_pool[(start + i) % len(aux_pool)] for i in range(aux_per_step)]


def combine_model_grads(
    grads: list[torch.Tensor],
    weights: list[float],
    *,
    pcgrad: bool = False,
    rng: np.random.Generator | None = None,
) -> torch.Tensor:
    """Sum model gradients after normalising each to unit norm, then to the mean norm.

    A detector with a large raw gradient (e.g. `yolov8s` on textured frames) otherwise drowns the
    smaller model's direction in the shared frame gradient. Dividing each by its L2 norm and
    rescaling by the batch's mean norm keeps every active model's direction weighted by its model
    weight instead of by its gradient magnitude. With `pcgrad`, each model's unit gradient is
    projected away from any conflicting model gradient before combining.
    """
    if not grads:
        raise ValueError("combine_model_grads needs at least one gradient")
    if len(grads) != len(weights):
        raise ValueError(f"expected one weight per gradient, got {len(grads)} and {len(weights)}")
    norms = torch.stack([grad.norm() for grad in grads]).clamp_min(1e-8)
    scale = norms.mean()
    unit = [grad / norm for grad, norm in zip(grads, norms, strict=True)]
    if pcgrad and len(unit) > 1:
        projected = [_project_pcgrad(unit, idx, rng) for idx in range(len(unit))]
    else:
        projected = unit
    total = torch.zeros_like(grads[0])
    for grad, weight in zip(projected, weights, strict=True):
        total = total + grad * scale * weight

    return total


def _project_pcgrad(
    unit_grads: list[torch.Tensor], idx: int, rng: np.random.Generator | None
) -> torch.Tensor:
    current = unit_grads[idx].clone()
    others = [j for j in range(len(unit_grads)) if j != idx]
    if rng is not None:
        rng.shuffle(others)
    for other_idx in others:
        other = unit_grads[other_idx]
        dot = (current * other).sum()
        if dot < 0.0:
            denom = other.square().sum().clamp_min(1e-12)
            current = current - (dot / denom) * other

    return current


def keep_refined(keep: bool, stage1_val: float, stage2_val: float) -> bool:
    """Whether the raw-refine patch replaces the first stage, judged on the val split."""
    return keep or stage2_val < stage1_val


def curriculum_size_range(
    size_range: tuple[float, float] | None, step: int, steps: int, frac: float
) -> tuple[float, float] | None:
    """Coarse-to-fine size curriculum: start near the large end, then widen down to `lo`."""
    if size_range is None or frac <= 0.0 or steps <= 1:
        return size_range
    lo, hi = size_range
    progress = min(1.0, step / max(1.0, frac * steps))
    start_lo = max(lo, 0.70 * hi)
    cur_lo = start_lo + (lo - start_lo) * progress

    return (cur_lo, hi)


def curriculum_eot(
    eot: EotConfig, zoom_prob: float, step: int, steps: int, frac: float
) -> tuple[EotConfig, float]:
    """Ramp EoT probabilities and blur sizes from clean during the first `frac` of steps."""
    if frac <= 0.0:
        return eot, zoom_prob
    progress = eot_curriculum_progress(step, steps, frac)
    if progress >= 1.0:
        return eot, zoom_prob
    blur_scale = 0.3 + 0.7 * progress
    scaled = replace(
        eot,
        blur_eot_prob=eot.blur_eot_prob * progress,
        blur_eot_max_sigma=eot.blur_eot_max_sigma * blur_scale,
        blur_eot_max_motion_len=eot.blur_eot_max_motion_len * blur_scale,
        discolor_eot_prob=eot.discolor_eot_prob * progress,
        shadow_eot_prob=eot.shadow_eot_prob * progress,
        patch_cutout_prob=eot.patch_cutout_prob * progress,
    )

    return scaled, zoom_prob * progress


def eot_curriculum_progress(step: int, steps: int, frac: float) -> float:
    """Ramp progress in `[0, 1]` over the first `frac` of steps; 1 when curriculum is off."""
    if frac <= 0.0:
        return 1.0

    return min(1.0, step / max(1.0, frac * steps))


def annealed_feat_disrupt_weight(
    weight: float, step: int, steps: int, *, anneal: bool, raw_refine: bool = False
) -> float:
    """Cosine-anneal the neck disruption weight from 1.0x to 0.25x; raw refine holds 0.25x."""
    if not anneal or weight <= 0.0:
        return weight
    if raw_refine:
        return 0.25 * weight
    frac = min(1.0, max(0.0, step / float(max(steps - 1, 1))))
    scale = 0.25 + 0.75 * 0.5 * (1.0 + math.cos(math.pi * frac))

    return weight * scale


def sample_multi_res_size(
    base_size: int,
    sizes: tuple[int, ...] | None,
    step: int,
    warmup_steps: int,
    rng: np.random.Generator,
) -> int:
    """Pick `base_size` or a uniform `sizes` entry, keeping the base size half the time."""
    if not sizes or step < warmup_steps:
        return base_size
    if float(rng.random()) < 0.5:
        return base_size

    return int(sizes[int(rng.integers(len(sizes)))])


def validation_composites(cfg: PhotorealTrainConfig) -> list[CompositeConfig]:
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


def step_composite(cfg: PhotorealTrainConfig, step: int, steps: int) -> CompositeConfig:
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
