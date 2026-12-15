"""Pure scheduling and sampling helpers for the photoreal trainer loop."""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
import torch

from yolo_patch_forge.photoreal.config import EotConfig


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


def combine_model_grads(grads: list[torch.Tensor], weights: list[float]) -> torch.Tensor:
    """Sum model gradients after normalising each to unit norm, then to the mean norm.

    A detector with a large raw gradient (e.g. `yolov8s` on textured frames) otherwise drowns the
    smaller model's direction in the shared frame gradient. Dividing each by its L2 norm and
    rescaling by the batch's mean norm keeps every active model's direction weighted by its model
    weight instead of by its gradient magnitude.
    """
    if not grads:
        raise ValueError("combine_model_grads needs at least one gradient")
    if len(grads) != len(weights):
        raise ValueError(f"expected one weight per gradient, got {len(grads)} and {len(weights)}")
    norms = torch.stack([grad.norm() for grad in grads]).clamp_min(1e-8)
    scale = norms.mean()
    total = torch.zeros_like(grads[0])
    for grad, weight, norm in zip(grads, weights, norms, strict=True):
        total = total + (grad / norm) * scale * weight

    return total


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
    progress = min(1.0, step / max(1.0, frac * steps))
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
