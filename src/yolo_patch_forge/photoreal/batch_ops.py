"""Per-step photoreal compositing and the ensemble forward/gradient pass."""

from __future__ import annotations

from dataclasses import dataclass
from typing import cast

import numpy as np
import torch

from yolo_patch_forge.attacks.losses import Box
from yolo_patch_forge.config import PrinterConfig
from yolo_patch_forge.models.yolo_adapter import YOLOEnsemble
from yolo_patch_forge.photoreal.coco_photos import PreparedFniPhoto, PreparedFpiPhoto
from yolo_patch_forge.photoreal.compositor import composite_fni_batch, composite_fpi_batch
from yolo_patch_forge.photoreal.config import CompositeConfig, PhotorealTrainConfig
from yolo_patch_forge.photoreal.drape_render import BakedDrape
from yolo_patch_forge.photoreal.frame_loss import CleanProbsCache, forward_clean_probs
from yolo_patch_forge.photoreal.guard_weight import guard_size_weight
from yolo_patch_forge.photoreal.objectives import _objective_terms
from yolo_patch_forge.photoreal.train_schedule import active_model_indices, combine_model_grads
from yolo_patch_forge.photoreal.train_transforms import maybe_distance_zoom

PreparedPhoto = PreparedFniPhoto | PreparedFpiPhoto


@dataclass(frozen=True)
class PhotoBatch:
    """One composited batch plus the geometry and clean pass its loss needs."""

    frames: torch.Tensor
    masks: torch.Tensor
    target_boxes: list[Box] | None
    clean: torch.Tensor | None = None
    board_side_cm: torch.Tensor | None = None
    image_ids: tuple[int, ...] = ()
    flips: tuple[bool, ...] = ()
    zoomed: bool = False


def _apply_synthetic_arm_occlusion(
    frames: torch.Tensor,
    masks: torch.Tensor,
    clean: torch.Tensor,
    occlude_prob: float,
    rng: torch.Generator | None,
) -> torch.Tensor:
    if occlude_prob <= 0.0:
        return frames

    b, _, h, w = frames.shape
    device = frames.device
    chosen = (torch.rand((b,), generator=rng) < occlude_prob).to(device)
    xs = torch.linspace(-1.0, 1.0, w, device=device)
    ys = torch.linspace(-1.0, 1.0, h, device=device)
    angle = (torch.rand((b,), generator=rng).to(device) - 0.5) * 1.4
    offset = (torch.rand((b,), generator=rng).to(device) - 0.5) * 1.3
    width = 0.04 + 0.10 * torch.rand((b,), generator=rng).to(device)
    coord = xs.view(1, 1, w) * angle.cos().view(b, 1, 1) + ys.view(1, h, 1) * angle.sin().view(
        b, 1, 1
    )
    stripe = ((coord - offset.view(b, 1, 1)).abs() <= width.view(b, 1, 1)).to(frames.dtype)
    stripe = stripe.unsqueeze(1) * masks * chosen.view(b, 1, 1, 1).to(frames.dtype)

    return frames * (1.0 - stripe) + clean.to(frames.dtype) * stripe


def _apply_train_lighting_jitter(frames: torch.Tensor, rng: torch.Generator | None) -> torch.Tensor:
    exposure = (0.92 + 0.16 * torch.rand((), generator=rng)).to(frames.device)
    contrast = (0.92 + 0.16 * torch.rand((), generator=rng)).to(frames.device)
    tint = (0.96 + 0.08 * torch.rand((1, 3, 1, 1), generator=rng)).to(frames.device)
    frames = (frames - 0.5) * contrast + 0.5

    return (frames * exposure * tint).clamp(0.0, 1.0)


def _fni_training_eot(
    frames: torch.Tensor,
    masks: torch.Tensor,
    clean: torch.Tensor,
    cfg: CompositeConfig,
    rng: torch.Generator | None,
) -> torch.Tensor:
    frames = _apply_synthetic_arm_occlusion(
        frames, masks, clean, cfg.fni_synthetic_arm_occlude_prob, rng
    )

    return _apply_train_lighting_jitter(frames, rng)


def composite_batch(
    patch: torch.Tensor,
    photos: list[PreparedPhoto],
    drapes: list[BakedDrape],
    printer: PrinterConfig,
    cfg: CompositeConfig,
    rng: torch.Generator | None,
    objective: str,
    *,
    zoom_min: float = 1.0,
    zoom_prob: float = 0.0,
) -> PhotoBatch:
    """Composite the patch onto a photo batch, then apply the optional far-distance zoom-out."""
    image_ids = tuple(photo.image_id for photo in photos)
    if objective == "fpi":
        frames, masks, _ = composite_fpi_batch(
            patch, cast(list[PreparedFpiPhoto], photos), drapes, printer, cfg, rng
        )
        zoom = maybe_distance_zoom(
            frames, masks, None, None, min_scale=zoom_min, prob=zoom_prob, rng=rng
        )
        return PhotoBatch(zoom.frames, zoom.masks, None, image_ids=image_ids, zoomed=zoom.zoomed)

    fni_photos = cast(list[PreparedFniPhoto], photos)
    no_flip = cfg.model_copy(update={"hflip_prob": 0.0})
    sides_cm: list[float] = []
    frames, masks = composite_fni_batch(
        patch, fni_photos, drapes, printer, no_flip, rng, board_side_cm_out=sides_cm
    )
    target_boxes = [photo.gt_person_box for photo in fni_photos]
    board_side_cm = torch.tensor(sides_cm, dtype=torch.float32) if sides_cm else None
    flips: tuple[bool, ...] = tuple(False for _ in image_ids)
    if cfg.deterministic:
        zoom = maybe_distance_zoom(
            frames, masks, None, target_boxes, min_scale=zoom_min, prob=zoom_prob, rng=rng
        )
        return PhotoBatch(
            zoom.frames,
            zoom.masks,
            zoom.target_boxes,
            board_side_cm=board_side_cm,
            image_ids=image_ids,
            zoomed=zoom.zoomed,
        )

    clean = torch.stack([p.image_srgb.to(frames.device).float() for p in fni_photos])
    if cfg.hflip_prob > 0.0:
        flip_mask = torch.rand((len(photos),), generator=rng) < cfg.hflip_prob
        flips = tuple(bool(flip) for flip in flip_mask.tolist())
        selector = flip_mask.view(-1, 1, 1, 1).to(frames.device)
        frames = torch.where(selector, torch.flip(frames, dims=(3,)), frames)
        masks = torch.where(selector, torch.flip(masks, dims=(3,)), masks)
        clean = torch.where(selector, torch.flip(clean, dims=(3,)), clean)
        width = float(frames.shape[-1])
        target_boxes = [
            (width - x2, y1, width - x1, y2) if flip else (x1, y1, x2, y2)
            for (x1, y1, x2, y2), flip in zip(target_boxes, flips, strict=True)
        ]
    frames = _fni_training_eot(frames, masks, clean, cfg, rng)
    zoom = maybe_distance_zoom(
        frames, masks, clean, target_boxes, min_scale=zoom_min, prob=zoom_prob, rng=rng
    )
    return PhotoBatch(
        zoom.frames,
        zoom.masks,
        zoom.target_boxes,
        zoom.clean,
        board_side_cm,
        image_ids,
        flips,
        zoom.zoomed,
    )


def forward_ensemble_step(
    ensemble: YOLOEnsemble,
    batch: PhotoBatch,
    cfg: PhotorealTrainConfig,
    use_amp: bool,
    step: int,
    model_peak_ema: np.ndarray,
    clean_cache: CleanProbsCache | None = None,
) -> tuple[torch.Tensor, float, dict[str, float], np.ndarray]:
    """Backpropagate the weighted multi-model objective into one frame-gradient tensor."""
    frames_det = batch.frames.detach().requires_grad_(True)
    active = active_model_indices(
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

    channels_last = cfg.channels_last and frames_det.is_cuda
    model_input = (
        frames_det.contiguous(memory_format=torch.channels_last) if channels_last else frames_det
    )
    side_cm_ref = cfg.board_side_cm_range[1] if cfg.board_side_cm_range is not None else None
    guard_weight = guard_size_weight(
        batch.board_side_cm, side_cm_ref, cfg.guard_size_power, cfg.guard_size_knee_cm
    )
    loss_total = torch.zeros((), device=frames_det.device)
    image_peak_sum = torch.zeros((batch.frames.shape[0],), device=frames_det.device)
    peak_means: list[torch.Tensor] = []
    normalized: list[torch.Tensor] = []
    normalize = cfg.normalize_model_grads and len(active) > 1
    for idx, weight in zip(active, weights.tolist(), strict=True):
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            boxes, probs = ensemble.models[idx].forward_raw(model_input)
        clean_probs = _step_clean_probs(
            ensemble, idx, batch, cfg, probs, clean_cache, use_amp=use_amp
        )
        loss, failure = _objective_terms(
            probs.float(),
            boxes.float(),
            batch.masks,
            batch.target_boxes,
            cfg,
            clean_probs,
            guard_weight,
            batch.board_side_cm,
        )
        if normalize:
            normalized.append(torch.autograd.grad(loss * cfg.attack_weight, frames_det)[0])
        else:
            (loss * (weight * cfg.attack_weight)).backward()
        loss_total = loss_total + loss.detach()
        image_peak_sum = image_peak_sum + failure.detach()
        peak_means.append(failure.detach().mean())
    if normalized:
        frames_det.grad = combine_model_grads(normalized, weights.tolist())
    assert frames_det.grad is not None
    peak_values = torch.stack(peak_means).cpu().numpy()
    peaks: dict[str, float] = {}
    for idx, mean_peak in zip(active, peak_values, strict=True):
        model_peak_ema[idx] = 0.85 * model_peak_ema[idx] + 0.15 * float(mean_peak)
        peaks[cfg.models[idx]] = float(mean_peak)
    image_peaks = (image_peak_sum / len(active)).cpu().numpy()

    return frames_det.grad, float(loss_total / len(active)), peaks, image_peaks


def _step_clean_probs(
    ensemble: YOLOEnsemble,
    idx: int,
    batch: PhotoBatch,
    cfg: PhotorealTrainConfig,
    probs: torch.Tensor,
    clean_cache: CleanProbsCache | None,
    *,
    use_amp: bool,
) -> torch.Tensor | None:
    """Cached clean pass when geometry is untouched, a fresh pass when it is not."""
    enabled = cfg.lambda_new > 0.0
    cached = (
        clean_cache is not None
        and enabled
        and batch.clean is not None
        and not batch.zoomed
        and bool(batch.image_ids)
    )
    if cached:
        assert clean_cache is not None
        assert batch.clean is not None
        return clean_cache.probs(
            ensemble.models[idx],
            idx,
            batch.clean,
            batch.image_ids,
            batch.flips,
            use_amp=use_amp,
            chunk=cfg.clean_chunk,
        )

    return forward_clean_probs(
        ensemble.models[idx],
        batch.clean,
        probs,
        use_amp=use_amp,
        enabled=enabled,
        chunk=cfg.clean_chunk,
    )
