"""Per-step photoreal compositing and the ensemble forward/gradient pass."""

from __future__ import annotations

from contextlib import nullcontext
from typing import cast

import numpy as np
import torch

from yolo_patch_forge.config import PrinterConfig
from yolo_patch_forge.models.yolo_adapter import DifferentiableYOLO, YOLOEnsemble
from yolo_patch_forge.photoreal.coco_photos import PreparedFniPhoto, PreparedFpiPhoto
from yolo_patch_forge.photoreal.compositor import composite_fni_batch, composite_fpi_batch
from yolo_patch_forge.photoreal.config import CompositeConfig, EotConfig, PhotorealTrainConfig
from yolo_patch_forge.photoreal.drape_render import BakedDrape
from yolo_patch_forge.photoreal.eot_degradations import clean_anchor_count
from yolo_patch_forge.photoreal.feature_disrupt import (
    CleanNeckCache,
    NeckFeatureCapture,
    compute_neck_feature_disruption_loss,
    forward_clean_probs_and_feats,
)
from yolo_patch_forge.photoreal.frame_loss import CleanProbsCache, forward_clean_probs
from yolo_patch_forge.photoreal.guard_weight import guard_size_weight
from yolo_patch_forge.photoreal.objectives import _objective_terms
from yolo_patch_forge.photoreal.paper_geometry import draw_board_side_cm
from yolo_patch_forge.photoreal.surrogate_shake import SurrogateShakeHooks
from yolo_patch_forge.photoreal.train_schedule import active_model_indices, combine_model_grads
from yolo_patch_forge.photoreal.train_transforms import (
    PhotoBatch,
    apply_training_eot,
    maybe_distance_zoom,
)
from yolo_patch_forge.photoreal.train_transforms import (
    resize_batch_for_yolo as resize_batch_for_yolo,
)

PreparedPhoto = PreparedFniPhoto | PreparedFpiPhoto


def _composite_fni_mixed(
    patch: torch.Tensor,
    photos: list[PreparedFniPhoto],
    drapes: list[BakedDrape],
    printer: PrinterConfig,
    cfg: CompositeConfig,
    rng: torch.Generator | None,
    mix_prob: float,
) -> tuple[torch.Tensor, torch.Tensor, list[float]]:
    """Route each FNI photo to cloth v5 or the handheld paper poster, preserving order."""
    batch = len(photos)
    use_v5 = (torch.rand((batch,), generator=rng) < mix_prob).tolist()
    poster_idx = [i for i, flag in enumerate(use_v5) if not flag]
    v5_idx = [i for i, flag in enumerate(use_v5) if flag]
    frames_by: list[torch.Tensor | None] = [None] * batch
    masks_by: list[torch.Tensor | None] = [None] * batch
    sides_by: list[float] = [0.0] * batch
    if poster_idx:
        poster_cfg = cfg.model_copy(update={"fni_mode": "poster_handheld", "media": "paper"})
        poster_sides: list[float] = []
        p_frames, p_masks = composite_fni_batch(
            patch,
            [photos[i] for i in poster_idx],
            [drapes[i] for i in poster_idx],
            printer,
            poster_cfg,
            rng,
            board_side_cm_out=poster_sides,
        )
        if len(poster_sides) != len(poster_idx):
            poster_sides = [poster_cfg.fni_physical_side_cm] * len(poster_idx)
        for offset, i in enumerate(poster_idx):
            frames_by[i] = p_frames[offset : offset + 1]
            masks_by[i] = p_masks[offset : offset + 1]
            sides_by[i] = poster_sides[offset]
    for i in v5_idx:
        side = draw_board_side_cm(cfg.fni_board_side_cm_range, cfg.fni_physical_side_cm, rng)
        v5_cfg = cfg.model_copy(
            update={"fni_mode": "v5", "media": "cloth", "fni_physical_side_cm": side}
        )
        v_frames, v_masks = composite_fni_batch(
            patch, [photos[i]], [drapes[i]], printer, v5_cfg, rng
        )
        frames_by[i] = v_frames
        masks_by[i] = v_masks
        sides_by[i] = side
    frames = torch.cat([f for f in frames_by if f is not None], dim=0)
    masks = torch.cat([m for m in masks_by if m is not None], dim=0)

    return frames, masks, sides_by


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
    eot: EotConfig | None = None,
    zoom_antialias: bool = False,
) -> PhotoBatch:
    """Composite the patch onto a photo batch, then apply the optional far-distance zoom-out."""
    eot = eot or EotConfig()
    image_ids = tuple(photo.image_id for photo in photos)
    unzoomed = clean_anchor_count(len(photos), eot.clean_anchor_frac)
    if objective == "fpi":
        frames, masks, _ = composite_fpi_batch(
            patch, cast(list[PreparedFpiPhoto], photos), drapes, printer, cfg, rng
        )
        if cfg.deterministic or not eot.has_frame_eot:
            zoom = maybe_distance_zoom(
                frames,
                masks,
                None,
                None,
                min_scale=zoom_min,
                prob=zoom_prob,
                rng=rng,
                antialias=zoom_antialias,
                unzoomed_count=unzoomed,
            )
            return PhotoBatch(
                zoom.frames, zoom.masks, None, image_ids=image_ids, zoomed=zoom.zoomed
            )
        clean_fpi = torch.stack([p.image_srgb.to(frames.device).float() for p in photos])
        frames, masks, clean_fpi, clean_dirty = apply_training_eot(
            frames, masks, clean_fpi, cfg, eot, rng, fni=False
        )
        zoom = maybe_distance_zoom(
            frames,
            masks,
            clean_fpi,
            None,
            min_scale=zoom_min,
            prob=zoom_prob,
            rng=rng,
            antialias=zoom_antialias,
            unzoomed_count=unzoomed,
        )
        return PhotoBatch(
            zoom.frames,
            zoom.masks,
            None,
            clean=zoom.clean,
            image_ids=image_ids,
            zoomed=zoom.zoomed,
            clean_dirty=clean_dirty,
        )

    fni_photos = cast(list[PreparedFniPhoto], photos)
    no_flip = cfg.model_copy(update={"hflip_prob": 0.0})
    if eot.fni_v5_mix_prob > 0.0 and not cfg.deterministic and drapes:
        frames, masks, sides_cm = _composite_fni_mixed(
            patch, fni_photos, drapes, printer, no_flip, rng, eot.fni_v5_mix_prob
        )
    else:
        sides_cm = []
        frames, masks = composite_fni_batch(
            patch, fni_photos, drapes, printer, no_flip, rng, board_side_cm_out=sides_cm
        )
    target_boxes = [photo.gt_person_box for photo in fni_photos]
    board_side_cm = torch.tensor(sides_cm, dtype=torch.float32) if sides_cm else None
    flips: tuple[bool, ...] = tuple(False for _ in image_ids)
    if cfg.deterministic:
        zoom = maybe_distance_zoom(
            frames,
            masks,
            None,
            target_boxes,
            min_scale=zoom_min,
            prob=zoom_prob,
            rng=rng,
            antialias=zoom_antialias,
            unzoomed_count=unzoomed,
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
    frames, masks, clean, clean_dirty = apply_training_eot(
        frames, masks, clean, cfg, eot, rng, fni=True
    )
    zoom = maybe_distance_zoom(
        frames,
        masks,
        clean,
        target_boxes,
        min_scale=zoom_min,
        prob=zoom_prob,
        rng=rng,
        antialias=zoom_antialias,
        unzoomed_count=unzoomed,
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
        clean_dirty,
    )


def forward_ensemble_step(
    ensemble: YOLOEnsemble,
    batch: PhotoBatch,
    cfg: PhotorealTrainConfig,
    use_amp: bool,
    step: int,
    model_peak_ema: np.ndarray,
    clean_cache: CleanProbsCache | None = None,
    neck_capture: NeckFeatureCapture | None = None,
    clean_neck_cache: CleanNeckCache | None = None,
    surrogate_shake: SurrogateShakeHooks | None = None,
    feat_disrupt_weight: float | None = None,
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
    normalize = (cfg.normalize_model_grads or cfg.pcgrad) and len(active) > 1
    disrupt_weight = (
        cfg.fni_feat_disrupt_weight if feat_disrupt_weight is None else feat_disrupt_weight
    )
    feature_disrupt = (
        cfg.objective == "fni"
        and disrupt_weight > 0.0
        and neck_capture is not None
        and batch.target_boxes is not None
    )
    for idx, weight in zip(active, weights.tolist(), strict=True):
        patched_feats: tuple[torch.Tensor, ...] | None = None
        shake_ctx = (
            surrogate_shake.active(idx)
            if surrogate_shake is not None and surrogate_shake.std > 0.0
            else nullcontext()
        )
        if feature_disrupt:
            assert neck_capture is not None
            with neck_capture.capture(idx), shake_ctx:
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                    boxes, probs = ensemble.models[idx].forward_raw(model_input)
                patched_feats = neck_capture.take(idx)
        else:
            with shake_ctx, torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                boxes, probs = ensemble.models[idx].forward_raw(model_input)
        clean_feats: tuple[torch.Tensor, ...] | None = None
        if feature_disrupt:
            clean_probs, clean_feats = _step_clean_probs_and_feats(
                ensemble.models[idx],
                idx,
                batch,
                cfg,
                probs,
                neck_capture,
                clean_neck_cache,
                use_amp=use_amp,
            )
        else:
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
        if feature_disrupt and patched_feats is not None and clean_feats is not None:
            assert batch.target_boxes is not None
            img_hw = (int(batch.frames.shape[2]), int(batch.frames.shape[3]))
            loss = loss + disrupt_weight * compute_neck_feature_disruption_loss(
                patched_feats,
                clean_feats,
                batch.target_boxes,
                img_hw,
            )
        if normalize:
            normalized.append(torch.autograd.grad(loss * cfg.attack_weight, frames_det)[0])
        else:
            (loss * (weight * cfg.attack_weight)).backward()
        loss_total = loss_total + loss.detach()
        image_peak_sum = image_peak_sum + failure.detach()
        peak_means.append(failure.detach().mean())
    if normalized:
        frames_det.grad = combine_model_grads(normalized, weights.tolist(), pcgrad=cfg.pcgrad)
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
        and not batch.clean_dirty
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


def _step_clean_probs_and_feats(
    model: DifferentiableYOLO,
    idx: int,
    batch: PhotoBatch,
    cfg: PhotorealTrainConfig,
    probs: torch.Tensor,
    capture: NeckFeatureCapture | None,
    cache: CleanNeckCache | None,
    *,
    use_amp: bool,
) -> tuple[torch.Tensor | None, tuple[torch.Tensor, ...] | None]:
    """Clean probabilities and neck features from one cached or fresh forward pass."""
    feat_enabled = cfg.objective == "fni" and cfg.fni_feat_disrupt_weight > 0.0
    enabled = cfg.lambda_new > 0.0 or feat_enabled
    cached = (
        cache is not None
        and batch.clean is not None
        and not batch.zoomed
        and not batch.clean_dirty
        and bool(batch.image_ids)
    )
    if cached:
        assert cache is not None
        assert batch.clean is not None
        return cache.probs_and_feats(
            model,
            idx,
            batch.clean,
            batch.image_ids,
            batch.flips,
            capture,
            use_amp=use_amp,
            chunk=cfg.clean_chunk,
        )

    return forward_clean_probs_and_feats(
        model,
        capture,
        idx,
        batch.clean,
        probs,
        use_amp=use_amp,
        enabled=enabled,
        chunk=cfg.clean_chunk,
    )
