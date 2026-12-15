"""Differentiable training-time frame transforms: far-distance zoom-out and size weights."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F

from yolo_patch_forge.attacks.losses import Box
from yolo_patch_forge.photoreal.config import CompositeConfig, EotConfig
from yolo_patch_forge.photoreal.eot_degradations import apply_training_eot_layers
from yolo_patch_forge.sim3d.physical_optics import defocus_motion_blur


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
    clean_dirty: bool = False


@dataclass(frozen=True)
class ZoomResult:
    """A batch after a differentiable zoom-out, with its geometry carried along."""

    frames: torch.Tensor
    masks: torch.Tensor
    clean: torch.Tensor | None
    target_boxes: list[Box] | None
    zoomed: bool


def apply_synthetic_arm_occlusion(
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


def apply_train_lighting_jitter(frames: torch.Tensor, rng: torch.Generator | None) -> torch.Tensor:
    exposure = (0.92 + 0.16 * torch.rand((), generator=rng)).to(frames.device)
    contrast = (0.92 + 0.16 * torch.rand((), generator=rng)).to(frames.device)
    tint = (0.96 + 0.08 * torch.rand((1, 3, 1, 1), generator=rng)).to(frames.device)
    frames = (frames - 0.5) * contrast + 0.5

    return (frames * exposure * tint).clamp(0.0, 1.0)


def apply_training_eot(
    frames: torch.Tensor,
    masks: torch.Tensor,
    clean: torch.Tensor | None,
    cfg: CompositeConfig,
    eot: EotConfig,
    rng: torch.Generator | None,
    *,
    fni: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, bool]:
    if fni:
        assert clean is not None
        frames = apply_synthetic_arm_occlusion(
            frames, masks, clean, cfg.fni_synthetic_arm_occlude_prob, rng
        )
        frames = apply_train_lighting_jitter(frames, rng)

    return apply_training_eot_layers(frames, masks, clean, eot, rng)


def resize_batch_for_yolo(batch: PhotoBatch, target_size: int) -> PhotoBatch:
    """Resize a batch's frames, masks, and clean images to a square YOLO input size."""
    _, _, orig_h, orig_w = batch.frames.shape
    if target_size == orig_w and target_size == orig_h:
        return batch
    size = (target_size, target_size)

    def resize(tensor: torch.Tensor) -> torch.Tensor:
        return F.interpolate(
            tensor, size=size, mode="bilinear", align_corners=False, antialias=True
        )

    scale_x = target_size / float(orig_w)
    scale_y = target_size / float(orig_h)
    boxes = None
    if batch.target_boxes is not None:
        boxes = [
            (x1 * scale_x, y1 * scale_y, x2 * scale_x, y2 * scale_y)
            for x1, y1, x2, y2 in batch.target_boxes
        ]

    return PhotoBatch(
        frames=resize(batch.frames),
        masks=resize(batch.masks),
        target_boxes=boxes,
        clean=None if batch.clean is None else resize(batch.clean),
        board_side_cm=batch.board_side_cm,
        image_ids=batch.image_ids,
        flips=batch.flips,
        zoomed=batch.zoomed,
        clean_dirty=True,
    )


def inverse_size_weights(
    sizes: torch.Tensor | None,
    power: float,
    reference: float | None = None,
) -> torch.Tensor | None:
    """Per-sample `(reference / size) ** power`, normalised to a batch mean of one.

    The reference defaults to the largest size in the batch, so the biggest poster keeps weight
    one and every smaller one is lifted. `power <= 0` or no sizes returns None, which callers read
    as "no weighting" and leaves their loss untouched.
    """
    if sizes is None or power <= 0.0:
        return None
    clamped = sizes.clamp_min(1e-3)
    ref = float(clamped.max().item()) if reference is None else reference
    weight = (ref / clamped).pow(power)

    return weight / weight.mean().clamp_min(1e-9)


def zoom_affine(
    scales: torch.Tensor,
    offsets_x: torch.Tensor,
    offsets_y: torch.Tensor,
    height: int,
    width: int,
) -> torch.Tensor:
    """Per-sample `(B, 2, 3)` affine grid that shrinks the canvas content by `scales`.

    `align_corners=True` is used throughout, where pixel `i` on an axis of length `n` maps to
    `2 * i / (n - 1) - 1`. Output pixel `x` reads input `(x - offset) / scale`, giving a theta
    row of `[1 / scale, 0, 1 / scale - 1 - 2 * offset / (scale * (n - 1))]`.
    """
    scales = scales.clamp_min(1e-4)
    inverse = 1.0 / scales
    theta = torch.zeros((scales.shape[0], 2, 3), device=scales.device, dtype=scales.dtype)
    theta[:, 0, 0] = inverse
    theta[:, 1, 1] = inverse
    theta[:, 0, 2] = inverse - 1.0 - 2.0 * offsets_x / (scales * max(width - 1, 1))
    theta[:, 1, 2] = inverse - 1.0 - 2.0 * offsets_y / (scales * max(height - 1, 1))

    return theta


def _antialias_for_scale(tensor: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    """Pre-blur zoomed-out samples before bilinear resampling to suppress aliasing."""
    scales_dev = scales.to(device=tensor.device, dtype=torch.float32).clamp_min(1e-4)
    sigma = torch.where(
        scales_dev < 0.85,
        0.45 * (1.0 / scales_dev - 1.0),
        torch.zeros_like(scales_dev),
    )
    idx = (sigma > 0.0).nonzero().squeeze(1)
    if idx.numel() == 0:
        return tensor
    zeros = torch.zeros_like(sigma[idx])
    blurred = defocus_motion_blur(tensor[idx].to(torch.float32), sigma[idx], zeros, zeros)
    out = tensor.index_copy(0, idx, blurred.to(tensor.dtype))

    return out


def apply_distance_zoom(
    frames: torch.Tensor,
    masks: torch.Tensor,
    clean: torch.Tensor | None,
    target_boxes: list[Box] | None,
    scales: torch.Tensor,
    offsets_x: torch.Tensor,
    offsets_y: torch.Tensor,
    *,
    antialias: bool = False,
) -> ZoomResult:
    """Shrink frames, masks, and clean frames onto a canvas at per-sample scale and offset.

    Edge pixels are replicated into the letterbox band, so the transform stays a single bilinear
    `grid_sample` and every gradient flows back to the patch. Target boxes are mapped with the
    same per-sample scale and offset, keeping frames, masks, and boxes 1:1. With `antialias`,
    samples zoomed below 0.85x get a Gaussian pre-blur sized to the downsampling ratio.
    """
    batch, _, height, width = frames.shape
    if scales.shape != (batch,):
        raise ValueError(f"scales must be a ({batch},) tensor, got {tuple(scales.shape)}")
    theta = zoom_affine(scales, offsets_x, offsets_y, height, width)

    def sample(tensor: torch.Tensor) -> torch.Tensor:
        source = _antialias_for_scale(tensor, scales) if antialias else tensor
        grid = F.affine_grid(theta.to(tensor.dtype), list(source.shape), align_corners=True)

        return F.grid_sample(
            source, grid, mode="bilinear", padding_mode="border", align_corners=True
        )

    zoomed_boxes: list[Box] | None = None
    if target_boxes is not None:
        factors = scales.tolist()
        shifts_x = offsets_x.tolist()
        shifts_y = offsets_y.tolist()
        zoomed_boxes = [
            (
                x1 * float(scale) + float(shift_x),
                y1 * float(scale) + float(shift_y),
                x2 * float(scale) + float(shift_x),
                y2 * float(scale) + float(shift_y),
            )
            for (x1, y1, x2, y2), scale, shift_x, shift_y in zip(
                target_boxes, factors, shifts_x, shifts_y, strict=True
            )
        ]

    return ZoomResult(
        frames=sample(frames),
        masks=sample(masks),
        clean=None if clean is None else sample(clean),
        target_boxes=zoomed_boxes,
        zoomed=True,
    )


def sample_distance_zoom(
    frames: torch.Tensor,
    masks: torch.Tensor,
    clean: torch.Tensor | None,
    target_boxes: list[Box] | None,
    *,
    min_scale: float,
    rng: torch.Generator | None,
    antialias: bool = False,
    unzoomed_count: int = 0,
) -> ZoomResult:
    """Draw a uniform scale in `[min_scale, 1]` per sample and apply the zoom-out."""
    batch, _, height, width = frames.shape
    keep = min(max(unzoomed_count, 0), batch)
    if keep >= batch:
        return ZoomResult(frames, masks, clean, target_boxes, False)
    if keep > 0:
        tail = sample_distance_zoom(
            frames[keep:],
            masks[keep:],
            None if clean is None else clean[keep:],
            None if target_boxes is None else target_boxes[keep:],
            min_scale=min_scale,
            rng=rng,
            antialias=antialias,
        )
        out_clean: torch.Tensor | None = None
        if clean is not None:
            assert tail.clean is not None
            out_clean = torch.cat([clean[:keep], tail.clean], dim=0)
        out_boxes: list[Box] | None = None
        if target_boxes is not None:
            assert tail.target_boxes is not None
            out_boxes = [*target_boxes[:keep], *tail.target_boxes]
        out_frames = torch.cat([frames[:keep], tail.frames], dim=0)
        out_masks = torch.cat([masks[:keep], tail.masks], dim=0)

        return ZoomResult(out_frames, out_masks, out_clean, out_boxes, True)
    scales = min_scale + (1.0 - min_scale) * torch.rand((batch,), generator=rng)
    scales = scales.clamp(max=1.0).to(frames.device)
    offsets_x = torch.rand((batch,), generator=rng) * max(width - 1, 1) * (1.0 - scales.cpu())
    offsets_y = torch.rand((batch,), generator=rng) * max(height - 1, 1) * (1.0 - scales.cpu())
    offsets_x = offsets_x.to(frames.device)
    offsets_y = offsets_y.to(frames.device)

    return apply_distance_zoom(
        frames,
        masks,
        clean,
        target_boxes,
        scales,
        offsets_x,
        offsets_y,
        antialias=antialias,
    )


def maybe_distance_zoom(
    frames: torch.Tensor,
    masks: torch.Tensor,
    clean: torch.Tensor | None,
    target_boxes: list[Box] | None,
    *,
    min_scale: float,
    prob: float,
    rng: torch.Generator | None,
    antialias: bool = False,
    unzoomed_count: int = 0,
) -> ZoomResult:
    """Zoom the batch out with probability `prob`; deterministic or disabled runs pass through."""
    if rng is None or prob <= 0.0 or min_scale >= 1.0:
        return ZoomResult(frames, masks, clean, target_boxes, False)
    if float(torch.rand((), generator=rng)) >= prob:
        return ZoomResult(frames, masks, clean, target_boxes, False)

    return sample_distance_zoom(
        frames,
        masks,
        clean,
        target_boxes,
        min_scale=min_scale,
        rng=rng,
        antialias=antialias,
        unzoomed_count=unzoomed_count,
    )
