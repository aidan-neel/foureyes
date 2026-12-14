"""Differentiable training-time frame transforms: far-distance zoom-out and size weights."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F

from yolo_patch_forge.attacks.losses import Box


@dataclass(frozen=True)
class ZoomResult:
    """A batch after a differentiable zoom-out, with its geometry carried along."""

    frames: torch.Tensor
    masks: torch.Tensor
    clean: torch.Tensor | None
    target_boxes: list[Box] | None
    zoomed: bool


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


def apply_distance_zoom(
    frames: torch.Tensor,
    masks: torch.Tensor,
    clean: torch.Tensor | None,
    target_boxes: list[Box] | None,
    scales: torch.Tensor,
    offsets_x: torch.Tensor,
    offsets_y: torch.Tensor,
) -> ZoomResult:
    """Shrink frames, masks, and clean frames onto a canvas at per-sample scale and offset.

    Edge pixels are replicated into the letterbox band, so the transform stays a single bilinear
    `grid_sample` and every gradient flows back to the patch. Target boxes are mapped with the
    same per-sample scale and offset, keeping frames, masks, and boxes 1:1.
    """
    batch, _, height, width = frames.shape
    if scales.shape != (batch,):
        raise ValueError(f"scales must be a ({batch},) tensor, got {tuple(scales.shape)}")
    theta = zoom_affine(scales, offsets_x, offsets_y, height, width)

    def sample(tensor: torch.Tensor) -> torch.Tensor:
        grid = F.affine_grid(theta.to(tensor.dtype), tensor.shape, align_corners=True)

        return F.grid_sample(
            tensor, grid, mode="bilinear", padding_mode="border", align_corners=True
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
) -> ZoomResult:
    """Draw a uniform scale in `[min_scale, 1]` per sample and apply the zoom-out."""
    batch, _, height, width = frames.shape
    scales = min_scale + (1.0 - min_scale) * torch.rand((batch,), generator=rng)
    scales = scales.clamp(max=1.0).to(frames.device)
    offsets_x = torch.rand((batch,), generator=rng) * max(width - 1, 1) * (1.0 - scales.cpu())
    offsets_y = torch.rand((batch,), generator=rng) * max(height - 1, 1) * (1.0 - scales.cpu())
    offsets_x = offsets_x.to(frames.device)
    offsets_y = offsets_y.to(frames.device)

    return apply_distance_zoom(frames, masks, clean, target_boxes, scales, offsets_x, offsets_y)


def maybe_distance_zoom(
    frames: torch.Tensor,
    masks: torch.Tensor,
    clean: torch.Tensor | None,
    target_boxes: list[Box] | None,
    *,
    min_scale: float,
    prob: float,
    rng: torch.Generator | None,
) -> ZoomResult:
    """Zoom the batch out with probability `prob`; deterministic or disabled runs pass through."""
    if rng is None or prob <= 0.0 or min_scale >= 1.0:
        return ZoomResult(frames, masks, clean, target_boxes, False)
    if float(torch.rand((), generator=rng)) >= prob:
        return ZoomResult(frames, masks, clean, target_boxes, False)

    return sample_distance_zoom(frames, masks, clean, target_boxes, min_scale=min_scale, rng=rng)
