"""Adaptive, feathered zoom inference on coarse patch proposals."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from pydantic import BaseModel, Field
from torch import Tensor, nn

from yolo_patch_forge.defense.detectors.v3_signals import pool_peaks

if TYPE_CHECKING:
    from yolo_patch_forge.defense.detectors.segnet_v3 import V3DetectorEngine

_STRIDE = 4
_TAPER = 0.15


class RoiRefineConfig(BaseModel, extra="forbid", allow_inf_nan=False):
    trigger_prob: float = Field(default=0.06, gt=0, lt=1)
    max_rois: int = Field(default=2, ge=1, le=16)
    crop_size: int = Field(default=160, ge=4)
    roi_input_size: int = Field(default=320, ge=32, le=2048)
    blend_alpha: float = Field(default=0.65, ge=0, le=1)
    window_kind: Literal["flat_top", "hann"] = "flat_top"
    skip_yolo_on_roi: bool = True
    skip_above_logit: float | None = None


@dataclass(frozen=True)
class _Window:
    top: int
    left: int
    size: int

    def overlaps(self, other: _Window) -> bool:
        return (
            self.left < other.left + other.size
            and other.left < self.left + self.size
            and self.top < other.top + other.size
            and other.top < self.top + self.size
        )

    def region(self, batch: Tensor, index: int) -> Tensor:
        return batch[
            index : index + 1, :, self.top : self.top + self.size, self.left : self.left + self.size
        ]


def _proposals(pooled: np.ndarray, height: int, width: int, cfg: RoiRefineConfig) -> list[_Window]:
    if pooled.max() <= cfg.trigger_prob:
        return []

    mask = (pooled > cfg.trigger_prob).astype(np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    maxima = np.zeros(count, dtype=pooled.dtype)
    np.maximum.at(maxima, labels.astype(np.int32, copy=False), pooled)
    windows: list[_Window] = []

    for label in np.argsort(-maxima[1:]) + 1:
        x, y, w, h = (int(v) * _STRIDE for v in stats[label, :4])
        span = max(w, h)
        size = min(height, width, max(cfg.crop_size, span + span // 4))
        top = min(height - size, max(0, y + (h - size) // 2))
        left = min(width - size, max(0, x + (w - size) // 2))
        window = _Window(top, left, size)

        if any(window.overlaps(previous) for previous in windows):
            continue

        windows.append(window)
        if len(windows) == cfg.max_rois:
            break

    return windows


_WINDOW_CACHE: dict[tuple[int, str, str], Tensor] = {}


def _window(size: int, kind: str, device: torch.device) -> Tensor:
    key = (size, kind, str(device))
    cached = _WINDOW_CACHE.get(key)
    if cached is not None:
        return cached
    if kind == "hann":
        axis = torch.hann_window(size, periodic=False, device=device)
    else:
        position = torch.linspace(0.0, 1.0, size, device=device)
        ramp = torch.clamp(torch.minimum(position, 1.0 - position) / _TAPER, 0.0, 1.0)
        axis = torch.sin(0.5 * torch.pi * ramp).square()

    win = torch.outer(axis, axis)
    if len(_WINDOW_CACHE) < 64:
        _WINDOW_CACHE[key] = win
    return win


def _square(x: Tensor, size: int) -> Tensor:
    return F.interpolate(x, size=(size, size), mode="bilinear", align_corners=False)


@torch.inference_mode()
def refine_logits_roi(
    engine: V3DetectorEngine,
    images: Tensor,
    coarse_logits: Tensor,
    cfg: RoiRefineConfig,
    *,
    model: nn.Module | None = None,
) -> Tensor:
    if not cfg.blend_alpha:
        return coarse_logits

    trigger_logit = math.log(cfg.trigger_prob / (1.0 - cfg.trigger_prob))
    active = coarse_logits.amax(dim=(1, 2, 3)) > trigger_logit
    if cfg.skip_above_logit is not None:
        peaks = pool_peaks(coarse_logits, (12,))[:, 0]
        active = active & (peaks < cfg.skip_above_logit)

    active_indices = torch.nonzero(active).flatten().tolist()
    if not active_indices:
        return coarse_logits

    sub_logits = (
        coarse_logits if len(active_indices) == coarse_logits.shape[0] else coarse_logits[active]
    )
    pooled = F.avg_pool2d(sub_logits.sigmoid(), _STRIDE, ceil_mode=True)
    grids = pooled[:, 0].to("cpu", torch.float32).numpy()
    h, w = images.shape[-2:]
    proposals = [
        (index, window)
        for index, grid in zip(active_indices, grids, strict=True)
        for window in _proposals(grid, h, w, cfg)
    ]
    if not proposals:
        return coarse_logits

    images = images.to(engine.device)
    crops = [_square(window.region(images, i), cfg.roi_input_size) for i, window in proposals]
    refined = engine.zoom_logits(torch.cat(crops), model, skip_yolo=cfg.skip_yolo_on_roi)
    output = coarse_logits.clone()

    for (index, window), prediction in zip(proposals, refined.split(1), strict=True):
        region = window.region(output, index)
        alpha = _window(window.size, cfg.window_kind, region.device) * cfg.blend_alpha
        region.lerp_(_square(prediction, window.size).to(region), alpha.to(region))

    return output
