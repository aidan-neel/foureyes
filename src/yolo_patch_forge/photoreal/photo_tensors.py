"""Letterboxed fp16 tensor helpers shared by the photo preparers."""

from __future__ import annotations

import numpy as np
import torch

from yolo_patch_forge.photoreal.photo_analysis import resize_and_letterbox_np

PAD_GRAY = 114.0 / 255.0


def fp16_hw(arr: np.ndarray, add_ch: bool = False) -> torch.Tensor:
    """Copy an `(H, W[, C])` array into a float16 tensor, optionally adding a channel axis."""
    return torch.from_numpy((arr[None, ...] if add_ch else arr).copy()).to(torch.float16)


def lb_fp16(
    arr: np.ndarray, img_size: int, pv: float, *, add_ch: bool = False, chw: bool = False
) -> torch.Tensor:
    """Resize-letterbox an `(H, W[, C])` array onto `img_size` and return float16 tensors."""
    lb = resize_and_letterbox_np(arr, img_size, pad_value=pv)[0]
    return fp16_hw(lb.transpose(2, 0, 1) if chw else lb, add_ch=add_ch)
