"""Shared 640x640 letterboxing for offline defense evaluation and live rendering."""

from __future__ import annotations

import cv2
import numpy as np

MODEL_INPUT = 640
PAD_GRAY = 114
Rect = tuple[int, int, int, int]


def letterbox_rgb(
    rgb: np.ndarray, size: int = MODEL_INPUT, pad_value: int = PAD_GRAY
) -> tuple[np.ndarray, Rect]:
    """Resize and gray-pad an RGB frame to `size x size`; no-op when already square."""
    if rgb.shape[:2] == (size, size):
        return rgb, (0, 0, size, size)
    height, width = rgb.shape[:2]
    scale = min(size / width, size / height)
    new_w, new_h = max(1, round(width * scale)), max(1, round(height * scale))
    interpolation = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    canvas = np.full((size, size, 3), pad_value, dtype=np.uint8)
    left, top = (size - new_w) // 2, (size - new_h) // 2
    canvas[top : top + new_h, left : left + new_w] = cv2.resize(
        rgb, (new_w, new_h), interpolation=interpolation
    )

    return canvas, (left, top, new_w, new_h)


def unpad_prob_map(prob: np.ndarray, rect: Rect, orig_hw: tuple[int, int]) -> np.ndarray:
    """Map a model probability map from the letterboxed frame back to original size."""
    left, top, new_w, new_h = rect
    orig_h, orig_w = orig_hw
    if rect == (0, 0, orig_w, orig_h) and prob.shape[:2] == (orig_h, orig_w):
        return prob
    cropped = prob[top : top + new_h, left : left + new_w]

    return cv2.resize(cropped, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)
