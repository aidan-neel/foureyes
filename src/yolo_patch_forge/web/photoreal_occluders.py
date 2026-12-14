"""Foreground-occluder masks for uploaded multi-person photos."""

from __future__ import annotations

import cv2
import numpy as np

_MIN_OVERLAP = 0.02


def _resize(mask: np.ndarray, out_hw: tuple[int, int]) -> np.ndarray:
    if mask.shape[:2] == out_hw:
        return mask

    return cv2.resize(
        mask.astype(np.float32), (out_hw[1], out_hw[0]), interpolation=cv2.INTER_LINEAR
    )


def _depth_occluders(
    others: np.ndarray, target_mask: np.ndarray, depth_m: np.ndarray
) -> np.ndarray:
    torso_px = depth_m[target_mask > 0.5]
    if torso_px.size == 0:
        return np.zeros_like(others)
    torso_depth = float(np.median(torso_px))
    margin = max(0.14 * torso_depth, 0.22)

    return np.where(depth_m < torso_depth - margin, others, 0.0).astype(np.float32)


def _geometry_occluders(
    masks: np.ndarray, boxes: np.ndarray, target_index: int, target_box: np.ndarray
) -> np.ndarray:
    """Standing people lower in the frame are nearer than the target: use them without depth."""
    height = float(target_box[3] - target_box[1])
    accum = np.zeros(masks.shape[1:], dtype=np.float32)
    for index, box in enumerate(boxes):
        if index == target_index or box[3] <= target_box[3] - 0.10 * height:
            continue
        overlap = max(0.0, min(box[2], target_box[2]) - max(box[0], target_box[0]))
        if overlap < _MIN_OVERLAP * max(box[2] - box[0], 1.0):
            continue
        accum = np.maximum(accum, masks[index])

    return accum


def other_people_occluder_mask(
    masks: np.ndarray,
    boxes: np.ndarray,
    target_index: int,
    target_box: np.ndarray,
    depth_m: np.ndarray | None,
    out_hw: tuple[int, int],
) -> np.ndarray | None:
    """Union of other people's masks when they sit in front of the target person.

    A second person walking past the subject, or a nearer rider, must hide the printed board
    instead of sitting behind it. Metric depth decides when it is available; otherwise a
    person standing lower in the frame and overlapping the subject counts as nearer.
    """
    stack = np.stack([_resize(mask, out_hw) for mask in masks])
    keep = [index for index in range(len(masks)) if index != target_index]
    if not keep:
        return None
    union = np.clip(stack[keep].max(axis=0), 0.0, 1.0)
    if float(union.max()) <= 0.0:
        return None
    if depth_m is not None:
        depth = _resize(np.asarray(depth_m, dtype=np.float32), out_hw)
        union = _depth_occluders(union, stack[target_index], depth)
    else:
        union = _geometry_occluders(stack, boxes, target_index, target_box)
    if float(union.max()) <= 0.0:
        return None

    return cv2.GaussianBlur(np.clip(union, 0.0, 1.0), (3, 3), 0.8)
