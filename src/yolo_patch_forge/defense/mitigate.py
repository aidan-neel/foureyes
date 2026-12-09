"""Mask-and-rerun mitigation: flag, mask, dilate, fill, re-detect, and drop boxes in the mask.

The pure pieces (dilation, fill, box suppression, attack outcome rules) live here; the
pipeline that runs them over a suite with YOLO lives in `mitigation_eval`.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import cv2
import numpy as np
import torch
from pydantic import BaseModel

from yolo_patch_forge.defense.metrics import box_iou
from yolo_patch_forge.defense.scoring import Detector, PixelRule
from yolo_patch_forge.models.yolo_adapter import Detection

FillMethod = Literal["gray", "telea"]
GRAY = 114
INPAINT_RADIUS = 5
INSIDE_FRACTION = 0.5
CONF_THRESHOLD = 0.25
FNI_MIN_IOU = 0.3
FPI_BOX_GROW = 0.10

Box = tuple[float, float, float, float]


class MitigationRecipe(BaseModel):
    """The defense applied at test time; chosen on val and frozen with the thresholds."""

    gate_fpr: float
    dilation_px: int
    fill: FillMethod
    suppress_inside: bool = True


def dilate(mask: np.ndarray, radius: int) -> np.ndarray:
    """Grow a bool mask by `radius` pixels with an elliptical kernel."""
    if radius <= 0:
        return mask.copy()

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))

    return cv2.dilate(mask.astype(np.uint8), kernel).astype(bool)


def fill(image: np.ndarray, mask: np.ndarray, method: FillMethod) -> np.ndarray:
    """Replace masked pixels of an `(H, W, 3)` uint8 image with gray or Telea inpainting."""
    if not mask.any():
        return image.copy()

    if method == "gray":
        filled = image.copy()
        filled[mask] = GRAY
        return filled

    return cv2.inpaint(image, mask.astype(np.uint8), INPAINT_RADIUS, cv2.INPAINT_TELEA)


def inside_fraction(box: Box, mask: np.ndarray) -> float:
    """Share of a box's pixels that the mask covers."""
    height, width = mask.shape
    x1, y1 = max(0, int(np.floor(box[0]))), max(0, int(np.floor(box[1])))
    x2, y2 = min(width, int(np.ceil(box[2]))), min(height, int(np.ceil(box[3])))
    if x2 <= x1 or y2 <= y1:
        return 0.0

    return float(mask[y1:y2, x1:x2].mean())


def suppress_inside(detections: Sequence[Detection], mask: np.ndarray) -> list[Detection]:
    """Drop detections whose box lies mostly (>= 50%) inside the mask."""
    return [
        det
        for det in detections
        if inside_fraction((det.x1, det.y1, det.x2, det.y2), mask) < INSIDE_FRACTION
    ]


def object_found(detections: Sequence[Detection], class_id: int, box: Box | None) -> bool:
    """FNI outcome: the target class is detected (on `box` at IoU >= 0.3 when given)."""
    for det in detections:
        if det.class_id != class_id:
            continue

        if box is None or box_iou((det.x1, det.y1, det.x2, det.y2), box) >= FNI_MIN_IOU:
            return True

    return False


def hallucinated(detections: Sequence[Detection], class_id: int, box: Box) -> bool:
    """FPI outcome: a target-class box is centred on the patch box grown 10% per side."""
    x1, y1, x2, y2 = box
    grow_x, grow_y = FPI_BOX_GROW * (x2 - x1), FPI_BOX_GROW * (y2 - y1)
    for det in detections:
        cx, cy = 0.5 * (det.x1 + det.x2), 0.5 * (det.y1 + det.y2)
        inside = x1 - grow_x <= cx <= x2 + grow_x and y1 - grow_y <= cy <= y2 + grow_y
        if det.class_id == class_id and inside:
            return True

    return False


@dataclass(frozen=True)
class DefendedBatch:
    """Per-image gate decision, defense mask, and the image to re-detect."""

    flagged: list[bool]
    masks: list[np.ndarray]
    filled: list[np.ndarray]


def defend_batch(
    detector: Detector,
    images: Sequence[np.ndarray],
    threshold: float,
    rule: PixelRule,
    recipe: MitigationRecipe,
) -> DefendedBatch:
    """Gate each image on its score, then mask, dilate, and fill the flagged ones."""
    batch = torch.from_numpy(np.stack(images)).permute(0, 3, 1, 2).float() / 255.0
    maps = detector.maps(batch)
    scores = detector.scores(maps).cpu().tolist()
    raw_masks = rule.apply(maps).cpu().numpy()[:, 0]
    flagged: list[bool] = []
    masks: list[np.ndarray] = []
    filled: list[np.ndarray] = []
    for image, score, raw in zip(images, scores, raw_masks, strict=True):
        hit = score >= threshold
        mask = dilate(raw, recipe.dilation_px) if hit else np.zeros_like(raw)
        flagged.append(hit)
        masks.append(mask)
        filled.append(fill(image, mask, recipe.fill) if hit else image)

    return DefendedBatch(flagged=flagged, masks=masks, filled=filled)
