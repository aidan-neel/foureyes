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

FillMethod = Literal["gray", "telea", "blur", "svd80"]
GRAY = 114
INPAINT_RADIUS = 5
BLUR_SIGMA = 12.0
SVD_KEEP_FRAC = 0.20
RESCUE_CLASS = 0
RESCUE_MIN_COVER = 0.5
INSIDE_FRACTION = 0.5
CONF_THRESHOLD = 0.25
FNI_MIN_IOU = 0.3
FPI_BOX_GROW = 0.10

Box = tuple[float, float, float, float]


class MitigationRecipe(BaseModel):
    """The defense applied at test time; chosen on val and frozen with the thresholds.

    `rescue_conf` lowers the person threshold, on flagged images only, for person boxes that
    cover most of the filled region (a worn patch sits on the person it hides). `oracle`
    replaces the detector's mask with the ground-truth patch mask; it only measures the fill's
    ceiling on val and is never frozen.
    """

    gate_fpr: float
    dilation_px: int
    fill: FillMethod
    suppress_inside: bool = True
    rescue_conf: float | None = None
    oracle: bool = False

    def label(self) -> str:
        """Short name for tables and logs."""
        name = f"{self.fill}_d{self.dilation_px}"
        name += f"_rescue{self.rescue_conf:g}" if self.rescue_conf is not None else ""

        return f"oracle_{name}" if self.oracle else f"{name}_gate{self.gate_fpr:g}"


def dilate(mask: np.ndarray, radius: int) -> np.ndarray:
    """Grow a bool mask by `radius` pixels with an elliptical kernel."""
    if radius <= 0:
        return mask.copy()

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))

    return cv2.dilate(mask.astype(np.uint8), kernel).astype(bool)


def _svd_reduce_region(
    image: np.ndarray, mask: np.ndarray, keep_frac: float = SVD_KEEP_FRAC
) -> np.ndarray:
    """Replace masked pixels with a 0.8 SVD rank reduction (top 20% singular values)."""
    rows, cols = np.nonzero(mask)
    y1, y2 = int(rows.min()), int(rows.max()) + 1
    x1, x2 = int(cols.min()), int(cols.max()) + 1
    crop = image[y1:y2, x1:x2].astype(np.float32)
    rank = max(1, int(round(min(crop.shape[0], crop.shape[1]) * keep_frac)))
    recon = np.empty_like(crop)
    for ch in range(crop.shape[2]):
        u, s, vt = np.linalg.svd(crop[:, :, ch], full_matrices=False)
        recon[:, :, ch] = (u[:, :rank] * s[:rank]) @ vt[:rank, :]

    filled = image.copy()
    sub_mask = mask[y1:y2, x1:x2]
    filled[y1:y2, x1:x2][sub_mask] = np.clip(np.rint(recon), 0, 255).astype(np.uint8)[sub_mask]
    return filled


def fill(image: np.ndarray, mask: np.ndarray, method: FillMethod) -> np.ndarray:
    """Replace masked pixels of an `(H, W, 3)` uint8 image with gray, SVD80, blur, or Telea."""
    if not mask.any():
        return image.copy()

    if method == "gray":
        filled = image.copy()
        filled[mask] = GRAY
        return filled

    if method == "svd80":
        return _svd_reduce_region(image, mask)

    if method == "blur":
        filled = image.copy()
        filled[mask] = cv2.GaussianBlur(image, (0, 0), BLUR_SIGMA)[mask]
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


def mask_box(mask: np.ndarray) -> Box | None:
    """Bounding box of a bool mask, or `None` when it is empty."""
    rows, cols = np.nonzero(mask)
    if not len(rows):
        return None

    return float(cols.min()), float(rows.min()), float(cols.max() + 1), float(rows.max() + 1)


def covers(box: Box, region: Box) -> float:
    """Share of `region`'s area that `box` covers."""
    ix = max(0.0, min(box[2], region[2]) - max(box[0], region[0]))
    iy = max(0.0, min(box[3], region[3]) - max(box[1], region[1]))
    area = (region[2] - region[0]) * (region[3] - region[1])

    return ix * iy / area if area > 0 else 0.0


def rescue(detections: Sequence[Detection], region: Box, conf: float) -> list[Detection]:
    """Raise person boxes with confidence >= `conf` that cover the filled region to the
    confident threshold; every other detection is unchanged."""
    rescued: list[Detection] = []
    for det in detections:
        box = (det.x1, det.y1, det.x2, det.y2)
        lift = det.class_id == RESCUE_CLASS and conf <= det.confidence < CONF_THRESHOLD
        if lift and covers(box, region) >= RESCUE_MIN_COVER:
            det = det.model_copy(update={"confidence": CONF_THRESHOLD})
        rescued.append(det)

    return rescued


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


def detector_outputs(
    detector: Detector, images: Sequence[np.ndarray], rule: PixelRule
) -> tuple[list[float], np.ndarray]:
    """Image score and raw pixel mask of each image."""
    batch = torch.from_numpy(np.stack(images)).permute(0, 3, 1, 2).float() / 255.0
    maps, scores = detector.outputs(batch)

    return scores.cpu().tolist(), rule.apply(maps).cpu().numpy()[:, 0]


def defend_batch(
    images: Sequence[np.ndarray],
    hits: Sequence[bool],
    raw_masks: Sequence[np.ndarray],
    recipe: MitigationRecipe,
) -> DefendedBatch:
    """Mask, dilate, and fill the flagged images."""
    flagged: list[bool] = []
    masks: list[np.ndarray] = []
    filled: list[np.ndarray] = []
    for image, hit, raw in zip(images, hits, raw_masks, strict=True):
        mask = dilate(raw, recipe.dilation_px) if hit else np.zeros_like(raw)
        flagged.append(hit)
        masks.append(mask)
        filled.append(fill(image, mask, recipe.fill) if hit else image)

    return DefendedBatch(flagged=flagged, masks=masks, filled=filled)
