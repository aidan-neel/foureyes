"""Mask-and-rerun mitigation: flag, mask, dilate, fill, re-detect, and drop boxes in the mask.

The pure pieces (dilation, fill, box suppression, attack outcome rules) live here; the
pipeline that runs them over a suite with YOLO lives in `mitigation_eval`.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from functools import lru_cache
from typing import TYPE_CHECKING, Literal, get_args

import cv2
import numpy as np
import torch
from pydantic import BaseModel

from yolo_patch_forge.defense.metrics import box_iou

if TYPE_CHECKING:
    from yolo_patch_forge.defense.scoring import Detector, PixelRule
    from yolo_patch_forge.models.yolo_adapter import Detection

FillMethod = Literal["gray", "svd80", "bleed", "blur", "telea"]
FILL_METHODS: tuple[FillMethod, ...] = get_args(FillMethod)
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


@lru_cache(maxsize=2)
def _grain(shape: tuple[int, int]) -> np.ndarray:
    mono = np.random.default_rng(42).standard_normal(shape, dtype=np.float32)
    return cv2.cvtColor(mono, cv2.COLOR_GRAY2RGB)


def _pull_push(color: np.ndarray, weight: np.ndarray) -> np.ndarray:
    """Pull-push normalized convolution (`color` premultiplied by `weight` in [0, 1])."""
    h, w = weight.shape
    keep = np.minimum(weight, 1.0)[..., None]
    if min(h, w) <= 2:
        denom = max(float(weight.sum()), 1e-6)
        return color + (1.0 - keep) * (color.sum((0, 1)) / denom)
    sz = ((w + 1) // 2, (h + 1) // 2)
    c2 = cv2.resize(color, sz, interpolation=cv2.INTER_AREA) * 4.0
    w2 = cv2.resize(weight, sz, interpolation=cv2.INTER_AREA) * 4.0
    norm = np.maximum(w2, 1.0)
    up = cv2.resize(
        _pull_push(c2 / norm[..., None], w2 / norm), (w, h), interpolation=cv2.INTER_LINEAR
    )
    return color + (1.0 - keep) * up


def _letterbox_bars(rgb: np.ndarray, mask_u8: np.ndarray) -> np.ndarray:
    """Mark full-width/height gray bars touching the frame edge, never gray scenery inside it."""
    gray = cv2.inRange(rgb, (GRAY - 1,) * 3, (GRAY + 1,) * 3) | (mask_u8 * 255)
    bars = np.zeros(mask_u8.shape, np.uint8)
    for axis, view in ((1, bars), (0, bars.T)):
        scene = np.flatnonzero(cv2.reduce(gray, axis, cv2.REDUCE_MIN).ravel() != 255)
        if scene.size:
            view[: scene[0]] = 255
            view[scene[-1] + 1 :] = 255
        else:
            view[:] = 255
    return bars


def _bleed_field(
    rgb: np.ndarray, mask_u8: np.ndarray, bar: np.ndarray, area_frac: float
) -> tuple[np.ndarray | None, float]:
    """Build boundary-matched pull-push replacement crop, excluding letterbox gray bars."""
    h, w = mask_u8.shape
    valid = (mask_u8 == 0).astype(np.uint8) * 255
    valid_no_bar = cv2.bitwise_and(valid, cv2.bitwise_not(bar))
    gap_k = np.ones((7, 7), np.uint8)
    known = cv2.bitwise_and(cv2.bitwise_not(cv2.dilate(mask_u8 * 255, gap_k)), valid_no_bar)
    if cv2.countNonZero(known) < 64:
        known = valid_no_bar
    if cv2.countNonZero(known) < 64:
        return None, 1.5

    scale = min(1.0, 64.0 / max(h, w))
    sz = (max(3, round(w * scale)), max(3, round(h * scale)))
    wt = cv2.resize(known, sz, interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
    ok = (wt >= 0.25).astype(np.float32)
    if not ok.any():
        return None, 1.5

    safe = cv2.copyTo(rgb, known).astype(np.float32)
    c_small = cv2.resize(safe, sz, interpolation=cv2.INTER_AREA)
    c_small *= (ok / np.maximum(wt, 0.25))[..., None]
    field = cv2.GaussianBlur(_pull_push(c_small, ok), (0, 0), 1.5, borderType=cv2.BORDER_REPLICATE)
    huge_t = 0.5 * float(np.clip((area_frac - 0.40) / 0.20, 0.0, 1.0))
    if huge_t > 0.0:
        field = field * (1.0 - huge_t) + np.median(c_small[ok > 0], axis=0) * huge_t

    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    hist = cv2.calcHist([cv2.absdiff(gray, cv2.blur(gray, (5, 5)))], [0], known, [32], [0, 32])
    cumsum = hist.ravel().cumsum()
    mad = float(np.searchsorted(cumsum, cumsum[-1] * 0.5)) if cumsum[-1] > 0 else 0.0
    grain = float(np.clip(1.4826 * mad, 1.5, 4.0))
    return cv2.resize(field, (w, h), interpolation=cv2.INTER_LINEAR), grain


def _bleed(image: np.ndarray, mask: np.ndarray, margin: int) -> np.ndarray:
    h, w = mask.shape
    out = image.copy()
    binary = (mask != 0).view(np.uint8)
    noise = _grain((h, w))
    area_frac = cv2.countNonZero(binary) / max(1, mask.size)
    if area_frac > 0.85:
        neutral = cv2.convertScaleAbs(noise, alpha=1.5, beta=GRAY)
        cv2.copyTo(neutral, binary, out)
        return out

    x, y, bw, bh = cv2.boundingRect(binary)
    pad = 24
    x0, y0 = max(x - pad, 0), max(y - pad, 0)
    x1, y1 = min(x + bw + pad, w), min(y + bh + pad, h)
    region = np.s_[y0:y1, x0:x1]
    local = np.s_[y - y0 : y - y0 + bh, x - x0 : x - x0 + bw]
    crop = np.s_[y : y + bh, x : x + bw]

    bars = _letterbox_bars(image, binary)
    field, std = _bleed_field(image[region], binary[region], bars[region], area_frac)
    if field is None:
        neutral = cv2.convertScaleAbs(noise, alpha=1.5, beta=GRAY)
        cv2.copyTo(neutral, binary, out)
        return out

    replacement = cv2.addWeighted(field[local], 1.0, noise[crop], std, 0.0, dtype=cv2.CV_8U)
    hole = binary[crop]
    if margin < 4:
        cv2.copyTo(replacement, hole, out[crop])
        return out

    # Only the outer four pixels of the dilated margin may retain source RGB.
    alpha = hole.astype(np.float32) * 0.04
    for radius, step in enumerate((0.22, 0.48, 0.22, 0.04), start=1):
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1,) * 2)
        eroded = cv2.erode(binary[region], kernel)[local]
        cv2.addWeighted(alpha, 1, eroded, step, 0, alpha, dtype=cv2.CV_32F)
    cv2.blendLinear(replacement, image[crop], alpha, 1 - alpha, out[crop])
    return out


def fill(image: np.ndarray, mask: np.ndarray, method: FillMethod, *, margin: int = 4) -> np.ndarray:
    """Replace a dilated mask. Pass the actual margin for masks with <4 px of padding."""
    if not mask.any():
        return image.copy()

    if method == "bleed":
        return _bleed(image, mask, margin)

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
        filled.append(fill(image, mask, recipe.fill, margin=recipe.dilation_px) if hit else image)

    return DefendedBatch(flagged=flagged, masks=masks, filled=filled)
