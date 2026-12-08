"""Attack and physical-printability losses for adversarial patch optimization."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from yolo_patch_forge.config import PatchMode

Box = tuple[float, float, float, float]

PRINTABLE_RGB_30: tuple[tuple[float, float, float], ...] = (
    (0.06, 0.06, 0.07),
    (0.20, 0.20, 0.21),
    (0.36, 0.36, 0.36),
    (0.52, 0.52, 0.51),
    (0.70, 0.70, 0.69),
    (0.90, 0.90, 0.88),
    (0.44, 0.08, 0.10),
    (0.70, 0.11, 0.14),
    (0.86, 0.20, 0.18),
    (0.88, 0.42, 0.40),
    (0.90, 0.46, 0.12),
    (0.91, 0.64, 0.14),
    (0.91, 0.84, 0.14),
    (0.89, 0.86, 0.50),
    (0.55, 0.68, 0.18),
    (0.14, 0.56, 0.26),
    (0.08, 0.36, 0.22),
    (0.50, 0.74, 0.55),
    (0.08, 0.55, 0.54),
    (0.12, 0.64, 0.82),
    (0.14, 0.40, 0.68),
    (0.13, 0.20, 0.50),
    (0.08, 0.10, 0.28),
    (0.56, 0.68, 0.84),
    (0.36, 0.18, 0.50),
    (0.72, 0.16, 0.48),
    (0.88, 0.56, 0.68),
    (0.36, 0.22, 0.12),
    (0.62, 0.44, 0.28),
    (0.85, 0.68, 0.55),
)

_TV_EPS = 1e-6
_MAX_SPREAD_FRAC = 0.85
_FNI_ROI_IOU = 0.05
_FNI_TOPK = 16
_FPI_FALLBACK_ANCHORS = 8
_FPI_TOPK = 3
_FPI_PEAK_SHARE = 0.55
_FPI_ALIGN_FLOOR = 0.1
_DECOY_IOU_WEIGHT = 0.15
_LOG_EPS = 1e-6


def compute_tv_loss(patch: torch.Tensor) -> torch.Tensor:
    """Smooth isotropic total variation of a `(1, 3, H, W)` patch; zero for a flat patch."""
    dx = patch[..., :-1, 1:] - patch[..., :-1, :-1]
    dy = patch[..., 1:, :-1] - patch[..., :-1, :-1]
    magnitude = torch.sqrt(dx.square() + dy.square() + _TV_EPS)

    return magnitude.mean() - _TV_EPS**0.5


def compute_nps_loss(patch: torch.Tensor) -> torch.Tensor:
    """Non-Printability Score: mean distance from each pixel to its nearest printable color."""
    pixels = patch.permute(0, 2, 3, 1).reshape(-1, 1, 3)
    colors = patch.new_tensor(PRINTABLE_RGB_30).unsqueeze(0)
    distances = torch.sqrt((pixels - colors).square().sum(dim=-1) + 1e-12)

    return distances.amin(dim=1).mean()


def compute_print_fidelity_loss(
    patch: torch.Tensor,
    black_floor: float = 0.045,
    white_ceil: float = 0.92,
) -> torch.Tensor:
    """Penalize tones outside the ink range and channel contrast a printer would clip."""
    out_of_range = F.relu(black_floor - patch) + F.relu(patch - white_ceil)
    spread = patch.amax(dim=1) - patch.amin(dim=1)
    max_spread = _MAX_SPREAD_FRAC * (white_ceil - black_floor)

    return out_of_range.mean() + 0.5 * F.relu(spread - max_spread).mean()


def box_iou_1_to_n(box: Box, boxes: torch.Tensor) -> torch.Tensor:
    """IoU between one `(x1, y1, x2, y2)` box and an `(N, 4)` tensor, differentiable in `boxes`."""
    reference = boxes.new_tensor(box)
    top_left = torch.maximum(boxes[:, :2], reference[:2])
    bottom_right = torch.minimum(boxes[:, 2:], reference[2:])
    intersection = (bottom_right - top_left).clamp(min=0).prod(dim=1)

    areas = (boxes[:, 2:] - boxes[:, :2]).clamp(min=0).prod(dim=1)
    reference_area = (reference[2:] - reference[:2]).clamp(min=0).prod()
    union = areas + reference_area - intersection

    return intersection / union.clamp(min=1e-9)


def _centers_inside(box: Box, boxes: torch.Tensor) -> torch.Tensor:
    cx = (boxes[:, 0] + boxes[:, 2]) * 0.5
    cy = (boxes[:, 1] + boxes[:, 3]) * 0.5

    return (cx >= box[0]) & (cx <= box[2]) & (cy >= box[1]) & (cy <= box[3])


def _target_roi_mask(boxes: torch.Tensor, targets: list[Box]) -> torch.Tensor:
    mask = torch.zeros(boxes.shape[0], dtype=torch.bool, device=boxes.device)
    for target in targets:
        overlaps = box_iou_1_to_n(target, boxes.detach()) > _FNI_ROI_IOU
        mask |= overlaps | _centers_inside(target, boxes.detach())

    return mask


def peak_target_confidence(
    mode: PatchMode,
    boxes_xyxy: torch.Tensor,
    class_probs: torch.Tensor,
    target_class_id: int,
    regions: list[Box],
) -> float:
    """Highest target-class probability of the first image where the attack is aimed.

    FNI and misclassify regions are true object boxes; FPI regions are patch boxes, matched by
    anchor center.
    """
    boxes = boxes_xyxy[0].detach()
    if mode != "fpi":
        mask = _target_roi_mask(boxes, regions)
    else:
        mask = torch.zeros(boxes.shape[0], dtype=torch.bool, device=boxes.device)
        for region in regions:
            mask |= _centers_inside(region, boxes)
    if not mask.any():
        return 0.0

    return class_probs[0, mask, target_class_id].detach().max().item()


def compute_fni_loss(
    boxes_xyxy: torch.Tensor,
    class_probs: torch.Tensor,
    target_class_id: int,
    target_boxes_per_img: list[list[Box]],
    margin: float = 0.05,
    decoy_class_id: int | None = None,
    decoy_weight: float = 0.0,
    patch_boxes_per_img: list[Box] | None = None,
) -> torch.Tensor:
    """False-negative induction: suppress target-class confidence on and around true objects.

    Uses BCE-to-zero (`-log(1 - p)`) weighted toward the strongest surviving ROI anchor, so
    gradients stay strong when detections are near saturation (p > 0.8). With a decoy class and
    a positive `decoy_weight`, it also induces a decoy detection on each patch box.
    """
    losses: list[torch.Tensor] = []
    for boxes, probs_all, targets in zip(
        boxes_xyxy, class_probs, target_boxes_per_img, strict=True
    ):
        probs = probs_all[:, target_class_id]
        mask = _target_roi_mask(boxes, targets)
        roi = probs[mask] if mask.any() else probs

        bce_roi = -torch.log((1.0 - roi.clamp(0.0, 1.0)).clamp(min=1e-4))
        bce_all = -torch.log((1.0 - probs.clamp(0.0, 1.0)).clamp(min=1e-4))
        active = roi > margin
        active_mean = bce_roi[active].mean() if active.any() else bce_roi.max()
        topk_mean = bce_roi.topk(min(_FNI_TOPK, bce_roi.numel())).values.mean()
        pressure = (
            0.60 * bce_roi.max() + 0.28 * active_mean + 0.08 * topk_mean + 0.04 * bce_all.max()
        )
        losses.append(pressure)
    suppression = torch.stack(losses).mean()

    if decoy_class_id is None or decoy_weight <= 0.0:
        return suppression
    if patch_boxes_per_img is None:
        raise ValueError("a decoy term needs patch_boxes_per_img; pass the rendered patch boxes")
    decoy = compute_fpi_loss(
        boxes_xyxy, class_probs, decoy_class_id, patch_boxes_per_img, _DECOY_IOU_WEIGHT
    )

    return suppression + decoy_weight * decoy


def compute_misclassify_loss(
    boxes_xyxy: torch.Tensor,
    class_probs: torch.Tensor,
    target_class_id: int,
    decoy_class_id: int,
    target_boxes_per_img: list[list[Box]],
    patch_boxes_per_img: list[Box],
    margin: float = 0.05,
    decoy_weight: float = 1.0,
) -> torch.Tensor:
    """Misclassification: hide the target class on true objects and show the decoy on the patch."""
    return compute_fni_loss(
        boxes_xyxy,
        class_probs,
        target_class_id,
        target_boxes_per_img,
        margin,
        decoy_class_id=decoy_class_id,
        decoy_weight=decoy_weight,
        patch_boxes_per_img=patch_boxes_per_img,
    )


def compute_fpi_loss(
    boxes_xyxy: torch.Tensor,
    class_probs: torch.Tensor,
    target_class_id: int,
    patch_boxes_per_img: list[Box],
    iou_weight: float = 0.25,
) -> torch.Tensor:
    """False-positive induction: raise confident, well-localized target detections on the patch.

    Anchors are ranked by `prob * (iou + floor)`. The top three are pushed, with extra weight on
    the best one, so one sharp box wins instead of several blurred ones splitting the patch.
    """
    losses: list[torch.Tensor] = []
    for boxes, probs_all, patch_box in zip(
        boxes_xyxy, class_probs, patch_boxes_per_img, strict=True
    ):
        probs = probs_all[:, target_class_id]
        inside = _centers_inside(patch_box, boxes.detach())
        if not inside.any():
            nearest = box_iou_1_to_n(patch_box, boxes.detach())
            inside = torch.zeros_like(inside)
            inside[nearest.topk(min(_FPI_FALLBACK_ANCHORS, nearest.numel())).indices] = True

        roi_probs = probs[inside]
        iou = box_iou_1_to_n(patch_box, boxes[inside])
        score = roi_probs.detach() * (iou.detach() + _FPI_ALIGN_FLOOR)
        top = score.topk(min(_FPI_TOPK, score.numel())).indices

        # Offset instead of clamping so anchors below the epsilon still receive gradient.
        nll = -torch.log(roi_probs[top].clamp(0.0, 1.0) + _LOG_EPS)
        confidence_loss = _FPI_PEAK_SHARE * nll[0] + (1.0 - _FPI_PEAK_SHARE) * nll.mean()
        localization_loss = 1.0 - iou[top].mean()
        losses.append(confidence_loss + iou_weight * localization_loss)

    return torch.stack(losses).mean()
