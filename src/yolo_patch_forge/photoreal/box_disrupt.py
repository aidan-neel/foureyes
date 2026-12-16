"""GT-person anchor masks and differentiable box/IoU disruption for FNI training."""

from __future__ import annotations

import torch

from yolo_patch_forge.attacks.losses import Box
from yolo_patch_forge.photoreal.guard_weight import weighted_mean


def _fni_target_anchor_mask(boxes: torch.Tensor, target_boxes: list[Box]) -> torch.Tensor:
    gt = boxes.new_tensor(target_boxes)
    size = (gt[:, 2:] - gt[:, :2]).clamp_min(1.0)
    grown = torch.cat((gt[:, :2] - 0.15 * size, gt[:, 2:] + 0.15 * size), dim=1)
    centers = 0.5 * (boxes[..., 0:2] + boxes[..., 2:4]).detach()
    inside = ((centers >= grown[:, None, :2]) & (centers <= grown[:, None, 2:])).all(dim=2)
    inside[~inside.any(dim=1)] = True

    return inside


def _gt_box_iou(boxes: torch.Tensor, target_boxes: list[Box]) -> torch.Tensor:
    """Per-anchor IoU with each image's GT person box."""
    candidate = boxes.detach()
    gt = boxes.new_tensor(target_boxes)
    inter = (
        torch.minimum(candidate[..., 2:], gt[:, None, 2:])
        - torch.maximum(candidate[..., :2], gt[:, None, :2])
    ).clamp_min(0.0)
    inter_area = inter[..., 0] * inter[..., 1]
    candidate_area = ((candidate[..., 2:] - candidate[..., :2]).clamp_min(0.0)).prod(dim=-1)
    gt_area = ((gt[:, 2:] - gt[:, :2]).clamp_min(0.0)).prod(dim=-1)[:, None]

    return inter_area / (candidate_area + gt_area - inter_area).clamp_min(1e-6)


def _gt_matched_anchor_mask(
    boxes: torch.Tensor, target_boxes: list[Box], iou_thresh: float
) -> torch.Tensor:
    """Anchors whose box matches the GT person at `iou_thresh`, the person term's matching rule."""
    return _gt_box_iou(boxes, target_boxes) >= iou_thresh


def _differentiable_gt_box_iou(boxes: torch.Tensor, target_boxes: list[Box]) -> torch.Tensor:
    gt = boxes.new_tensor(target_boxes)
    inter = (
        torch.minimum(boxes[..., 2:], gt[:, None, 2:])
        - torch.maximum(boxes[..., :2], gt[:, None, :2])
    ).clamp_min(0.0)
    inter_area = inter[..., 0] * inter[..., 1]
    candidate_area = (boxes[..., 2:] - boxes[..., :2]).clamp_min(0.0).prod(dim=-1)
    gt_area = (gt[:, 2:] - gt[:, :2]).clamp_min(0.0).prod(dim=-1)[:, None]

    return inter_area / (candidate_area + gt_area - inter_area).clamp_min(1e-6)


def compute_box_iou_disruption_loss(
    boxes: torch.Tensor,
    probs: torch.Tensor,
    target_boxes: list[Box],
    target_class_id: int = 0,
    *,
    iou_thresh: float = 0.10,
    conf_thresh: float = 0.15,
    sample_weight: torch.Tensor | None = None,
) -> torch.Tensor:
    """Push active target-person boxes off the GT box with a differentiable IoU term."""
    with torch.no_grad():
        overlap = _fni_target_anchor_mask(boxes.detach(), target_boxes) | _gt_matched_anchor_mask(
            boxes.detach(), target_boxes, iou_thresh
        )
        p_det = probs[:, :, target_class_id].detach()
        weights = p_det * (overlap & (p_det > conf_thresh)).float()
    diff_iou = _differentiable_gt_box_iou(boxes, target_boxes)
    active = weights.sum(dim=1)
    per_image = (weights * diff_iou).sum(dim=1) / active.clamp_min(1e-4)
    per_image = per_image * (active >= 1e-6).to(per_image.dtype)

    return weighted_mean(per_image, sample_weight)
