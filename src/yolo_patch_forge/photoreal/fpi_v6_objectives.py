"""Next-gen FPI v6 objectives: multi-scale lift, spatial crowd-swarm, and editorial smoothness."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from yolo_patch_forge.attacks.gbuffer_objectives import (
    compute_region_fpi_loss,
    fpi_failure_scores,
    rank_on_patch_anchors,
    region_weights,
)
from yolo_patch_forge.photoreal.guard_weight import weighted_mean

_PROB_MIN = 1e-5
_PROB_MAX = 1.0 - 1e-5


def _mask_bboxes_xyxy(masks: torch.Tensor) -> torch.Tensor:
    """Compute tight `[x0, y0, x1, y1]` pixel bounding boxes for each `(B, 1, H, W)` mask."""
    batch, _, height, width = masks.shape
    device = masks.device
    active = masks[:, 0] > 0.20
    xs = torch.arange(width, device=device, dtype=torch.float32).view(1, 1, width)
    ys = torch.arange(height, device=device, dtype=torch.float32).view(1, height, 1)
    has_any = active.flatten(1).any(dim=1)

    x_min = torch.where(active, xs, float(width)).amin(dim=(1, 2))
    x_max = torch.where(active, xs + 1.0, 0.0).amax(dim=(1, 2))
    y_min = torch.where(active, ys, float(height)).amin(dim=(1, 2))
    y_max = torch.where(active, ys + 1.0, 0.0).amax(dim=(1, 2))

    default = torch.tensor(
        [0.25 * width, 0.25 * height, 0.75 * width, 0.75 * height],
        device=device,
        dtype=torch.float32,
    ).unsqueeze(0)
    boxes = torch.stack((x_min, y_min, x_max, y_max), dim=-1)
    boxes = torch.where(has_any.unsqueeze(-1), boxes, default)
    # Guard degenerate 0-width masks.
    boxes[:, 2] = torch.maximum(boxes[:, 2], boxes[:, 0] + 4.0)
    boxes[:, 3] = torch.maximum(boxes[:, 3], boxes[:, 1] + 4.0)

    return boxes


def _logit_lift(probs: torch.Tensor, target_logit: float = 0.4) -> torch.Tensor:
    logits = torch.logit(probs.clamp(_PROB_MIN, _PROB_MAX))
    return F.softplus(target_logit - logits)


def compute_crowd_swarm_fpi_loss(
    class_probs: torch.Tensor,
    boxes: torch.Tensor,
    masks: torch.Tensor,
    target_class_id: int = 0,
    *,
    grid_size: int = 2,
    topk_per_cell: int = 4,
    class_margin: float = 0.14,
    spatial_seed_bias: float = 0.45,
    max_box_frac: float = 0.62,
    size_penalty_weight: float = 0.35,
    sample_weight: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Partition the poster mask into `G x G` sub-cells and independently lift person anchors
    in every cell while softly discouraging oversized boxes that NMS-merge neighboring cells."""
    base_weights = region_weights(boxes, masks)
    target = class_probs[:, :, target_class_id].clamp(1e-4, 0.9999)
    others = class_probs.clone()
    others[:, :, target_class_id] = 0.0
    rival_all = others.amax(dim=2)

    centers = 0.5 * (boxes[..., 0:2] + boxes[..., 2:4]).detach()
    box_wh = (boxes[..., 2:4] - boxes[..., 0:2]).clamp_min(1.0)
    poster_xyxy = _mask_bboxes_xyxy(masks)
    px0, py0, px1, py1 = poster_xyxy.unbind(dim=1)
    pw = (px1 - px0).clamp_min(4.0).unsqueeze(1)
    ph = (py1 - py0).clamp_min(4.0).unsqueeze(1)

    rel_x = (centers[..., 0] - px0.unsqueeze(1)) / pw
    rel_y = (centers[..., 1] - py0.unsqueeze(1)) / ph
    bw_frac = box_wh[..., 0] / pw
    bh_frac = box_wh[..., 1] / ph

    cell_losses: list[torch.Tensor] = []
    cell_peaks: list[torch.Tensor] = []
    g = max(int(grid_size), 1)
    margin_overlap = 0.06
    for gy in range(g):
        y_lo = gy / g - margin_overlap
        y_hi = (gy + 1) / g + margin_overlap
        in_y = (rel_y >= y_lo) & (rel_y <= y_hi)
        for gx in range(g):
            x_lo = gx / g - margin_overlap
            x_hi = (gx + 1) / g + margin_overlap
            in_cell = in_y & (rel_x >= x_lo) & (rel_x <= x_hi)
            # Soft weight favors anchors squarely inside this cell and sized for the cell.
            compact_bonus = (1.0 - 0.45 * F.relu(bw_frac.detach() - max_box_frac)).clamp(0.25, 1.0)
            cell_w = base_weights * in_cell.float() * compact_bonus
            ranked = rank_on_patch_anchors(target, cell_w, topk_per_cell, spatial_seed_bias)
            top_p = target.gather(1, ranked)
            top_rival = rival_all.gather(1, ranked)
            top_w = cell_w.gather(1, ranked)
            valid_cell = (top_w[:, 0] > 0.05).float()

            bce = -torch.log(top_p)
            lift = _logit_lift(top_p, target_logit=0.5)
            atk = 0.55 * bce[:, 0] + 0.45 * bce.mean(dim=1)
            atk = atk + 0.45 * (0.55 * lift[:, 0] + 0.45 * lift.mean(dim=1))
            margin = F.relu(top_rival - top_p + class_margin).mean(dim=1)

            top_bw = bw_frac.gather(1, ranked)
            top_bh = bh_frac.gather(1, ranked)
            size_pen = F.relu(top_bw - max_box_frac).mean(dim=1) + F.relu(
                top_bh - min(max_box_frac * 1.15, 0.85)
            ).mean(dim=1)
            cell_loss = (atk + 0.55 * margin + size_penalty_weight * size_pen) * (
                0.25 + 0.75 * valid_cell
            )
            cell_losses.append(cell_loss)
            cell_peaks.append((target.detach() * cell_w).amax(dim=1))

    stacked_loss = torch.stack(cell_losses, dim=1)
    # Mix mean across all cells + hard emphasis on the weakest 2 cells so no quadrant dies.
    worst_k = min(2, stacked_loss.shape[1])
    worst_loss = stacked_loss.topk(worst_k, dim=1).values.mean(dim=1)
    total_per_img = 0.65 * stacked_loss.mean(dim=1) + 0.35 * worst_loss
    mean_cell_peak = torch.stack(cell_peaks, dim=1).mean(dim=1)
    failure = (1.0 - mean_cell_peak).clamp(0.0, 1.0)

    return weighted_mean(total_per_img, sample_weight), failure


def compute_fpi_v6_loss(
    class_probs: torch.Tensor,
    boxes: torch.Tensor,
    masks: torch.Tensor,
    target_class_id: int = 0,
    *,
    mode: str = "standard",
    grid_size: int = 2,
    topk: int = 10,
    class_margin: float = 0.14,
    spatial_seed_bias: float = 0.50,
    focal_hard_power: float = 2.0,
    attack_size_power: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Unified FPI v6 attack loss returning `(scalar_loss, per_image_failure)`."""
    if mode == "crowd_swarm":
        base_failure = fpi_failure_scores(class_probs, boxes, masks, target_class_id)
        weights = None
        if focal_hard_power > 0.0:
            focal = (base_failure.clamp(0.0, 1.0) + 0.08).pow(focal_hard_power)
            weights = focal / focal.mean().clamp_min(1e-6)
        loss, cell_failure = compute_crowd_swarm_fpi_loss(
            class_probs,
            boxes,
            masks,
            target_class_id,
            grid_size=grid_size,
            topk_per_cell=4,
            class_margin=class_margin,
            spatial_seed_bias=spatial_seed_bias,
            sample_weight=weights,
        )
        # Anchor global on-patch signal too so the patch never drops below 1 detection.
        global_loss = compute_region_fpi_loss(
            class_probs,
            boxes,
            masks,
            target_class_id,
            topk=topk,
            class_margin=class_margin,
            spatial_seed_bias=spatial_seed_bias,
            sample_weight=weights,
        )
        return 0.78 * loss + 0.22 * global_loss, cell_failure

    failure = fpi_failure_scores(class_probs, boxes, masks, target_class_id)
    sample_weight: torch.Tensor | None = None
    if focal_hard_power > 0.0:
        focal = (failure.clamp(0.0, 1.0) + 0.08).pow(focal_hard_power)
        sample_weight = focal / focal.mean().clamp_min(1e-6)
    if attack_size_power > 0.0:
        area = masks.detach().sum(dim=(1, 2, 3)).clamp_min(1.0)
        size_w = (area.sqrt() / area.sqrt().mean().clamp_min(1.0)).pow(-attack_size_power)
        size_w = size_w.clamp(0.25, 4.0)
        size_w = size_w / size_w.mean().clamp_min(1e-6)
        sample_weight = size_w if sample_weight is None else (sample_weight * size_w)
        sample_weight = sample_weight / sample_weight.mean().clamp_min(1e-6)

    loss = compute_region_fpi_loss(
        class_probs,
        boxes,
        masks,
        target_class_id,
        topk=topk,
        class_margin=class_margin,
        margin_weight=0.55,
        spatial_seed_bias=spatial_seed_bias,
        sample_weight=sample_weight,
    )
    return loss, failure


def compute_editorial_smoothness_loss(patch: torch.Tensor) -> torch.Tensor:
    """Isotropic TV + discrete 2D Laplacian curvature penalty for crisp low-noise poster art."""
    dx = patch[:, :, :, 1:] - patch[:, :, :, :-1]
    dy = patch[:, :, 1:, :] - patch[:, :, :-1, :]
    iso_tv = torch.sqrt(dx[:, :, :-1, :].pow(2) + dy[:, :, :, :-1].pow(2) + 1e-6).mean()
    lap = (
        patch[:, :, 1:-1, 1:-1] * 4.0
        - patch[:, :, :-2, 1:-1]
        - patch[:, :, 2:, 1:-1]
        - patch[:, :, 1:-1, :-2]
        - patch[:, :, 1:-1, 2:]
    )
    lap_l2 = lap.pow(2).mean()
    return iso_tv + 2.5 * lap_l2
