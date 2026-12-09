"""Attack objectives for the batched G-buffer trainer: FNI suppression and region-bound FPI.

Every objective also exposes a per-image failure score in `[0, 1]` (higher = attack failing)
that drives hard-view mining, worst-model weighting, and best-checkpoint validation.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F


def compute_all_anchor_fni_loss(
    class_probs: torch.Tensor,
    target_class_id: int = 0,
    *,
    lse_beta: float = 8.0,
    topk: int = 32,
    fni_margin: float = 0.0,
    decoy_class_id: int | None = None,
    decoy_weight: float = 0.0,
) -> torch.Tensor:
    """Top-K focused all-anchor Person-FNI loss `(B, N, C) -> scalar` with margin & decoy."""
    probs = class_probs[:, :, target_class_id].clamp(0.0, 0.9999)
    k = min(topk, probs.shape[1])
    top_p = probs.topk(k, dim=1).values
    eff_p = F.relu(top_p - fni_margin) / (1.0 - fni_margin) if fni_margin > 0.0 else top_p
    bce = -torch.log((1.0 - eff_p).clamp_min(1e-4))
    hard_max = bce[:, 0]
    soft_max = (torch.logsumexp(lse_beta * bce, dim=1) - math.log(float(k))) / lse_beta
    topk_mean = bce.mean(dim=1)
    suppression = (0.45 * hard_max + 0.35 * soft_max + 0.20 * topk_mean).mean()

    if decoy_class_id is not None and decoy_weight > 0.0:
        decoy_peak = class_probs[:, :, decoy_class_id].clamp(0.0, 1.0).amax(dim=1)
        decoy_loss = -torch.log(decoy_peak.clamp_min(1e-4)).mean()
        return suppression + decoy_weight * decoy_loss

    return suppression


def fni_failure_scores(class_probs: torch.Tensor, target_class_id: int) -> torch.Tensor:
    """Per-image peak target probability `(B,)`: the hidden object is still detected."""
    return class_probs[:, :, target_class_id].detach().amax(dim=1)


def region_weights(boxes: torch.Tensor, masks: torch.Tensor) -> torch.Tensor:
    """Sample the `(B, 1, H, W)` patch mask at each predicted box center -> `(B, N)` weights."""
    height, width = masks.shape[-2:]
    centers = 0.5 * (boxes[..., 0:2] + boxes[..., 2:4]).detach()
    norm = torch.stack(
        (centers[..., 0] / width * 2.0 - 1.0, centers[..., 1] / height * 2.0 - 1.0), dim=-1
    )
    sampled = F.grid_sample(
        masks.float(), norm.unsqueeze(1).float(), mode="bilinear", align_corners=False
    )

    return sampled[:, 0, 0, :].clamp(0.0, 1.0)


def compute_region_fpi_loss(
    class_probs: torch.Tensor,
    boxes: torch.Tensor,
    masks: torch.Tensor,
    target_class_id: int,
    *,
    topk: int = 8,
    class_margin: float = 0.1,
    margin_weight: float = 0.5,
) -> torch.Tensor:
    """Raise the target class on anchors whose box centers land on the patch.

    Anchors are ranked by `p_target * mask(center)`; the loss is a top-1 heavy BCE-to-one on the
    best `topk` on-patch anchors plus a hinge keeping the target class ahead of every other class,
    because NMS labels each anchor with its argmax class.
    """
    weights = region_weights(boxes, masks)
    target = class_probs[:, :, target_class_id].clamp(1e-4, 0.9999)
    k = min(topk, target.shape[1])
    ranked = (target.detach() * weights).topk(k, dim=1).indices
    top_p = target.gather(1, ranked)
    bce = -torch.log(top_p)
    attack = 0.6 * bce[:, 0] + 0.4 * bce.mean(dim=1)

    others = class_probs.clone()
    others[:, :, target_class_id] = 0.0
    rival = others.amax(dim=2).gather(1, ranked)
    margin = F.relu(rival - top_p + class_margin).mean(dim=1)

    return (attack + margin_weight * margin).mean()


def fpi_failure_scores(
    class_probs: torch.Tensor, boxes: torch.Tensor, masks: torch.Tensor, target_class_id: int
) -> torch.Tensor:
    """Per-image `1 - max on-patch target probability` `(B,)`: no hallucination yet."""
    weights = region_weights(boxes, masks.detach())
    on_patch = class_probs[:, :, target_class_id].detach() * weights

    return 1.0 - on_patch.amax(dim=1)
