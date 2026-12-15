"""Pixel and image losses using only the visible, augmented target."""

from typing import Literal

import torch
import torch.nn.functional as F
from pydantic import BaseModel, NonNegativeFloat, PositiveFloat, PositiveInt
from torch import Tensor

from yolo_patch_forge.defense.detectors.segnet_v3 import differentiable_image_logit


class V3LossConfig(BaseModel, extra="forbid", allow_inf_nan=False):
    pos_weight: PositiveFloat = 3.0
    dice_weight: NonNegativeFloat = 0.8
    loss_mode: Literal["dice", "tversky"] = "dice"
    tversky_alpha: NonNegativeFloat = 0.55
    tversky_beta: NonNegativeFloat = 0.45
    hard_neg_weight: NonNegativeFloat = 0.25
    hard_neg_topk: PositiveInt = 1024
    image_weight: NonNegativeFloat = 0.15
    min_visible_pixels: PositiveInt = 8


def _overlap_loss(probs: Tensor, truth: Tensor, visible: Tensor, cfg: V3LossConfig) -> Tensor:
    tp = (probs * truth).sum(1)

    if cfg.loss_mode == "dice":
        similarity = (2 * tp + 1) / (probs.sum(1) + truth.sum(1) + 1)
    else:
        fp = probs.sum(1) - tp
        fn = truth.sum(1) - tp
        similarity = (tp + 1) / (tp + cfg.tversky_alpha * fp + cfg.tversky_beta * fn + 1)

    return ((1 - similarity) * visible).sum() / visible.sum().clamp_min(1)


def _hard_negative(logits: Tensor, truth: Tensor, topk: int) -> Tensor:
    background = truth < 0.5
    k = min(topk, truth.shape[1])
    losses = F.softplus(logits).masked_fill(~background, 0)
    worst = losses.topk(k, dim=1, sorted=False).values
    count = background.sum(1).clamp(min=1, max=k)

    return (worst.sum(1) / count).mean()


def compute_v3_loss(
    logits: Tensor, masks: Tensor, cfg: V3LossConfig
) -> tuple[Tensor, dict[str, float]]:
    with torch.autocast(logits.device.type, enabled=False):
        logits = logits.float()
        flat = logits.flatten(1)
        truth = masks.float().flatten(1)
        visible = (truth.sum(1) >= cfg.min_visible_pixels).float()
        bce = F.binary_cross_entropy_with_logits(
            flat, truth, pos_weight=flat.new_tensor(cfg.pos_weight)
        )
        seg = _overlap_loss(flat.sigmoid(), truth, visible, cfg)
        hard_neg = _hard_negative(flat, truth, cfg.hard_neg_topk)
        image = F.binary_cross_entropy_with_logits(differentiable_image_logit(logits), visible)
        total = (
            bce + cfg.dice_weight * seg + cfg.hard_neg_weight * hard_neg + cfg.image_weight * image
        )

    values = torch.stack([bce, seg, hard_neg, image, total]).detach().tolist()

    return total, dict(zip(("bce", "seg", "hard_neg", "image", "total"), values, strict=True))
