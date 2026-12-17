"""Pixel and image losses using only the visible, augmented target."""

from typing import Literal

import torch
import torch.nn.functional as F
from pydantic import BaseModel, Field, NonNegativeFloat, PositiveFloat, PositiveInt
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
    image_pool_sizes: tuple[PositiveInt, ...] = Field(default=(8, 16), min_length=1)
    min_visible_pixels: PositiveInt = 8
    tiny_image_weight: float = Field(default=1.0, ge=1.0)
    boundary_weight: float = Field(default=0.0, ge=0.0)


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
        target = masks.float()
        flat = logits.flatten(1)
        truth = target.flatten(1)
        visible_pixels = truth.sum(1)
        visible = (visible_pixels >= cfg.min_visible_pixels).float()
        pixel_bce = F.binary_cross_entropy_with_logits(
            flat, truth, pos_weight=flat.new_tensor(cfg.pos_weight), reduction="none"
        )
        if cfg.boundary_weight > 0:
            eroded = -F.max_pool2d(-target, kernel_size=5, stride=1, padding=2)
            boundary = (target - eroded).clamp(0.0, 1.0).flatten(1)
            pixel_bce = pixel_bce * (1.0 + cfg.boundary_weight * boundary)
        bce = pixel_bce.mean()
        seg = _overlap_loss(flat.sigmoid(), truth, visible, cfg)
        hard_neg = _hard_negative(flat, truth, cfg.hard_neg_topk)
        image_logit = differentiable_image_logit(logits, cfg.image_pool_sizes)
        per_image = F.binary_cross_entropy_with_logits(image_logit, visible, reduction="none")
        tiny_pos = (visible_pixels >= cfg.min_visible_pixels) & (visible_pixels < 1024)
        image_weights = torch.where(
            tiny_pos, per_image.new_tensor(cfg.tiny_image_weight), per_image.new_tensor(1.0)
        )
        image = (per_image * image_weights).mean()
        total = (
            bce + cfg.dice_weight * seg + cfg.hard_neg_weight * hard_neg + cfg.image_weight * image
        )

    values = torch.stack([bce, seg, hard_neg, image, total]).detach().tolist()

    return total, dict(zip(("bce", "seg", "hard_neg", "image", "total"), values, strict=True))
