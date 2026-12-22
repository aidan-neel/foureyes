"""Multimodal auxiliary supervision + matched ranking loss for Defense v11."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from pydantic import BaseModel, Field, NonNegativeFloat, PositiveFloat
from torch import Tensor

from yolo_patch_forge.defense.detectors.segnet_v11 import V11Outputs
from yolo_patch_forge.defense.detectors.v3_signals import differentiable_image_logit
from yolo_patch_forge.defense.v3_losses import V3LossConfig, compute_v3_loss


class V11LossConfig(BaseModel, extra="forbid", allow_inf_nan=False):
    base: V3LossConfig = Field(
        default_factory=lambda: V3LossConfig(
            pos_weight=3.0,
            dice_weight=0.8,
            hard_neg_weight=0.25,
            hard_neg_topk=512,
            image_weight=0.20,
            image_pool_sizes=(12,),
            tiny_image_weight=1.15,
        )
    )
    rgb_aux_weight: NonNegativeFloat = 0.25
    yolo_aux_weight: NonNegativeFloat = 0.35
    forensic_aux_weight: NonNegativeFloat = 0.10
    rank_weight: NonNegativeFloat = 0.10
    rank_margin: PositiveFloat = 2.0


def _pairwise_rank_loss(
    logits: Tensor, masks: Tensor, pool_sizes: tuple[int, ...], margin: float
) -> Tensor:
    """Smooth margin ranking loss between positive and negative images in the batch."""
    scores = differentiable_image_logit(logits.float(), pool_sizes)
    pos_mask = masks.float().flatten(1).sum(1) >= 8.0
    pos_s = scores[pos_mask]
    neg_s = scores[~pos_mask]
    if pos_s.numel() == 0 or neg_s.numel() == 0:
        return scores.new_zeros(())
    diff = pos_s[:, None] - neg_s[None, :]
    return F.softplus(margin - diff).mean()


def compute_v11_loss(
    out: V11Outputs,
    masks: Tensor,
    cfg: V11LossConfig,
    *,
    warmup_evidence_only: bool = False,
) -> tuple[Tensor, dict[str, float]]:
    """Compute final + independent RGB/YOLO/Forensic auxiliary losses + pairwise ranking loss."""
    metrics: dict[str, float] = {}
    if warmup_evidence_only:
        total = out.logits.new_zeros((), dtype=torch.float32)
        if out.yolo_logits is not None:
            yl, _ = compute_v3_loss(out.yolo_logits, masks, cfg.base)
            total = total + yl
            metrics["yolo"] = float(yl.detach().item())
        if out.forensic_logits is not None:
            fl, _ = compute_v3_loss(out.forensic_logits, masks, cfg.base)
            total = total + 0.5 * fl
            metrics["forensic"] = float(fl.detach().item())
        main_l, main_m = compute_v3_loss(out.logits, masks, cfg.base)
        total = total + 0.5 * main_l
        metrics["main"] = main_m["total"]
        metrics["total"] = float(total.detach().item())
        return total, metrics

    main_l, main_m = compute_v3_loss(out.logits, masks, cfg.base)
    total = main_l
    metrics.update(main_m)

    if cfg.rgb_aux_weight > 0 and out.rgb_logits is not out.logits:
        rl, _ = compute_v3_loss(out.rgb_logits, masks, cfg.base)
        total = total + cfg.rgb_aux_weight * rl
        metrics["rgb_aux"] = float(rl.detach().item())

    if cfg.yolo_aux_weight > 0 and out.yolo_logits is not None:
        yl, _ = compute_v3_loss(out.yolo_logits, masks, cfg.base)
        total = total + cfg.yolo_aux_weight * yl
        metrics["yolo_aux"] = float(yl.detach().item())

    if cfg.forensic_aux_weight > 0 and out.forensic_logits is not None:
        fl, _ = compute_v3_loss(out.forensic_logits, masks, cfg.base)
        total = total + cfg.forensic_aux_weight * fl
        metrics["for_aux"] = float(fl.detach().item())

    if cfg.rank_weight > 0:
        rk = _pairwise_rank_loss(out.logits, masks, cfg.base.image_pool_sizes, cfg.rank_margin)
        total = total + cfg.rank_weight * rk
        metrics["rank"] = float(rk.detach().item())

    metrics["total"] = float(total.detach().item())
    return total, metrics
