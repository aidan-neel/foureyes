"""FP32 upper-tail Huber penalty, negative score queue, twin ranking & teacher anchor for v14."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from pydantic import BaseModel, Field, NonNegativeFloat, PositiveFloat
from torch import Tensor

from yolo_patch_forge.defense.detectors.segnet_v11 import V11Outputs
from yolo_patch_forge.defense.detectors.v3_signals import differentiable_image_logit
from yolo_patch_forge.defense.v3_losses import V3LossConfig, compute_v3_loss


class V14LossConfig(BaseModel, extra="forbid", allow_inf_nan=False):
    base: V3LossConfig = Field(
        default_factory=lambda: V3LossConfig(
            pos_weight=3.0,
            dice_weight=0.8,
            hard_neg_weight=0.25,
            hard_neg_topk=144,
            image_weight=0.20,
            image_pool_sizes=(12,),
            tiny_image_weight=1.25,
        )
    )
    rgb_aux_weight: NonNegativeFloat = 0.50
    yolo_aux_weight: NonNegativeFloat = 0.25
    forensic_aux_weight: NonNegativeFloat = 0.10
    rank_weight: NonNegativeFloat = 0.15
    rank_margin: PositiveFloat = 2.0
    queue_margin: PositiveFloat = 1.5
    queue_topk: int = Field(default=16, ge=1)
    neg_tail_weight: NonNegativeFloat = 0.04
    neg_tail_offset: float = 2.0
    neg_tail_delta: PositiveFloat = 6.0
    teacher_anchor_weight: NonNegativeFloat = 0.10
    teacher_anchor_slack: NonNegativeFloat = 0.50


class NegativeScoreQueue:
    """Detached ring buffer of recent negative pool12 logits for cross-step tail ranking."""

    def __init__(self, capacity: int = 128) -> None:
        self.capacity = max(1, int(capacity))
        self._buf: list[float] = []

    def push(self, neg_scores: Tensor) -> None:
        if neg_scores.numel() == 0:
            return
        vals = [float(v) for v in neg_scores.detach().float().reshape(-1).cpu().tolist()]
        self._buf.extend(vals)
        if len(self._buf) > self.capacity:
            self._buf = self._buf[-self.capacity :]

    def topk(self, k: int, device: torch.device) -> Tensor | None:
        if not self._buf:
            return None
        t = torch.tensor(self._buf, dtype=torch.float32, device=device)
        return torch.topk(t, min(k, t.numel())).values


def _upper_tail_huber(neg_scores: Tensor, offset: float, delta: float) -> Tensor:
    if neg_scores.numel() == 0:
        return neg_scores.new_zeros((), dtype=torch.float32)
    excess = F.relu(neg_scores.float() + float(offset))
    return F.huber_loss(excess, torch.zeros_like(excess), delta=float(delta))


def compute_v14_loss(
    out: V11Outputs,
    masks: Tensor,
    cfg: V14LossConfig,
    *,
    neg_queue: NegativeScoreQueue | None = None,
    teacher_scores: Tensor | None = None,
) -> tuple[Tensor, dict[str, float]]:
    """Compute v14 segmentation + auxiliary + FP32 tail/rank/teacher-anchor loss."""
    metrics: dict[str, float] = {}
    main_l, main_m = compute_v3_loss(out.logits, masks, cfg.base)
    total = main_l.float()
    metrics.update(main_m)

    if cfg.rgb_aux_weight > 0 and out.rgb_logits is not out.logits:
        rl, _ = compute_v3_loss(out.rgb_logits, masks, cfg.base)
        total = total + cfg.rgb_aux_weight * rl.float()
        metrics["rgb_aux"] = float(rl.detach().item())

    if cfg.yolo_aux_weight > 0 and out.yolo_logits is not None:
        yl, _ = compute_v3_loss(out.yolo_logits, masks, cfg.base)
        total = total + cfg.yolo_aux_weight * yl.float()
        metrics["yolo_aux"] = float(yl.detach().item())

    if cfg.forensic_aux_weight > 0 and out.forensic_logits is not None:
        fl, _ = compute_v3_loss(out.forensic_logits, masks, cfg.base)
        total = total + cfg.forensic_aux_weight * fl.float()
        metrics["for_aux"] = float(fl.detach().item())

    # FP32 pool12 image-level scores for tail suppression, twin/queue ranking & teacher anchor
    pools = cfg.base.image_pool_sizes
    s12 = differentiable_image_logit(out.logits.float(), pools)
    pos_mask = masks.float().flatten(1).sum(1) >= 8.0
    pos_s = s12[pos_mask]
    neg_s = s12[~pos_mask]

    if cfg.neg_tail_weight > 0 and neg_s.numel() > 0:
        tail = _upper_tail_huber(neg_s, cfg.neg_tail_offset, cfg.neg_tail_delta)
        if out.rgb_logits is not out.logits:
            rgb_s = differentiable_image_logit(out.rgb_logits.float(), pools)[~pos_mask]
            tail = tail + 0.5 * _upper_tail_huber(rgb_s, cfg.neg_tail_offset, cfg.neg_tail_delta)
        total = total + cfg.neg_tail_weight * tail
        metrics["neg_tail"] = float(tail.detach().item())

    if cfg.rank_weight > 0 and pos_s.numel() > 0:
        rk_terms: list[Tensor] = []
        if neg_s.numel() > 0:
            batch_rk = F.softplus(cfg.rank_margin - (pos_s[:, None] - neg_s[None, :])).mean()
            rk_terms.append(0.6 * batch_rk if neg_queue is not None else batch_rk)
        if neg_queue is not None:
            q_top = neg_queue.topk(cfg.queue_topk, s12.device)
            if q_top is not None:
                q_rk = F.softplus(cfg.queue_margin - (pos_s[:, None] - q_top[None, :])).mean()
                rk_terms.append(0.4 * q_rk)
        if rk_terms:
            rk = sum(rk_terms[1:], rk_terms[0])
            total = total + cfg.rank_weight * rk
            metrics["rank"] = float(rk.detach().item())

    if cfg.teacher_anchor_weight > 0 and teacher_scores is not None and pos_s.numel() > 0:
        t_pos = teacher_scores.float().to(pos_s.device)[pos_mask]
        anchor = F.relu(t_pos - pos_s - float(cfg.teacher_anchor_slack)).mean()
        total = total + cfg.teacher_anchor_weight * anchor
        metrics["anchor"] = float(anchor.detach().item())

    if neg_queue is not None and neg_s.numel() > 0:
        neg_queue.push(neg_s)

    metrics["total"] = float(total.detach().item())
    return total, metrics
