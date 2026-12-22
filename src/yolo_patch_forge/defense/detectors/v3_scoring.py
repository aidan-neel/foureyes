"""Shared v3 segmentation scoring rules and logit fusion helpers."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Literal, Self

import cv2
import numpy as np
import torch
from pydantic import BaseModel, Field, PositiveFloat, PositiveInt, model_validator
from torch import Tensor

from yolo_patch_forge.defense.detectors.segnet import topk_score
from yolo_patch_forge.defense.detectors.v3_signals import pool_peaks


class ScoreRule(BaseModel, extra="forbid", allow_inf_nan=False):
    kind: Literal["topk", "pool12", "pool16", "multiscale_pool", "cc_topk"] = "pool16"
    topk: PositiveInt = 256
    pool_sizes: tuple[PositiveInt, ...] = Field(default=(8, 16, 32), min_length=1)
    neg_mean: list[float] | None = None
    neg_std: list[PositiveFloat] | None = None
    cc_min_area: PositiveInt = 16
    cc_prob_thr: float = Field(default=0.25, gt=0, lt=1)
    cc_top_frac: float = Field(default=0.25, gt=0, le=1)

    @model_validator(mode="after")
    def check_stats(self) -> Self:
        if self.neg_mean is None and self.neg_std is None:
            return self

        if len(self.neg_mean or []) != len(self.pool_sizes) or len(self.neg_std or []) != len(
            self.pool_sizes
        ):
            raise ValueError("supply a negative mean and standard deviation per pool size")

        return self


def _component_peak(values: np.ndarray, rule: ScoreRule) -> float:
    threshold = math.log(rule.cc_prob_thr / (1 - rule.cc_prob_thr))
    _, labels, stats, _ = cv2.connectedComponentsWithStats((values >= threshold).astype(np.uint8))
    best = threshold

    for label, (x, y, w, h, area) in enumerate(stats[1:], start=1):
        if area < rule.cc_min_area:
            continue

        region = np.s_[y : y + h, x : x + w]
        pixels = values[region][labels[region] == label]
        k = math.ceil(area * rule.cc_top_frac)
        best = max(best, float(np.partition(pixels, -k)[-k:].mean()))

    return best


def score_logits(logits: Tensor, rule: ScoreRule) -> Tensor:
    logits = logits.float()

    if rule.kind == "topk":
        return topk_score(logits, rule.topk)

    if rule.kind in ("pool12", "pool16"):
        return pool_peaks(logits, (12 if rule.kind == "pool12" else 16,))[:, 0]

    if rule.kind == "cc_topk":
        maps = logits.detach().cpu().numpy()[:, 0]

        return logits.new_tensor([_component_peak(m, rule) for m in maps])

    peaks = pool_peaks(logits, rule.pool_sizes)

    return fuse_peaks(peaks, rule)


def fuse_peaks(peaks: Tensor, rule: ScoreRule) -> Tensor:
    if rule.neg_mean is not None and rule.neg_std is not None:
        peaks = (peaks - peaks.new_tensor(rule.neg_mean)) / peaks.new_tensor(rule.neg_std)

    return peaks.amax(1)


def _fuse_logits(
    logits_list: Sequence[Tensor], weights: Sequence[float], fusion_mode: str
) -> Tensor:
    if fusion_mode == "soft_or":
        probs = [x.sigmoid().clamp(1e-6, 1.0 - 1e-6) for x in logits_list]
        count = float(len(probs))
        complement = torch.ones_like(probs[0])
        for prob, weight in zip(probs, weights, strict=True):
            complement = complement * (1.0 - prob).pow(weight * count)
        fused = (1.0 - complement).clamp(1e-6, 1.0 - 1e-6)
        return torch.logit(fused)
    if fusion_mode == "prob":
        logits_list = [x.sigmoid() for x in logits_list]
    out = sum((x * w for x, w in zip(logits_list, weights, strict=True)), logits_list[0] * 0)
    return out if fusion_mode == "logit" else torch.logit(out.clamp(1e-6, 1.0 - 1e-6))


def apply_cascade_fade(
    logits0: Tensor, fused: Tensor, scores0: Tensor, hi: float | None, fade: float
) -> Tensor:
    """Smooth Hermite cubic fade from full fusion to Stage-1-only across [hi - fade, hi]."""
    if fade <= 0.0 or hi is None:
        return fused
    u = ((hi - scores0.to(fused.device)) / fade).clamp(0.0, 1.0)
    g = (u * u * (3.0 - 2.0 * u)).view(-1, 1, 1, 1)
    return logits0 + g * (fused - logits0)
