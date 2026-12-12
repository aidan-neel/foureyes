"""Per-sample guard weights: price board and novelty evidence by printed board size."""

from __future__ import annotations

import torch


def guard_size_weight(
    board_side_cm: torch.Tensor | None,
    side_cm_ref: float | None,
    power: float,
    knee_cm: float | None = None,
) -> torch.Tensor | None:
    """Per-sample guard weight, up-weighting boards smaller than a reference side.

    Size EoT samples the printed side log-uniformly, so a small board is one sample among many and
    its guard penalty is averaged against large boards where the same terms are easy to satisfy.
    Without a knee, `power` re-prices the guard terms by `(side_cm_ref / side_cm) ** power`,
    normalised so the batch mean weight is 1 and the two-term balance stays as it was. With
    `knee_cm` set the weight is `max(1, (knee_cm / side_cm) ** power)` and is not normalised, so
    boards at or above the knee keep weight exactly 1: the premium is paid only where the guard
    fails, and large boards are never discounted. `power = 0` returns None, which every caller
    reads as "no weighting", leaving the loss exactly as before.
    """
    if power <= 0.0 or board_side_cm is None:
        return None
    side = board_side_cm.clamp_min(1e-3)
    if knee_cm is not None:
        return (knee_cm / side).pow(power).clamp_min(1.0)
    if side_cm_ref is None:
        return None
    weight = (side_cm_ref / side).pow(power)

    return weight / weight.mean().clamp_min(1e-9)


def weighted_mean(loss: torch.Tensor, weight: torch.Tensor | None) -> torch.Tensor:
    """Mean of a per-image loss, or its weight-normalised mean when weights are given."""
    if weight is None:
        return loss.mean()

    return (loss * weight.to(loss.device, loss.dtype)).sum() / weight.sum()
