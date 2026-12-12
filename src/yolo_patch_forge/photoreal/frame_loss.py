"""Clean-relative whole-frame novelty: price what the patch raises above the clean photo."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from yolo_patch_forge.models.yolo_adapter import DifferentiableYOLO
from yolo_patch_forge.photoreal.guard_weight import weighted_mean

_CLEAN_CHUNK = 4


def forward_clean_probs(
    model: DifferentiableYOLO,
    clean_frames: torch.Tensor | None,
    patched_probs: torch.Tensor,
    *,
    use_amp: bool,
    enabled: bool,
) -> torch.Tensor | None:
    """Detector class probabilities on the unpatched frame, with no graph and aligned anchors."""
    if not enabled or clean_frames is None:
        return None
    chunks: list[torch.Tensor] = []
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
        for start in range(0, clean_frames.shape[0], _CLEAN_CHUNK):
            _, chunk = model.forward_raw(clean_frames[start : start + _CLEAN_CHUNK])
            chunks.append(chunk)
    probs = torch.cat(chunks, dim=0)
    if probs.shape != patched_probs.shape:
        raise ValueError(
            "clean and patched detector passes must share anchors 1:1, got "
            f"{tuple(probs.shape)} and {tuple(patched_probs.shape)}"
        )

    return probs.float()


def clean_relative_rise(
    patched_probs: torch.Tensor, clean_probs: torch.Tensor, margin: float
) -> torch.Tensor:
    """Per-anchor, per-class score the patched frame raises above the clean frame's own score.

    The clean and patched passes come from the same detector on the same geometry, so their
    anchors line up one for one. Anchors whose score the patch does not lift above the clean
    score (or above `margin` where the clean frame was quiet) contribute exactly 0.
    """
    if patched_probs.shape != clean_probs.shape:
        raise ValueError(
            "clean and patched anchor tensors must align 1:1, got "
            f"{tuple(patched_probs.shape)} and {tuple(clean_probs.shape)}"
        )

    return F.relu(patched_probs - clean_probs.clamp_min(margin))


def compute_clean_relative_new_loss(
    patched_probs: torch.Tensor,
    clean_probs: torch.Tensor,
    target_class_id: int = 0,
    *,
    margin: float = 0.15,
    topk: int = 64,
    person_matched: torch.Tensor | None = None,
    sample_weight: torch.Tensor | None = None,
) -> torch.Tensor:
    """Suppress anchors where the patch adds a box the clean photo did not already show.

    Each anchor is scored by the class it raises most above the clean pass; the excess enters the
    same max/square/top-k shape as the person and board terms, so the few anchors that would turn
    into a real NMS box drive the loss. A box already detected in the clean photo has zero rise
    and costs nothing, which keeps bystanders out of the objective: only evidence the patch itself
    adds is priced. `person_matched` (the GT-person-matched anchors) exempts the person class on
    those anchors, leaving the GT person to the person term while other classes still count.
    `sample_weight` prices each image's loss by its printed board size; unset is a plain mean.
    """
    rise = clean_relative_rise(patched_probs, clean_probs, margin)
    if person_matched is not None:
        if person_matched.shape != rise.shape[:2]:
            raise ValueError(
                f"person_matched must be {tuple(rise.shape[:2])}, got {tuple(person_matched.shape)}"
            )
        classes = torch.arange(rise.shape[-1], device=rise.device)
        exempt = person_matched.unsqueeze(-1) & classes.eq(target_class_id)
        rise = rise.masked_fill(exempt, 0.0)
    score = rise.amax(dim=2)
    peak = score.max(dim=1).values
    top = score.topk(min(topk, score.shape[1]), dim=1).values
    loss = 2.5 * peak + 6.0 * peak.pow(2) + 1.5 * top.mean(dim=1)

    return weighted_mean(loss, sample_weight)
