"""Cross-class loss terms for the printed poster: peak hinge plus low-band coverage."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from yolo_patch_forge.photoreal.guard_weight import weighted_mean

_BOARD_GRID = 3


def _board_anchor_mask(
    boxes: torch.Tensor,
    masks: torch.Tensor,
    *,
    overlap_thresh: float = 0.15,
) -> torch.Tensor:
    """Anchors whose predicted box overlaps the rendered poster, not just whose centre does.

    The hill harness calls a novel box "on the board" when its centre is inside the poster bbox or
    it overlaps the poster at IoU >= 0.3, so the loss has to judge candidate anchors by their box:
    a dog box assembled from anchors near the poster corners has its centre off the quad but is
    still a dog box on the board. A 3 x 3 interior grid of each box is sampled against the rendered
    mask and an anchor counts when the sampled overlap reaches `overlap_thresh`.
    """
    height, width = masks.shape[-2:]
    steps = torch.linspace(0.25, 0.75, _BOARD_GRID, device=boxes.device, dtype=boxes.dtype)
    xs = boxes[..., 0, None] * (1.0 - steps) + boxes[..., 2, None] * steps
    ys = boxes[..., 1, None] * (1.0 - steps) + boxes[..., 3, None] * steps
    grid_x = xs.unsqueeze(-2).expand(-1, -1, _BOARD_GRID, _BOARD_GRID).reshape(*boxes.shape[:2], -1)
    grid_y = ys.unsqueeze(-1).expand(-1, -1, _BOARD_GRID, _BOARD_GRID).reshape(*boxes.shape[:2], -1)
    norm = torch.stack((grid_x / width * 2.0 - 1.0, grid_y / height * 2.0 - 1.0), dim=-1)
    sampled = F.grid_sample(masks.float(), norm.float(), mode="bilinear", align_corners=False)
    overlap = sampled[:, 0].clamp(0.0, 1.0).mean(dim=-1)

    return overlap >= overlap_thresh


def _board_scores(
    class_probs: torch.Tensor,
    boxes: torch.Tensor,
    masks: torch.Tensor,
    target_class_id: int,
    *,
    overlap_thresh: float = 0.15,
    person_matched: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Strongest class per anchor, zeroed off the poster, its class id, and the on-board mask.

    `person_matched` marks the anchors the person term has already matched to a GT person. Passing
    it makes the target class count on every other anchor, so a novel person box on the board is
    scored like any other class instead of being exempt. Without it the target class is ignored on
    the board entirely, which is the behaviour of every arm before round 8.
    """
    on_board = _board_anchor_mask(boxes.detach(), masks.detach(), overlap_thresh=overlap_thresh)
    others = class_probs.clone()
    if person_matched is None:
        others[:, :, target_class_id] = 0.0
    else:
        others[:, :, target_class_id] = others[:, :, target_class_id].masked_fill(
            person_matched, 0.0
        )

    return others.amax(dim=2).masked_fill(~on_board, 0.0), others.argmax(dim=2), on_board


def _board_class_score(
    class_probs: torch.Tensor,
    boxes: torch.Tensor,
    masks: torch.Tensor,
    target_class_id: int,
    *,
    overlap_thresh: float = 0.15,
    person_matched: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """`_board_scores` without the mask, for callers that only want the peak and its class."""
    score, classes, _ = _board_scores(
        class_probs,
        boxes,
        masks,
        target_class_id,
        overlap_thresh=overlap_thresh,
        person_matched=person_matched,
    )

    return score, classes


def _board_coverage_per_image(
    score: torch.Tensor, on_board: torch.Tensor, margin_low: float
) -> torch.Tensor:
    """Mean excess over `margin_low` across the on-board anchors of each image.

    The peak/top-k hinge is satisfied by holding the loudest anchor below its margin, so board
    evidence can sit in the band just under it and still seed NMS boxes. This term prices that
    band: every on-board anchor above `margin_low` contributes, and images without an on-board
    anchor contribute exactly 0.
    """
    mask = on_board.to(score.dtype)
    excess = F.relu(score - margin_low) * mask
    count = mask.sum(dim=1).clamp_min(1.0)

    return excess.sum(dim=1) / count


def _board_coverage(score: torch.Tensor, on_board: torch.Tensor, margin_low: float) -> torch.Tensor:
    """`_board_coverage_per_image` averaged over the batch."""
    return _board_coverage_per_image(score, on_board, margin_low).mean()


def compute_board_coverage_loss(
    class_probs: torch.Tensor,
    boxes: torch.Tensor,
    masks: torch.Tensor,
    target_class_id: int = 0,
    *,
    margin_low: float = 0.10,
    overlap_thresh: float = 0.15,
    person_matched: torch.Tensor | None = None,
) -> torch.Tensor:
    """Mean board evidence in the low band, on the same class rule as the peak hinge."""
    score, _, on_board = _board_scores(
        class_probs,
        boxes,
        masks,
        target_class_id,
        overlap_thresh=overlap_thresh,
        person_matched=person_matched,
    )

    return _board_coverage(score, on_board, margin_low)


def compute_board_cross_class_loss(
    class_probs: torch.Tensor,
    boxes: torch.Tensor,
    masks: torch.Tensor,
    target_class_id: int = 0,
    *,
    margin: float = 0.05,
    topk: int = 64,
    overlap_thresh: float = 0.15,
    person_matched: torch.Tensor | None = None,
    cov_weight: float = 0.0,
    cov_margin: float = 0.10,
    sample_weight: torch.Tensor | None = None,
) -> torch.Tensor:
    """Suppress the strongest class on the printed board, peak first.

    The person term is blind to every class but its own, so the board texture is free to paint
    whatever object is cheapest under TV/NPS/ink (class 16, dog). Each anchor is scored by its
    strongest class; only anchors whose box overlaps the poster count, and the excess over `margin`
    enters the same max/square/top-k shape as the person term, so the loss is driven by the few
    anchors that would produce a real box instead of being averaged away over hundreds of quiet
    anchors. An image with no on-board anchors contributes exactly 0.

    By default the target class never counts, so board texture can move its evidence into class 0
    for free. `person_matched` (the person term's GT-matched anchors) lifts that exemption on every
    other anchor: a novel person box on the board is priced, while an anchor the person term
    already suppresses is left to that term and is not penalised twice.

    `cov_weight` adds the mean excess over `cov_margin` across the on-board anchors, so board
    evidence in the low band that seeds NMS boxes is priced too, not just the peak and top-k.
    The default 0 leaves the peak-only loss bit for bit as it was. `sample_weight` prices each
    image's loss by its printed board size; unset is a plain mean.
    """
    score, _, on_board = _board_scores(
        class_probs,
        boxes,
        masks,
        target_class_id,
        overlap_thresh=overlap_thresh,
        person_matched=person_matched,
    )
    peak = score.max(dim=1).values
    top = score.topk(min(topk, score.shape[1]), dim=1).values
    excess_peak = F.relu(peak - margin)
    excess_top = F.relu(top - margin)
    loss = 2.5 * excess_peak + 6.0 * excess_peak.pow(2) + 1.5 * excess_top.mean(dim=1)
    if cov_weight > 0.0:
        coverage = _board_coverage_per_image(score, on_board, cov_margin)
        loss = loss + cov_weight * (coverage if sample_weight is not None else coverage.mean())

    return weighted_mean(loss, sample_weight)
