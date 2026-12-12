"""CPU-only tests for the per-sample guard weight that prices small printed boards."""

from __future__ import annotations

import pytest
import torch

from yolo_patch_forge.photoreal.board_loss import compute_board_cross_class_loss
from yolo_patch_forge.photoreal.config import PhotorealTrainConfig
from yolo_patch_forge.photoreal.frame_loss import compute_clean_relative_new_loss
from yolo_patch_forge.photoreal.guard_weight import guard_size_weight, weighted_mean
from yolo_patch_forge.photoreal.objectives import (
    _objective_terms,
    compute_pre_nms_vanishing_fni_loss,
)

TARGET = 0
OTHER = 1
DOG = 16
MARGIN = 0.05
PERSON_BOX = (90.0, 90.0, 210.0, 310.0)
INSIDE_CENTER = (150.0, 200.0)
OUTSIDE_CENTER = (450.0, 500.0)
SMALL_SIDE_CM, LARGE_SIDE_CM = 60.96, 101.6


def _mask(batch: int = 1, size: int = 640) -> torch.Tensor:
    mask = torch.zeros((batch, 1, size, size))
    mask[..., 100:300, 100:200] = 1.0

    return mask


def _boxes(*anchor_centers: tuple[float, float], batch: int = 1) -> torch.Tensor:
    row = torch.tensor([(cx - 20.0, cy - 20.0, cx + 20.0, cy + 20.0) for cx, cy in anchor_centers])

    return row.unsqueeze(0).repeat(batch, 1, 1)


def _per_image_board_term(probs: torch.Tensor, boxes: torch.Tensor, cfg: PhotorealTrainConfig):
    return torch.tensor(
        [
            compute_board_cross_class_loss(
                probs[i : i + 1],
                boxes[i : i + 1],
                _mask(1),
                TARGET,
                margin=MARGIN,
                topk=cfg.fni_vanish_topk,
            ).item()
            for i in range(probs.shape[0])
        ]
    )


def test_guard_size_weight_is_off_at_power_zero() -> None:
    sides = torch.tensor([SMALL_SIDE_CM, LARGE_SIDE_CM])

    assert guard_size_weight(sides, 101.6, 0.0) is None


def test_guard_size_weight_up_weights_smaller_boards_with_mean_one() -> None:
    sides = torch.tensor([SMALL_SIDE_CM, LARGE_SIDE_CM])

    weight = guard_size_weight(sides, 101.6, 1.0)

    assert weight is not None
    assert weight[0].item() > weight[1].item()
    assert float(weight.mean()) == pytest.approx(1.0)
    assert (weight[0] / weight[1]).item() == pytest.approx(LARGE_SIDE_CM / SMALL_SIDE_CM)


def test_guard_size_weight_without_a_knee_matches_the_normalised_weight() -> None:
    sides = torch.tensor([SMALL_SIDE_CM, 76.2, LARGE_SIDE_CM])
    expected = (101.6 / sides).pow(2.0)
    expected = expected / expected.mean()

    weight = guard_size_weight(sides, 101.6, 2.0, knee_cm=None)

    assert weight is not None
    assert torch.allclose(weight, expected, atol=1e-6)
    assert float(weight.mean()) == pytest.approx(1.0)


def test_guard_size_weight_knee_keeps_boards_at_or_above_the_knee_at_one() -> None:
    sides = torch.tensor([76.2, 81.28, LARGE_SIDE_CM])

    weight = guard_size_weight(sides, 101.6, 2.0, knee_cm=76.2)

    assert weight is not None
    assert torch.allclose(weight, torch.ones(3), atol=1e-6)


def test_guard_size_weight_knee_pays_the_premium_only_below_the_knee() -> None:
    sides = torch.tensor([SMALL_SIDE_CM, 68.58, LARGE_SIDE_CM])

    weight = guard_size_weight(sides, 101.6, 2.0, knee_cm=76.2)

    assert weight is not None
    assert weight[0].item() == pytest.approx((76.2 / SMALL_SIDE_CM) ** 2.0)
    assert weight[1].item() == pytest.approx((76.2 / 68.58) ** 2.0)
    assert weight[2].item() == pytest.approx(1.0)
    assert float(weight.mean()) > 1.0


def test_weighted_mean_reduces_to_the_plain_mean_for_uniform_weights() -> None:
    loss = torch.tensor([0.4, 0.1, 0.2])

    assert weighted_mean(loss, torch.ones(3)).item() == pytest.approx(loss.mean().item())
    assert weighted_mean(loss, None).item() == pytest.approx(loss.mean().item())


def test_board_term_at_power_zero_is_identical_to_the_unweighted_loss() -> None:
    probs = torch.zeros((2, 2, 5))
    probs[0, 0, OTHER] = 0.55
    probs[1, 1, OTHER] = 0.45
    boxes = _boxes(INSIDE_CENTER, INSIDE_CENTER, batch=2)
    sides = torch.tensor([SMALL_SIDE_CM, LARGE_SIDE_CM])

    base = compute_board_cross_class_loss(probs, boxes, _mask(2), TARGET, margin=MARGIN)
    weighted = compute_board_cross_class_loss(
        probs,
        boxes,
        _mask(2),
        TARGET,
        margin=MARGIN,
        sample_weight=guard_size_weight(sides, 101.6, 0.0),
    )

    assert weighted.item() == base.item()


def test_board_term_prices_the_small_board_by_its_weight() -> None:
    probs = torch.zeros((2, 2, 5))
    probs[0, 1, OTHER] = 0.55
    probs[1, 1, OTHER] = 0.10
    boxes = _boxes(INSIDE_CENTER, INSIDE_CENTER, batch=2)
    sides = torch.tensor([SMALL_SIDE_CM, LARGE_SIDE_CM])
    weight = guard_size_weight(sides, 101.6, 1.0)

    base = compute_board_cross_class_loss(probs, boxes, _mask(2), TARGET, margin=MARGIN)
    weighted = compute_board_cross_class_loss(
        probs, boxes, _mask(2), TARGET, margin=MARGIN, sample_weight=weight
    )

    assert weight is not None
    assert weighted.item() > base.item()
    assert weighted.item() == pytest.approx(
        weighted_mean(_per_image_board_term(probs, boxes, PhotorealTrainConfig()), weight).item(),
        rel=1e-5,
    )


def test_novelty_term_prices_the_small_board_by_its_weight() -> None:
    clean = torch.zeros((2, 2, 5))
    patched = torch.zeros((2, 2, 5))
    patched[0, 0, OTHER] = 0.65
    patched[1, 0, OTHER] = 0.35
    sides = torch.tensor([SMALL_SIDE_CM, LARGE_SIDE_CM])
    weight = guard_size_weight(sides, 101.6, 1.0)
    per_image = torch.tensor(
        [
            compute_clean_relative_new_loss(
                patched[i : i + 1], clean[i : i + 1], TARGET, margin=0.15
            ).item()
            for i in range(2)
        ]
    )

    base = compute_clean_relative_new_loss(patched, clean, TARGET, margin=0.15)
    weighted = compute_clean_relative_new_loss(
        patched, clean, TARGET, margin=0.15, sample_weight=weight
    )

    assert weight is not None
    assert weighted.item() > base.item()
    assert weighted.item() == pytest.approx(weighted_mean(per_image, weight).item(), rel=1e-5)


def test_objective_terms_with_the_flag_off_equals_the_unweighted_objective() -> None:
    probs = torch.zeros((2, 2, 80))
    probs[0, 0, TARGET] = 0.55
    probs[0, 1, DOG] = 0.35
    probs[1, 1, DOG] = 0.25
    boxes = _boxes(INSIDE_CENTER, OUTSIDE_CENTER, batch=2)
    target = [PERSON_BOX, PERSON_BOX]
    cfg = PhotorealTrainConfig(name="off", lambda_xcls=1.0, lambda_new=1.0)
    base, _ = _objective_terms(probs, boxes, _mask(2), target, cfg, probs.clone())
    sides = torch.tensor([SMALL_SIDE_CM, LARGE_SIDE_CM])

    loss, _ = _objective_terms(
        probs,
        boxes,
        _mask(2),
        target,
        cfg,
        probs.clone(),
        guard_size_weight(sides, 101.6, cfg.guard_size_power),
    )

    assert cfg.guard_size_power == 0.0
    assert loss.item() == base.item()


def test_guard_weight_raises_the_loss_when_the_small_board_carries_the_evidence() -> None:
    probs = torch.zeros((2, 2, 80))
    probs[0, 0, TARGET] = 0.55
    probs[0, 1, DOG] = 0.55
    probs[1, 0, TARGET] = 0.55
    probs[1, 1, DOG] = 0.10
    boxes = _boxes(INSIDE_CENTER, INSIDE_CENTER, batch=2)
    target = [PERSON_BOX, PERSON_BOX]
    cfg = PhotorealTrainConfig(name="on", lambda_xcls=1.0)
    attach, _ = compute_pre_nms_vanishing_fni_loss(probs, boxes, target, TARGET)
    per_image = _per_image_board_term(probs, boxes, cfg)
    sides = torch.tensor([SMALL_SIDE_CM, LARGE_SIDE_CM])
    weight = guard_size_weight(sides, 101.6, 1.0)
    base, _ = _objective_terms(probs, boxes, _mask(2), target, cfg)

    loss, _ = _objective_terms(probs, boxes, _mask(2), target, cfg, None, weight)

    assert weight is not None
    assert per_image[0] > per_image[1]
    assert loss.item() > base.item()
    assert loss.item() == pytest.approx(
        attach.item() + weighted_mean(per_image, weight).item(), rel=1e-5
    )
