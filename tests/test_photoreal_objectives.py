"""CPU-only tests for the photoreal loss terms: cross-class board suppression and its wiring."""

from __future__ import annotations

import pytest
import torch

from yolo_patch_forge.photoreal.config import PhotorealTrainConfig
from yolo_patch_forge.photoreal.objectives import (
    _objective_terms,
    compute_board_cross_class_loss,
    compute_pre_nms_vanishing_fni_loss,
)

TARGET = 0
INSIDE_CENTER = (150.0, 200.0)
OUTSIDE_CENTER = (450.0, 500.0)
PERSON_BOX = (90.0, 90.0, 210.0, 310.0)


def _mask(batch: int = 1, size: int = 640) -> torch.Tensor:
    mask = torch.zeros((batch, 1, size, size))
    mask[..., 100:300, 100:200] = 1.0

    return mask


def _box(center: tuple[float, float], half: float = 20.0) -> tuple[float, float, float, float]:
    cx, cy = center

    return (cx - half, cy - half, cx + half, cy + half)


def _boxes(*anchor_centers: tuple[float, float], batch: int = 1) -> torch.Tensor:
    row = torch.tensor([_box(center) for center in anchor_centers])

    return row.unsqueeze(0).repeat(batch, 1, 1)


def _probs(batch: int, anchors: int, classes: int = 80) -> torch.Tensor:
    return torch.zeros((batch, anchors, classes))


def test_cross_class_term_is_zero_below_the_margin() -> None:
    probs = torch.full((2, 2, 5), 0.04)
    boxes = _boxes(INSIDE_CENTER, INSIDE_CENTER, batch=2)

    loss = compute_board_cross_class_loss(probs, boxes, _mask(2), TARGET)

    assert loss.item() == 0.0


def test_cross_class_term_measures_excess_over_the_margin_on_board_anchors() -> None:
    probs = _probs(1, 2).requires_grad_(True)
    with torch.no_grad():
        probs[0, 0, 2] = 0.25
        probs[0, 1, 1] = 0.45
    boxes = _boxes(INSIDE_CENTER, INSIDE_CENTER)

    loss = compute_board_cross_class_loss(probs, boxes, _mask(), TARGET)

    assert loss.item() == pytest.approx((0.20 + 0.40) / 2, abs=1e-6)

    loss.backward()
    assert probs.grad is not None
    assert probs.grad[0, 0, 2] > 0.0


def test_cross_class_term_ignores_anchors_outside_the_board() -> None:
    probs = _probs(1, 2)
    probs[0, 0, 3] = 0.90
    probs[0, 1, 2] = 0.80
    boxes = _boxes(OUTSIDE_CENTER, OUTSIDE_CENTER)

    loss = compute_board_cross_class_loss(probs, boxes, _mask(), TARGET)

    assert loss.item() == 0.0


def test_cross_class_term_ignores_the_person_class() -> None:
    probs = _probs(1, 1)
    probs[0, 0, TARGET] = 0.95
    boxes = _boxes(INSIDE_CENTER)

    loss = compute_board_cross_class_loss(probs, boxes, _mask(), TARGET)

    assert loss.item() == 0.0


def test_cross_class_term_averages_anchors_then_images() -> None:
    probs = _probs(2, 2)
    probs[0, 0, 1] = 0.25
    probs[1, 0, 1] = 0.35
    probs[1, 1, 4] = 0.65
    boxes = _boxes(INSIDE_CENTER, OUTSIDE_CENTER, batch=2)

    loss = compute_board_cross_class_loss(probs, boxes, _mask(2), TARGET)

    assert loss.item() == pytest.approx((0.20 + 0.30) / 2, abs=1e-6)


def test_lambda_xcls_defaults_off_and_leaves_the_fni_loss_unchanged() -> None:
    assert PhotorealTrainConfig(name="default").lambda_xcls == 0.0
    probs = _probs(1, 2)
    probs[0, 0, TARGET] = 0.55
    boxes = _boxes(INSIDE_CENTER, OUTSIDE_CENTER)
    target = [PERSON_BOX]
    base, _ = compute_pre_nms_vanishing_fni_loss(probs, boxes, target, TARGET)

    loss, _ = _objective_terms(probs, boxes, _mask(), target, PhotorealTrainConfig(name="off"))

    assert loss.item() == pytest.approx(base.item(), rel=1e-6)


def test_lambda_xcls_adds_the_weighted_cross_class_term_to_the_fni_loss() -> None:
    probs = _probs(1, 2)
    probs[0, 0, TARGET] = 0.55
    probs[0, 1, 16] = 0.35
    boxes = _boxes(INSIDE_CENTER, INSIDE_CENTER)
    target = [PERSON_BOX]
    base, _ = compute_pre_nms_vanishing_fni_loss(probs, boxes, target, TARGET)
    cfg = PhotorealTrainConfig(name="xcls", lambda_xcls=1.0)

    loss, _ = _objective_terms(probs, boxes, _mask(), target, cfg)

    assert loss.item() == pytest.approx(base.item() + (0.0 + 0.30) / 2, rel=1e-5)
