"""CPU-only tests for the clean-relative whole-frame novelty term and its wiring."""

from __future__ import annotations

import pytest
import torch

from yolo_patch_forge.photoreal.config import PhotorealTrainConfig
from yolo_patch_forge.photoreal.frame_loss import (
    clean_relative_rise,
    compute_clean_relative_new_loss,
)
from yolo_patch_forge.photoreal.objectives import (
    _objective_terms,
    compute_pre_nms_vanishing_fni_loss,
)

TARGET = 0
DOG = 16
MARGIN = 0.15
PERSON_BOX = (90.0, 90.0, 210.0, 310.0)
INSIDE_CENTER = (150.0, 200.0)
OUTSIDE_CENTER = (450.0, 500.0)


def _mask() -> torch.Tensor:
    mask = torch.zeros((1, 1, 640, 640))
    mask[..., 100:300, 100:200] = 1.0

    return mask


def _boxes(*centers: tuple[float, float], half: float = 20.0) -> torch.Tensor:
    row = torch.tensor([(cx - half, cy - half, cx + half, cy + half) for cx, cy in centers])

    return row.unsqueeze(0)


def _probs(anchors: int, classes: int = 80) -> torch.Tensor:
    return torch.zeros((1, anchors, classes))


def _peak_term(excess: float) -> float:
    return 2.5 * excess + 6.0 * excess**2 + 1.5 * excess


def test_clean_relative_rise_is_zero_when_the_patch_adds_nothing() -> None:
    clean = torch.full((1, 2, 80), 0.40)

    loss = compute_clean_relative_new_loss(clean.clone(), clean, TARGET, margin=MARGIN)

    assert clean_relative_rise(clean, clean, MARGIN).abs().max().item() == 0.0
    assert loss.item() == 0.0


def test_clean_relative_term_prices_a_new_box_off_the_board() -> None:
    clean = _probs(2)
    patched = _probs(2)
    patched[0, 1, DOG] = 0.65

    loss = compute_clean_relative_new_loss(patched, clean, TARGET, margin=MARGIN)

    assert loss.item() == pytest.approx(2.5 * 0.50 + 6.0 * 0.50**2 + 1.5 * 0.25, abs=1e-6)


def test_clean_relative_term_leaves_a_bystander_the_clean_photo_detects() -> None:
    clean = _probs(1)
    patched = _probs(1)
    clean[0, 0, DOG] = 0.90
    patched[0, 0, DOG] = 0.90

    loss = compute_clean_relative_new_loss(patched, clean, TARGET, margin=MARGIN)

    assert loss.item() == 0.0


def test_clean_relative_term_exempts_only_the_gt_person_class() -> None:
    clean = _probs(1)
    person = _probs(1)
    person[0, 0, TARGET] = 0.90
    matched = torch.ones((1, 1), dtype=torch.bool)
    novel = torch.zeros((1, 1), dtype=torch.bool)

    exempt = compute_clean_relative_new_loss(person, clean, TARGET, person_matched=matched)
    priced = compute_clean_relative_new_loss(person, clean, TARGET, person_matched=novel)
    other_class = _probs(1)
    other_class[0, 0, DOG] = 0.50
    mixed = compute_clean_relative_new_loss(other_class, clean, TARGET, person_matched=matched)

    assert exempt.item() == 0.0
    assert priced.item() == pytest.approx(_peak_term(0.90 - MARGIN), abs=1e-6)
    assert mixed.item() == pytest.approx(_peak_term(0.50 - MARGIN), abs=1e-6)


def test_clean_relative_term_rejects_misaligned_anchor_tensors() -> None:
    with pytest.raises(ValueError, match="align 1:1"):
        clean_relative_rise(_probs(3), _probs(2), MARGIN)


def test_lambda_new_defaults_off_and_leaves_the_fni_loss_unchanged() -> None:
    assert PhotorealTrainConfig(name="default").lambda_new == 0.0
    assert PhotorealTrainConfig(name="default").new_margin == MARGIN
    probs = _probs(2)
    probs[0, 0, DOG] = 0.55
    boxes = _boxes(INSIDE_CENTER, OUTSIDE_CENTER)
    target = [PERSON_BOX]
    base, _ = compute_pre_nms_vanishing_fni_loss(probs, boxes, target, TARGET)
    cfg = PhotorealTrainConfig(name="off")

    loss, _ = _objective_terms(probs, boxes, _mask(), target, cfg, clean_probs=_probs(2))

    assert loss.item() == pytest.approx(base.item(), rel=1e-6)


def test_lambda_new_adds_the_weighted_clean_relative_term() -> None:
    probs = _probs(2)
    probs[0, 0, DOG] = 0.70
    clean = _probs(2)
    boxes = _boxes(INSIDE_CENTER, OUTSIDE_CENTER)
    target = [PERSON_BOX]
    cfg = PhotorealTrainConfig(name="new", lambda_new=0.7)
    base, _ = compute_pre_nms_vanishing_fni_loss(probs, boxes, target, TARGET)
    term = compute_clean_relative_new_loss(probs, clean, TARGET, margin=cfg.new_margin)

    loss, _ = _objective_terms(probs, boxes, _mask(), target, cfg, clean_probs=clean)
    unaligned, _ = _objective_terms(probs, boxes, _mask(), target, cfg)

    assert loss.item() == pytest.approx(base.item() + 0.7 * term.item(), rel=1e-5)
    assert unaligned.item() == pytest.approx(base.item(), rel=1e-6)


def test_lambda_new_and_new_margin_are_recorded_in_the_train_config() -> None:
    recorded = PhotorealTrainConfig(name="arm", lambda_new=1.0, new_margin=0.15).model_dump(
        mode="json"
    )

    assert recorded["lambda_new"] == 1.0
    assert recorded["new_margin"] == 0.15
