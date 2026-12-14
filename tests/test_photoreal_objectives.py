"""CPU-only tests for the photoreal loss terms: cross-class board suppression and its wiring."""

from __future__ import annotations

import pytest
import torch

from yolo_patch_forge.photoreal.board_loss import (
    _board_anchor_mask,
    compute_board_coverage_loss,
    compute_board_cross_class_loss,
)
from yolo_patch_forge.photoreal.config import PhotorealTrainConfig
from yolo_patch_forge.photoreal.guard_weight import weighted_mean
from yolo_patch_forge.photoreal.objectives import (
    _objective_terms,
    _person_term_matched_mask,
    compute_logit_margin_fni_loss,
    compute_pre_nms_vanishing_fni_loss,
    logit_softplus_margin,
)
from yolo_patch_forge.photoreal.train_transforms import inverse_size_weights

TARGET = 0
MARGIN = 0.05
INSIDE_CENTER = (150.0, 200.0)
OUTSIDE_CENTER = (450.0, 500.0)
PERSON_BOX = (90.0, 90.0, 210.0, 310.0)
CORNER_BOX = (160.0, 180.0, 260.0, 220.0)
BAND_BOX = (110.0, 170.0, 190.0, 230.0)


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

    loss = compute_board_cross_class_loss(probs, boxes, _mask(2), TARGET, margin=MARGIN)

    assert loss.item() == 0.0


def test_cross_class_term_matches_the_person_peak_square_topk_shape() -> None:
    probs = _probs(1, 2).requires_grad_(True)
    with torch.no_grad():
        probs[0, 0, 2] = 0.25
        probs[0, 1, 1] = 0.45
    boxes = _boxes(INSIDE_CENTER, INSIDE_CENTER)

    loss = compute_board_cross_class_loss(probs, boxes, _mask(), TARGET, margin=MARGIN)

    peak, top_mean = 0.40, (0.20 + 0.40) / 2
    assert loss.item() == pytest.approx(2.5 * peak + 6.0 * peak**2 + 1.5 * top_mean, abs=1e-6)

    loss.backward()
    assert probs.grad is not None
    assert probs.grad[0, 1, 1] > probs.grad[0, 0, 2] > 0.0


def test_cross_class_term_is_driven_by_the_loudest_anchor_not_diluted_by_quiet_ones() -> None:
    loud = _probs(1, 201)
    loud[0, 0, 16] = 0.60
    quiet_only_zeros = _probs(1, 201)
    quiet_only_zeros[0, 0, 16] = 0.60
    dense_quiet = quiet_only_zeros.clone()
    dense_quiet[0, 1:, 16] = 0.06
    boxes = _boxes(*([INSIDE_CENTER] * 201))

    sparse = compute_board_cross_class_loss(quiet_only_zeros, boxes, _mask(), TARGET)
    dense = compute_board_cross_class_loss(dense_quiet, boxes, _mask(), TARGET)
    mean_hinge = (0.60 - MARGIN + 200 * (0.06 - MARGIN)) / 201

    assert dense.item() == pytest.approx(sparse.item(), abs=0.02)
    assert dense.item() > 20.0 * mean_hinge


def test_cross_class_term_ignores_anchors_off_the_board() -> None:
    probs = _probs(1, 2)
    probs[0, 0, 3] = 0.90
    probs[0, 1, 2] = 0.80
    boxes = _boxes(OUTSIDE_CENTER, OUTSIDE_CENTER)

    loss = compute_board_cross_class_loss(probs, boxes, _mask(), TARGET)

    assert loss.item() == 0.0


def test_cross_class_term_counts_a_corner_box_whose_centre_misses_the_board() -> None:
    probs = _probs(1, 1)
    probs[0, 0, 16] = 0.40
    boxes = torch.tensor([[CORNER_BOX]])

    assert _board_anchor_mask(boxes, _mask())[0, 0].item() is True
    assert compute_board_cross_class_loss(probs, boxes, _mask(), TARGET).item() > 0.0


def test_cross_class_term_ignores_the_person_class() -> None:
    probs = _probs(1, 1)
    probs[0, 0, TARGET] = 0.95
    boxes = _boxes(INSIDE_CENTER)

    loss = compute_board_cross_class_loss(probs, boxes, _mask(), TARGET)

    assert loss.item() == 0.0


def test_cross_class_term_averages_over_images_and_skips_empty_ones() -> None:
    probs = _probs(2, 2)
    probs[0, 0, 1] = 0.45
    probs[1, 1, 4] = 0.65
    boxes = _boxes(INSIDE_CENTER, OUTSIDE_CENTER, batch=2)

    loss = compute_board_cross_class_loss(probs, boxes, _mask(2), TARGET)
    single = compute_board_cross_class_loss(probs[:1], boxes[:1], _mask(), TARGET)

    assert loss.item() == pytest.approx(single.item() / 2, abs=1e-6)


def test_lambda_xcls_and_its_margin_default_off_and_leave_the_fni_loss_unchanged() -> None:
    assert PhotorealTrainConfig(name="default").lambda_xcls == 0.0
    assert PhotorealTrainConfig(name="default").xcls_margin == MARGIN
    probs = _probs(1, 2)
    probs[0, 0, TARGET] = 0.55
    boxes = _boxes(INSIDE_CENTER, OUTSIDE_CENTER)
    target = [PERSON_BOX]
    base, _ = compute_pre_nms_vanishing_fni_loss(probs, boxes, target, TARGET)

    loss, _ = _objective_terms(probs, boxes, _mask(), target, PhotorealTrainConfig(name="off"))

    assert loss.item() == pytest.approx(base.item(), rel=1e-6)


def test_lambda_xcls_adds_the_weighted_cross_class_term_with_its_margin() -> None:
    probs = _probs(1, 2)
    probs[0, 0, TARGET] = 0.55
    probs[0, 1, 16] = 0.35
    boxes = _boxes(INSIDE_CENTER, INSIDE_CENTER)
    target = [PERSON_BOX]
    base, _ = compute_pre_nms_vanishing_fni_loss(probs, boxes, target, TARGET)
    cfg = PhotorealTrainConfig(name="xcls", lambda_xcls=1.0)

    loss, _ = _objective_terms(probs, boxes, _mask(), target, cfg)
    term = compute_board_cross_class_loss(probs, boxes, _mask(), TARGET, topk=cfg.fni_vanish_topk)
    raised, _ = _objective_terms(
        probs, boxes, _mask(), target, cfg.model_copy(update={"xcls_margin": 0.30})
    )

    assert loss.item() == pytest.approx(base.item() + term.item(), rel=1e-5)
    assert raised.item() < loss.item()


def test_cross_class_term_prices_a_novel_person_box_when_given_the_matched_set() -> None:
    probs = _probs(1, 1)
    probs[0, 0, TARGET] = 0.55
    boxes = _boxes(INSIDE_CENTER)
    matched = torch.zeros((1, 1), dtype=torch.bool)

    loss = compute_board_cross_class_loss(
        probs, boxes, _mask(), TARGET, margin=MARGIN, person_matched=matched
    )
    peak = 0.55 - MARGIN

    assert loss.item() == pytest.approx(2.5 * peak + 6.0 * peak**2 + 1.5 * peak, abs=1e-6)


def test_cross_class_term_leaves_a_gt_matched_person_anchor_to_the_person_term() -> None:
    probs = _probs(1, 1)
    probs[0, 0, TARGET] = 0.95
    boxes = _boxes(INSIDE_CENTER)
    matched = torch.ones((1, 1), dtype=torch.bool)

    loss = compute_board_cross_class_loss(
        probs, boxes, _mask(), TARGET, margin=MARGIN, person_matched=matched
    )

    assert loss.item() == 0.0


def test_cross_class_term_keeps_non_person_scores_identical_with_no_novel_person() -> None:
    probs = _probs(1, 2)
    probs[0, 0, 16] = 0.25
    probs[0, 1, 1] = 0.45
    boxes = _boxes(INSIDE_CENTER, INSIDE_CENTER)
    before = compute_board_cross_class_loss(probs, boxes, _mask(), TARGET, margin=MARGIN)
    after = compute_board_cross_class_loss(
        probs,
        boxes,
        _mask(),
        TARGET,
        margin=MARGIN,
        person_matched=torch.zeros((1, 2), dtype=torch.bool),
    )

    assert after.item() == pytest.approx(before.item(), abs=1e-7)
    assert after.item() == pytest.approx(2.5 * 0.40 + 6.0 * 0.40**2 + 1.5 * 0.30, abs=1e-6)


def test_xcls_include_novel_person_defaults_off_and_leaves_the_loss_unchanged() -> None:
    probs = _probs(1, 2)
    probs[0, 0, TARGET] = 0.55
    probs[0, 1, 16] = 0.35
    boxes = _boxes(INSIDE_CENTER, INSIDE_CENTER)
    target = [PERSON_BOX]
    cfg = PhotorealTrainConfig(name="off", lambda_xcls=0.5)
    before = compute_board_cross_class_loss(probs, boxes, _mask(), TARGET, topk=cfg.fni_vanish_topk)
    base, _ = compute_pre_nms_vanishing_fni_loss(probs, boxes, target, TARGET)

    loss, _ = _objective_terms(probs, boxes, _mask(), target, cfg)

    assert cfg.xcls_include_novel_person is False
    assert loss.item() == pytest.approx(base.item() + 0.5 * before.item(), rel=1e-6)


def test_xcls_include_novel_person_adds_the_novel_person_box_to_the_board_term() -> None:
    probs = _probs(1, 2)
    probs[0, 0, TARGET] = 0.55
    probs[0, 1, 16] = 0.35
    boxes = _boxes(INSIDE_CENTER, INSIDE_CENTER)
    target = [PERSON_BOX]
    off = PhotorealTrainConfig(name="off", lambda_xcls=0.5)
    on = off.model_copy(update={"xcls_include_novel_person": True})
    term = compute_board_cross_class_loss(
        probs,
        boxes,
        _mask(),
        TARGET,
        topk=off.fni_vanish_topk,
        person_matched=torch.zeros((1, 2), dtype=torch.bool),
    )

    loss_off, _ = _objective_terms(probs, boxes, _mask(), target, off)
    loss_on, _ = _objective_terms(probs, boxes, _mask(), target, on)
    base, _ = compute_pre_nms_vanishing_fni_loss(probs, boxes, target, TARGET)

    assert loss_on.item() == pytest.approx(base.item() + 0.5 * term.item(), rel=1e-5)
    assert loss_on.item() > loss_off.item()


def test_coverage_term_is_zero_below_the_low_margin() -> None:
    probs = _probs(1, 2)
    probs[0, 0, 16] = 0.09
    probs[0, 1, 1] = 0.09
    boxes = _boxes(INSIDE_CENTER, INSIDE_CENTER)

    loss = compute_board_coverage_loss(probs, boxes, _mask(), TARGET, margin_low=0.10)

    assert loss.item() == 0.0


def test_coverage_term_prices_the_low_band_mean_over_on_board_anchors() -> None:
    probs = _probs(1, 3)
    probs[0, 0, 16] = 0.20
    probs[0, 1, 16] = 0.08
    probs[0, 2, 16] = 0.90
    boxes = _boxes((120.0, 150.0), (180.0, 150.0), OUTSIDE_CENTER)

    loss = compute_board_coverage_loss(probs, boxes, _mask(), TARGET, margin_low=0.10)

    assert loss.item() == pytest.approx((0.10 + 0.0) / 2, abs=1e-6)


def test_coverage_term_follows_the_novel_person_rule_when_given_the_matched_set() -> None:
    probs = _probs(1, 1)
    probs[0, 0, TARGET] = 0.55
    boxes = _boxes(INSIDE_CENTER)

    novel = compute_board_coverage_loss(
        probs,
        boxes,
        _mask(),
        TARGET,
        margin_low=0.10,
        person_matched=torch.zeros((1, 1), dtype=torch.bool),
    )
    matched = compute_board_coverage_loss(
        probs,
        boxes,
        _mask(),
        TARGET,
        margin_low=0.10,
        person_matched=torch.ones((1, 1), dtype=torch.bool),
    )

    assert novel.item() == pytest.approx(0.45, abs=1e-6)
    assert matched.item() == 0.0


def test_coverage_weight_defaults_off_and_leaves_the_board_term_unchanged() -> None:
    probs = _probs(1, 2)
    probs[0, 0, 16] = 0.30
    probs[0, 1, 16] = 0.12
    boxes = _boxes(INSIDE_CENTER, INSIDE_CENTER)
    before = compute_board_cross_class_loss(probs, boxes, _mask(), TARGET, margin=MARGIN)
    after = compute_board_cross_class_loss(
        probs, boxes, _mask(), TARGET, margin=MARGIN, cov_margin=0.02
    )

    assert PhotorealTrainConfig(name="default").xcls_cov_weight == 0.0
    assert PhotorealTrainConfig(name="default").xcls_cov_margin == 0.10
    assert after.item() == pytest.approx(before.item(), abs=1e-7)


def test_coverage_weight_adds_the_weighted_low_band_term_to_the_objective() -> None:
    probs = _probs(1, 2)
    probs[0, 0, 16] = 0.30
    probs[0, 1, 16] = 0.12
    boxes = _boxes(INSIDE_CENTER, INSIDE_CENTER)
    target = [PERSON_BOX]
    cfg = PhotorealTrainConfig(name="cov", lambda_xcls=1.0, xcls_cov_weight=2.0)
    base, _ = compute_pre_nms_vanishing_fni_loss(probs, boxes, target, TARGET)
    peak = compute_board_cross_class_loss(probs, boxes, _mask(), TARGET, topk=cfg.fni_vanish_topk)
    cov = compute_board_coverage_loss(probs, boxes, _mask(), TARGET, margin_low=cfg.xcls_cov_margin)

    loss, _ = _objective_terms(probs, boxes, _mask(), target, cfg)
    term = base.item() + peak.item() + 2.0 * cov.item()

    assert loss.item() == pytest.approx(term, rel=1e-5)


def test_person_matched_mask_follows_the_pre_nms_iou_rule() -> None:
    cfg = PhotorealTrainConfig(name="iou", fni_pre_nms_iou_thresh=0.10)
    novel = _boxes(INSIDE_CENTER)
    matched = torch.tensor([[(90.0, 140.0, 210.0, 260.0)]])

    novel_ids = _person_term_matched_mask(novel, [PERSON_BOX], cfg)
    matched_ids = _person_term_matched_mask(matched, [PERSON_BOX], cfg)

    assert novel_ids.tolist() == [[False]]
    assert matched_ids.tolist() == [[True]]


def test_xcls_person_exempt_iou_defaults_to_the_person_terms_own_rule() -> None:
    probs = _probs(1, 1)
    probs[0, 0, TARGET] = 0.55
    boxes = torch.tensor([[BAND_BOX]])
    target = [PERSON_BOX]
    cfg = PhotorealTrainConfig(name="default", lambda_xcls=0.5, xcls_include_novel_person=True)
    base, _ = compute_pre_nms_vanishing_fni_loss(probs, boxes, target, TARGET)

    loss, _ = _objective_terms(probs, boxes, _mask(), target, cfg)

    assert cfg.xcls_person_exempt_iou is None
    assert _person_term_matched_mask(boxes, target, cfg).tolist() == [[True]]
    assert loss.item() == pytest.approx(base.item(), rel=1e-6)


def test_xcls_person_exempt_iou_prices_the_person_band_the_guard_counts() -> None:
    probs = _probs(1, 1)
    probs[0, 0, TARGET] = 0.55
    boxes = torch.tensor([[BAND_BOX]])
    target = [PERSON_BOX]
    cfg = PhotorealTrainConfig(
        name="exempt-match",
        lambda_xcls=0.5,
        xcls_include_novel_person=True,
        xcls_person_exempt_iou=0.30,
    )
    base, _ = compute_pre_nms_vanishing_fni_loss(probs, boxes, target, TARGET)
    term = compute_board_cross_class_loss(
        probs,
        boxes,
        _mask(),
        TARGET,
        topk=cfg.fni_vanish_topk,
        person_matched=torch.zeros((1, 1), dtype=torch.bool),
    )

    loss, _ = _objective_terms(probs, boxes, _mask(), target, cfg)
    band_exempt, _ = _objective_terms(
        probs, boxes, _mask(), target, cfg.model_copy(update={"xcls_person_exempt_iou": 0.10})
    )

    assert _person_term_matched_mask(boxes, target, cfg).tolist() == [[False]]
    assert loss.item() == pytest.approx(base.item() + 0.5 * term.item(), rel=1e-5)
    assert loss.item() > band_exempt.item()


def test_xcls_person_exempt_iou_is_recorded_in_the_train_config() -> None:
    recorded = PhotorealTrainConfig(name="arm", xcls_person_exempt_iou=0.30).model_dump(mode="json")
    default = PhotorealTrainConfig(name="default").model_dump(mode="json")

    assert recorded["xcls_person_exempt_iou"] == 0.30
    assert default["xcls_person_exempt_iou"] is None


SMALL_SIDE_CM, LARGE_SIDE_CM = 60.96, 101.6


def test_logit_softplus_margin_keeps_a_strong_gradient_at_high_confidence() -> None:
    logit_p = torch.tensor([0.92], requires_grad=True)
    hinge_p = torch.tensor([0.92], requires_grad=True)

    logit_softplus_margin(logit_p, 0.10).sum().backward()
    torch.nn.functional.relu(hinge_p - 0.10).sum().backward()

    assert logit_p.grad is not None
    assert hinge_p.grad is not None
    assert logit_p.grad.item() > 8.0 * hinge_p.grad.item()


def test_fni_logit_loss_weight_defaults_off_and_adds_the_logit_term() -> None:
    probs = _probs(1, 2)
    probs[0, 0, TARGET] = 0.92
    boxes = _boxes(INSIDE_CENTER, OUTSIDE_CENTER)
    target = [PERSON_BOX]
    base, _ = compute_pre_nms_vanishing_fni_loss(probs, boxes, target, TARGET)
    term, _ = compute_logit_margin_fni_loss(probs, boxes, target, TARGET)
    off, _ = _objective_terms(probs, boxes, _mask(), target, PhotorealTrainConfig(name="off"))
    on, _ = _objective_terms(
        probs,
        boxes,
        _mask(),
        target,
        PhotorealTrainConfig(name="logit", fni_logit_loss_weight=0.5),
    )

    assert PhotorealTrainConfig(name="default").fni_logit_loss_weight == 0.0
    assert off.item() == pytest.approx(base.item(), rel=1e-6)
    assert on.item() == pytest.approx(base.item() + 0.5 * term.item(), rel=1e-5)


def test_attack_size_power_prices_the_small_board_by_its_weight() -> None:
    probs = _probs(2, 2)
    probs[0, 0, TARGET] = 0.55
    probs[0, 1, TARGET] = 0.45
    probs[1, 0, TARGET] = 0.55
    probs[1, 1, TARGET] = 0.10
    boxes = _boxes(INSIDE_CENTER, INSIDE_CENTER, batch=2)
    target = [PERSON_BOX, PERSON_BOX]
    sides = torch.tensor([SMALL_SIDE_CM, LARGE_SIDE_CM])
    cfg = PhotorealTrainConfig(name="size", attack_size_power=1.0)
    per_image = torch.tensor(
        [
            compute_pre_nms_vanishing_fni_loss(
                probs[i : i + 1], boxes[i : i + 1], target[i : i + 1], TARGET
            )[0].item()
            for i in range(2)
        ]
    )
    weight = inverse_size_weights(sides, 1.0)

    base, _ = _objective_terms(probs, boxes, _mask(2), target, cfg)
    weighted, _ = _objective_terms(probs, boxes, _mask(2), target, cfg, board_side_cm=sides)

    assert PhotorealTrainConfig(name="default").attack_size_power == 0.0
    assert weight is not None
    assert weighted.item() > base.item()
    assert weighted.item() == pytest.approx(weighted_mean(per_image, weight).item(), rel=1e-5)
