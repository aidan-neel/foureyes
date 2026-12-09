"""Tests for the defense metric math."""

from __future__ import annotations

import numpy as np
import pytest

from yolo_patch_forge.defense.metrics import (
    ScoredBox,
    auroc,
    map50,
    mask_iou,
    rate_at_threshold,
    recovery,
    removal,
    threshold_at_fpr,
)


def test_auroc_is_one_for_perfect_separation_and_half_for_ties() -> None:
    assert auroc([0.9, 0.8, 0.1, 0.2], [1, 1, 0, 0]) == 1.0
    assert auroc([0.5, 0.5], [1, 0]) == 0.5


def test_auroc_is_none_without_both_classes() -> None:
    assert auroc([0.1, 0.2], [1, 1]) is None


def test_threshold_at_fpr_flags_at_most_the_allowed_negatives() -> None:
    negatives = list(np.linspace(0.0, 1.0, 200))
    threshold = threshold_at_fpr(negatives, 0.05)

    assert rate_at_threshold(negatives, threshold) == pytest.approx(10 / 200)


def test_threshold_at_zero_fpr_sits_above_every_negative() -> None:
    threshold = threshold_at_fpr([0.1, 0.7, 0.3], 0.0)

    assert threshold > 0.7
    assert rate_at_threshold([0.1, 0.7, 0.3], threshold) == 0.0


def test_mask_iou_counts_overlap_over_union() -> None:
    a = np.zeros((4, 4), dtype=bool)
    b = np.zeros((4, 4), dtype=bool)
    a[:2] = True
    b[1:3] = True

    assert mask_iou(a, b) == pytest.approx(4 / 12)
    assert mask_iou(np.zeros((2, 2), bool), np.zeros((2, 2), bool)) == 1.0


def test_recovery_is_share_of_the_recall_gap_closed() -> None:
    assert recovery(clean=0.9, attacked=0.1, defended=0.5) == pytest.approx(0.5)
    assert recovery(clean=0.5, attacked=0.5, defended=0.7) is None


def test_removal_is_share_of_added_hallucinations_removed() -> None:
    assert removal(clean=0.0, attacked=0.8, defended=0.2) == pytest.approx(0.75)
    assert removal(clean=0.3, attacked=0.3, defended=0.0) is None


def test_map50_is_one_for_exact_detections_and_zero_for_misses() -> None:
    truth = [[ScoredBox(xyxy=(0, 0, 10, 10), class_id=0)]]
    exact = [[ScoredBox(xyxy=(0, 0, 10, 10), class_id=0, confidence=0.9)]]
    miss = [[ScoredBox(xyxy=(50, 50, 60, 60), class_id=0, confidence=0.9)]]

    assert map50(exact, truth) == pytest.approx(1.0)
    assert map50(miss, truth) == 0.0
    assert map50(exact, [[]]) is None
