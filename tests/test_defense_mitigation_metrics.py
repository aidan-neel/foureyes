"""Tests for FNI recovery, FPI removal, and clean-cost bookkeeping over sample outcomes."""

from __future__ import annotations

import pytest

from yolo_patch_forge.defense.metrics import ScoredBox
from yolo_patch_forge.defense.mitigation_eval import SampleOutcome, attack_metrics, clean_cost
from yolo_patch_forge.defense.records import SampleRecord

MODEL = "yolo11n.pt"
AGENT = (10.0, 10.0, 50.0, 90.0)
PATCH = (100.0, 100.0, 140.0, 140.0)


def _person(box: tuple[float, float, float, float], conf: float = 0.9) -> ScoredBox:
    return ScoredBox(xyxy=box, class_id=0, confidence=conf)


def _outcome(before: list[ScoredBox], after: list[ScoredBox]) -> SampleOutcome:
    return SampleOutcome(
        flagged=before != after, mask_area=0.0, undefended={MODEL: before}, defended={MODEL: after}
    )


def _fni(sample_id: str) -> SampleRecord:
    return SampleRecord(
        sample_id=sample_id,
        suite="dust2_fni",
        label=1,
        kind="patch",
        image_path="x.png",
        background_id="dust2:v",
        view_id="v",
        attack_mode="fni",
        target_class_id=0,
        reference_id="ref",
        target_box_xyxy=AGENT,
    )


def test_fni_recovery_counts_hidden_agents_found_again_after_defense() -> None:
    found = [_person(AGENT)]
    outcomes = {
        "ref": _outcome(found, found),
        "hidden_then_found": _outcome([], found),
        "hidden_stays_hidden": _outcome([], []),
        "never_hidden": _outcome(found, found),
    }
    records = [_fni(key) for key in ("hidden_then_found", "hidden_stays_hidden", "never_hidden")]
    metrics = attack_metrics(records, outcomes, MODEL, fni=True)

    assert metrics.clean_rate == 1.0
    assert metrics.attacked_rate == pytest.approx(1 / 3)
    assert metrics.defended_rate == pytest.approx(2 / 3)
    assert metrics.recovery == pytest.approx(0.5)
    assert metrics.effective == 2
    assert metrics.effective_fixed == pytest.approx(0.5)


def test_fni_ignores_low_confidence_and_off_target_person_boxes() -> None:
    outcomes = {
        "ref": _outcome([_person(AGENT)], [_person(AGENT)]),
        "a": _outcome([_person(AGENT, conf=0.1), _person((300, 300, 340, 380))], []),
    }
    metrics = attack_metrics([_fni("a")], outcomes, MODEL, fni=True)

    assert metrics.attacked_rate == 0.0
    assert metrics.effective == 1


def test_fpi_removal_counts_hallucinations_gone_after_defense() -> None:
    fake_sign = ScoredBox(xyxy=(105, 105, 135, 135), class_id=11, confidence=0.8)
    record = _fni("p").model_copy(
        update={"attack_mode": "fpi", "target_class_id": 11, "target_box_xyxy": PATCH}
    )
    outcomes = {"ref": _outcome([], []), "p": _outcome([fake_sign], [])}
    metrics = attack_metrics([record], outcomes, MODEL, fni=False)

    assert metrics.attacked_rate == 1.0
    assert metrics.defended_rate == 0.0
    assert metrics.recovery == 1.0
    assert metrics.effective_fixed == 1.0


def test_clean_cost_counts_confident_detections_before_and_after() -> None:
    kept, dropped = _person((0, 0, 10, 10)), _person((20, 20, 30, 30))
    outcomes = {"c": _outcome([kept, dropped, _person((40, 40, 50, 50), conf=0.05)], [kept])}
    cost = clean_cost(outcomes, {}, MODEL)

    assert (cost.detections_before, cost.detections_after) == (2, 1)
    assert (cost.person_before, cost.person_after) == (2, 1)
    assert cost.flagged_rate == 1.0
    assert cost.map50_before is None
