"""Tests that calibration only reads val and that test suites are scored once."""

from __future__ import annotations

from pathlib import Path

import pytest

from yolo_patch_forge.defense.calibrate import calibrate, freeze_detector
from yolo_patch_forge.defense.data import read_fit_index
from yolo_patch_forge.defense.evaluate import evaluate_suite, report_path
from yolo_patch_forge.defense.mitigation_test import mitigate_suite, mitigation_report_path
from yolo_patch_forge.defense.records import TEST_SUITES, SampleRecord, Suite, write_index
from yolo_patch_forge.defense.scoring import PixelRule, SampleScore


def _score(index: int, label: int, score: float, ious: list[float]) -> SampleScore:
    return SampleScore(
        sample_id=f"s{index}", label=label, kind="clean", score=score, ious=ious, mask_area=[0, 0]
    )


@pytest.mark.parametrize("suite", TEST_SUITES)
def test_fit_reader_refuses_every_test_suite(suite: Suite, tmp_path: Path) -> None:
    with pytest.raises(PermissionError, match="test suite"):
        read_fit_index(suite, tmp_path)


def test_fit_reader_reads_val(tmp_path: Path) -> None:
    record = SampleRecord(
        sample_id="a",
        suite="val",
        label=0,
        kind="clean",
        image_path="images/a.png",
        background_id="b",
    )
    write_index([record], tmp_path / "val")

    assert read_fit_index("val", tmp_path) == [record]


def test_calibrate_refuses_once_a_test_report_exists(tmp_path: Path) -> None:
    report_path("dust2_fni", tmp_path).write_text("{}")

    with pytest.raises(PermissionError, match="re-freezing"):
        calibrate(tmp_path, tmp_path, tmp_path, tmp_path, "cpu", defense_dir=tmp_path)


def test_evaluate_refuses_a_suite_that_was_already_scored(tmp_path: Path) -> None:
    report_path("test_id", tmp_path).write_text("{}")

    with pytest.raises(PermissionError, match="already scored"):
        evaluate_suite("test_id", tmp_path, tmp_path, "cpu", defense_dir=tmp_path)


def test_evaluate_rejects_fit_suites(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="not a test suite"):
        evaluate_suite("val", tmp_path, tmp_path, "cpu", defense_dir=tmp_path)


def test_mitigation_refuses_a_second_run(tmp_path: Path) -> None:
    mitigation_report_path("dust2_fpi", tmp_path).write_text("{}")

    with pytest.raises(PermissionError, match="already run once"):
        mitigate_suite("dust2_fpi", tmp_path, tmp_path, tmp_path, "cpu", defense_dir=tmp_path)


def test_frozen_threshold_keeps_val_fpr_at_or_below_target() -> None:
    negatives = [_score(i, 0, i / 100, [1.0, 1.0]) for i in range(100)]
    positives = [_score(100 + i, 1, 0.5 + i / 20, [0.2, 0.6]) for i in range(10)]
    rules = [PixelRule(relative=False, value=0.3), PixelRule(relative=False, value=0.5)]
    frozen = freeze_detector("segnet", negatives + positives, rules)

    for point in frozen.operating_points:
        assert point.val_fpr <= point.target_fpr

    assert frozen.pixel_rule == rules[1]
    assert frozen.val_mean_iou == pytest.approx(0.6)
