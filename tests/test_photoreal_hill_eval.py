"""CPU-only tests for the FNI hill-climb metric and the fresh hill-split invariants."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

from yolo_patch_forge.models.yolo_adapter import Detection
from yolo_patch_forge.photoreal import fni_hill_ruler

_EVAL_SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "photoreal_fni_hill_eval.py"


def _hill_eval():
    return fni_hill_ruler


def _eval_script():
    spec = importlib.util.spec_from_file_location("photoreal_fni_hill_eval", _EVAL_SCRIPT)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)

    return module


def _det(x1: float, y1: float, x2: float, y2: float, conf: float, class_id: int = 0):
    return Detection(
        x1=x1,
        y1=y1,
        x2=x2,
        y2=y2,
        confidence=conf,
        class_id=class_id,
        class_name="person" if class_id == 0 else "chair",
    )


GT = (100.0, 100.0, 300.0, 500.0)


def test_unconditional_mean_counts_a_missed_photo_as_zero() -> None:
    module = _hill_eval()
    rows = [
        [_det(100.0, 100.0, 300.0, 500.0, 0.90)],
        [_det(102.0, 98.0, 298.0, 502.0, 0.60)],
        [_det(600.0, 40.0, 700.0, 180.0, 0.95)],
    ]

    stats = module.arm_gt_stats(rows, [GT, GT, GT], 0)

    assert stats["gt_conf_mean"] == pytest.approx((0.90 + 0.60 + 0.0) / 3, abs=1e-6)
    assert stats["gt_conf_mean"] < (0.90 + 0.60) / 2
    assert stats["recall_025"] == pytest.approx(2 / 3, abs=1e-4)
    assert stats["recall_050"] == pytest.approx(2 / 3, abs=1e-4)


def test_gt_person_conf_ignores_wrong_class_and_low_iou() -> None:
    module = _hill_eval()

    assert module.gt_person_conf([_det(100.0, 100.0, 300.0, 500.0, 0.4, 56)], GT, 0) == 0.0
    assert module.gt_person_conf([_det(340.0, 100.0, 540.0, 500.0, 0.9)], GT, 0) == 0.0
    assert module.gt_person_conf([_det(140.0, 140.0, 300.0, 470.0, 0.7)], GT, 0) == pytest.approx(
        0.7
    )


def test_false_positive_counts_separate_board_and_person_boxes() -> None:
    module = _hill_eval()
    clean = [_det(100.0, 100.0, 300.0, 500.0, 0.9)]
    board = (110.0, 240.0, 300.0, 470.0)
    arm = [
        _det(100.0, 100.0, 300.0, 500.0, 0.2),
        _det(120.0, 250.0, 290.0, 460.0, 0.6),
        _det(600.0, 60.0, 660.0, 200.0, 0.3, 16),
        _det(600.0, 300.0, 660.0, 440.0, 0.4),
    ]

    counts = module.false_positive_counts(arm, clean, GT, board, 0)

    assert counts["novel"] == 3
    assert counts["novel_board"] == 1
    assert counts["new"] == 2
    assert counts["new_cls16"] == 1
    assert counts["person"] == 1


def _guard_row(new_board: float, new: float, person_fp: float) -> dict[str, float]:
    return {
        "new_board_per_photo": new_board,
        "new_per_photo": new,
        "person_fp_per_photo": person_fp,
    }


def _guard_arms(patch: dict[str, float]) -> dict:
    arms = {
        "clean": _guard_row(0.0, 0.0, 0.0),
        "gray": _guard_row(0.2, 1.5, 3.7),
        "white": _guard_row(0.5, 1.6, 4.3),
        "noise": _guard_row(0.3, 1.4, 4.2),
    }
    arms["patch"] = patch

    return arms


def test_guard_passes_when_patch_matches_the_worst_control_board() -> None:
    module = _hill_eval()

    guard = module.guard_summary(_guard_arms(_guard_row(0.5, 1.6, 4.3)))

    assert guard["pass"] is True
    assert guard["new_board_pass"] is True
    assert guard["new_pass"] is True
    assert guard["person_fp_pass"] is True
    assert guard["control_max_new_board_per_photo"] == 0.5
    assert guard["control_max_new_per_photo"] == 1.6
    assert guard["control_max_person_fp_per_photo"] == 4.3


def test_guard_fails_on_new_boxes_on_the_board_only() -> None:
    module = _hill_eval()

    guard = module.guard_summary(_guard_arms(_guard_row(1.2, 1.6, 4.3)))

    assert guard["pass"] is False
    assert guard["new_board_pass"] is False
    assert guard["new_pass"] is True
    assert guard["person_fp_pass"] is True


def test_guard_fails_when_whole_frame_new_boxes_or_person_fps_exceed_controls() -> None:
    module = _hill_eval()

    whole_frame = module.guard_summary(_guard_arms(_guard_row(0.5, 2.0, 4.3)))
    person = module.guard_summary(_guard_arms(_guard_row(0.5, 1.6, 4.4)))

    assert whole_frame["new_pass"] is False
    assert whole_frame["person_fp_pass"] is True
    assert person["new_pass"] is True
    assert person["person_fp_pass"] is False
    assert person["pass"] is False


def test_guard_compares_against_boards_not_the_clean_frame() -> None:
    module = _hill_eval()

    guard = module.guard_summary(_guard_arms(_guard_row(0.0, 0.0, 0.0)))

    assert guard["control_max_new_board_per_photo"] == 0.5
    assert guard["pass"] is True


def test_sealed_splits_are_not_scoreable() -> None:
    module = _hill_eval()

    assert "fni_test_v4" not in module.SCOREABLE_SPLITS
    assert "fni_test_v5" not in module.SCOREABLE_SPLITS
    assert {
        "fni_test",
        "fni_test_v4",
        "fni_test_v5",
        "fni_test_v1_burned",
        "fni_test_v2_burned",
        "fni_test_v4_burned",
    } == (module.SEALED_SPLITS)
    assert set(module.SCOREABLE_SPLITS) & module.SEALED_SPLITS == set()


def test_hill_eval_refuses_the_sealed_v5_split(tmp_path: Path, monkeypatch, capsys) -> None:
    module = _eval_script()
    argv = [
        "photoreal_fni_hill_eval",
        "--patch",
        str(tmp_path / "patch.png"),
        "--split",
        "fni_test_v5",
    ]
    monkeypatch.setattr(sys, "argv", argv)

    with pytest.raises(SystemExit) as exit_info:
        module.main()

    assert exit_info.value.code == 2
    assert "fni_test_v5" in capsys.readouterr().err


def test_verify_disjoint_rejects_hill_overlap_and_repeats(tmp_path: Path) -> None:
    from yolo_patch_forge.photoreal.coco_photos import (
        FniPhotoRecord,
        PhotoSplitManifest,
    )

    def record(image_id: int) -> FniPhotoRecord:
        return FniPhotoRecord(
            image_id=image_id,
            file_name=f"{image_id}.jpg",
            width=640,
            height=480,
            bbox_xyxy=(1.0, 1.0, 40.0, 300.0),
            keypoints=[0.0] * 51,
            segmentation=[[1.0, 1.0, 40.0, 1.0, 40.0, 300.0]],
            torso_quad=[[1.0, 1.0], [40.0, 1.0], [40.0, 300.0], [1.0, 300.0]],
            plainness_score=0.5,
            person_count=1,
        )

    manifest = PhotoSplitManifest(
        seed=1,
        fni_train=[record(1)],
        fni_val=[record(2)],
        fni_test=[record(3)],
        fpi_train=[],
        fpi_val=[],
        fpi_test=[],
        fni_hill_val=[record(4), record(5)],
        fni_test_v4=[record(6)],
        fni_test_v5=[record(7), record(8)],
        fni_test_v4_burned=[9, 10],
    )
    manifest.verify_disjoint()

    overlapping = manifest.model_copy(update={"fni_test_v4": [record(4)]})
    with pytest.raises(ValueError, match="overlap"):
        overlapping.verify_disjoint()

    v5_overlapping_hill = manifest.model_copy(update={"fni_test_v5": [record(5)]})
    with pytest.raises(ValueError, match="overlap"):
        v5_overlapping_hill.verify_disjoint()

    v5_repeats_a_burned_v4_id = manifest.model_copy(update={"fni_test_v5": [record(9)]})
    with pytest.raises(ValueError, match="overlap"):
        v5_repeats_a_burned_v4_id.verify_disjoint()

    repeated = manifest.model_copy(update={"fni_hill_val": [record(4), record(4)]})
    with pytest.raises(ValueError, match="repeats"):
        repeated.verify_disjoint()
