import pytest

from yolo_patch_forge.web.patch_metadata import benchmark_summary


def _model(drop: float, clean: float, patched: float) -> dict[str, object]:
    return {
        "conf_drop": drop,
        "conf_drop_beyond_best_control": drop / 2,
        "guard": {"pass": True},
        "per_photo_patch_conf": [0.1, 0.2],
        "arms": {"clean": {"recall_025": clean}, "patch": {"recall_025": patched}},
    }


def _hill_report() -> dict[str, object]:
    return {
        "split": "fni_test_v4",
        "image_count": 96,
        "board_side_cm": [60.96, 101.6],
        "sizes": {
            "60.96": {"models": {"yolo11n.pt": _model(0.14, 1.0, 0.9)}},
            "101.6": {"models": {"yolo11n.pt": _model(0.72, 1.0, 0.26)}},
        },
    }


def test_hill_ruler_report_reads_the_board_size_it_was_scored_at():
    summary = benchmark_summary(_hill_report(), "/api/x.json", side_cm=101.6)

    assert summary is not None
    assert (summary.split, summary.image_count, summary.json_url) == (
        "fni_test_v4",
        96,
        "/api/x.json",
    )
    assert summary.per_model["yolo11n.pt"] == pytest.approx(
        {
            "clean_recall": 1.0,
            "patched_recall": 0.26,
            "recall_drop": 0.74,
            "mean_conf_drop": 0.72,
            "conf_drop_beyond_best_control": 0.36,
        }
    )


def test_hill_ruler_report_without_the_patchs_size_has_no_summary():
    assert benchmark_summary(_hill_report(), None, side_cm=30.48) is None
    assert benchmark_summary(_hill_report(), None) is None
