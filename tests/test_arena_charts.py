"""Tests for the editorial benchmark charts and their Wilson confidence intervals."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import pytest
from PIL import Image

from yolo_patch_forge.config import PatchMode
from yolo_patch_forge.eval import (
    ComparisonReport,
    ModelBenchMetrics,
    PatchBenchReport,
    save_2d_vs_3d_chart,
    save_arena_leaderboard,
    save_condition_dumbbell,
    save_hillclimb_chart,
    save_pareto_frontier,
    wilson_ci,
)
from yolo_patch_forge.eval.chart_style import attackable_count
from yolo_patch_forge.eval.frontier_chart import printability

MODELS = ("yolo11n.pt", "yolov8n.pt")


def _metrics(model: str, asr: float, clean_rate: float = 1.0) -> ModelBenchMetrics:
    return ModelBenchMetrics(
        model_name=model,
        samples_evaluated=32,
        clean_detection_rate=clean_rate,
        patched_detection_rate=1.0 - asr,
        attack_success_rate=asr,
        mean_clean_conf=0.8,
        mean_patched_conf=0.8 - 0.6 * asr,
        mean_conf_delta=-0.6 * asr,
    )


def _report(name: str, mode: PatchMode, asr: float, models: tuple[str, ...]) -> PatchBenchReport:
    conditions = {"rigid_board": asr, "cloth_fold": asr / 2, "curved_panel": asr}

    return PatchBenchReport(
        patch_name=name,
        patch_path=Path(f"{name}.png"),
        mode=mode,
        target_class_name="person",
        target_class_id=0,
        tv_loss=0.3 - 0.1 * asr,
        nps_loss=0.17,
        per_model={model: _metrics(model, asr) for model in models},
        by_surface=conditions,
        by_distance={"near": asr, "mid": asr / 2, "far": 0.0},
        by_lighting={"sunny_direct": asr, "indoor_warm": asr / 3},
    )


def _comparison(
    preset: str, mode: PatchMode, before: float, after: float, models: tuple[str, ...] = MODELS
) -> ComparisonReport:
    return ComparisonReport(
        preset_name=preset,
        mode=mode,
        baseline_2d=_report(f"{preset}_2d_eot", mode, before, models),
        trained_3d=_report(f"{preset}_3d_world", mode, after, models),
        primary_model=models[0],
        asr_gain_3d_over_2d=after - before,
        conf_delta_gain_3d_over_2d=0.6 * (after - before),
    )


def _suite(lift: float = 0.0) -> list[ComparisonReport]:
    return [
        _comparison("person_fni", "fni", 0.125, 0.094 + lift),
        _comparison("car_fni", "fni", 0.094, 0.219 + lift),
        _comparison("person_fpi", "fpi", 0.344, 1.0),
        _comparison("stop_sign_fpi", "fpi", 0.3125, min(1.0, 0.844 + lift)),
    ]


def _assert_print_png(path: Path) -> None:
    with Image.open(path) as image:
        assert image.format == "PNG" and min(image.size) > 1000
        assert round(image.info["dpi"][0]) == 300


@pytest.mark.parametrize(
    ("rate", "n", "expected"),
    [
        (0.5, 10, (0.2366, 0.7634)),
        (0.0, 32, (0.0, 0.1072)),
        (1.0, 32, (0.8928, 1.0)),
        (0.25, 100, (0.1754, 0.3430)),
    ],
)
def test_wilson_ci_matches_the_score_interval(
    rate: float, n: int, expected: tuple[float, float]
) -> None:
    low, high = wilson_ci(rate, n)

    assert low == pytest.approx(expected[0], abs=1e-4)
    assert high == pytest.approx(expected[1], abs=1e-4)


def test_wilson_ci_without_samples_spans_the_whole_range() -> None:
    assert wilson_ci(0.0, 0) == (0.0, 1.0)


@pytest.mark.parametrize(("rate", "n"), [(-0.1, 10), (1.2, 10), (0.5, -1)])
def test_wilson_ci_rejects_impossible_inputs(rate: float, n: int) -> None:
    with pytest.raises(ValueError, match="wilson_ci needs"):
        wilson_ci(rate, n)


@pytest.mark.parametrize(("mode", "expected"), [("fni", 31), ("fpi", 1)])
def test_attackable_count_uses_the_samples_an_attack_could_flip(
    mode: PatchMode, expected: int
) -> None:
    assert attackable_count(_metrics("m.pt", 0.1, clean_rate=0.96875), mode) == expected


def test_printability_rewards_smooth_printable_patches() -> None:
    report = _report("p", "fni", 0.0, MODELS)

    assert printability(report) == pytest.approx(100 * (1 - 0.6 * 0.3 - 0.4 * 0.17))


@pytest.mark.parametrize(
    "save",
    [save_arena_leaderboard, save_condition_dumbbell, save_pareto_frontier, save_2d_vs_3d_chart],
)
def test_suite_charts_write_300_dpi_png(
    save: Callable[[list[ComparisonReport], Path], Path], tmp_path: Path
) -> None:
    path = save(_suite(), tmp_path / "charts" / "chart.png")

    _assert_print_png(path)


def test_leaderboard_renders_without_a_transfer_model(tmp_path: Path) -> None:
    solo = [_comparison("person_fpi", "fpi", 0.3, 0.9, models=MODELS[:1])]

    _assert_print_png(save_arena_leaderboard(solo, tmp_path / "solo.png"))


def test_hillclimb_chart_writes_png(tmp_path: Path) -> None:
    path = save_hillclimb_chart(_suite(), _suite(lift=0.1), tmp_path / "hillclimb.png")

    _assert_print_png(path)


def test_hillclimb_chart_rejects_mismatched_presets(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="lack presets"):
        save_hillclimb_chart(_suite(), _suite()[:2], tmp_path / "hillclimb.png")


@pytest.mark.parametrize(
    "save",
    [
        lambda path: save_arena_leaderboard([], path),
        lambda path: save_condition_dumbbell([], path),
        lambda path: save_pareto_frontier([], path),
        lambda path: save_hillclimb_chart([], _suite(), path),
    ],
)
def test_charts_reject_empty_input(save: Callable[[Path], Path], tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="at least one"):
        save(tmp_path / "none.png")
