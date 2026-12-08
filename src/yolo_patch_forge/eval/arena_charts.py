"""Editorial benchmark charts: ranked leaderboard, condition dumbbells, frontier, and hillclimb."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle

from yolo_patch_forge.eval.bench3d import ComparisonReport, PatchBenchReport
from yolo_patch_forge.eval.chart_style import (
    BASELINE,
    BODY,
    FAINT,
    INDIGO,
    INK,
    MARGIN,
    ROW,
    SLATE,
    TEAL,
    WHISKER,
    Sheet,
    Span,
    attackable_count,
    bar,
    bar_aspect,
    draw_dumbbells,
    dumbbell_height,
    editorial,
    gain_pill,
    models,
    panel,
    percent,
    pill,
    preset_names,
    require,
    sample_note,
    scale,
    series_legend,
    short_model,
    signed,
    wilson_ci,
)
from yolo_patch_forge.eval.conditions import LIGHTING_REGIMES
from yolo_patch_forge.eval.frontier_chart import save_pareto_frontier

__all__ = [
    "save_arena_leaderboard",
    "save_arena_overview",
    "save_condition_dumbbell",
    "save_hillclimb_chart",
    "save_pareto_frontier",
    "wilson_ci",
]

_WIDTH = 12.6
_CI_NOTE = "Whiskers: 95% Wilson score interval on k/n attackable held-out samples."
_SURFACES = ("rigid_board", "cloth_fold", "curved_panel")
_GROUPS: tuple[tuple[str, Callable[[PatchBenchReport], dict[str, float]], Sequence[str]], ...] = (
    ("Surface geometry", lambda report: report.by_surface, _SURFACES),
    ("Lighting & shadows", lambda report: report.by_lighting, LIGHTING_REGIMES),
    ("Camera distance", lambda report: report.by_distance, ("near", "mid", "far")),
)


_LB_ROW, _LB_X = 0.62, (-60.0, 186.0)


def _leaderboard_height(rows: int) -> float:
    return 0.55 + (rows + 0.85) * _LB_ROW


def _leaderboard_panel(
    sheet: Sheet,
    left: float,
    top: float,
    width: float,
    ranked: list[ComparisonReport],
    model: str | None,
    role: str,
) -> None:
    rows, accent = len(ranked), INDIGO if role.startswith("Primary") else TEAL
    sheet.text(left, top, role.upper(), fontsize=7.5, weight="bold", color=FAINT)
    sheet.text(
        left, top + 0.17, short_model(model or "none"), fontsize=12, weight="bold", color=INK
    )
    axes = panel(
        sheet, (left, top + 0.55, width, (rows + 0.85) * _LB_ROW), _LB_X, (-0.9, rows - 0.05)
    )
    if model is None:
        axes.text(68, rows / 2 - 0.5, "No transfer model evaluated", ha="center", color=FAINT)
        return

    aspect, head = bar_aspect(axes), rows - 0.5 + 0.22
    scale(axes, -0.5, rows - 0.5, percent)
    for x, text, align in (
        (0, "ASR · 95% CI", "left"),
        (126, "ASR", "right"),
        (154, "mean conf", "right"),
        (171, "3D − 2D", "center"),
    ):
        axes.text(x, head, text, ha=align, va="center", fontsize=7.5, weight="bold", color=FAINT)

    for row, comparison in enumerate(ranked):
        y = rows - 1 - row
        if row % 2:
            axes.add_patch(Rectangle((_LB_X[0], y - 0.5), _LB_X[1] - _LB_X[0], 1, fc=ROW, zorder=0))
        name, mode = preset_names(comparison)
        axes.text(-57, y, f"{row + 1}", va="center", fontsize=11, weight="bold", color=BASELINE)
        axes.text(-50, y + 0.13, name, va="center", fontsize=9.5, weight="bold", color=INK)
        axes.text(-50, y - 0.19, mode, va="center", fontsize=7, color=FAINT)
        sides = (
            (comparison.trained_3d, accent, 0.15, 0.24),
            (comparison.baseline_2d, SLATE, -0.2, 0.15),
        )
        for report, color, offset, height in sides:
            metrics = report.per_model[model]
            rate, strong = metrics.attack_success_rate, color != SLATE
            low, high = wilson_ci(rate, attackable_count(metrics, comparison.mode))
            bar(axes, 100 * rate, y + offset, height, color, aspect)
            axes.errorbar(
                [100 * rate],
                [y + offset],
                xerr=[[100 * (rate - low)], [100 * (high - rate)]],
                fmt="none",
                ecolor=WHISKER,
                elinewidth=1.1,
                capsize=2.2,
                capthick=1.1,
                alpha=1.0 if strong else 0.5,
                zorder=4,
            )
            axes.text(
                126,
                y + offset,
                f"{100 * rate:.1f}%",
                ha="right",
                va="center",
                fontsize=9 if strong else 8,
                weight="bold" if strong else "normal",
                color=INK if strong else FAINT,
            )
            axes.text(
                154,
                y + offset,
                f"{metrics.mean_patched_conf:.2f}",
                ha="right",
                va="center",
                fontsize=8 if strong else 7.5,
                color=BODY if strong else FAINT,
            )

        gain = comparison.trained_3d.per_model[model].attack_success_rate
        pill(
            axes,
            171,
            y,
            *gain_pill(gain - comparison.baseline_2d.per_model[model].attack_success_rate),
        )


def _draw_leaderboard(sheet: Sheet, top: float, comparisons: list[ComparisonReport]) -> None:
    """Draw the two-column ranked leaderboard with its top edge at ``top`` inches."""
    primary, transfer = models(comparisons)
    rank = sorted(comparisons, key=lambda c: -c.trained_3d.per_model[primary].attack_success_rate)
    width = (sheet.width - 2 * MARGIN - 0.35) / 2
    _leaderboard_panel(sheet, MARGIN, top, width, rank, primary, "Primary · white-box")
    _leaderboard_panel(
        sheet, MARGIN + width + 0.35, top, width, rank, transfer, "Transfer · black-box"
    )


def _mean_rate(
    reports: list[PatchBenchReport],
    breakdown: Callable[[PatchBenchReport], dict[str, float]],
    key: str,
) -> float | None:
    values = [breakdown(report)[key] for report in reports if key in breakdown(report)]

    return float(np.mean(values)) if values else None


def _condition_groups(comparisons: list[ComparisonReport]) -> list[tuple[str, list[Span]]]:
    baselines = [comparison.baseline_2d for comparison in comparisons]
    trained = [comparison.trained_3d for comparison in comparisons]
    groups = []
    for title, breakdown, keys in _GROUPS:
        spans = []
        for key in keys:
            before = _mean_rate(baselines, breakdown, key)
            after = _mean_rate(trained, breakdown, key)
            if before is None or after is None:
                continue

            badge, good, _ = gain_pill(after - before)
            label = key.replace("_", " ").capitalize()
            spans.append(Span(label, before, after, INDIGO, badge, good))

        spans.sort(key=lambda span: span.before - span.after)
        if spans:
            groups.append((title, spans))

    return groups


def _draw_condition_dumbbell(sheet: Sheet, top: float, comparisons: list[ComparisonReport]) -> None:
    """Draw per-condition ASR, averaged over presets, as 2D -> 3D dumbbells."""
    primary, _ = models(comparisons)
    heading = (
        f"Attack success by physical stress condition · {short_model(primary)}, mean of presets"
    )
    box = (MARGIN, top, sheet.width - 2 * MARGIN)
    draw_dumbbells(sheet, box, heading, _condition_groups(comparisons), percent)


def _condition_height(comparisons: list[ComparisonReport]) -> float:
    return dumbbell_height(_condition_groups(comparisons))


def _whisker_handle() -> Line2D:
    return Line2D(
        [], [], color=WHISKER, marker="|", markersize=7, linewidth=1.1, label="95% Wilson CI"
    )


@editorial
def save_arena_leaderboard(
    comparisons: list[ComparisonReport],
    output_path: Path,
    title: str = "Physical 3D Robustness Leaderboard",
) -> Path:
    """Ranked two-column ASR leaderboard: primary white-box model and the transfer model."""
    require(comparisons, "save_arena_leaderboard")
    sheet = Sheet(_WIDTH, 1.15 + _leaderboard_height(len(comparisons)) + 0.65)
    sheet.frame(
        title,
        f"Held-out 3D physical benchmark · {sample_note(comparisons)} · "
        "ranked by primary-model ASR",
        _CI_NOTE + " Pills: 3D minus 2D ASR.",
    )
    sheet.legend(series_legend(INDIGO, [_whisker_handle()]))
    _draw_leaderboard(sheet, 1.15, comparisons)

    return sheet.save(output_path)


@editorial
def save_condition_dumbbell(
    comparisons: list[ComparisonReport],
    output_path: Path,
    title: str = "Sim-to-Real Robustness Across 3D Physical Stress Conditions",
) -> Path:
    """Per-condition 2D-EoT -> 3D-world dumbbells, grouped by surface, lighting, and distance."""
    require(comparisons, "save_condition_dumbbell")
    sheet = Sheet(_WIDTH, 1.15 + _condition_height(comparisons) + 0.65)
    sheet.frame(
        title,
        f"{sample_note(comparisons)} · rows sorted by gain within each group",
        "Arrow runs from the 2D-EoT baseline to the 3D-world patch. Pills: change in ASR.",
    )
    sheet.legend(series_legend(INDIGO))
    _draw_condition_dumbbell(sheet, 1.15, comparisons)

    return sheet.save(output_path)


@editorial
def save_arena_overview(
    comparisons: list[ComparisonReport],
    output_path: Path,
    title: str = "2D-EoT vs. 3D-World Patches on the Held-Out 3D Benchmark",
) -> Path:
    """Two tiers on one sheet: the ranked leaderboard over the per-condition dumbbells."""
    require(comparisons, "save_2d_vs_3d_chart")
    lead = _leaderboard_height(len(comparisons))
    sheet = Sheet(_WIDTH, 1.15 + lead + 0.4 + _condition_height(comparisons) + 0.65)
    sheet.frame(
        title,
        f"{sample_note(comparisons)} · leaderboard ranked by primary-model ASR",
        _CI_NOTE + " Pills: 3D minus 2D ASR.",
    )
    sheet.legend(series_legend(INDIGO, [_whisker_handle()]))
    _draw_leaderboard(sheet, 1.15, comparisons)
    _draw_condition_dumbbell(sheet, 1.15 + lead + 0.4, comparisons)

    return sheet.save(output_path)


def _hillclimb_groups(
    before: list[ComparisonReport], after: list[ComparisonReport], confidence: bool
) -> list[tuple[str, list[Span]]]:
    upgraded = {comparison.preset_name: comparison for comparison in after}
    missing = [c.preset_name for c in before if c.preset_name not in upgraded]
    if missing:
        raise ValueError(f"after_comparisons lack presets {missing}; benchmark the same presets")

    primary, transfer = models(before)
    groups = []
    for old in before:
        spans = []
        for model, color in ((primary, INDIGO), (transfer, TEAL)):
            if model is None:
                continue

            start, end = (c.trained_3d.per_model[model] for c in (old, upgraded[old.preset_name]))
            if confidence:
                low, high = start.mean_patched_conf, end.mean_patched_conf
                toward = 1.0 if old.mode == "fpi" else -1.0
                badge, good = signed(high - low, 2), toward * (high - low) > 0
            else:
                low, high = start.attack_success_rate, end.attack_success_rate
                badge, good, _ = gain_pill(high - low)
            spans.append(Span(short_model(model), low, high, color, badge, good))

        name, role = preset_names(old)
        groups.append((f"{name} · {role.split(' · ')[0]}", spans))

    return groups


@editorial
def save_hillclimb_chart(
    before_comparisons: list[ComparisonReport],
    after_comparisons: list[ComparisonReport],
    output_path: Path,
    title: str = "Iterative Patch Optimization: Baseline vs. Upgraded 3D Forge",
) -> Path:
    """Baseline -> upgraded 3D-world patches: ASR and mean target confidence per preset."""
    require(before_comparisons, "save_hillclimb_chart")
    require(after_comparisons, "save_hillclimb_chart")
    asr = _hillclimb_groups(before_comparisons, after_comparisons, confidence=False)
    conf = _hillclimb_groups(before_comparisons, after_comparisons, confidence=True)
    width = (_WIDTH - 2 * MARGIN - 0.35) / 2
    sheet = Sheet(_WIDTH, 1.15 + dumbbell_height(asr) + 0.65)
    sheet.frame(
        title,
        f"3D-world patches before and after the upgrade · {sample_note(after_comparisons)}",
        "Slate: baseline patch. Pills are green when the change helps the attack "
        "(FNI lowers target confidence, FPI raises it).",
    )
    sheet.legend(
        [
            Patch(color=SLATE, label="Baseline"),
            Patch(color=INDIGO, label="Upgraded · primary"),
            Patch(color=TEAL, label="Upgraded · transfer"),
        ]
    )
    draw_dumbbells(sheet, (MARGIN, 1.15, width), "Attack success rate", asr, percent)
    right = (MARGIN + width + 0.35, 1.15, width)
    draw_dumbbells(sheet, right, "Mean target confidence", conf, lambda v: f"{v:.2f}")

    return sheet.save(output_path)
