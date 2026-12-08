"""Printability vs. physical-robustness scatter with its Pareto frontier."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
from matplotlib.lines import Line2D

from yolo_patch_forge.eval.bench3d import ComparisonReport, ModelBenchMetrics, PatchBenchReport
from yolo_patch_forge.eval.chart_style import (
    BASELINE,
    BODY,
    FAINT,
    GRID,
    INDIGO,
    INK,
    PANEL,
    SLATE,
    Sheet,
    editorial,
    models,
    preset_names,
    require,
    sample_note,
    short_model,
)


def printability(report: PatchBenchReport) -> float:
    """Printability fidelity: 100 * (1 - 0.6 * TV - 0.4 * NPS); higher prints cleaner."""
    return 100 * (1 - 0.6 * report.tv_loss - 0.4 * report.nps_loss)


def _frontier(points: list[tuple[float, float]]) -> list[tuple[float, float]]:
    """Points no other point beats on both axes, ordered by printability."""
    best, kept = -math.inf, []
    for x, y in sorted(points, key=lambda p: (-p[0], -p[1])):
        if y > best:
            kept.append((x, y))
            best = y

    return sorted(kept)


def _spread(values: list[float], gap: float) -> list[float]:
    """Nudge sorted positions apart until neighbours sit at least ``gap`` from each other."""
    order = np.argsort(values)
    placed = [values[i] for i in order]
    for _ in range(50):
        for i in range(1, len(placed)):
            overlap = gap - (placed[i] - placed[i - 1])
            if overlap > 0:
                placed[i - 1] -= overlap / 2
                placed[i] += overlap / 2
    result = [0.0] * len(values)
    for slot, index in enumerate(order):
        result[index] = placed[slot]

    return result


def _label_offset(
    anchor: np.ndarray, radius: float, width: float, arrows: list[np.ndarray]
) -> tuple[float, float, str]:
    """First of right, left, above, below where no arrow crosses the label, in points."""
    lift = radius + 17
    candidates = (
        (radius + 6, 0.0, "left", (radius + 6, radius + 6 + width, -13, 13)),
        (-radius - 6, 0.0, "right", (-radius - 6 - width, -radius - 6, -13, 13)),
        (0.0, lift, "center", (-width / 2, width / 2, lift - 13, lift + 13)),
        (0.0, -lift, "center", (-width / 2, width / 2, -lift - 13, -lift + 13)),
    )
    steps = np.linspace(0.0, 1.0, 64)[:, None]
    tracks = [start + steps * (end - start) - anchor for start, end in arrows]
    for dx, dy, align, (left, right, low, high) in candidates:
        inside = [
            (left <= t[:, 0]) & (t[:, 0] <= right) & (low <= t[:, 1]) & (t[:, 1] <= high)
            for t in tracks
        ]
        if not any(hits.any() for hits in inside):
            return dx, dy, align

    return candidates[0][:3]


def _bubble(metrics: ModelBenchMetrics) -> float:
    return 40 + 700 * abs(metrics.mean_conf_delta)


@editorial
def save_pareto_frontier(
    comparisons: list[ComparisonReport],
    output_path: Path,
    title: str = "Physical Robustness vs. Printability Frontier",
) -> Path:
    """Printability against held-out ASR per patch, with the frontier and 2D -> 3D arrows."""
    require(comparisons, "save_pareto_frontier")
    primary, _ = models(comparisons)
    sheet = Sheet(10.5, 7.4)
    sheet.frame(
        title,
        f"Primary model {short_model(primary)} · {sample_note(comparisons)} · "
        "printability = 100 × (1 − 0.6·TV − 0.4·NPS)",
        "Bubble area: mean confidence shift |Δconf|. Dashed arrows: 2D-EoT -> 3D-world "
        "for one preset. Shaded: region the frontier dominates.",
    )
    axes = sheet.axes(1.0, 1.25, 7.55, 5.15)
    pairs = [
        (c, c.baseline_2d.per_model[primary], c.trained_3d.per_model[primary]) for c in comparisons
    ]
    points = [
        (printability(r), 100 * r.per_model[primary].attack_success_rate)
        for c in comparisons
        for r in (c.baseline_2d, c.trained_3d)
    ]
    xs = [x for x, _ in points]
    pad = max(2.0, 0.18 * (max(xs) - min(xs)))
    axes.set_xlim(min(xs) - pad, max(xs) + 2.2 * pad)
    axes.set_ylim(-6, 112)
    axes.set_facecolor(PANEL)
    edge = _frontier(points)
    steps_x = [axes.get_xlim()[0]] + [x for x, _ in edge] + [edge[-1][0]]
    steps_y = [edge[0][1]] + [y for _, y in edge] + [-6]
    axes.fill_between(steps_x, steps_y, -6, step="pre", color=INDIGO, alpha=0.045, zorder=0)
    axes.step(
        steps_x,
        steps_y,
        where="pre",
        color=INDIGO,
        linestyle=(0, (4, 3)),
        linewidth=1.1,
        alpha=0.7,
        zorder=1,
    )
    axes.text(
        steps_x[0] + 0.3,
        edge[0][1] + 2.5,
        "Pareto frontier",
        fontsize=8,
        color=INDIGO,
        style="italic",
    )
    labels = []
    for comparison, before, after in pairs:
        start = (printability(comparison.baseline_2d), 100 * before.attack_success_rate)
        end = (printability(comparison.trained_3d), 100 * after.attack_success_rate)
        arrow = {
            "arrowstyle": "-|>,head_length=0.4,head_width=0.2",
            "color": FAINT,
            "linestyle": (0, (3, 2.5)),
            "linewidth": 1.0,
            "shrinkA": 6,
            "shrinkB": math.sqrt(_bubble(after)) / 2 + 2,
        }
        axes.annotate("", xy=end, xytext=start, arrowprops=arrow, zorder=2)
        axes.scatter(
            *start,
            s=_bubble(before),
            marker="s",
            color=SLATE,
            alpha=0.85,
            edgecolors=PANEL,
            linewidths=1.0,
            zorder=3,
        )
        axes.scatter(
            *end,
            s=_bubble(after),
            color=INDIGO,
            alpha=0.9,
            edgecolors=PANEL,
            linewidths=1.2,
            zorder=4,
        )
        labels.append(
            (
                end,
                math.sqrt(_bubble(after)) / 2,
                preset_names(comparison)[0],
                f"{comparison.mode.upper()} · {end[1]:.0f}% ASR",
            )
        )

    to_points = axes.transData.transform
    dpi = sheet.figure.dpi
    arrows = [
        np.array([to_points(start), to_points(end)]) * 72 / dpi
        for start, end in zip(points[::2], points[1::2], strict=True)
    ]
    anchors = [to_points(xy) * 72 / dpi for xy, *_ in labels]
    spots = _spread([float(anchor[1]) for anchor in anchors], 24.0)
    for ((x, y), radius, name, detail), anchor, spot in zip(labels, anchors, spots, strict=True):
        width = 5.2 * max(len(name) * 1.1, len(detail))
        shifted = np.array([anchor[0], spot])
        dx, dy, align = _label_offset(shifted, radius, width, arrows)
        for text, size, weight, color in (
            (f"{name}\n", 9, "bold", INK),
            (f"\n{detail}", 7.5, "normal", BODY),
        ):
            axes.annotate(
                text,
                (x, y),
                xytext=(dx, dy + spot - anchor[1]),
                textcoords="offset points",
                ha=align,
                va="center",
                fontsize=size,
                weight=weight,
                color=color,
                zorder=5,
            )

    axes.grid(color=GRID, linewidth=0.6)
    axes.set_axisbelow(True)
    axes.set_yticks(range(0, 101, 25))
    axes.tick_params(length=0, labelsize=8, labelcolor=FAINT, pad=6)
    for side, spine in axes.spines.items():
        spine.set_visible(side == "bottom")
    axes.spines["bottom"].set_color(BASELINE)
    axes.set_xlabel(
        "Printability fidelity score  →  cleaner to print", fontsize=9, color=BODY, labelpad=10
    )
    axes.set_ylabel("Held-out 3D physical ASR (%)  →", fontsize=9, color=BODY, labelpad=10)
    sizes = [
        Line2D(
            [],
            [],
            marker="o",
            linestyle="",
            markersize=math.sqrt(40 + 700 * v),
            color=GRID,
            markeredgecolor=FAINT,
            label=f"|Δconf| {v:.1f}",
        )
        for v in (0.2, 0.5, 0.8)
    ]
    marks = [
        Line2D([], [], marker=m, linestyle="", color=c, markersize=8, label=n)
        for m, c, n in (("o", INDIGO, "3D-world trained"), ("s", SLATE, "2D-EoT baseline"))
    ]
    axes.legend(
        handles=marks + sizes,
        loc="upper left",
        bbox_to_anchor=(1.03, 1.0),
        frameon=False,
        fontsize=8,
        labelcolor=BODY,
        ncols=1,
        labelspacing=1.3,
        handletextpad=1.3,
        borderpad=0.8,
    )

    return sheet.save(output_path)
