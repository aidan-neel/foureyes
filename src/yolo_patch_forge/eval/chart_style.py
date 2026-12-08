"""Shared editorial chart theme: palette, inch-based sheets, bars, pills, and dumbbells."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from functools import wraps
from pathlib import Path
from typing import NamedTuple

import matplotlib
from matplotlib.axes import Axes
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch, Patch, Rectangle

from yolo_patch_forge.config import PatchMode
from yolo_patch_forge.eval.bench3d import ComparisonReport, ModelBenchMetrics

CANVAS, PANEL, GRID, BASELINE = "#FAFBFC", "#FFFFFF", "#E2E8F0", "#CBD5E1"
INK, BODY, FAINT, ROW = "#0F172A", "#475569", "#94A3B8", "#F8FAFC"
INDIGO, TEAL, SLATE, WHISKER = "#4338CA", "#0F766E", "#94A3B8", "#1E1B4B"
_GOOD, _BAD, _FLAT = ("#059669", "#ECFDF5"), ("#BE123C", "#FFF1F2"), ("#475569", "#F1F5F9")
MARGIN = 0.45
_FONTS = ["Liberation Sans", "DejaVu Sans"]


def editorial[**P, R](render: Callable[P, R]) -> Callable[P, R]:
    """Run a chart function under the shared editorial font settings."""

    @wraps(render)
    def styled(*args: P.args, **kwargs: P.kwargs) -> R:
        with matplotlib.rc_context({"font.family": _FONTS, "font.size": 9.0}):
            return render(*args, **kwargs)

    return styled


class Sheet:
    """A fixed-size figure laid out in inches from its top-left corner, so nothing overlaps."""

    def __init__(self, width: float, height: float) -> None:
        self.width, self.height = width, height
        self.figure = Figure(figsize=(width, height), facecolor=CANVAS)
        FigureCanvasAgg(self.figure)

    def axes(self, left: float, top: float, width: float, height: float) -> Axes:
        bottom = self.height - top - height
        rect = (left / self.width, bottom / self.height, width / self.width, height / self.height)

        return self.figure.add_axes(rect)

    def text(
        self,
        left: float,
        top: float,
        content: str,
        *,
        fontsize: float,
        color: str,
        weight: str = "normal",
    ) -> None:
        x, y = left / self.width, 1 - top / self.height
        self.figure.text(x, y, content, va="top", fontsize=fontsize, color=color, weight=weight)

    def frame(self, title: str, subtitle: str, caption: str) -> None:
        self.text(MARGIN, 0.3, title, fontsize=15, weight="bold", color=INK)
        self.text(MARGIN, 0.66, subtitle, fontsize=9.5, color=BODY)
        self.text(MARGIN, self.height - 0.34, caption, fontsize=8, color=FAINT)

    def legend(self, handles: list[Line2D | Patch], top: float = 0.3) -> None:
        anchor = (1 - MARGIN / self.width, 1 - top / self.height)
        self.figure.legend(
            handles=handles,
            loc="upper right",
            bbox_to_anchor=anchor,
            ncols=len(handles),
            frameon=False,
            fontsize=8.5,
            labelcolor=BODY,
            handlelength=1.2,
            columnspacing=1.4,
        )

    def save(self, output_path: Path, dpi: int = 300) -> Path:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        self.figure.savefig(output_path, format="png", dpi=dpi, facecolor=CANVAS)

        return output_path


class Span(NamedTuple):
    """One dumbbell row: a reference value, an improved value, and its verdict pill."""

    label: str
    before: float
    after: float
    color: str
    pill: str
    good: bool


def wilson_ci(rate: float, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion ``rate`` observed over ``n`` trials."""
    if not 0.0 <= rate <= 1.0 or n < 0:
        raise ValueError(f"wilson_ci needs 0 <= rate <= 1 and n >= 0, got rate={rate}, n={n}")
    if n == 0:
        return 0.0, 1.0

    shrink = 1 + z * z / n
    center = (rate + z * z / (2 * n)) / shrink
    half = z * math.sqrt(rate * (1 - rate) / n + z * z / (4 * n * n)) / shrink

    return max(0.0, center - half), min(1.0, center + half)


def attackable_count(metrics: ModelBenchMetrics, mode: PatchMode) -> int:
    """Samples an attack could flip: clean detections for FNI, clean misses for FPI."""
    detected = metrics.clean_detection_rate if mode == "fni" else 1 - metrics.clean_detection_rate

    return round(metrics.samples_evaluated * detected)


def short_model(model: str) -> str:
    return model.removesuffix(".pt")


def preset_names(comparison: ComparisonReport) -> tuple[str, str]:
    raw = comparison.preset_name.removesuffix("_matte")
    is_matte = raw != comparison.preset_name
    name = raw.removesuffix(f"_{comparison.mode}").replace("_", " ")
    if is_matte:
        role = "FPI · Epson matte" if comparison.mode == "fpi" else "FNI · Epson matte"
    else:
        role = "FPI · fake detection" if comparison.mode == "fpi" else "FNI · hide target"

    return name.capitalize(), role


def sample_note(comparisons: list[ComparisonReport]) -> str:
    counts = {m.samples_evaluated for c in comparisons for m in c.trained_3d.per_model.values()}
    sizes = "/".join(str(count) for count in sorted(counts))

    return f"{sizes} seeded held-out scenes per patch and model"


def models(comparisons: list[ComparisonReport]) -> tuple[str, str | None]:
    primary = comparisons[0].primary_model
    others = [name for name in comparisons[0].trained_3d.per_model if name != primary]

    return primary, (others[0] if others else None)


def require(comparisons: list[ComparisonReport], name: str) -> None:
    if not comparisons:
        raise ValueError(f"{name} needs at least one comparison report")


def panel(
    sheet: Sheet,
    box: tuple[float, float, float, float],
    xlim: tuple[float, float],
    ylim: tuple[float, float],
) -> Axes:
    axes = sheet.axes(*box)
    axes.set_facecolor(PANEL)
    axes.set_xlim(*xlim)
    axes.set_ylim(*ylim)
    axes.set_xticks([])
    axes.set_yticks([])
    for side, spine in axes.spines.items():
        spine.set_visible(side == "bottom")
    axes.spines["bottom"].set_color(BASELINE)
    axes.spines["bottom"].set_linewidth(0.8)

    return axes


def scale(axes: Axes, low: float, high: float, fmt: Callable[[float], str]) -> None:
    for tick in (0, 25, 50, 75, 100):
        axes.plot([tick, tick], [low, high], color=GRID, linewidth=0.6, zorder=0.5)
        axes.text(
            tick, low - 0.12, fmt(tick / 100), ha="center", va="top", fontsize=7.5, color=FAINT
        )


def bar_aspect(axes: Axes) -> float:
    """Data-y per data-x for equal physical lengths, so rounded bar ends stay circular."""
    box = axes.get_window_extent()
    (x0, x1), (y0, y1) = axes.get_xlim(), axes.get_ylim()

    return ((y1 - y0) / box.height) / ((x1 - x0) / box.width)


def bar(axes: Axes, stop: float, y: float, height: float, color: str, aspect: float) -> None:
    radius = height / aspect / 2
    style = f"round,pad=0,rounding_size={radius}"
    axes.add_patch(
        FancyBboxPatch(
            (0.0, y - height / 2),
            max(stop, 2 * radius),
            height,
            boxstyle=style,
            mutation_aspect=aspect,
            fc=color,
            ec="none",
            zorder=2,
        )
    )


def pill(axes: Axes, x: float, y: float, text: str, good: bool, flat: bool = False) -> None:
    fg, bg = _FLAT if flat else (_GOOD if good else _BAD)
    bbox = {"boxstyle": "round,pad=0.42,rounding_size=0.8", "fc": bg, "ec": "none"}
    axes.text(x, y, text, ha="center", va="center", fontsize=8, weight="bold", color=fg, bbox=bbox)


def gain_pill(delta: float) -> tuple[str, bool, bool]:
    return f"{signed(100 * delta, 1)} pts", delta > 0, abs(delta) < 5e-4


def percent(value: float) -> str:
    return f"{100 * value:.0f}%"


def signed(value: float, digits: int) -> str:
    """Explicitly signed number with a typographic minus."""
    return f"{value:+.{digits}f}".replace("-", "\u2212")


def series_legend(accent: str, extra: list[Line2D | Patch] | None = None) -> list[Line2D | Patch]:
    return [
        Patch(color=accent, label="3D-world trained"),
        Patch(color=SLATE, label="2D-EoT baseline"),
        *(extra or []),
    ]


_DB_ROW, _DB_HEAD, _DB_GAP, _DB_FOOT = 0.34, 0.75, 0.4, 0.85


def _dumbbell_units(groups: Sequence[tuple[str, Sequence[Span]]]) -> float:
    return sum(len(rows) + _DB_HEAD for _, rows in groups) + _DB_GAP * (len(groups) - 1)


def dumbbell_height(groups: Sequence[tuple[str, Sequence[Span]]]) -> float:
    return 0.45 + (_dumbbell_units(groups) + 0.2 + _DB_FOOT) * _DB_ROW


def _dumbbell_row(
    axes: Axes, y: float, span: Span, fmt: Callable[[float], str], min_arrow: float
) -> None:
    before, after = 100 * span.before, 100 * span.after
    if abs(after - before) > min_arrow:
        tint = span.color if span.good else _BAD[0]
        arrow = {
            "arrowstyle": "-|>,head_length=0.32,head_width=0.16",
            "color": tint,
            "alpha": 0.55,
            "linewidth": 1.8,
            "shrinkA": 4.5,
            "shrinkB": 5.5,
        }
        axes.annotate("", xy=(after, y), xytext=(before, y), arrowprops=arrow, zorder=2)
    axes.scatter([before], [y], s=46, color=SLATE, edgecolors=PANEL, linewidths=1.2, zorder=3)
    axes.scatter([after], [y], s=64, color=span.color, edgecolors=PANEL, linewidths=1.2, zorder=4)
    side = 1 if after >= before else -1
    for value, sign, color, weight in (
        (before, -side, FAINT, "normal"),
        (after, side, INK, "bold"),
    ):
        axes.annotate(
            fmt(value / 100),
            (value, y),
            xytext=(7.5 * sign, 0),
            textcoords="offset points",
            ha="left" if sign > 0 else "right",
            va="center",
            fontsize=8,
            color=color,
            weight=weight,
        )


def draw_dumbbells(
    sheet: Sheet,
    box: tuple[float, float, float],
    heading: str,
    groups: Sequence[tuple[str, Sequence[Span]]],
    fmt: Callable[[float], str],
    label_in: float = 1.7,
) -> None:
    """Draw grouped dumbbell rows in a ``(left, top, width)`` box, in inches."""
    left, top, width = box
    pill_in = 1.35
    unit = 100 / (width - label_in - pill_in)
    xlim = (-label_in * unit, 100 + pill_in * unit)
    cursor = _dumbbell_units(groups)
    sheet.text(left, top, heading, fontsize=10.5, weight="bold", color=INK)
    box_in = (left, top + 0.45, width, dumbbell_height(groups) - 0.45)
    axes = panel(sheet, box_in, xlim, (-_DB_FOOT, cursor + 0.2))
    scale(axes, -0.25, cursor + 0.2, fmt)
    for index, (title, rows) in enumerate(groups):
        cursor -= _DB_GAP if index else 0.0
        axes.text(
            xlim[0] + 0.12 * unit,
            cursor - _DB_HEAD / 2,
            title.upper(),
            va="center",
            fontsize=7.5,
            weight="bold",
            color=INDIGO,
        )
        cursor -= _DB_HEAD
        for row, span in enumerate(rows):
            y = cursor - 0.5 - row
            if row % 2 == 0:
                axes.add_patch(
                    Rectangle((xlim[0], y - 0.5), xlim[1] - xlim[0], 1, fc=ROW, zorder=0)
                )
            axes.text(xlim[0] + 0.12 * unit, y, span.label, va="center", fontsize=9, color=INK)
            _dumbbell_row(axes, y, span, fmt, 0.24 * unit)
            flat = abs(span.after - span.before) < 5e-4
            pill(axes, 100 + (pill_in - 0.5) * unit, y, span.pill, span.good, flat)
        cursor -= len(rows)
