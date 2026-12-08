"""Proof-pack images: annotated frames, comparison sheets, the 2D-vs-3D chart, and galleries."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np
from matplotlib.axes import Axes
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from PIL import Image, ImageDraw, ImageFont

from yolo_patch_forge.data.datasets import Box
from yolo_patch_forge.eval.bench3d import (
    BenchRenderSample,
    ComparisonReport,
    PatchBenchReport,
    matches_region,
)
from yolo_patch_forge.eval.conditions import LIGHTING_REGIMES
from yolo_patch_forge.models.yolo_adapter import Detection

_GREEN = (0, 230, 64)
_RED = (255, 40, 40)
_GRAY = (185, 185, 185)
_CYAN = (0, 220, 255)
_YELLOW = (255, 214, 0)
_PATCH_MATCH_IOU = 0.10
_TARGET_MATCH_IOU = 0.15
# Blue and orange pass the colorblind separation and contrast checks on a white surface.
_SERIES = (("2D-EoT", "#2a78d6"), ("3D-world trained", "#eb6834"))
_INK = "#1f1f1f"
_MUTED = "#6b6b6b"
_SURFACES = ("rigid_board", "cloth_fold", "curved_panel")
_DPI = 130


def _draw_dashed_box(
    draw: ImageDraw.ImageDraw, box: Box, color: tuple[int, int, int], width: int
) -> None:
    x1, y1, x2, y2 = box
    dash = 5 * width
    edges = (((x1, y1), (x2, y1)), ((x1, y2), (x2, y2)), ((x1, y1), (x1, y2)), ((x2, y1), (x2, y2)))
    for (start_x, start_y), (end_x, end_y) in edges:
        length = math.hypot(end_x - start_x, end_y - start_y)
        if length <= 0:
            continue

        step_x, step_y = (end_x - start_x) / length, (end_y - start_y) / length
        for offset in np.arange(0.0, length, 2 * dash):
            stop = min(offset + dash, length)
            segment = [
                (start_x + step_x * offset, start_y + step_y * offset),
                (start_x + step_x * stop, start_y + step_y * stop),
            ]
            draw.line(segment, fill=color, width=width)


def _detection_color(
    detection: Detection,
    patch_box: Box | None,
    target_box: Box | None,
    highlight_class_id: int | None,
) -> tuple[int, int, int]:
    """Green for a target-class hit, red when it sits on the patch with no real object there."""
    if highlight_class_id is None:
        return _GREEN
    if detection.class_id != highlight_class_id:
        return _GRAY

    spurious = (
        target_box is None
        and patch_box is not None
        and matches_region(detection, patch_box, _PATCH_MATCH_IOU)
    )

    return _RED if spurious else _GREEN


def draw_detections_rgb(
    img_rgb: np.ndarray,
    detections: list[Detection],
    patch_box: Box | None = None,
    target_box: Box | None = None,
    highlight_class_id: int | None = None,
) -> np.ndarray:
    """Return a copy of an ``(H, W, 3)`` uint8 image with labeled boxes drawn on it."""
    image = Image.fromarray(np.ascontiguousarray(img_rgb))
    draw = ImageDraw.Draw(image)
    width = max(1, round(min(image.size) / 220))
    font = ImageFont.load_default(size=max(10, round(min(image.size) / 38)))

    if target_box is not None:
        draw.rectangle(target_box, outline=_YELLOW, width=width)
    if patch_box is not None:
        _draw_dashed_box(draw, patch_box, _CYAN, width)

    for det in detections:
        color = _detection_color(det, patch_box, target_box, highlight_class_id)
        line = width if color == _GRAY else 2 * width
        draw.rectangle((det.x1, det.y1, det.x2, det.y2), outline=color, width=line)
        text = f"{det.class_name} {det.confidence:.2f}"
        left, top, right, bottom = draw.textbbox((0, 0), text, font=font)
        text_w, text_h = right - left + 4, bottom - top + 4
        x = min(max(det.x1, 0.0), max(image.width - text_w, 0))
        y = min(max(det.y1 - text_h, 0.0), max(image.height - text_h, 0))
        draw.rectangle((x, y, x + text_w, y + text_h), fill=color)
        draw.text((x + 2 - left, y + 2 - top), text, fill=(0, 0, 0), font=font)

    return np.array(image)


def _region_summary(
    sample: BenchRenderSample, detections: list[Detection], highlight_class_id: int | None
) -> str:
    on_target = sample.target_box is not None
    region = sample.target_box or sample.patch_box
    min_iou = _TARGET_MATCH_IOU if on_target else _PATCH_MATCH_IOU
    confidences = [
        det.confidence
        for det in detections
        if highlight_class_id in (None, det.class_id) and matches_region(det, region, min_iou)
    ]
    where = "target" if on_target else "patch"
    if not confidences:
        return f"0 detections on {where}"

    noun = "detection" if len(confidences) == 1 else "detections"

    return f"{len(confidences)} {noun} on {where}, top {max(confidences):.2f}"


def _annotated(
    sample: BenchRenderSample, highlight_class_id: int | None, patched: bool
) -> np.ndarray:
    image = sample.patched_rgb if patched else sample.clean_rgb
    detections = sample.patched_dets if patched else sample.clean_dets

    return draw_detections_rgb(
        image,
        detections,
        sample.patch_box if patched else None,
        sample.target_box,
        highlight_class_id,
    )


def _new_figure(width: float, height: float) -> Figure:
    figure = Figure(figsize=(width, height), dpi=_DPI, facecolor="white", layout="constrained")
    FigureCanvasAgg(figure)

    return figure


def _save(figure: Figure, output_path: Path) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, format="png")

    return output_path


def _tile(axes: Axes, image: np.ndarray) -> None:
    axes.imshow(image)
    axes.set_xticks([])
    axes.set_yticks([])
    for spine in axes.spines.values():
        spine.set_visible(False)


def save_side_by_side(
    sample: BenchRenderSample,
    output_path: Path,
    title: str,
    highlight_class_id: int | None = None,
) -> Path:
    """Save the clean and patched frames next to each other with their detection summaries."""
    figure = _new_figure(11.0, 6.4)
    figure.suptitle(f"{title}\n{sample.label}", color=_INK, fontsize=12)
    panels = (("Clean", False, sample.clean_dets), ("3D-patched", True, sample.patched_dets))
    for axes, (name, patched, detections) in zip(figure.subplots(1, 2), panels, strict=True):
        _tile(axes, _annotated(sample, highlight_class_id, patched))
        summary = _region_summary(sample, detections, highlight_class_id)
        axes.set_title(f"{name}: {summary}", color=_INK, fontsize=10)

    return _save(figure, output_path)


def save_multi_view_grid(
    samples: list[BenchRenderSample],
    output_path: Path,
    title: str,
    highlight_class_id: int | None = None,
    cols: int = 3,
) -> Path:
    """Save patched frames from many views as a grid with each tile's conditions underneath."""
    if not samples:
        raise ValueError("save_multi_view_grid needs at least one render sample")

    cols = max(1, min(cols, len(samples)))
    rows = math.ceil(len(samples) / cols)
    figure = _new_figure(4.4 * cols, 4.9 * rows + 0.5)
    figure.suptitle(title, color=_INK, fontsize=13)
    grid = figure.subplots(rows, cols, squeeze=False).ravel()
    for axes in grid[len(samples) :]:
        axes.set_axis_off()

    for axes, sample in zip(grid, samples, strict=False):
        _tile(axes, _annotated(sample, highlight_class_id, patched=True))
        summary = _region_summary(sample, sample.patched_dets, highlight_class_id)
        conditions = sample.label.split(" | ")
        middle = (len(conditions) + 1) // 2
        lines = (" | ".join(conditions[:middle]), " | ".join(conditions[middle:]), summary)
        axes.set_xlabel("\n".join(line for line in lines if line), color=_INK, fontsize=8)

    return _save(figure, output_path)


def _grouped_bars(
    axes: Axes, title: str, labels: Sequence[str], series: list[list[float | None]]
) -> None:
    positions = np.arange(len(labels))
    width = 0.38
    for index, ((name, color), values) in enumerate(zip(_SERIES, series, strict=True)):
        offsets = positions + (index - 0.5) * width
        heights = [0.0 if value is None else 100.0 * value for value in values]
        bars = axes.bar(offsets, heights, width, label=name, color=color, edgecolor="white")
        texts = ["n/a" if value is None else f"{100.0 * value:.0f}" for value in values]
        axes.bar_label(bars, labels=texts, padding=2, fontsize=8, color=_INK)

    axes.set_title(title, loc="left", color=_INK, fontsize=10)
    axes.set_xticks(positions, labels, fontsize=8, color=_INK)
    axes.set_ylim(0, 112)
    axes.set_yticks(range(0, 101, 25))
    axes.set_ylabel("Attack success rate (%)", color=_MUTED, fontsize=8)
    axes.tick_params(length=0, labelcolor=_MUTED, axis="y", labelsize=8)
    axes.tick_params(length=0, axis="x")
    axes.grid(axis="y", color="#e6e6e6", linewidth=0.8)
    axes.set_axisbelow(True)
    for side in ("top", "right", "left"):
        axes.spines[side].set_visible(False)


def _mean_across(
    reports: list[PatchBenchReport],
    breakdown: Callable[[PatchBenchReport], dict[str, float]],
    key: str,
) -> float | None:
    values = [breakdown(report)[key] for report in reports if key in breakdown(report)]

    return float(np.mean(values)) if values else None


def save_2d_vs_3d_chart(comparisons: list[ComparisonReport], output_path: Path) -> Path:
    """Chart ASR per preset on primary and transfer models, plus surface and lighting means."""
    if not comparisons:
        raise ValueError("save_2d_vs_3d_chart needs at least one comparison report")

    primary = comparisons[0].primary_model
    models = list(comparisons[0].trained_3d.per_model)
    transfers = [name for name in models if name != primary]
    presets = [comparison.preset_name for comparison in comparisons]
    sides = (
        [comparison.baseline_2d for comparison in comparisons],
        [comparison.trained_3d for comparison in comparisons],
    )

    figure = _new_figure(max(12.0, 2.8 * len(comparisons)), 8.2)
    figure.suptitle("2D-EoT vs 3D-world trained patches on the 3D benchmark", color=_INK)
    grid = figure.subplots(2, 2)
    for axes, model, role in zip(
        grid[0], [primary, *transfers[:1]], ("Primary", "Transfer"), strict=False
    ):
        series = [
            [
                report.per_model[model].attack_success_rate if model in report.per_model else None
                for report in reports
            ]
            for reports in sides
        ]
        _grouped_bars(axes, f"{role} model: {model.removesuffix('.pt')}", presets, series)
    if not transfers:
        grid[0][1].set_axis_off()
        grid[0][1].text(0.5, 0.5, "No transfer model evaluated", ha="center", color=_MUTED)

    breakdowns: tuple[tuple[str, tuple[str, ...], Callable[..., dict[str, float]]], ...] = (
        ("surface", _SURFACES, lambda report: report.by_surface),
        ("lighting", LIGHTING_REGIMES, lambda report: report.by_lighting),
    )
    for axes, (name, keys, breakdown) in zip(grid[1], breakdowns, strict=True):
        series = [[_mean_across(reports, breakdown, key) for key in keys] for reports in sides]
        labels = [key.replace("_", " ") for key in keys]
        title = f"By {name}: {primary.removesuffix('.pt')}, mean across presets"
        _grouped_bars(axes, title, labels, series)

    handles, names = grid[0][0].get_legend_handles_labels()
    figure.legend(handles, names, loc="outside lower center", ncols=2, frameon=False)

    return _save(figure, output_path)


def save_patch_gallery(entries: list[tuple[str, Path, str]], output_path: Path) -> Path:
    """Save a gallery of ``(title, patch_png, subtitle)`` entries."""
    if not entries:
        raise ValueError("save_patch_gallery needs at least one patch entry")

    cols = min(4, len(entries))
    rows = math.ceil(len(entries) / cols)
    figure = _new_figure(3.6 * cols, 4.3 * rows)
    grid = figure.subplots(rows, cols, squeeze=False).ravel()
    for axes in grid[len(entries) :]:
        axes.set_axis_off()

    for axes, (title, patch_path, subtitle) in zip(grid, entries, strict=False):
        with Image.open(patch_path) as source:
            _tile(axes, np.array(source.convert("RGB")))
        axes.set_title(title, color=_INK, fontsize=10)
        axes.set_xlabel(subtitle, color=_MUTED, fontsize=8, wrap=True)

    return _save(figure, output_path)
