"""Proof-pack images: annotated frames, comparison sheets, the 2D-vs-3D chart, and galleries."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from yolo_patch_forge.data.datasets import Box
from yolo_patch_forge.eval.arena_charts import (
    save_arena_leaderboard,
    save_arena_overview,
    save_condition_dumbbell,
    save_hillclimb_chart,
    save_pareto_frontier,
    wilson_ci,
)
from yolo_patch_forge.eval.bench3d import BenchRenderSample, ComparisonReport, matches_region
from yolo_patch_forge.eval.chart_style import BODY, FAINT, GRID, INK, MARGIN, Sheet, editorial
from yolo_patch_forge.models.yolo_adapter import Detection

__all__ = [
    "draw_detections_rgb",
    "save_2d_vs_3d_chart",
    "save_arena_leaderboard",
    "save_condition_dumbbell",
    "save_hillclimb_chart",
    "save_multi_view_grid",
    "save_pareto_frontier",
    "save_patch_gallery",
    "save_side_by_side",
    "wilson_ci",
]

_GREEN = (0, 230, 64)
_RED = (255, 40, 40)
_GRAY = (185, 185, 185)
_CYAN = (0, 220, 255)
_YELLOW = (255, 214, 0)
_PATCH_MATCH_IOU = 0.10
_TARGET_MATCH_IOU = 0.15
_PHOTO_DPI = 200
_HEADER = 1.15
_GUTTER = 0.3
_KEY = (
    "Yellow: real target · cyan dashed: patch · green: target-class detection · "
    "red: detection on the patch alone"
)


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


def _tile(sheet: Sheet, left: float, top: float, width: float, image: np.ndarray) -> float:
    """Place an image at its own aspect ratio inside a hairline frame; returns its height."""
    height = width * image.shape[0] / image.shape[1]
    axes = sheet.axes(left, top, width, height)
    axes.imshow(image, aspect="auto")
    axes.set_xticks([])
    axes.set_yticks([])
    for spine in axes.spines.values():
        spine.set_color(GRID)
        spine.set_linewidth(0.8)

    return height


def _grid_shape(count: int, cols: int) -> tuple[int, int]:
    cols = max(1, min(cols, count))

    return cols, math.ceil(count / cols)


@editorial
def save_side_by_side(
    sample: BenchRenderSample,
    output_path: Path,
    title: str,
    highlight_class_id: int | None = None,
) -> Path:
    """Save the clean and patched frames next to each other with their detection summaries."""
    tile_w = 5.4
    tile_h = tile_w * sample.clean_rgb.shape[0] / sample.clean_rgb.shape[1]
    sheet = Sheet(2 * MARGIN + 2 * tile_w + _GUTTER, _HEADER + tile_h + 0.75 + 0.6)
    sheet.frame(title, sample.label.replace(" | ", " · "), _KEY)
    panels = (("Clean", False, sample.clean_dets), ("3D-patched", True, sample.patched_dets))
    for index, (name, patched, detections) in enumerate(panels):
        left = MARGIN + index * (tile_w + _GUTTER)
        _tile(sheet, left, _HEADER, tile_w, _annotated(sample, highlight_class_id, patched))
        summary = _region_summary(sample, detections, highlight_class_id)
        sheet.text(left, _HEADER + tile_h + 0.14, name, fontsize=10.5, weight="bold", color=INK)
        sheet.text(left, _HEADER + tile_h + 0.4, summary, fontsize=8.5, color=BODY)

    return sheet.save(output_path, dpi=_PHOTO_DPI)


@editorial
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

    cols, rows = _grid_shape(len(samples), cols)
    tile_w = 3.9
    tile_h = max(tile_w * s.patched_rgb.shape[0] / s.patched_rgb.shape[1] for s in samples)
    block = tile_h + 0.85
    sheet = Sheet(2 * MARGIN + cols * tile_w + (cols - 1) * _GUTTER, _HEADER + rows * block + 0.5)
    noun = "view" if len(samples) == 1 else "views"
    sheet.frame(title, f"{len(samples)} patched {noun} · primary-model detections", _KEY)
    for index, sample in enumerate(samples):
        left = MARGIN + (index % cols) * (tile_w + _GUTTER)
        top = _HEADER + (index // cols) * block
        height = _tile(sheet, left, top, tile_w, _annotated(sample, highlight_class_id, True))
        summary = _region_summary(sample, sample.patched_dets, highlight_class_id)
        conditions = sample.label.split(" | ")
        middle = (len(conditions) + 1) // 2
        sheet.text(left, top + height + 0.1, summary, fontsize=8.5, weight="bold", color=INK)
        for line, text in enumerate((conditions[:middle], conditions[middle:])):
            row_top = top + height + 0.33 + 0.18 * line
            sheet.text(left, row_top, " · ".join(text), fontsize=7.5, color=FAINT)

    return sheet.save(output_path, dpi=_PHOTO_DPI)


def save_2d_vs_3d_chart(comparisons: list[ComparisonReport], output_path: Path) -> Path:
    """The proof-pack chart: ranked leaderboard over per-condition dumbbells."""
    return save_arena_overview(comparisons, output_path)


@editorial
def save_patch_gallery(entries: list[tuple[str, Path, str]], output_path: Path) -> Path:
    """Save a gallery of ``(title, patch_png, subtitle)`` entries."""
    if not entries:
        raise ValueError("save_patch_gallery needs at least one patch entry")

    images = []
    for _, patch_path, _ in entries:
        with Image.open(patch_path) as source:
            images.append(np.array(source.convert("RGB")))

    cols, rows = _grid_shape(len(entries), 4)
    tile_w = 2.7
    tile_h = max(tile_w * image.shape[0] / image.shape[1] for image in images)
    block = tile_h + 0.75
    sheet = Sheet(2 * MARGIN + cols * tile_w + (cols - 1) * _GUTTER, _HEADER + rows * block + 0.2)
    noun = "patch" if len(entries) == 1 else "patches"
    sheet.frame("Adversarial Patch Gallery", f"{len(entries)} optimized {noun}", "")
    for index, ((title, _, subtitle), image) in enumerate(zip(entries, images, strict=True)):
        left = MARGIN + (index % cols) * (tile_w + _GUTTER)
        top = _HEADER + (index // cols) * block
        height = _tile(sheet, left, top, tile_w, image)
        sheet.text(left, top + height + 0.12, title, fontsize=9.5, weight="bold", color=INK)
        sheet.text(left, top + height + 0.36, subtitle, fontsize=8, color=BODY)

    return sheet.save(output_path, dpi=_PHOTO_DPI)
