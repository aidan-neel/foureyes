"""Five-column diagnostic sheets from one-shot predictions, with a fixed probability scale."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import numpy as np
from matplotlib.axes import Axes
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle

from yolo_patch_forge.defense.mitigate import CONF_THRESHOLD, defend_batch, mask_box
from yolo_patch_forge.defense.mitigation_eval import YoloBank, final_detections
from yolo_patch_forge.defense.v3_eval import (
    EVAL_SUITES,
    FrozenV3,
    ScoredFrame,
    load_frozen_v3,
    read_report,
    report_path,
)
from yolo_patch_forge.defense.v3_schema import (
    DEFENSE_V3_DIR,
    V3_CACHE_DIR,
    V3LoadedSample,
    load_v3_sample,
)
from yolo_patch_forge.models.yolo_adapter import Detection

MODEL = "yolo11n.pt"
GREEN = "#52fa84"
CYAN = "#4cedff"
GOLD = "#ffba43"
INK = "#182737"
type Row = tuple[str, ScoredFrame]


def _recording(frames: list[ScoredFrame]) -> list[Row]:
    sessions = defaultdict(list)
    for f in frames:
        sessions[f.record.background_id].append(f)

    longest = max(sessions.values(), key=len)
    rows = []
    for i, frame in enumerate(longest[:6]):
        label = "First frame" if i == 0 else f"Δ score {frame.score - longest[i - 1].score:+.3f}"
        rows.append((label, frame))

    return rows


def select_rows(frames: list[ScoredFrame], threshold: float) -> list[Row]:
    if frames[0].record.suite == "recorded":
        return _recording(frames)

    positives = [f for f in frames if f.record.label]
    negatives = [f for f in frames if not f.record.label]
    chosen = {}

    def take(label: str, candidates: list[ScoredFrame], limit: int) -> None:
        for frame in candidates:
            key = (frame.record.suite, frame.record.sample_id)
            if key in chosen:
                continue

            chosen[key] = (label, frame)
            limit -= 1
            if limit == 0:
                break

    take("Smallest patch", sorted(positives, key=lambda f: f.visible_px), 1)
    take("Miss", sorted((f for f in positives if f.score < threshold), key=lambda f: f.score), 1)
    take("Low IoU", sorted(positives, key=lambda f: f.result.iou or 0), 1)
    varied = {}
    for f in positives:
        varied.setdefault(f.record.lineage_id or f.record.patch_key or f.record.sample_id, f)

    take("Lineage sample", list(varied.values()), 3)
    take("High negative", sorted(negatives, key=lambda f: -f.score), 2 if positives else 6)

    return list(chosen.values())


def _outline(ax: Axes, mask: np.ndarray, color: str, dashed: bool = False) -> None:
    if not mask.any():
        return

    h, w = mask.shape
    ax.contour(
        np.arange(-1, w + 1),
        np.arange(-1, h + 1),
        np.pad(mask.astype(float), 1),
        levels=[0.5],
        colors=[color],
        linewidths=1.15,
        linestyles="dashed" if dashed else "solid",
    )
    ax.set(xlim=(-0.5, w - 0.5), ylim=(h - 0.5, -0.5))


def _zoom(truth: np.ndarray, prob: np.ndarray) -> tuple[slice, slice]:
    h, w = truth.shape
    box = mask_box(truth)
    if box:
        x1, y1, x2, y2 = box
        x, y = int((x1 + x2) / 2), int((y1 + y2) / 2)
        span = max(48, round(max(x2 - x1, y2 - y1) * 1.65))
    else:
        y, x = np.unravel_index(prob.argmax(), prob.shape)
        span = max(48, min(h, w) // 4)

    span = min(span, h, w)
    top = min(max(0, y - span // 2), h - span)
    left = min(max(0, x - span // 2), w - span)

    return slice(top, top + span), slice(left, left + span)


def _draw_boxes(ax: Axes, detections: list[Detection]) -> None:
    for d in detections:
        if d.confidence < CONF_THRESHOLD:
            continue

        box = Rectangle((d.x1, d.y1), d.x2 - d.x1, d.y2 - d.y1, fill=False, ec=CYAN, lw=1.1)
        ax.add_patch(box)
        ax.text(
            d.x1,
            d.y1,
            f"{d.class_name}  {d.confidence:.2f}",
            fontsize=7,
            color="white",
            clip_on=True,
            bbox={"facecolor": INK, "edgecolor": CYAN, "pad": 1.5, "alpha": 0.9},
        )


def _panels(
    axes: list[Axes],
    sample: V3LoadedSample,
    prob: np.ndarray,
    mask: np.ndarray,
    flagged: bool,
    frozen: FrozenV3,
    bank: YoloBank,
) -> None:
    image = sample.image
    truth = sample.mask & bool(sample.record.label)
    original, heat, zoom, binary, defended = axes
    original.imshow(image)
    _outline(original, truth, GREEN)
    if sample.record.suite.startswith("apricot"):
        original.text(
            0.03, 0.91, "GT box", transform=original.transAxes, color=GREEN, backgroundcolor=INK
        )

    heat.imshow(image.mean(2), cmap="gray", vmin=0, vmax=320)
    heat.imshow(prob, cmap="inferno", vmin=0, vmax=1, alpha=0.76, interpolation="nearest")
    region = _zoom(truth, prob)
    zoom.imshow(image[region], interpolation="nearest")
    _outline(zoom, mask[region], CYAN)
    _outline(zoom, prob[region] >= 0.5, GOLD, dashed=True)

    recipe = frozen.mitigation
    result = defend_batch([image], [flagged], [mask], recipe)
    binary.imshow(mask, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
    _outline(binary, result.masks[0], GOLD)
    filled = result.filled[0]
    h, w = filled.shape[:2]
    padded = np.pad(filled, ((0, -h % 32), (0, -w % 32), (0, 0)), constant_values=114)
    boxes = bank.detect(MODEL, [padded])[0]
    defended.imshow(filled)
    _draw_boxes(defended, final_detections(boxes, recipe, flagged, result.masks[0]))
    defended.set(xlim=(-0.5, w - 0.5), ylim=(h - 0.5, -0.5))

    for ax in axes:
        ax.set_axis_off()


def _caption(frame: ScoredFrame, frozen: FrozenV3) -> str:
    result = frame.result
    val = frozen.val
    flag = "YES" if frame.score >= frozen.threshold else "NO"
    iou = "—" if result.iou is None else f"{result.iou:.3f}"
    visible = f"{frame.visible_px:,}"
    outside = f"{result.fp_pixels_outside_gt:,}"
    if frame.record.suite == "recorded":
        visible = outside = "—"

    return (
        f"score {frame.score:.9g}     thr@1% {val.thr_at_1:.9g}     thr@5% {val.thr_at_5:.9g}"
        f"     flagged {flag}     visible {visible} px     IoU {iou}     FP px outside GT {outside}"
    )


def render_sheet(
    path: Path, rows: list[Row], frozen: FrozenV3, bank: YoloBank, cache: Path, folder: Path
) -> None:
    if not rows:
        raise ValueError("select at least one diagnostic frame")

    width, height = 16.0, 1.25 + 3.72 * len(rows)
    fig = Figure(figsize=(width, height), facecolor="#f6f8fa")
    fig.text(
        0.02,
        1 - 0.36 / height,
        path.stem.replace("_", " ").upper(),
        color=INK,
        weight="bold",
        size=17,
    )
    recipe = frozen.mitigation
    legend = (
        f"Green  GT    /    Cyan  p ≥ {frozen.val.pixel_threshold:g}    /    Dashed  p ≥ 0.5"
        f"    /    Gold  gated dilation +{recipe.dilation_px}px"
        f"    /    {recipe.fill} at {recipe.gate_fpr:.0%}"
    )
    fig.text(0.02, 1 - 0.66 / height, legend, size=9, color=INK)
    scale = fig.add_axes((0.79, 1 - 0.39 / height, 0.185, 0.11 / height))
    bar = fig.colorbar(
        ScalarMappable(norm=Normalize(0, 1), cmap="inferno"),
        cax=scale,
        orientation="horizontal",
        ticks=[0, 0.25, 0.5, 0.75, 1],
    )
    bar.ax.tick_params(labelsize=8, length=2)

    titles = (
        "Original + GT",
        "Raw probability",
        "Patch / peak detail",
        "Mask + dilation",
        "Defended · YOLO11n",
    )
    for i, title in enumerate(titles):
        fig.text(0.02 + 0.193 * i, 1 - 1.04 / height, title, size=11, color=INK, weight="bold")

    for i, (label, frame) in enumerate(rows):
        y = 1.25 + i * 3.72
        fig.text(
            0.02,
            1 - (y + 0.13) / height,
            f"{label}    /    {frame.record.sample_id}",
            fontsize=9,
            weight="bold",
            color=INK,
            parse_math=False,
        )
        fig.text(
            0.02, 1 - (y + 0.35) / height, _caption(frame, frozen), fontsize=9, color="#374c63"
        )
        axes = [
            fig.add_axes((0.02 + 0.193 * j, 1 - (y + 3.47) / height, 0.187, 2.99 / height))
            for j in range(5)
        ]
        sample = load_v3_sample(frame.record, cache)
        prob, mask = frame.maps(folder)
        _panels(axes, sample, prob, mask, frame.score >= frozen.threshold, frozen, bank)

    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    fig.clear()


def generate_heatmaps(
    cache_dir: Path = V3_CACHE_DIR, defense_dir: Path = DEFENSE_V3_DIR, device: str = "cuda"
) -> list[Path]:
    frozen = load_frozen_v3(defense_dir)
    bank = YoloBank([MODEL], frozen.weights_dir, device)
    sheets = {}
    unseen = []
    for suite in EVAL_SUITES:
        if not report_path(defense_dir, suite).exists():
            continue

        report = read_report(defense_dir, suite)
        frames = list(report.frames)
        if suite.startswith("apricot"):
            frames.extend(read_report(defense_dir, "coco_reserved").frames)

        if suite.startswith("dust2") or suite == "photoreal_test":
            unseen.extend(f for f in frames if not f.record.label and f.record.is_unseen_benign)

        sheets[suite] = select_rows(frames, frozen.threshold)

    if unseen:
        sheets["unseen_benign"] = select_rows(unseen, frozen.threshold)

    if not sheets:
        raise ValueError("evaluate at least one suite before rendering heatmaps")

    paths = []
    for name, rows in sheets.items():
        path = defense_dir / "figures" / f"{name}.png"
        render_sheet(path, rows, frozen, bank, cache_dir, defense_dir)
        paths.append(path)

    return paths
