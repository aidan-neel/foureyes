"""OpenCV local comparison views, optional detection telemetry and MP4 recording."""

from __future__ import annotations

import math
import time
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING

import cv2
import numpy as np

from yolo_patch_forge.defense.local_runner import (
    FramePrediction,
    LocalFill,
    LocalGate,
    LocalPatchDetector,
)
from yolo_patch_forge.defense.v3_letterbox import Rect
from yolo_patch_forge.defense.v13_viz import HeatmapStyle, draw_rounded_pill, render_xray_strip

if TYPE_CHECKING:
    from yolo_patch_forge.web.defense_live_render import YoloRunner

_WHITE = (246, 246, 246)
_MUTED = (192, 196, 200)
_MINT = (65, 238, 164)
_ROSE = (255, 121, 142)
_FONT = cv2.FONT_HERSHEY_SIMPLEX


def load_yolo(weights: Path | None, device: str) -> YoloRunner | None:
    if weights is None:
        return None
    try:
        from yolo_patch_forge.web.defense_live_render import YoloRunner
    except ModuleNotFoundError as exc:
        if exc.name != "ultralytics":
            raise
        raise RuntimeError("--yolo requires ultralytics (uv run --with ultralytics)") from exc
    return YoloRunner(weights, device)


def _compare(
    yolo: YoloRunner,
    display: np.ndarray,
    mitigated: np.ndarray,
    rect: Rect,
    pred: FramePrediction,
    *,
    annotate: bool,
) -> tuple[np.ndarray, np.ndarray]:
    from yolo_patch_forge.web import defense_live_render as render

    pred.rescued_count = pred.suppressed_count = 0
    if not pred.flagged:
        return display, mitigated
    before = render.detect(yolo, render.repad(display, rect), rect)
    after = render.detect(yolo, render.repad(mitigated, rect), rect)
    rescued, suppressed = render.diff_detections(before, after)
    pred.rescued_count, pred.suppressed_count = len(rescued), len(suppressed)
    if not annotate:
        return display, mitigated
    return (
        render.draw_boxes(display, before, render.BEFORE_BOX),
        render.draw_after_boxes(mitigated, after, rescued, suppressed),
    )


def _text(
    image: np.ndarray,
    x: int,
    y: int,
    label: str,
    color: tuple[int, int, int] = _WHITE,
    scale: float = 0.46,
) -> None:
    cv2.putText(image, label, (x, y), _FONT, scale, color, 1, cv2.LINE_AA)


def _meter(
    bar: np.ndarray,
    pred: FramePrediction,
    detector: LocalPatchDetector,
    gate: LocalGate,
    color: tuple[int, int, int],
) -> None:
    lo, hi = detector.spec.thr_at_5, detector.spec.thr_at_1
    pad = max((hi - lo) * 0.65, 2.0)

    def position(value: float) -> int:
        fraction = (value - lo + pad) / (hi - lo + 2 * pad)
        return 154 + round(180 * min(1.0, max(0.0, fraction)))

    _text(bar, 16, 60, f"Score {pred.score:+.2f}")
    cv2.rectangle(bar, (154, 52), (334, 57), (80, 85, 92), -1)
    cv2.rectangle(bar, (154, 52), (position(pred.score), 57), color, -1)
    for value, name, active in ((lo, "5", gate == "recall"), (hi, "1", gate == "strict")):
        tick = _WHITE if active else _MUTED
        x = position(value)
        cv2.line(bar, (x, 48), (x, 61), tick, 2 if active else 1)
        _text(bar, 358 if name == "5" else 482, 60, f"thr@{name} {value:+.2f}", tick, 0.42)


def _views(
    display: np.ndarray, heatmap: np.ndarray, mitigated: np.ndarray, split: bool, wipe: float
) -> np.ndarray:
    h, w = display.shape[:2]
    if split:
        compare = display.copy()
        cut = round(w * wipe)
        compare[:, cut:] = mitigated[:, cut:]
        scale = min(1280 / w, 800 / h)
        view = cv2.resize(compare, (round(w * scale), round(h * scale)))
        x = round(cut * scale)
        cv2.line(view, (x, 0), (x, len(view)), (18, 21, 24), 3)
        cv2.line(view, (x, 0), (x, len(view)), _WHITE, 1)
        labels = [(10, "Input"), (view.shape[1] - 104, "Mitigated")]
    else:
        view = np.hstack((display, heatmap, mitigated))
        labels = [(10, "Input"), (w + 10, "Heatmap"), (2 * w + 10, "Mitigated")]
    for x, label in labels:
        draw_rounded_pill(view, x, 32, label, _MINT if label == "Mitigated" else _WHITE, _WHITE)
    extra = max(0, 1180 - view.shape[1])
    if extra:
        view = cv2.copyMakeBorder(view, 0, 0, extra // 2, extra - extra // 2, cv2.BORDER_CONSTANT)
    return view


def render_hud(
    display: np.ndarray,
    heatmap: np.ndarray,
    mitigated: np.ndarray,
    pred: FramePrediction,
    rect: Rect,
    *,
    detector: LocalPatchDetector,
    gate: LocalGate,
    fill_method: LocalFill,
    heatmap_style: HeatmapStyle,
    loop_fps: float,
    model_fps_ema: float,
    split: bool = False,
    wipe: float = 0.5,
    recording: bool = False,
    yolo: YoloRunner | None = None,
) -> np.ndarray:
    if yolo is not None:
        display, mitigated = _compare(yolo, display, mitigated, rect, pred, annotate=not split)
    view = _views(display, heatmap, mitigated, split, wipe)
    width = view.shape[1]
    sample = cv2.resize(view[:76], (width // 16, 5), interpolation=cv2.INTER_AREA)
    frost = cv2.resize(cv2.blur(sample, (5, 5)), (width, 76))
    bar = cv2.addWeighted(frost, 0.11, np.full_like(frost, (13, 17, 22)), 0.89, 0)
    color = _ROSE if pred.flagged else _MINT
    cv2.circle(bar, (21, 22), 5, color, -1, cv2.LINE_AA)
    _text(bar, 36, 28, "Patch detected" if pred.flagged else "Clean", color, 0.54)
    _text(bar, 192, 28, detector.spec.name)
    _text(bar, 330, 28, detector.backend_label, _MUTED)
    _text(bar, 526, 28, f"{loop_fps:.1f} FPS")
    _text(bar, 640, 28, f"Model {model_fps_ema:.0f} FPS", _MUTED)
    for x, label, count, tint in (
        (width - 376, "Rescued", pred.rescued_count, _MINT),
        (width - 258, "Suppressed", pred.suppressed_count, _ROSE),
    ):
        draw_rounded_pill(
            bar, x, 35, f"{label} {count if count is not None else '-'}", tint, _WHITE
        )
    if recording:
        pulse = int(190 + 65 * math.sin(time.monotonic() * 6))
        cv2.circle(bar, (width - 68, 22), 5, (pulse, 43, 58), -1, cv2.LINE_AA)
        _text(bar, width - 55, 28, "REC")
    _meter(bar, pred, detector, gate, color)
    _text(bar, 610, 60, f"[M] {fill_method}    [H] {heatmap_style}")
    layout = "Wipe [ ]" if split else "3-up"
    _text(bar, width - 322, 60, f"[V] {layout}   [X] X-Ray   [R] Record", _MUTED, 0.43)
    panels = [bar, view]
    if pred.xray_visuals is not None and pred.xray_summary is not None:
        s = pred.xray_summary
        panels.append(
            render_xray_strip(
                pred.xray_visuals,
                rgb_share=s.rgb_share,
                yolo_share=s.yolo_share,
                forensic_share=s.forensic_share,
                fusion_boost=s.fusion_boost,
                dominant_branch=s.dominant_branch,
                supported=s.supported,
                target_width=width,
            )
        )
    return np.vstack(panels)


class DemoRecorder:
    """Keep a fixed, even frame size across view, source and X-Ray changes."""

    def __init__(self, directory: Path):
        self.directory = directory
        self.writer: cv2.VideoWriter | None = None
        self.fps = 1
        self.frames = 0
        self.started = 0.0

    def close(self) -> None:
        if self.writer is not None:
            self.writer.release()
            self.writer = None

    def toggle(self, panel: np.ndarray, fps: float, now: float | None = None) -> None:
        if self.writer is not None:
            self.close()
            return
        self.directory.mkdir(parents=True, exist_ok=True)
        path = self.directory / f"foureyes_{datetime.now():%Y%m%d_%H%M%S_%f}.mp4"
        h, w = panel.shape[:2]
        self.size = (w + w % 2, h + h % 2)
        self.fps = min(120, max(1, round(fps)))
        self.frames = 0
        self.started = time.perf_counter() if now is None else now
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), self.fps, self.size)
        if not writer.isOpened():
            writer.release()
            raise OSError(f"Could not open MP4 recording at {path}")
        self.writer = writer
        print(f"[foureyes] recording to {path}")

    def write(self, bgr: np.ndarray, now: float | None = None) -> None:
        """Repeat or drop frames so playback keeps wall-clock speed when the loop rate changes."""
        if self.writer is None:
            return
        elapsed = (time.perf_counter() if now is None else now) - self.started
        due = round(elapsed * self.fps) + 1 - self.frames
        if due <= 0:
            return
        if due > self.fps:  # Trim long stalls (model switch, benchmark) to one second of video.
            self.started += (due - self.fps) / self.fps
            due = self.fps
        w, h = self.size
        if bgr.shape[:2] != (h, w):
            scale = min(w / bgr.shape[1], h / bgr.shape[0])
            frame = cv2.resize(bgr, None, fx=scale, fy=scale)
            dy, dx = h - frame.shape[0], w - frame.shape[1]
            bgr = cv2.copyMakeBorder(
                frame, dy // 2, dy - dy // 2, dx // 2, dx - dx // 2, cv2.BORDER_CONSTANT
            )
        for _ in range(due):
            self.writer.write(bgr)
        self.frames += due
