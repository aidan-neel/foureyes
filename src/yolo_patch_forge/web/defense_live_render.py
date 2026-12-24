"""Image decoding, letterboxing, YOLO detection and JPEG rendering for live defense v3."""

from __future__ import annotations

import base64
import io
import warnings
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image, ImageOps
from pydantic import BaseModel
from torch import Tensor

from yolo_patch_forge.defense.detectors.segnet_v3 import V3DetectorEngine, V3InferenceConfig
from yolo_patch_forge.defense.mitigate import FillMethod, dilate, fill
from yolo_patch_forge.defense.v3_letterbox import MODEL_INPUT, PAD_GRAY, Rect, letterbox_rgb
from yolo_patch_forge.defense.v13_viz import (
    draw_dashed_contour,
    draw_rounded_pill,
    render_heatmap,
    render_xray_maps,
)
from yolo_patch_forge.defense.v13_xray import XRayResult, fallback_xray_result, predict_xray
from yolo_patch_forge.models.yolo_adapter import Detection, DifferentiableYOLO
from yolo_patch_forge.web.uploads import (
    ALLOWED_FORMATS,
    MAX_UPLOAD_BYTES,
    UnsupportedMediaError,
    UploadError,
    UploadTooLargeError,
)

heatmap_overlay = render_heatmap
JPEG_QUALITY = 82
YOLO_WEIGHTS = "yolo11n.pt"
YOLO_CONF = 0.25
MAX_IMAGE_PIXELS = 40_000_000
BEFORE_BOX = (250, 204, 21)
AFTER_BOX = (74, 222, 128)


class LiveDetection(BaseModel):
    x1: float
    y1: float
    x2: float
    y2: float
    confidence: float
    class_id: int
    class_name: str


class LiveXRayPayload(BaseModel):
    supported: bool
    fused_score: float
    rgb_score: float
    yolo_score: float | None = None
    forensic_score: float | None = None
    rgb_peak: float
    yolo_peak: float | None = None
    forensic_peak: float | None = None
    rgb_share: float
    yolo_share: float
    forensic_share: float
    fusion_boost: float
    dominant_branch: str
    cascade_used_secondary: bool | None = None
    composite_jpeg_b64: str
    rgb_jpeg_b64: str
    yolo_jpeg_b64: str | None = None
    forensic_jpeg_b64: str | None = None


class YoloRunner:
    def __init__(self, weights_dir: Path, device: str) -> None:
        self.model = DifferentiableYOLO(YOLO_WEIGHTS, weights_dir, device)
        self.device = device

    def detect(self, rgb: np.ndarray) -> list[Detection]:
        tensor = torch.from_numpy(rgb).permute(2, 0, 1).float().div(255.0).unsqueeze(0)
        return self.model.predict_nms(tensor.to(self.device), conf_threshold=YOLO_CONF)[0]


@dataclass
class LiveModels:
    cascade: Callable[[Tensor], tuple[Tensor, Tensor, Tensor]]
    fast: Callable[[Tensor], tuple[Tensor, Tensor, Tensor]]
    yolo: YoloRunner | None = None
    haiku: Callable[[Tensor], tuple[Tensor, Tensor, Tensor]] | None = None


def load_live_models(
    config: V3InferenceConfig,
    weights_dir: Path,
    device: str,
    *,
    fast_config: V3InferenceConfig | None = None,
    haiku_config: V3InferenceConfig | None = None,
) -> LiveModels:
    cascade = V3DetectorEngine(config, device)
    haiku = V3DetectorEngine(haiku_config, device) if haiku_config is not None else None
    if fast_config is not None:
        fast = V3DetectorEngine(fast_config, device)
        return LiveModels(
            cascade=cascade, fast=fast, yolo=YoloRunner(weights_dir, device), haiku=haiku
        )
    index = 1 if len(cascade.models) > 1 else 0
    derived = config.model_copy(
        update={
            "checkpoints": config.checkpoints[index : index + 1],
            "weights": (1.0,),
            "cascade_gray_zone": None,
        }
    )
    fast = V3DetectorEngine(derived, device, models=[cascade.models[index]])
    return LiveModels(cascade=cascade, fast=fast, yolo=YoloRunner(weights_dir, device), haiku=haiku)


def decode_image(data: bytes) -> np.ndarray:
    if not data:
        raise UploadError("the frame is empty; send a JPEG or PNG image")
    if len(data) > MAX_UPLOAD_BYTES:
        raise UploadTooLargeError(
            f"the frame is over {MAX_UPLOAD_BYTES >> 20} MB; send a smaller image"
        )

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(io.BytesIO(data)) as opened:
                if opened.format not in ALLOWED_FORMATS:
                    raise UnsupportedMediaError(
                        f"got a {opened.format or 'unknown'} image; send a JPEG or PNG"
                    )
                if opened.width * opened.height > MAX_IMAGE_PIXELS:
                    raise UploadError("the image has too many pixels; resize it and retry")
                array = np.asarray(ImageOps.exif_transpose(opened).convert("RGB"), dtype=np.uint8)
    except (UploadError, Image.DecompressionBombError, Image.DecompressionBombWarning):
        raise
    except (OSError, SyntaxError, ValueError) as error:
        raise UploadError("the frame could not be decoded as a JPEG or PNG image") from error

    return array


def letterbox(rgb: np.ndarray) -> tuple[np.ndarray, Rect]:
    return letterbox_rgb(rgb, MODEL_INPUT, PAD_GRAY)


def repad(rgb: np.ndarray, rect: Rect) -> np.ndarray:
    left, top, new_w, new_h = rect
    canvas = np.full((MODEL_INPUT, MODEL_INPUT, 3), PAD_GRAY, dtype=np.uint8)
    canvas[top : top + new_h, left : left + new_w] = rgb
    return canvas


def segment(
    engine: Callable[[Tensor], tuple[Tensor, Tensor, Tensor]], canvas: np.ndarray
) -> tuple[np.ndarray, float]:
    tensor = torch.from_numpy(canvas).permute(2, 0, 1).float().div(255.0).unsqueeze(0)
    with torch.inference_mode():
        probs, _, scores = engine(tensor)
    probability = probs[0, 0].detach().to("cpu", torch.float32).numpy()
    if probability.shape != (MODEL_INPUT, MODEL_INPUT):
        probability = cv2.resize(probability, (MODEL_INPUT, MODEL_INPUT))
    return probability, float(scores.reshape(-1)[0].item())


def segment_xray(
    engine: Callable[[Tensor], tuple[Tensor, Tensor, Tensor]], canvas: np.ndarray
) -> XRayResult:
    """Run branch-level X-Ray decomposition when supported, with a clean pure-RGB fallback."""
    if isinstance(engine, V3DetectorEngine):
        result = predict_xray(engine, canvas)
        if result.probs.shape != (MODEL_INPUT, MODEL_INPUT):
            result.probs = cv2.resize(result.probs, (MODEL_INPUT, MODEL_INPUT))
        return result

    prob, score = segment(engine, canvas)
    return fallback_xray_result(prob, score)


def build_xray_payload(
    display: np.ndarray,
    xray: XRayResult,
    rect: Rect,
    *,
    pixel_threshold: float,
) -> LiveXRayPayload:
    """Crop X-Ray maps to the active letterbox rect and encode optical plates as JPEG data URLs."""
    left, top, new_w, new_h = rect

    def _crop(arr: np.ndarray | None) -> np.ndarray | None:
        if arr is None:
            return None
        if arr.shape != (MODEL_INPUT, MODEL_INPUT):
            arr = cv2.resize(arr, (MODEL_INPUT, MODEL_INPUT), interpolation=cv2.INTER_LINEAR)
        return arr[top : top + new_h, left : left + new_w]

    rgb_crop = _crop(xray.rgb_prob)
    assert rgb_crop is not None
    visuals = render_xray_maps(
        display,
        rgb_prob=rgb_crop,
        yolo_prob=_crop(xray.yolo_prob),
        forensic_prob=_crop(xray.forensic_prob),
        fused_prob=_crop(xray.probs),
        fusion_delta=_crop(xray.fusion_delta),
        pixel_threshold=pixel_threshold,
    )
    s = xray.summary
    return LiveXRayPayload(
        supported=s.supported,
        fused_score=s.fused_score,
        rgb_score=s.rgb_score,
        yolo_score=s.yolo_score,
        forensic_score=s.forensic_score,
        rgb_peak=s.rgb_peak,
        yolo_peak=s.yolo_peak,
        forensic_peak=s.forensic_peak,
        rgb_share=s.rgb_share,
        yolo_share=s.yolo_share,
        forensic_share=s.forensic_share,
        fusion_boost=s.fusion_boost,
        dominant_branch=s.dominant_branch,
        cascade_used_secondary=s.cascade_used_secondary,
        composite_jpeg_b64=jpeg_data_url(visuals.composite),
        rgb_jpeg_b64=jpeg_data_url(visuals.rgb_map),
        yolo_jpeg_b64=jpeg_data_url(visuals.yolo_map) if visuals.yolo_map is not None else None,
        forensic_jpeg_b64=(
            jpeg_data_url(visuals.forensic_map) if visuals.forensic_map is not None else None
        ),
    )


def detect(yolo: YoloRunner, canvas: np.ndarray, rect: Rect) -> list[LiveDetection]:
    left, top, new_w, new_h = rect
    found: list[LiveDetection] = []
    for det in yolo.detect(canvas):
        x1 = float(np.clip(det.x1 - left, 0.0, new_w))
        y1 = float(np.clip(det.y1 - top, 0.0, new_h))
        x2 = float(np.clip(det.x2 - left, 0.0, new_w))
        y2 = float(np.clip(det.y2 - top, 0.0, new_h))
        if x2 - x1 < 1.0 or y2 - y1 < 1.0:
            continue
        found.append(
            LiveDetection(
                x1=round(x1, 1),
                y1=round(y1, 1),
                x2=round(x2, 1),
                y2=round(y2, 1),
                confidence=round(float(det.confidence), 3),
                class_id=int(det.class_id),
                class_name=str(det.class_name),
            )
        )
    return sorted(found, key=lambda det: -det.confidence)


def draw_boxes(
    rgb: np.ndarray, detections: list[LiveDetection], color: tuple[int, int, int]
) -> np.ndarray:
    out = rgb.copy()
    thickness = max(1, round(min(out.shape[:2]) / 320))
    for det in detections:
        p1 = (int(round(det.x1)), int(round(det.y1)))
        p2 = (int(round(det.x2)), int(round(det.y2)))
        cv2.rectangle(out, p1, p2, color, thickness, cv2.LINE_AA)
        label = f"{det.class_name} {det.confidence:.2f}"
        (text_w, text_h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
        baseline = max(text_h + 4, p1[1])
        cv2.rectangle(
            out, (p1[0], baseline - text_h - 4), (p1[0] + text_w + 4, baseline), color, -1
        )
        cv2.putText(
            out,
            label,
            (p1[0] + 2, baseline - 3),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (18, 20, 24),
            1,
            cv2.LINE_AA,
        )
    return out


def jpeg_data_url(rgb: np.ndarray) -> str:
    ok, buffer = cv2.imencode(
        ".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY]
    )
    if not ok:
        raise RuntimeError("could not encode the live frame as JPEG")
    return "data:image/jpeg;base64," + base64.b64encode(buffer.tobytes()).decode("ascii")


def mitigate(
    display: np.ndarray,
    base_mask: np.ndarray,
    flagged: bool,
    method: FillMethod,
    dilation_px: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Dilate the undilated patch mask exactly once and fill it when the frame is flagged."""
    mask = dilate(base_mask, dilation_px) if flagged else np.zeros(base_mask.shape, bool)
    filled = fill(display, mask, method, margin=dilation_px) if flagged else display.copy()
    return mask, filled


def _iou(a: LiveDetection, b: LiveDetection) -> float:
    iw = max(0.0, min(a.x2, b.x2) - max(a.x1, b.x1))
    ih = max(0.0, min(a.y2, b.y2) - max(a.y1, b.y1))
    inter = iw * ih
    union = (a.x2 - a.x1) * (a.y2 - a.y1) + (b.x2 - b.x1) * (b.y2 - b.y1) - inter
    return inter / union if union > 0 else 0.0


def diff_detections(
    before: list[LiveDetection], after: list[LiveDetection], *, iou_thr: float = 0.35
) -> tuple[list[LiveDetection], list[LiveDetection]]:
    """Greedily pair same-class boxes by descending overlap, preserving input order."""
    pairs = [
        (iou, i, j)
        for i, a in enumerate(before)
        for j, b in enumerate(after)
        if a.class_id == b.class_id and (iou := _iou(a, b)) >= iou_thr
    ]
    matched_before, matched_after = set(), set()
    for _, i, j in sorted(pairs, key=lambda pair: -pair[0]):
        if i not in matched_before and j not in matched_after:
            matched_before.add(i)
            matched_after.add(j)
    return (
        [det for j, det in enumerate(after) if j not in matched_after],
        [det for i, det in enumerate(before) if i not in matched_before],
    )


def draw_after_boxes(
    rgb: np.ndarray,
    after: list[LiveDetection],
    rescued: list[LiveDetection],
    suppressed: list[LiveDetection],
) -> np.ndarray:
    if not (after or suppressed):
        return rgb
    recovered = {id(box) for box in rescued}
    normal = [box for box in after if id(box) not in recovered]
    out = draw_boxes(rgb, normal, AFTER_BOX)
    rose, mint = (250, 143, 162), (48, 255, 169)
    for box in suppressed:
        x, y, r, b = map(round, (box.x1, box.y1, box.x2, box.y2))
        corners = np.array([(x, y), (r, y), (r, b), (x, b)])
        draw_dashed_contour(out, corners, rose)
    for box in rescued:
        x, y, r, b = map(round, (box.x1, box.y1, box.x2, box.y2))
        cv2.rectangle(out, (x - 3, y - 3), (r + 3, b + 3), mint, 1, cv2.LINE_AA)
        cv2.rectangle(out, (x, y), (r, b), mint, 2, cv2.LINE_AA)
    for box in suppressed:
        x, b = round(box.x1), round(box.y2)
        tag_y = b + 24 if b + 24 < out.shape[0] else b
        draw_rounded_pill(out, x, tag_y, f"SUPPRESSED {box.class_name}", rose, (255, 208, 216))
    for box in rescued:
        x, y = round(box.x1), round(box.y1)
        label = f"RECOVERED {box.class_name} {box.confidence:.2f}"
        draw_rounded_pill(out, x, y, label, mint, (196, 255, 226))
    return out


@dataclass
class _BoxTrack:
    det: LiveDetection
    hits: int
    last_ms: float
    missed: int = 0
    shown: bool = False


@dataclass
class DisplayBoxSmoother:
    """Presentation-only YOLO box EMA; API detections stay raw, only drawn boxes are smoothed."""

    iou_match: float = 0.40
    box_ema: float = 0.55
    conf_ema: float = 0.35
    show_conf: float = 0.40
    confirm_hits: int = 2
    hold_frames: int = 1
    hold_ms: float = 80.0
    tracks: list[_BoxTrack] = field(default_factory=list)

    def reset(self) -> None:
        self.tracks = []

    def _blend(self, old: LiveDetection, new: LiveDetection) -> LiveDetection:
        a, c = self.box_ema, self.conf_ema
        coords = {
            k: round(a * getattr(new, k) + (1 - a) * getattr(old, k), 1)
            for k in ("x1", "y1", "x2", "y2")
        }
        conf = round(c * new.confidence + (1 - c) * old.confidence, 3)
        return new.model_copy(update={**coords, "confidence": conf})

    def update(self, detections: list[LiveDetection], now_ms: float) -> list[LiveDetection]:
        pool, kept = list(self.tracks), []
        for det in sorted(detections, key=lambda item: -item.confidence):
            same = [t for t in pool if t.det.class_id == det.class_id]
            best = max(same, key=lambda t: _iou(t.det, det), default=None)
            if best is not None and _iou(best.det, det) >= self.iou_match:
                pool.remove(best)
                track = _BoxTrack(self._blend(best.det, det), best.hits + 1, now_ms, 0, best.shown)
            else:
                track = _BoxTrack(det, 1, now_ms)
            track.shown = track.shown or det.confidence >= self.show_conf
            track.shown = track.shown or track.hits >= self.confirm_hits
            kept.append(track)
        for track in pool:
            fresh = now_ms - track.last_ms <= self.hold_ms
            if track.shown and track.missed < self.hold_frames and fresh:
                track.missed += 1
                kept.append(track)
        self.tracks = kept
        return [track.det for track in kept if track.shown]


@dataclass
class SessionBoxSmoother:
    """Independent before/after display smoothers; after-boxes reset when `flagged` flips."""

    before: DisplayBoxSmoother = field(default_factory=DisplayBoxSmoother)
    after: DisplayBoxSmoother = field(default_factory=DisplayBoxSmoother)
    last_flagged: bool | None = None

    def update(
        self,
        before: list[LiveDetection],
        after: list[LiveDetection],
        flagged: bool,
        now_ms: float,
    ) -> tuple[list[LiveDetection], list[LiveDetection]]:
        if self.last_flagged is not None and flagged != self.last_flagged:
            self.after.reset()
        self.last_flagged = flagged
        return self.before.update(before, now_ms), self.after.update(after, now_ms)
