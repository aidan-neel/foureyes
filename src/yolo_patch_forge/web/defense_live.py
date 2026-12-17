"""Live webcam defense: frozen v3/v4/v5 cascade or fast detector plus fill mitigation."""

from __future__ import annotations

import gc
import threading
import time
from collections import OrderedDict
from collections.abc import Callable
from pathlib import Path
from typing import Literal

import numpy as np
import torch
from pydantic import BaseModel, Field

from yolo_patch_forge.defense.detectors.segnet_v3 import V3InferenceConfig
from yolo_patch_forge.defense.mitigate import FillMethod
from yolo_patch_forge.defense.v6_temporal import (
    TemporalPatchTracker,
    TemporalTrackerConfig,
    TrackedPatchBox,
)
from yolo_patch_forge.web import catalog
from yolo_patch_forge.web import defense_live_render as render
from yolo_patch_forge.web.defense_live_render import LiveDetection, LiveModels, load_live_models
from yolo_patch_forge.web.defense_live_versions import (
    VERSION_ORDER,
    LiveVersion,
    LiveVersionInfo,
    VersionState,
    build_downloads,
    scan_versions,
)
from yolo_patch_forge.web.gpu import UnavailableError

LiveMode = Literal["cascade", "fast", "haiku"]
LiveGate = Literal["recall", "strict"]
FLAGGED_PIXEL_THRESHOLD = 0.15
CLEAN_PIXEL_THRESHOLD = 0.50
__all__ = [
    "LiveDefenseEngine",
    "LiveDefenseStatus",
    "LiveFrameOptions",
    "LiveFrameResponse",
    "LiveGate",
    "LiveMode",
    "LiveVersion",
    "LiveVersionInfo",
]


class LiveFrameOptions(BaseModel):
    version: LiveVersion | None = None
    mode: LiveMode = "cascade"
    gate: LiveGate = "recall"
    fill: FillMethod = "gray"
    dilation_px: int = Field(default=12, ge=0, le=64)
    pixel_threshold: float | None = Field(default=None, gt=0, lt=1)
    run_yolo: bool = True
    temporal: bool = False
    session_id: str = Field(default="default", min_length=1, max_length=64)


class LiveDownloadFile(BaseModel):
    id: str
    filename: str
    label: str
    size_bytes: int
    url: str


class LiveDefenseStatus(BaseModel):
    ready: bool
    frozen_utc: str | None = None
    git_head: str | None = None
    thr_at_1: float | None = None
    thr_at_5: float | None = None
    default_gate: LiveGate = "recall"
    default_fill: FillMethod = "gray"
    default_dilation_px: int = 12
    default_pixel_threshold: float = FLAGGED_PIXEL_THRESHOLD
    models_loaded: bool = False
    device: str = "cpu"
    error: str | None = None
    downloads: list[LiveDownloadFile] = Field(default_factory=list)
    default_version: LiveVersion | None = None
    active_version: LiveVersion | None = None
    available_versions: list[LiveVersionInfo] = Field(default_factory=list)


class LiveFrameResponse(BaseModel):
    version: LiveVersion = "v3"
    score: float
    threshold: float
    flagged: bool
    gate: LiveGate
    mode: LiveMode
    fill: FillMethod
    dilation_px: int
    pixel_threshold: float
    mask_pixels: int
    mask_frac: float
    latency_ms: float
    before_detections: list[LiveDetection]
    after_detections: list[LiveDetection]
    before_jpeg_b64: str
    heatmap_jpeg_b64: str
    after_jpeg_b64: str
    raw_score: float | None = None
    raw_flagged: bool | None = None
    track_state: Literal["clean", "tentative", "confirmed", "coasting"] = "clean"
    tracked_boxes: list[TrackedPatchBox] = Field(default_factory=list)


class LiveDefenseEngine:
    """Loads one frozen defense version at a time and swaps lazily on request."""

    def __init__(
        self,
        runs_dir: Path,
        weights_dir: Path,
        device: str = "cuda",
        *,
        loader: Callable[[V3InferenceConfig, Path, str], LiveModels] | None = None,
    ) -> None:
        self.runs_dir, self.weights_dir = runs_dir, weights_dir
        self._requested_device, self._loader = device, loader or load_live_models
        self._lock = threading.RLock()
        self._models: LiveModels | None = None
        self._active_device: str | None = None
        self._active_version: LiveVersion | None = None
        self._states, self._error = scan_versions(runs_dir, weights_dir)
        self._default_version = next(
            (version for version in VERSION_ORDER if version in self._states), None
        )
        self._downloads = build_downloads(runs_dir, weights_dir, self._states)
        self._trackers: OrderedDict[str, TemporalPatchTracker] = OrderedDict()
        self._max_trackers = 16
        self._tracker_config = TemporalTrackerConfig()

    def reset_tracker(self, session_id: str | None = None) -> bool:
        with self._lock:
            if session_id is None:
                had = bool(self._trackers)
                self._trackers.clear()
                return had
            return self._trackers.pop(session_id, None) is not None

    def _tracker_locked(self, session_id: str) -> TemporalPatchTracker:
        tracker = self._trackers.get(session_id)
        if tracker is None:
            tracker = TemporalPatchTracker(self._tracker_config)
            self._trackers[session_id] = tracker
        else:
            self._trackers.move_to_end(session_id)
        while len(self._trackers) > self._max_trackers:
            self._trackers.popitem(last=False)
        return tracker

    def download_file(self, file_id: str) -> tuple[Path, str]:
        entry = self._downloads.get(file_id)
        if entry is None:
            raise catalog.NotFoundError(f"unknown defense checkpoint '{file_id}'")
        path, filename, _ = entry
        if not path.is_file():
            raise catalog.NotFoundError(f"defense checkpoint '{file_id}' is missing on disk")
        return path, filename

    def _download_list(self) -> list[LiveDownloadFile]:
        items: list[LiveDownloadFile] = []
        for file_id, (path, filename, label) in self._downloads.items():
            if not path.is_file():
                continue
            items.append(
                LiveDownloadFile(
                    id=file_id,
                    filename=filename,
                    label=label,
                    size_bytes=path.stat().st_size,
                    url=f"/api/defense/live/downloads/{file_id}",
                )
            )
        return items

    @property
    def loaded(self) -> bool:
        return self._models is not None

    def status(self) -> LiveDefenseStatus:
        with self._lock:
            loaded, device = self._models is not None, self._active_device or self._requested_device
            active_version = self._active_version
        state = self._states.get(self._default_version) if self._default_version else None
        available = [
            self._states[version].info() for version in VERSION_ORDER if version in self._states
        ]
        return LiveDefenseStatus(
            ready=self._default_version is not None,
            frozen_utc=state.frozen_utc if state else None,
            git_head=state.git_head if state else None,
            thr_at_1=state.thr_at_1 if state else None,
            thr_at_5=state.thr_at_5 if state else None,
            models_loaded=loaded,
            device=device,
            error=self._error,
            downloads=self._download_list(),
            default_version=self._default_version,
            active_version=active_version,
            available_versions=available,
        )

    def _release_models_locked(self) -> None:
        self._models = None
        self._active_version = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def unload(self) -> bool:
        with self._lock:
            had_models = self._models is not None
            if had_models:
                self._release_models_locked()
            else:
                self._active_version = None
            return had_models

    def _ensure_loaded(self, version: LiveVersion) -> tuple[LiveModels, VersionState]:
        state = self._states.get(version)
        if state is None:
            raise UnavailableError(f"defense {version} is not available")
        if self._models is not None and self._active_version == version:
            return self._models, state
        if self._models is not None:
            self._release_models_locked()
        device = self._requested_device
        if device.startswith("cuda") and not torch.cuda.is_available():
            device = "cpu"
        try:
            if (
                state.fast_config is None and state.haiku_config is None
            ) or self._loader is not load_live_models:
                models = self._loader(state.config, self.weights_dir, device)
            else:
                models = load_live_models(
                    state.config,
                    self.weights_dir,
                    device,
                    fast_config=state.fast_config,
                    haiku_config=state.haiku_config,
                )
        except Exception as error:
            raise UnavailableError(
                f"could not load defense {version} models on {device}: {error}"
            ) from error
        self._models, self._active_version, self._active_device = models, version, device
        return models, state

    def analyze_rgb(self, rgb: np.ndarray, opts: LiveFrameOptions) -> LiveFrameResponse:
        started = time.perf_counter()
        version = opts.version or self._default_version
        with self._lock:
            if version is None:
                raise UnavailableError(self._error or "missing frozen operating points")
            models, state = self._ensure_loaded(version)
            response = self._analyze(models, state, version, rgb, opts)
        latency = round((time.perf_counter() - started) * 1000.0, 1)
        return response.model_copy(update={"latency_ms": latency})

    def analyze_frame(self, image_bytes: bytes, opts: LiveFrameOptions) -> LiveFrameResponse:
        rgb = render.decode_image(image_bytes)
        return self.analyze_rgb(rgb, opts)

    def _analyze(
        self,
        models: LiveModels,
        state: VersionState,
        version: LiveVersion,
        rgb: np.ndarray,
        opts: LiveFrameOptions,
    ) -> LiveFrameResponse:
        canvas, rect = render.letterbox(rgb)
        left, top, new_w, new_h = rect
        display = canvas[top : top + new_h, left : left + new_w].copy()
        if opts.mode == "haiku":
            if models.haiku is None or state.haiku_thr_at_5 is None or state.haiku_thr_at_1 is None:
                raise UnavailableError(f"defense {version} does not have a haiku model")
            engine = models.haiku
            thr_5, thr_1 = state.haiku_thr_at_5, state.haiku_thr_at_1
        elif opts.mode == "fast":
            engine = models.fast
            thr_5, thr_1 = state.fast_thr_at_5, state.fast_thr_at_1
        else:
            engine = models.cascade
            thr_5, thr_1 = state.thr_at_5, state.thr_at_1
        probability, score = render.segment(engine, canvas)
        threshold = thr_5 if opts.gate == "recall" else thr_1
        raw_flagged = bool(score >= threshold)
        flagged = raw_flagged
        cutoff = (
            opts.pixel_threshold
            if opts.pixel_threshold is not None
            else (FLAGGED_PIXEL_THRESHOLD if raw_flagged else CLEAN_PIXEL_THRESHOLD)
        )
        prob = probability[top : top + new_h, left : left + new_w]
        track_state: Literal["clean", "tentative", "confirmed", "coasting"] = "clean"
        tracked_boxes: list[TrackedPatchBox] = []
        extra_dilation = 0
        if opts.temporal:
            tracker = self._tracker_locked(opts.session_id)
            update = tracker.update(
                prob,
                score,
                thr_1=thr_1,
                thr_5=thr_5,
                pixel_threshold=cutoff,
                context_key=f"{version}:{opts.mode}:{opts.gate}",
            )
            prob = update.prob_map
            flagged = update.flagged
            track_state = update.track_state
            tracked_boxes = update.boxes
            extra_dilation = update.extra_dilation_px
        effective_dilation = opts.dilation_px + extra_dilation
        mask, filled = render.mitigate(
            display, prob, flagged, cutoff, opts.fill, effective_dilation
        )
        heatmap = render.heatmap_overlay(display, prob)

        before_dets: list[LiveDetection] = []
        after_dets: list[LiveDetection] = []
        if opts.run_yolo and models.yolo is not None:
            before_dets = render.detect(models.yolo, canvas, rect)
            after_dets = (
                render.detect(models.yolo, render.repad(filled, rect), rect)
                if flagged
                else before_dets
            )

        mask_pixels = int(mask.sum())
        before_b64 = render.jpeg_data_url(
            render.draw_boxes(display, before_dets, render.BEFORE_BOX) if before_dets else display
        )
        after_b64 = (
            before_b64
            if not flagged and not after_dets
            else render.jpeg_data_url(
                render.draw_boxes(filled, after_dets, render.AFTER_BOX) if after_dets else filled
            )
        )
        return LiveFrameResponse(
            version=version,
            score=round(score, 4),
            threshold=round(float(threshold), 4),
            flagged=flagged,
            gate=opts.gate,
            mode=opts.mode,
            fill=opts.fill,
            dilation_px=effective_dilation,
            pixel_threshold=cutoff,
            mask_pixels=mask_pixels,
            mask_frac=round(mask_pixels / mask.size, 5) if mask.size else 0.0,
            latency_ms=0.0,
            before_detections=before_dets,
            after_detections=after_dets,
            before_jpeg_b64=before_b64,
            heatmap_jpeg_b64=render.jpeg_data_url(heatmap),
            after_jpeg_b64=after_b64,
            raw_score=round(score, 4),
            raw_flagged=raw_flagged,
            track_state=track_state,
            tracked_boxes=tracked_boxes,
        )
