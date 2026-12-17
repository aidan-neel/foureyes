"""Live webcam defense v3: frozen cascade or fast single detector plus fill mitigation."""

from __future__ import annotations

import gc
import json
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Literal

import numpy as np
import torch
from pydantic import BaseModel, Field

from yolo_patch_forge.defense.detectors.segnet_v3 import V3InferenceConfig
from yolo_patch_forge.defense.mitigate import FillMethod
from yolo_patch_forge.web import catalog
from yolo_patch_forge.web import defense_live_render as render
from yolo_patch_forge.web.defense_live_render import LiveDetection, LiveModels, load_live_models
from yolo_patch_forge.web.gpu import UnavailableError

LiveMode = Literal["cascade", "fast"]
LiveGate = Literal["recall", "strict"]
FLAGGED_PIXEL_THRESHOLD = 0.15
CLEAN_PIXEL_THRESHOLD = 0.50


class LiveFrameOptions(BaseModel):
    mode: LiveMode = "cascade"
    gate: LiveGate = "recall"
    fill: FillMethod = "gray"
    dilation_px: int = Field(default=12, ge=0, le=64)
    pixel_threshold: float | None = Field(default=None, gt=0, lt=1)
    run_yolo: bool = True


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


class LiveFrameResponse(BaseModel):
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


class LiveDefenseEngine:
    """Loads the frozen defense v3 models on first frame and releases them when idle."""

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
        self._config: V3InferenceConfig | None = None
        self._fast_config: V3InferenceConfig | None = None
        self._version: str = "defense_v3"
        self._frozen_utc: str | None = None
        self._git_head: str | None = None
        self._thr_at_1: float | None = None
        self._thr_at_5: float | None = None
        self._fast_thr_at_1: float | None = None
        self._fast_thr_at_5: float | None = None
        self._error: str | None = None
        self._downloads: dict[str, tuple[Path, str, str]] = {}
        self._read_frozen()

    def _resolve(self, raw: Path) -> Path:
        if raw.is_absolute():
            return raw
        for candidate in (self.runs_dir.parent / raw, self.runs_dir / raw):
            if candidate.is_file():
                return candidate
        return self.runs_dir.parent / raw

    def _parse_inference(self, raw: dict) -> tuple[V3InferenceConfig, tuple[Path, ...]]:
        inference = dict(raw)
        resolved = tuple(self._resolve(Path(item)) for item in inference.get("checkpoints", []))
        if not resolved:
            raise ValueError("frozen inference lists no checkpoints")
        inference["checkpoints"] = resolved
        if inference.get("recon_ae_checkpoint"):
            inference["recon_ae_checkpoint"] = self._resolve(Path(inference["recon_ae_checkpoint"]))
        return V3InferenceConfig.model_validate(inference), resolved

    def _read_frozen(self) -> None:
        v4_path = self.runs_dir / "defense_v4" / "frozen_operating_points.json"
        v3_path = self.runs_dir / "defense_v3" / "frozen_operating_points.json"
        path = v4_path if v4_path.is_file() else v3_path
        if not path.is_file():
            self._error = f"missing frozen operating points at {v3_path}"
            return
        try:
            frozen = json.loads(path.read_text(encoding="utf-8"))
            config, resolved = self._parse_inference(frozen["inference"])
            fast_config: V3InferenceConfig | None = None
            fast_resolved: tuple[Path, ...] = ()
            if frozen.get("fast_inference"):
                fast_config, fast_resolved = self._parse_inference(frozen["fast_inference"])
            val = frozen["val"]
            thr_at_1, thr_at_5 = float(val["thr_at_1"]), float(val["thr_at_5"])
            fast_thr_1 = (
                float(val["fast_thr_at_1"]) if val.get("fast_thr_at_1") is not None else thr_at_1
            )
            fast_thr_5 = (
                float(val["fast_thr_at_5"]) if val.get("fast_thr_at_5") is not None else thr_at_5
            )
            missing = [str(item) for item in (*resolved, *fast_resolved) if not item.is_file()]
            if not (self.weights_dir / render.YOLO_WEIGHTS).is_file():
                missing.append(str(self.weights_dir / render.YOLO_WEIGHTS))
            if missing:
                raise ValueError("missing weights: " + ", ".join(missing))
        except (OSError, KeyError, TypeError, ValueError) as error:
            self._error = f"invalid frozen operating points at {path}: {error}"
            return
        self._version = str(
            frozen.get("version") or ("defense_v4" if path == v4_path else "defense_v3")
        )
        self._config, self._fast_config = config, fast_config
        self._thr_at_1, self._thr_at_5 = thr_at_1, thr_at_5
        self._fast_thr_at_1, self._fast_thr_at_5 = fast_thr_1, fast_thr_5
        self._frozen_utc, self._git_head = frozen.get("frozen_utc"), frozen.get("git_head")
        self._downloads = self._build_downloads(resolved, fast_resolved, path, v3_path)

    def _build_downloads(
        self,
        checkpoints: tuple[Path, ...],
        fast_checkpoints: tuple[Path, ...],
        config_path: Path,
        v3_config_path: Path,
    ) -> dict[str, tuple[Path, str, str]]:
        entries: dict[str, tuple[Path, str, str]] = {}
        if self._version == "defense_v4":
            if fast_checkpoints:
                entries["v4_fast_convnext_t"] = (
                    fast_checkpoints[0],
                    "patchguard_v4_fast_convnext_tiny.pt",
                    "v4 Ultra-Fast ConvNeXt-Tiny (114 FPS, No YOLO)",
                )
            ts_path = self.runs_dir / "defense_v4" / "exports" / "last_ema_512.pt"
            if ts_path.is_file():
                entries["v4_fast_torchscript"] = (
                    ts_path,
                    "patchguard_v4_fast_512_torchscript.pt",
                    "v4 Fast 512 TorchScript (ANE/CoreML Ready)",
                )
            for ckpt in checkpoints:
                lower = str(ckpt).lower()
                if "convnext" in lower and "v4_convnext_s" not in entries:
                    entries["v4_convnext_s"] = (
                        ckpt,
                        "patchguard_v4_convnext_small.pt",
                        "v4 ConvNeXt-S (Cascade #1, No YOLO)",
                    )
                elif "swinv2" in lower and "v4_swinv2_t" not in entries:
                    entries["v4_swinv2_t"] = (
                        ckpt,
                        "patchguard_v4_swinv2_t.pt",
                        "v4 SwinV2-T (Cascade #2, No YOLO)",
                    )
            entries["v4_config"] = (
                config_path,
                "defense_v4_operating_points.json",
                "v4 Operating Points JSON",
            )
            if v3_config_path.is_file():
                self._append_v3_downloads(entries, v3_config_path)
            return entries

        self._append_v3_downloads(entries, config_path, checkpoints)
        return entries

    def _append_v3_downloads(
        self,
        entries: dict[str, tuple[Path, str, str]],
        v3_config_path: Path,
        checkpoints: tuple[Path, ...] | None = None,
    ) -> None:
        if checkpoints is None:
            try:
                frozen = json.loads(v3_config_path.read_text(encoding="utf-8"))
                checkpoints = tuple(
                    self._resolve(Path(p)) for p in frozen["inference"].get("checkpoints", [])
                )
            except (OSError, KeyError, TypeError, ValueError):
                checkpoints = ()
        ordered = sorted(checkpoints, key=lambda p: 0 if "convnext" in str(p).lower() else 1)
        for idx, ckpt in enumerate(ordered):
            lower = str(ckpt).lower()
            if "convnext" in lower and "convnext" not in entries:
                entries["convnext"] = (
                    ckpt,
                    "patchguard_v3_convnext_small.pt",
                    "v3 ConvNeXt-S (Fast & Cascade #2)",
                )
            elif "swinv2" in lower and "swinv2" not in entries:
                entries["swinv2"] = (
                    ckpt,
                    "patchguard_v3_swinv2_t.pt",
                    "v3 SwinV2-T (Cascade #1)",
                )
            elif self._version != "defense_v4":
                key = f"ckpt_{idx}"
                entries[key] = (ckpt, f"{ckpt.parent.name}_{ckpt.name}", ckpt.parent.name)
        entries["yolo11n"] = (
            self.weights_dir / render.YOLO_WEIGHTS,
            render.YOLO_WEIGHTS,
            "YOLO11n (v3 Anomaly / Live Overlay)",
        )
        entries["config"] = (
            v3_config_path,
            "frozen_operating_points.json",
            "v3 Operating Points JSON",
        )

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
        return LiveDefenseStatus(
            ready=self._config is not None,
            frozen_utc=self._frozen_utc,
            git_head=self._git_head,
            thr_at_1=self._thr_at_1,
            thr_at_5=self._thr_at_5,
            models_loaded=loaded,
            device=device,
            error=self._error,
            downloads=self._download_list(),
        )

    def unload(self) -> bool:
        with self._lock:
            had_models = self._models is not None
            self._models = None
            if had_models:
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            return had_models

    def _ensure_loaded(self) -> LiveModels:
        if self._models is not None:
            return self._models
        if self._config is None:
            raise UnavailableError(self._error or "defense v3 is unavailable")
        device = self._requested_device
        if device.startswith("cuda") and not torch.cuda.is_available():
            device = "cpu"
        try:
            models = (
                self._loader(self._config, self.weights_dir, device)
                if self._fast_config is None or self._loader is not load_live_models
                else load_live_models(
                    self._config, self.weights_dir, device, fast_config=self._fast_config
                )
            )
        except Exception as error:
            raise UnavailableError(
                f"could not load defense v3 models on {device}: {error}"
            ) from error
        self._models, self._active_device = models, device
        return models

    def analyze_frame(self, image_bytes: bytes, opts: LiveFrameOptions) -> LiveFrameResponse:
        started = time.perf_counter()
        rgb = render.decode_image(image_bytes)
        with self._lock:
            models = self._ensure_loaded()
            response = self._analyze(models, rgb, opts)
        latency = round((time.perf_counter() - started) * 1000.0, 1)
        return response.model_copy(update={"latency_ms": latency})

    def _analyze(
        self, models: LiveModels, rgb: np.ndarray, opts: LiveFrameOptions
    ) -> LiveFrameResponse:
        canvas, rect = render.letterbox(rgb)
        left, top, new_w, new_h = rect
        display = canvas[top : top + new_h, left : left + new_w].copy()
        engine = models.cascade if opts.mode == "cascade" else models.fast
        probability, score = render.segment(engine, canvas)
        if opts.mode == "fast":
            threshold = self._fast_thr_at_5 if opts.gate == "recall" else self._fast_thr_at_1
        else:
            threshold = self._thr_at_5 if opts.gate == "recall" else self._thr_at_1
        if threshold is None:
            raise UnavailableError("frozen thresholds are unavailable")
        flagged = bool(score >= threshold)
        cutoff = (
            opts.pixel_threshold
            if opts.pixel_threshold is not None
            else (FLAGGED_PIXEL_THRESHOLD if flagged else CLEAN_PIXEL_THRESHOLD)
        )
        prob = probability[top : top + new_h, left : left + new_w]
        mask, filled = render.mitigate(display, prob, flagged, cutoff, opts.fill, opts.dilation_px)
        heatmap = render.heatmap_overlay(display, prob)

        before_dets: list[LiveDetection] = []
        after_dets: list[LiveDetection] = []
        if opts.run_yolo and models.yolo is not None:
            before_dets = render.detect(models.yolo, canvas, rect)
            after_dets = render.detect(models.yolo, render.repad(filled, rect), rect)

        mask_pixels = int(mask.sum())
        return LiveFrameResponse(
            score=round(score, 4),
            threshold=round(float(threshold), 4),
            flagged=flagged,
            gate=opts.gate,
            mode=opts.mode,
            fill=opts.fill,
            dilation_px=opts.dilation_px,
            pixel_threshold=cutoff,
            mask_pixels=mask_pixels,
            mask_frac=round(mask_pixels / mask.size, 5) if mask.size else 0.0,
            latency_ms=0.0,
            before_detections=before_dets,
            after_detections=after_dets,
            before_jpeg_b64=render.jpeg_data_url(
                render.draw_boxes(display, before_dets, render.BEFORE_BOX)
            ),
            heatmap_jpeg_b64=render.jpeg_data_url(heatmap),
            after_jpeg_b64=render.jpeg_data_url(
                render.draw_boxes(filled, after_dets, render.AFTER_BOX)
            ),
        )
