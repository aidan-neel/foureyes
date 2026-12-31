"""Studio 3D catalog, path tracing, detector comparison and live-frame analysis."""

from __future__ import annotations

import asyncio
import base64
import gc
import time
from dataclasses import asdict
from pathlib import Path
from typing import Literal, Self

import cv2
import numpy as np
import torch
from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import FileResponse
from PIL import Image
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from yolo_patch_forge.attacks.patch_io import load_patch_tensor
from yolo_patch_forge.config import ForgeSettings
from yolo_patch_forge.models.yolo_adapter import DifferentiableYOLO
from yolo_patch_forge.sim3d.dust2_callouts import DEFAULT_ASSETS_DIR, DUST2_CALLOUTS
from yolo_patch_forge.sim3d.eot2d import BoxXYXY
from yolo_patch_forge.sim3d.studio_pathtracer import DUST2_FILE, HDRI_FILE, Studio3DPathTracer
from yolo_patch_forge.sim3d.studio_worlds import (
    LIGHTING,
    MOUNTS,
    WORLDS,
    Lighting,
    LightingId,
    Mount,
    MountId,
    WorldId,
    threejs_camera_to_mitsuba,
)
from yolo_patch_forge.web import catalog, uploads
from yolo_patch_forge.web.defense_live import LiveDefenseEngine, LiveFrameOptions
from yolo_patch_forge.web.defense_live_render import LiveDetection, decode_image, letterbox
from yolo_patch_forge.web.gpu import GpuQueue, UnavailableError
from yolo_patch_forge.web.patch_gallery import PatchGallery

EVAL_MODELS = ("yolo11n.pt", "yolov8n.pt", "yolo11m.pt")
_PREFIX = "/api/studio3d"


Vec3 = tuple[float, float, float]


class StudioCameraPose(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False)
    position: Vec3
    target: Vec3
    up: Vec3 = (0.0, 1.0, 0.0)
    vfov_deg: float = Field(ge=18, le=95)
    aperture_radius: float = Field(default=0.009, ge=0, le=0.08)
    focus_distance: float | None = Field(default=None, ge=0.4, le=30)

    @model_validator(mode="after")
    def validate_view(self) -> Self:
        threejs_camera_to_mitsuba(self.position, self.target, self.up, self.vfov_deg, 1, 1)
        return self


class StudioWorldPreset(BaseModel):
    id: WorldId
    label: str
    group: Literal["dust2", "architectural"]
    description: str
    poster_position: Vec3
    poster_facing_yaw_deg: float
    default_mount: MountId
    default_lighting: LightingId
    default_camera: StudioCameraPose


class StudioAssets(BaseModel):
    dust2_glb_url: str = f"{_PREFIX}/assets/dust2.glb"
    hdri_exr_url: str = f"{_PREFIX}/assets/goegap.exr"
    dust2_available: bool
    hdri_available: bool


class StudioCatalog(BaseModel):
    worlds: list[StudioWorldPreset]
    mounts: list[Mount]
    lighting: list[Lighting]
    eval_models: list[str]
    assets: StudioAssets


def _validate_models(names: list[str]) -> list[str]:
    if any(name not in EVAL_MODELS for name in names):
        raise ValueError("Unknown studio detector")
    return list(dict.fromkeys(names))


class StudioPathTraceRequest(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False)
    patch_id: str | None = Field(min_length=1, max_length=128)
    world_id: WorldId
    mount_id: MountId
    lighting_id: LightingId
    surface_mode: Literal["printed", "raw", "gray_control"] = "printed"
    physical_side_cm: float = Field(default=61, ge=15, le=140)
    bow_cm: float = Field(default=1.6, ge=0, le=8)
    tilt_deg: float = Field(default=4, ge=-15, le=25)
    sun_elevation_deg: float = Field(ge=2, le=88)
    sun_azimuth_deg: float = Field(ge=-180, le=180)
    sun_intensity: float = Field(default=2.6, ge=0.02, le=6)
    kelvin: float = Field(default=5400, ge=2200, le=10000)
    exposure: float = Field(default=1, ge=0.15, le=2.4)
    camera: StudioCameraPose
    width: int = Field(default=768, ge=320, le=1280)
    height: int = Field(default=512, ge=240, le=1024)
    spp: int = Field(default=32, ge=8, le=128)
    include_gray_control: bool = True
    run_foureyes: bool = True
    eval_models: list[str] = Field(default_factory=lambda: list(EVAL_MODELS))

    _known_models = field_validator("eval_models")(_validate_models)


class StudioModelResult(BaseModel):
    model: str
    detections: list[LiveDetection]
    on_poster_conf: float
    person_count: int


class StudioMitigationSummary(BaseModel):
    before_count: int
    after_count: int
    suppressed_count: int
    rescued_count: int
    mask_frac: float


class StudioFoureyesResult(BaseModel):
    version: str
    flagged: bool
    score: float
    threshold: float
    heatmap_data_url: str | None
    mitigated_data_url: str | None
    mitigation: StudioMitigationSummary | None
    after_detections: list[LiveDetection]
    latency_ms: float


class StudioPathTraceResponse(BaseModel):
    image_data_url: str
    gray_control_data_url: str | None
    width: int
    height: int
    spp: int
    render_ms: float
    poster_box: BoxXYXY
    models: list[StudioModelResult]
    gray_models: list[StudioModelResult]
    foureyes: StudioFoureyesResult | None


class StudioDetectFrameResponse(BaseModel):
    width: int
    height: int
    latency_ms: float
    models: list[StudioModelResult]
    foureyes: StudioFoureyesResult | None


def _png_url(rgb: np.ndarray) -> str:
    ok, data = cv2.imencode(".png", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    if not ok:
        raise UnavailableError("Could not encode studio render")
    return "data:image/png;base64," + base64.b64encode(data).decode("ascii")


def _elapsed(started: float) -> float:
    return round((time.perf_counter() - started) * 1000, 2)


class Studio3DEngine:
    """One GpuQueue owns all calls to the renderer and the detector cache."""

    def __init__(
        self, weights_dir: Path, device: str = "cuda", assets_dir: Path = DEFAULT_ASSETS_DIR
    ) -> None:
        self.weights_dir = weights_dir
        self.device = device
        self.assets_dir = assets_dir
        self._tracer: Studio3DPathTracer | None = None
        self._models: dict[str, DifferentiableYOLO] = {}

    @property
    def loaded(self) -> bool:
        return self._tracer is not None or bool(self._models)

    def unload(self) -> bool:
        if not self.loaded:
            return False
        self._models.clear()
        if self._tracer is not None:
            self._tracer.unload()
            self._tracer = None
        gc.collect()
        if self.device.startswith("cuda") and torch.cuda.is_available():
            torch.cuda.empty_cache()
        return True

    def pathtrace(
        self, req: StudioPathTraceRequest, path: Path | None
    ) -> tuple[StudioPathTraceResponse, np.ndarray]:
        started = time.perf_counter()
        try:
            if self._tracer is None:
                self._tracer = Studio3DPathTracer(self.device, self.assets_dir)
            patch = None
            if path is not None and req.surface_mode != "gray_control":
                patch = load_patch_tensor(path)
            frame, gray, box = self._tracer.render(req, patch)
        except (OSError, RuntimeError) as exc:
            self.unload()
            raise UnavailableError(f"Studio render failed: {exc}") from exc
        render_ms = _elapsed(started)
        return StudioPathTraceResponse(
            image_data_url=_png_url(frame),
            gray_control_data_url=_png_url(gray) if gray is not None else None,
            width=req.width,
            height=req.height,
            spp=req.spp,
            render_ms=render_ms,
            poster_box=box,
            models=self.detect(frame, req.eval_models, box),
            gray_models=[] if gray is None else self.detect(gray, req.eval_models, box),
            foureyes=None,
        ), frame

    def _detector(self, name: str) -> DifferentiableYOLO:
        if name not in self._models:
            device = self.device
            if device.startswith("cuda") and not torch.cuda.is_available():
                device = "cpu"
            try:
                self._models[name] = DifferentiableYOLO(name, self.weights_dir, device)
            except (OSError, RuntimeError) as exc:
                raise UnavailableError(f"Could not load {name}") from exc
        return self._models[name]

    @torch.inference_mode()
    def detect(
        self, rgb: np.ndarray, names: list[str], box: BoxXYXY | None = None
    ) -> list[StudioModelResult]:
        if not names:
            return []
        h, w = rgb.shape[:2]
        canvas, (left, top, cw, ch) = letterbox(rgb)
        batch = torch.from_numpy(canvas.copy()).permute(2, 0, 1).float().div_(255).unsqueeze(0)
        results = []
        for name in _validate_models(names):
            model = self._detector(name)
            detections = []
            for det in model.predict_nms(batch.to(model.device))[0]:
                x1, x2 = np.clip((np.array([det.x1, det.x2]) - left) * w / cw, 0, w)
                y1, y2 = np.clip((np.array([det.y1, det.y2]) - top) * h / ch, 0, h)
                if x1 >= x2 or y1 >= y2:
                    continue
                detections.append(
                    LiveDetection(
                        x1=x1,
                        y1=y1,
                        x2=x2,
                        y2=y2,
                        confidence=det.confidence,
                        class_id=det.class_id,
                        class_name=det.class_name,
                    )
                )
            people = [d for d in detections if d.class_id == 0]
            on_poster = [
                d.confidence
                for d in people
                if box is not None
                and box[0] <= (d.x1 + d.x2) / 2 <= box[2]
                and box[1] <= (d.y1 + d.y2) / 2 <= box[3]
            ]
            results.append(
                StudioModelResult(
                    model=name,
                    detections=detections,
                    on_poster_conf=max(on_poster, default=0),
                    person_count=len(people),
                )
            )
        return results


async def _read_frame(request: Request) -> np.ndarray:
    # Import lazily because the application factory also imports this router.
    from yolo_patch_forge.web.app import _read_upload

    try:
        return await asyncio.to_thread(decode_image, await _read_upload(request))
    except uploads.UnsupportedMediaError as exc:
        raise HTTPException(415, str(exc)) from exc
    except uploads.UploadTooLargeError as exc:
        raise HTTPException(413, str(exc)) from exc
    except (
        uploads.UploadError,
        Image.DecompressionBombError,
        Image.DecompressionBombWarning,
    ) as exc:
        raise HTTPException(400, "Invalid studio image") from exc


def build_studio3d_router(
    forge: ForgeSettings,
    gallery: PatchGallery,
    studio_engine: Studio3DEngine,
    studio_queue: GpuQueue,
    live_engine: LiveDefenseEngine,
    live_queue: GpuQueue,
) -> APIRouter:
    router = APIRouter(prefix=_PREFIX, tags=["studio3d"])
    dust2 = studio_engine.assets_dir / DUST2_FILE
    hdri = studio_engine.assets_dir / HDRI_FILE

    @router.get("/catalog")
    def studio_catalog() -> StudioCatalog:
        worlds = [
            StudioWorldPreset(
                **asdict(world),
                group="dust2" if world.id in DUST2_CALLOUTS else "architectural",
                default_camera=StudioCameraPose(**world.camera()),
            )
            for world in WORLDS.values()
        ]
        return StudioCatalog(
            worlds=worlds,
            mounts=list(MOUNTS),
            lighting=list(LIGHTING.values()),
            eval_models=list(EVAL_MODELS),
            assets=StudioAssets(dust2_available=dust2.is_file(), hdri_available=hdri.is_file()),
        )

    @router.get("/assets/dust2.glb")
    def dust2_asset() -> FileResponse:
        if not dust2.is_file():
            raise HTTPException(404, "Dust II map is unavailable")
        return FileResponse(dust2, media_type="model/gltf-binary")

    @router.get("/assets/goegap.exr")
    def hdri_asset() -> FileResponse:
        if not hdri.is_file():
            raise HTTPException(404, "Studio HDRI is unavailable")
        return FileResponse(hdri, media_type="image/x-exr")

    async def analyze(rgb: np.ndarray) -> StudioFoureyesResult:
        options = LiveFrameOptions(
            version="v13", run_yolo=True, session_id="studio3d", draw_boxes=False
        )
        result = await live_queue.submit(lambda: live_engine.analyze_rgb(rgb, options))
        return StudioFoureyesResult(
            version=result.version,
            score=result.score,
            flagged=result.flagged,
            threshold=result.threshold,
            heatmap_data_url=result.heatmap_jpeg_b64,
            mitigated_data_url=result.after_jpeg_b64,
            after_detections=result.after_detections,
            latency_ms=result.latency_ms,
            mitigation=StudioMitigationSummary(
                before_count=len(result.before_detections),
                after_count=len(result.after_detections),
                suppressed_count=len(result.suppressed_detections),
                rescued_count=len(result.rescued_detections),
                mask_frac=result.mask_frac,
            ),
        )

    @router.post("/pathtrace")
    async def pathtrace(req: StudioPathTraceRequest) -> StudioPathTraceResponse:
        def render():
            try:
                path = gallery.patch(req.patch_id).path if req.patch_id is not None else None
            except catalog.NotFoundError as exc:
                raise HTTPException(404, str(exc)) from exc
            return studio_engine.pathtrace(req, path)

        response, frame = await studio_queue.submit(render)
        if req.run_foureyes:
            response.foureyes = await analyze(frame)
        return response

    @router.post("/detect-frame")
    async def detect_frame(
        request: Request, models: str = ",".join(EVAL_MODELS), run_foureyes: bool = False
    ) -> StudioDetectFrameResponse:
        started = time.perf_counter()
        try:
            names = _validate_models([m.strip() for m in models.split(",") if m.strip()])
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        rgb = await _read_frame(request)
        found = await studio_queue.submit(lambda: studio_engine.detect(rgb, names))
        defense = await analyze(rgb) if run_foureyes else None
        return StudioDetectFrameResponse(
            width=rgb.shape[1],
            height=rgb.shape[0],
            latency_ms=_elapsed(started),
            models=found,
            foureyes=defense,
        )

    @router.post("/unload")
    async def unload() -> dict[str, bool]:
        return {"unloaded": await studio_queue.unload()}

    return router
