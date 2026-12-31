"""FastAPI application factory: API routes, error mapping, and the built single-page app."""

from __future__ import annotations

import asyncio
import contextlib
import ipaddress
from collections.abc import AsyncGenerator
from pathlib import Path
from typing import Annotated, Literal

from fastapi import FastAPI, Query, Request
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from yolo_patch_forge.config import ForgeSettings
from yolo_patch_forge.defense.mitigate import FillMethod
from yolo_patch_forge.defense.v13_viz import HeatmapStyle
from yolo_patch_forge.photoreal.config import DEFAULT_EVAL_MODELS, HELD_OUT_MODEL
from yolo_patch_forge.web import catalog, uploads
from yolo_patch_forge.web.defense import DefenseResponse, list_defense_runs
from yolo_patch_forge.web.defense_live import (
    LiveDefenseEngine,
    LiveDefenseStatus,
    LiveFrameOptions,
    LiveFrameResponse,
    LiveGate,
    LiveMode,
    LiveVersion,
)
from yolo_patch_forge.web.defense_live_rtsp import (
    RtspError,
    RtspStartRequest,
    RtspStatus,
    RtspStreamManager,
)
from yolo_patch_forge.web.gpu import (
    BusyError,
    GpuQueue,
    QueueFullError,
    RenderTimeoutError,
    UnavailableError,
    read_gpu_info,
)
from yolo_patch_forge.web.patch_gallery import PATCH_THUMB_PX, PatchGallery
from yolo_patch_forge.web.photoreal_backend import PhotorealBackend
from yolo_patch_forge.web.photoreal_catalog import PhotorealCatalog, thumbnail_jpeg
from yolo_patch_forge.web.photoreal_tester import PhotoUnsuitableError, TesterBackend, TesterEngine
from yolo_patch_forge.web.schemas import (
    GalleryId,
    HealthResponse,
    PatchId,
    PhotorealCatalogResponse,
    TesterRenderRequest,
    TesterRenderResponse,
    UploadResponse,
)
from yolo_patch_forge.web.studio3d import Studio3DEngine, build_studio3d_router

_REPO_ROOT = Path(__file__).resolve().parents[3]
_ERROR_STATUS: dict[type[Exception], int] = {
    catalog.UnsafePathError: 400,
    catalog.NotFoundError: 404,
    uploads.UploadError: 400,
    uploads.UploadTooLargeError: 413,
    uploads.UnsupportedMediaError: 415,
    uploads.UploadExpiredError: 404,
    PhotoUnsuitableError: 422,
    BusyError: 409,
    QueueFullError: 503,
    UnavailableError: 503,
    RenderTimeoutError: 504,
    RtspError: 400,
}


class WebSettings(BaseSettings):
    """`YPF_WEB_HOST`, `YPF_WEB_PORT`, `YPF_IDLE_UNLOAD_SECONDS`, and the patch tester limits."""

    model_config = SettingsConfigDict(env_prefix="YPF_", extra="ignore")

    web_host: str = "127.0.0.1"
    web_port: int = Field(default=8097, ge=1, le=65535)
    idle_unload_seconds: float = Field(default=300.0, gt=0.0)
    web_dist_dir: Path = _REPO_ROOT / "web" / "dist"
    patch_dataset_dir: Path = _REPO_ROOT / "datasets" / "patch_forge_v1"
    tester_cache_dir: Path = Path.home() / ".cache" / "yolo-patch-forge" / "photoreal-tester"
    tester_cache_size: int = Field(default=32, ge=1, le=256)
    render_timeout_seconds: float = Field(default=120.0, gt=0.0, le=600.0)
    tester_vram_budget_mb: int = Field(default=1536, ge=256)
    tester_min_free_vram_mb: int = Field(default=2048, ge=0)

    @field_validator("web_host")
    @classmethod
    def _loopback_only(cls, value: str) -> str:
        if value != "localhost" and not ipaddress.ip_address(value).is_loopback:
            raise ValueError(
                f"YPF_WEB_HOST={value} would expose the API; keep 127.0.0.1 and proxy to it"
            )

        return value


async def _handle_known_error(request: Request, error: Exception) -> JSONResponse:
    return JSONResponse({"detail": str(error)}, status_code=_ERROR_STATUS[type(error)])


async def _read_upload(request: Request) -> bytes:
    """The raw request body, refused early when it is not a PNG/JPEG or exceeds the byte limit."""
    content_type = request.headers.get("content-type", "").split(";", 1)[0].strip().lower()
    if content_type not in uploads.ALLOWED_CONTENT_TYPES:
        raise uploads.UnsupportedMediaError(
            f"Content-Type {content_type or 'missing'} is not allowed; send image/png or image/jpeg"
        )

    limit_mb = uploads.MAX_UPLOAD_BYTES >> 20
    declared = request.headers.get("content-length", "")
    if declared.isdigit() and int(declared) > uploads.MAX_UPLOAD_BYTES:
        raise uploads.UploadTooLargeError(f"the upload is over {limit_mb} MB; send a smaller file")

    body = bytearray()
    async for chunk in request.stream():
        body.extend(chunk)
        if len(body) > uploads.MAX_UPLOAD_BYTES:
            raise uploads.UploadTooLargeError(
                f"the upload is over {limit_mb} MB; send a smaller file"
            )

    return bytes(body)


def _add_api_routes(
    app: FastAPI,
    forge: ForgeSettings,
    photoreal: PhotorealCatalog,
    gallery: PatchGallery,
    engine: TesterEngine,
    queue: GpuQueue,
    live: LiveDefenseEngine,
    live_queue: GpuQueue,
    rtsp: RtspStreamManager,
    studio: Studio3DEngine,
    studio_queue: GpuQueue,
) -> None:
    runs_dir = forge.runs_dir

    @app.get("/healthz")
    def healthz() -> HealthResponse:
        gpu = read_gpu_info()

        return HealthResponse(
            gpu_available=gpu.available,
            gpu_name=gpu.name,
            vram_used_mb=gpu.used_mb,
            vram_total_mb=gpu.total_mb,
            models_loaded=engine.loaded or studio.loaded or live.loaded,
            busy=queue.busy or studio_queue.busy or live_queue.busy,
        )

    @app.get("/api/photoreal/catalog")
    def photoreal_catalog() -> PhotorealCatalogResponse:
        photos = [photo.entry for photo in (*photoreal.coco_photos(), *photoreal.stock_photos())]

        return PhotorealCatalogResponse(
            patches=[item.entry for item in gallery.patches()],
            photos=photos,
            eval_models=list(DEFAULT_EVAL_MODELS),
            held_out_model=HELD_OUT_MODEL,
        )

    @app.get("/api/photoreal/patches/{patch_id}/thumb")
    def patch_thumb(patch_id: PatchId) -> Response:
        path = gallery.patch(patch_id).path
        jpeg = thumbnail_jpeg(path, path.stat().st_mtime_ns, PATCH_THUMB_PX)

        return Response(jpeg, media_type="image/jpeg", headers={"Cache-Control": "max-age=3600"})

    @app.get("/api/photoreal/patches/{patch_id}/image")
    def patch_image(patch_id: PatchId) -> FileResponse:
        return FileResponse(gallery.patch(patch_id).path, media_type="image/png")

    @app.get("/api/photoreal/photos/{photo_id}/thumb")
    def photo_thumb(photo_id: GalleryId) -> Response:
        path = photoreal.photo_file(photoreal.photo(photo_id))
        jpeg = thumbnail_jpeg(path, path.stat().st_mtime_ns)

        return Response(jpeg, media_type="image/jpeg", headers={"Cache-Control": "max-age=3600"})

    @app.get("/api/photoreal/photos/{photo_id}/image")
    def photo_image(photo_id: GalleryId) -> FileResponse:
        return FileResponse(photoreal.photo_file(photoreal.photo(photo_id)))

    @app.post("/api/photoreal/uploads/{role}")
    async def upload(role: Literal["photo", "patch"], request: Request) -> UploadResponse:
        data = await _read_upload(request)

        return await asyncio.to_thread(engine.upload, data, role)

    @app.post("/api/photoreal/render")
    async def render(request: TesterRenderRequest) -> TesterRenderResponse:
        return await queue.submit(lambda: engine.render(request))

    @app.get("/api/artifacts/{suite}/{relpath:path}")
    def artifact(suite: str, relpath: str) -> FileResponse:
        return FileResponse(catalog.artifact_file(runs_dir, suite, relpath))

    @app.get("/api/defense")
    def defense() -> DefenseResponse:
        return list_defense_runs(runs_dir)

    @app.get("/api/defense/live/status")
    def defense_live_status() -> LiveDefenseStatus:
        return live.status()

    @app.post("/api/defense/live/frame")
    async def defense_live_frame(
        request: Request,
        version: Annotated[LiveVersion | None, Query()] = None,
        mode: Annotated[LiveMode, Query()] = "cascade",
        gate: Annotated[LiveGate, Query()] = "recall",
        fill: Annotated[FillMethod, Query()] = "gray",
        heatmap_style: Annotated[HeatmapStyle, Query()] = "ember",
        xray: Annotated[bool, Query()] = False,
        dilation_px: Annotated[int, Query(ge=0, le=64)] = 12,
        pixel_threshold: Annotated[float | None, Query(gt=0, lt=1)] = None,
        run_yolo: Annotated[bool, Query()] = True,
        draw_boxes: Annotated[bool, Query()] = True,
        temporal: Annotated[bool, Query()] = False,
        session_id: Annotated[str, Query(min_length=1, max_length=64)] = "default",
        source_seq: Annotated[int | None, Query(ge=0)] = None,
        capture_ms: Annotated[float | None, Query(ge=0, allow_inf_nan=False)] = None,
    ) -> LiveFrameResponse:
        data = await _read_upload(request)
        opts = LiveFrameOptions(
            version=version,
            mode=mode,
            gate=gate,
            fill=fill,
            heatmap_style=heatmap_style,
            xray=xray,
            dilation_px=dilation_px,
            pixel_threshold=pixel_threshold,
            run_yolo=run_yolo,
            draw_boxes=draw_boxes,
            temporal=temporal,
            session_id=session_id,
            source_seq=source_seq,
            capture_ms=capture_ms,
        )

        return await live_queue.submit(lambda: live.analyze_frame(data, opts))

    @app.get("/api/defense/live/rtsp/status")
    def defense_live_rtsp_status() -> RtspStatus:
        return rtsp.status()

    @app.post("/api/defense/live/rtsp/start")
    async def defense_live_rtsp_start(request: RtspStartRequest) -> RtspStatus:
        return await asyncio.to_thread(rtsp.start, request.url)

    @app.post("/api/defense/live/rtsp/stop")
    async def defense_live_rtsp_stop() -> dict[str, bool]:
        return {"stopped": await asyncio.to_thread(rtsp.stop)}

    @app.post("/api/defense/live/rtsp/frame")
    async def defense_live_rtsp_frame(
        version: Annotated[LiveVersion | None, Query()] = None,
        mode: Annotated[LiveMode, Query()] = "cascade",
        gate: Annotated[LiveGate, Query()] = "recall",
        fill: Annotated[FillMethod, Query()] = "gray",
        heatmap_style: Annotated[HeatmapStyle, Query()] = "ember",
        xray: Annotated[bool, Query()] = False,
        dilation_px: Annotated[int, Query(ge=0, le=64)] = 12,
        pixel_threshold: Annotated[float | None, Query(gt=0, lt=1)] = None,
        run_yolo: Annotated[bool, Query()] = True,
        draw_boxes: Annotated[bool, Query()] = True,
        temporal: Annotated[bool, Query()] = False,
        session_id: Annotated[str, Query(min_length=1, max_length=64)] = "default",
    ) -> LiveFrameResponse:
        rgb, seq, captured_ms = await asyncio.to_thread(rtsp.latest_frame_meta)
        opts = LiveFrameOptions(
            version=version,
            mode=mode,
            gate=gate,
            fill=fill,
            heatmap_style=heatmap_style,
            xray=xray,
            dilation_px=dilation_px,
            pixel_threshold=pixel_threshold,
            run_yolo=run_yolo,
            draw_boxes=draw_boxes,
            temporal=temporal,
            session_id=session_id,
            source_seq=seq,
            capture_ms=captured_ms,
        )

        return await live_queue.submit(lambda: live.analyze_rgb(rgb, opts))

    @app.post("/api/defense/live/reset")
    async def defense_live_reset(
        session_id: Annotated[str | None, Query(max_length=64)] = None,
    ) -> dict[str, bool]:
        return {"reset": live.reset_tracker(session_id)}

    @app.post("/api/defense/live/unload")
    async def defense_live_unload() -> dict[str, bool]:
        return {"unloaded": await live_queue.unload()}

    @app.get("/api/defense/live/downloads/{file_id}")
    def defense_live_download(file_id: str) -> FileResponse:
        path, filename = live.download_file(file_id)
        return FileResponse(path, filename=filename, media_type="application/octet-stream")


def _add_spa_routes(app: FastAPI, dist: Path) -> None:
    """Serve the built frontend, answering unknown client-side routes with its index page."""
    index = dist / "index.html"
    if not index.is_file():
        return

    if (dist / "assets").is_dir():
        app.mount("/assets", StaticFiles(directory=dist / "assets"), name="assets")

    @app.get("/{path:path}", include_in_schema=False)
    def spa(path: str) -> FileResponse:
        if path.split("/", 1)[0] in ("api", "healthz"):
            raise catalog.NotFoundError(f"no API route at /{path}")

        try:
            return FileResponse(catalog.confined_file(dist, path))
        except catalog.NotFoundError:
            return FileResponse(index)


def _default_backend(web: WebSettings, forge: ForgeSettings) -> TesterBackend:
    return PhotorealBackend(
        weights_dir=forge.weights_dir,
        drapes_dir=forge.runs_dir / "photoreal" / "drapes",
        coco_dir=forge.coco_dir,
        vram_budget_mb=web.tester_vram_budget_mb,
        min_free_vram_mb=web.tester_min_free_vram_mb,
    )


def create_app(
    web: WebSettings | None = None,
    forge: ForgeSettings | None = None,
    backend: TesterBackend | None = None,
    live_engine: LiveDefenseEngine | None = None,
    rtsp_manager: RtspStreamManager | None = None,
) -> FastAPI:
    web = web or WebSettings()
    forge = forge or ForgeSettings()
    photoreal = PhotorealCatalog(forge.runs_dir, forge.coco_dir)
    gallery = PatchGallery(forge.runs_dir, web.patch_dataset_dir)
    store = uploads.UploadStore(web.tester_cache_dir, web.tester_cache_size)
    engine = TesterEngine(
        photoreal,
        gallery,
        store,
        backend or _default_backend(web, forge),
        web.render_timeout_seconds,
    )
    live = live_engine or LiveDefenseEngine(forge.runs_dir, forge.weights_dir, forge.device)
    rtsp = rtsp_manager or RtspStreamManager()
    studio = Studio3DEngine(forge.weights_dir, forge.device)
    queue = GpuQueue(engine, web.idle_unload_seconds, web.render_timeout_seconds)
    live_queue = GpuQueue(live, web.idle_unload_seconds, web.render_timeout_seconds)
    studio_queue = GpuQueue(studio, web.idle_unload_seconds, web.render_timeout_seconds)

    @contextlib.asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncGenerator[None]:
        unloaders = [
            asyncio.create_task(queue.unload_when_idle_forever()),
            asyncio.create_task(live_queue.unload_when_idle_forever()),
            asyncio.create_task(studio_queue.unload_when_idle_forever()),
        ]
        try:
            yield
        finally:
            for task in unloaders:
                task.cancel()
            for task in unloaders:
                with contextlib.suppress(asyncio.CancelledError):
                    await task
            rtsp.stop()

    app = FastAPI(title="yolo-patch-forge", lifespan=lifespan)
    app.state.gpu_queue = queue
    app.state.live_queue = live_queue
    app.state.live_engine = live
    app.state.rtsp_manager = rtsp
    app.state.studio_engine = studio
    app.state.studio_queue = studio_queue
    for error_type in _ERROR_STATUS:
        app.add_exception_handler(error_type, _handle_known_error)

    _add_api_routes(
        app, forge, photoreal, gallery, engine, queue, live, live_queue, rtsp, studio, studio_queue
    )
    app.include_router(
        build_studio3d_router(forge, gallery, studio, studio_queue, live, live_queue)
    )
    _add_spa_routes(app, web.web_dist_dir)

    return app
