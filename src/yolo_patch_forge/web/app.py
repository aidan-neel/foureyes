"""FastAPI application factory: API routes, error mapping, and the built single-page app."""

from __future__ import annotations

import asyncio
import contextlib
import ipaddress
from collections.abc import AsyncGenerator
from pathlib import Path
from typing import Annotated

from fastapi import FastAPI, Query, Request
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from yolo_patch_forge.config import ForgeSettings
from yolo_patch_forge.web import catalog
from yolo_patch_forge.web.defense import DefenseResponse, list_defense_runs
from yolo_patch_forge.web.schemas import (
    BenchmarksResponse,
    DatasetPageResponse,
    HealthResponse,
    PatchListResponse,
    SimRenderRequest,
    SimRenderResponse,
    UnloadResponse,
)
from yolo_patch_forge.web.sim_service import (
    MitsubaEngine,
    RenderEngine,
    SimBusyError,
    SimQueueFullError,
    SimService,
    SimUnavailableError,
    read_gpu_info,
)

_REPO_ROOT = Path(__file__).resolve().parents[3]
_ERROR_STATUS: dict[type[Exception], int] = {
    catalog.UnsafePathError: 400,
    catalog.NotFoundError: 404,
    SimBusyError: 409,
    SimQueueFullError: 503,
    SimUnavailableError: 503,
}


class WebSettings(BaseSettings):
    """`YPF_WEB_HOST`, `YPF_WEB_PORT`, `YPF_IDLE_UNLOAD_SECONDS`, and served folders."""

    model_config = SettingsConfigDict(env_prefix="YPF_", extra="ignore")

    web_host: str = "127.0.0.1"
    web_port: int = Field(default=8097, ge=1, le=65535)
    idle_unload_seconds: float = Field(default=300.0, gt=0.0)
    web_dataset_dir: Path = _REPO_ROOT / "datasets" / "patch_forge_v1"
    web_dist_dir: Path = _REPO_ROOT / "web" / "dist"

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


def _add_api_routes(
    app: FastAPI, web: WebSettings, forge: ForgeSettings, service: SimService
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
            sim_loaded=service.engine.loaded,
            busy=service.busy,
        )

    @app.post("/api/sim/unload")
    async def unload() -> UnloadResponse:
        return UnloadResponse(unloaded=await service.unload())

    @app.post("/api/sim/render")
    async def render(request: SimRenderRequest) -> SimRenderResponse:
        patch = await asyncio.to_thread(catalog.find_patch, runs_dir, request.patch_id)

        return await service.render(request, patch)

    @app.get("/api/patches")
    def patches() -> PatchListResponse:
        return PatchListResponse(patches=catalog.list_patches(runs_dir))

    @app.get("/api/patches/{patch_id}/raw")
    def patch_raw(patch_id: str) -> FileResponse:
        return FileResponse(catalog.find_patch(runs_dir, patch_id).raw_path, media_type="image/png")

    @app.get("/api/patches/{patch_id}/print")
    def patch_print(patch_id: str) -> FileResponse:
        files = catalog.find_patch(runs_dir, patch_id)
        filename = f"{files.item.preset}_{files.item.backend}_print_ready.png"

        return FileResponse(
            files.print_path or files.raw_path, media_type="image/png", filename=filename
        )

    @app.get("/api/artifacts/{suite}/{relpath:path}")
    def artifact(suite: str, relpath: str) -> FileResponse:
        return FileResponse(catalog.artifact_file(runs_dir, suite, relpath))

    @app.get("/api/benchmarks")
    def benchmarks() -> BenchmarksResponse:
        return BenchmarksResponse(
            suites=catalog.list_benchmarks(runs_dir),
            hillclimb_log=catalog.read_hillclimb_log(runs_dir),
        )

    @app.get("/api/defense")
    def defense() -> DefenseResponse:
        return list_defense_runs(runs_dir)

    @app.get("/api/dataset")
    def dataset(query: Annotated[catalog.DatasetQuery, Query()]) -> DatasetPageResponse:
        return catalog.dataset_page(web.web_dataset_dir, query)

    @app.get("/api/dataset/file/{relpath:path}")
    def dataset_file(relpath: str) -> FileResponse:
        path = catalog.confined_file(web.web_dataset_dir, relpath, catalog.DATASET_SUFFIXES)

        return FileResponse(path)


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


def create_app(
    web: WebSettings | None = None,
    forge: ForgeSettings | None = None,
    engine: RenderEngine | None = None,
) -> FastAPI:
    web = web or WebSettings()
    forge = forge or ForgeSettings()
    service = SimService(engine or MitsubaEngine(forge), web.idle_unload_seconds)

    @contextlib.asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncGenerator[None]:
        unloader = asyncio.create_task(service.unload_when_idle_forever())
        try:
            yield
        finally:
            unloader.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await unloader

    app = FastAPI(title="yolo-patch-forge", lifespan=lifespan)
    app.state.sim_service = service
    for error_type in _ERROR_STATUS:
        app.add_exception_handler(error_type, _handle_known_error)

    _add_api_routes(app, web, forge, service)
    _add_spa_routes(app, web.web_dist_dir)

    return app
