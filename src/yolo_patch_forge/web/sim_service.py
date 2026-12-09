"""Single-file GPU queue around the Mitsuba renderer and YOLO detectors, with idle unload."""

from __future__ import annotations

import asyncio
import base64
import gc
import io
import logging
import subprocess
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from typing import NamedTuple, Protocol

import drjit as dr
import numpy as np
import torch
from PIL import Image

from yolo_patch_forge.attacks.patch_io import load_patch_tensor, patch_to_image
from yolo_patch_forge.config import EvalConfig, ForgeSettings, Sim3DConfig
from yolo_patch_forge.data.datasets import Box, SceneDataset
from yolo_patch_forge.eval.bench3d import Physical3DBenchmark, _Run
from yolo_patch_forge.eval.conditions import LIGHTING_REGIMES, Condition, plan_conditions
from yolo_patch_forge.eval.visualize import draw_detections_rgb
from yolo_patch_forge.models.yolo_adapter import DifferentiableYOLO, YOLOEnsemble
from yolo_patch_forge.sim3d.dust2_poster import FROZEN_POSTER_MOUNTS, Dust2PosterSimulator
from yolo_patch_forge.sim3d.dust2_world import Dust2WorldSimulator, is_dust2_world
from yolo_patch_forge.sim3d.mitsuba_world import MitsubaWorldSimulator
from yolo_patch_forge.web.catalog import PatchFiles
from yolo_patch_forge.web.schemas import SimRenderRequest, SimRenderResponse

logger = logging.getLogger(__name__)

MAX_PENDING_JOBS = 8
_DETECTORS = ["yolo11n.pt", "yolov8n.pt"]
_CONTROL_GRAY = 0.5
_MAX_SCENES = 200
_MAX_SCENE_TRIES = 24
_IDLE_POLL_SECONDS = 5.0
_POSTER_MOUNTS = {mount.name: mount for mount in FROZEN_POSTER_MOUNTS}
_POSTER_PRINTER = "epson_enhanced_matte"


class SimBusyError(RuntimeError):
    """The GPU is rendering, so its models cannot be released."""


class SimQueueFullError(RuntimeError):
    """Too many renders are already waiting for the GPU."""


class SimUnavailableError(RuntimeError):
    """The renderer lacks GPU memory or a file it needs."""


class GpuInfo(NamedTuple):
    available: bool
    name: str
    used_mb: int
    total_mb: int


def read_gpu_info() -> GpuInfo:
    """VRAM of the first GPU, preferring `nvidia-smi` because it creates no CUDA context."""
    command = [
        "nvidia-smi",
        "--query-gpu=name,memory.used,memory.total",
        "--format=csv,noheader,nounits",
    ]
    try:
        output = subprocess.run(command, capture_output=True, text=True, check=True, timeout=5)
        name, used, total = output.stdout.splitlines()[0].rsplit(",", 2)
        return GpuInfo(True, name.strip(), int(used), int(total))
    except (OSError, subprocess.SubprocessError, ValueError, IndexError):
        logger.debug("nvidia-smi unavailable; asking torch", exc_info=True)

    if not torch.cuda.is_available():
        return GpuInfo(False, "cpu", 0, 0)

    free, total = torch.cuda.mem_get_info()

    return GpuInfo(True, torch.cuda.get_device_name(), (total - free) >> 20, total >> 20)


class RenderEngine(Protocol):
    @property
    def loaded(self) -> bool: ...

    def render(self, request: SimRenderRequest, patch: PatchFiles) -> SimRenderResponse: ...

    def unload(self) -> bool: ...


class _Frames(NamedTuple):
    clean: torch.Tensor
    patched: torch.Tensor
    patch_box: Box
    target_box: Box | None


def _png_data_url(image: Image.Image) -> str:
    buffer = io.BytesIO()
    image.save(buffer, format="PNG", compress_level=3)

    return f"data:image/png;base64,{base64.b64encode(buffer.getvalue()).decode('ascii')}"


def _condition(request: SimRenderRequest, sim: Sim3DConfig) -> Condition:
    """The benchmark's own schedule, pinned to the requested pose and lighting regime."""
    pinned = EvalConfig(
        seed=request.seed,
        distances_m=[request.distance_m],
        azimuths_deg=[request.azimuth_deg],
        elevations_deg=[request.elevation_deg],
        surface_types=[request.surface_type],
    )
    full_world = request.world_scene != "composite_world"
    # The schedule cycles the regimes in order, so one full cycle holds each exactly once.
    schedule = plan_conditions(pinned, sim, len(LIGHTING_REGIMES), full_world)
    condition = schedule[LIGHTING_REGIMES.index(request.lighting)]
    sample = condition.sample.model_copy(update={"world_scene": request.world_scene})

    return condition._replace(sample=sample)


class MitsubaEngine:
    """Lazily loaded simulator, detectors, and COCO index. Not thread-safe: callers serialize."""

    def __init__(
        self,
        settings: ForgeSettings,
        simulator_factory: Callable[..., MitsubaWorldSimulator] = MitsubaWorldSimulator,
        ensemble_factory: Callable[..., YOLOEnsemble] = YOLOEnsemble,
    ) -> None:
        self.settings = settings
        self._simulator_factory = simulator_factory
        self._ensemble_factory = ensemble_factory
        self._simulator: MitsubaWorldSimulator | None = None
        self._dust2: Dust2WorldSimulator | None = None
        self._poster: Dust2PosterSimulator | None = None
        self._ensemble: YOLOEnsemble | None = None
        self._extra_detectors: dict[str, DifferentiableYOLO] = {}
        self._dataset: SceneDataset | None = None

    @property
    def loaded(self) -> bool:
        return (
            self._simulator is not None
            or self._dust2 is not None
            or self._poster is not None
            or self._ensemble is not None
            or bool(self._extra_detectors)
        )

    def unload(self) -> bool:
        was_loaded = self.loaded
        self._simulator = self._dust2 = self._poster = self._ensemble = self._dataset = None
        self._extra_detectors.clear()
        gc.collect()
        if torch.cuda.is_available():
            # Dr.Jit keeps its own CUDA pool, which torch cannot release.
            dr.sync_thread()
            dr.flush_malloc_cache()
            torch.cuda.empty_cache()

        return was_loaded

    def render(self, request: SimRenderRequest, patch: PatchFiles) -> SimRenderResponse:
        try:
            with torch.no_grad():
                return self._render(request, patch)
        except torch.cuda.OutOfMemoryError as error:
            self.unload()
            raise SimUnavailableError(
                "the GPU ran out of memory; stop other GPU jobs and retry"
            ) from error
        except FileNotFoundError as error:
            raise SimUnavailableError(str(error)) from error

    def _resources(self, sim: Sim3DConfig) -> tuple[MitsubaWorldSimulator, YOLOEnsemble]:
        if self._simulator is None or self._simulator.cfg != sim:
            self._simulator = self._simulator_factory(sim, device=self.settings.device)
        if self._ensemble is None:
            self._ensemble = self._ensemble_factory(
                _DETECTORS, weights_dir=self.settings.weights_dir, device=self.settings.device
            )

        return self._simulator, self._ensemble

    def _detector(self, model_name: str, ensemble: YOLOEnsemble) -> DifferentiableYOLO:
        for model in ensemble.models:
            if model.model_name == model_name:
                return model

        if model_name not in self._extra_detectors:
            weight = self.settings.weights_dir / model_name
            self._extra_detectors[model_name] = DifferentiableYOLO(
                str(weight if weight.is_file() else model_name), device=self.settings.device
            )

        return self._extra_detectors[model_name]

    def _dust2_simulator(self, sim: Sim3DConfig) -> Dust2WorldSimulator:
        self._poster = None
        if self._dust2 is None or self._dust2.cfg != sim:
            self._dust2 = Dust2WorldSimulator(sim, device=self.settings.device)

        return self._dust2

    def _poster_simulator(self, sim: Sim3DConfig) -> Dust2PosterSimulator:
        """Holds one Dust II world at a time, since the agent and poster scenes are each large."""
        self._dust2 = None
        if self._poster is None or self._poster.cfg != sim:
            self._poster = Dust2PosterSimulator(sim, device=self.settings.device)

        return self._poster

    def _render(self, request: SimRenderRequest, patch: PatchFiles) -> SimRenderResponse:
        started = time.perf_counter()
        train = patch.train_config
        simulator, ensemble = self._resources(train.sim3d)
        detectors = {model.model_name: model for model in ensemble.models}
        texture = load_patch_tensor(patch.raw_path, train.patch_resolution, self.settings.device)
        condition = _condition(request, train.sim3d)
        if request.world_scene == "composite_world":
            run = _Run(train, simulator, [detectors[name] for name in _DETECTORS])
            frames = self._composite_frames(run, patch, texture, condition, request)
        elif request.staging == "poster":
            frames = self._poster_frames(patch, texture, condition, request)
        elif is_dust2_world(request.world_scene):
            frames = self._dust2_frames(patch, texture, condition, request)
        else:
            frames = self._world_frames(simulator, patch, texture, condition, request.spp)

        detector = self._detector(request.model, ensemble)
        response = self._describe(request, patch, detector, frames)
        response.elapsed_ms = round((time.perf_counter() - started) * 1000, 1)

        return response

    def _dust2_frames(
        self,
        patch: PatchFiles,
        texture: torch.Tensor,
        condition: Condition,
        request: SimRenderRequest,
    ) -> _Frames:
        """Render the real CS2 agent clean in Dust II, then wearing the shirt/vest patch."""
        dust2 = self._dust2_simulator(patch.train_config.sim3d)
        cinema_spp = max(request.spp * 3, 24)
        clean, char_box, _ = dust2.render_character_world(
            None,
            condition.sample,
            character_id=request.character,
            img_size=patch.train_config.img_size,
            calibration=patch.calibration,
            rng=torch.Generator().manual_seed(condition.pixel_seed),
            spp=cinema_spp,
            deterministic_isp=True,
            cinema=True,
            device=self.settings.device,
        )
        patched, _, patch_box = dust2.render_character_world(
            texture,
            condition.sample,
            character_id=request.character,
            img_size=patch.train_config.img_size,
            calibration=patch.calibration,
            rng=torch.Generator().manual_seed(condition.pixel_seed),
            spp=cinema_spp,
            deterministic_isp=True,
            cinema=True,
            device=self.settings.device,
        )

        return _Frames(clean, patched, patch_box, char_box)

    def _poster_frames(
        self,
        patch: PatchFiles,
        texture: torch.Tensor,
        condition: Condition,
        request: SimRenderRequest,
    ) -> _Frames:
        """The FPI benchmark's agent-free Dust II poster, printed gray, then with the patch."""
        sim = patch.train_config.sim3d.model_copy(deep=True)
        sim.printer.profile = _POSTER_PRINTER
        poster = self._poster_simulator(sim)
        sample = condition.sample.model_copy(update={"roll_deg": 0.0})
        mount = _POSTER_MOUNTS[request.mount]
        spp = max(request.spp * 3, 24)
        (clean, poster_box), (patched, _) = (
            poster.render_poster_world(
                surface, sample, mount, img_size=patch.train_config.img_size, spp=spp
            )
            for surface in (None, texture)
        )

        return _Frames(clean, patched, poster_box, None)

    def _world_frames(
        self,
        simulator: MitsubaWorldSimulator,
        patch: PatchFiles,
        texture: torch.Tensor,
        condition: Condition,
        spp: int,
    ) -> _Frames:
        """The same 3D scene with a blank gray board, then with the patch."""
        (clean, _), (patched, patch_box) = (
            simulator.render_full_world(
                surface,
                condition.sample,
                img_size=patch.train_config.img_size,
                calibration=patch.calibration,
                rng=torch.Generator().manual_seed(condition.pixel_seed),
                spp=spp,
            )
            for surface in (torch.full_like(texture, _CONTROL_GRAY), texture)
        )

        return _Frames(clean, patched, patch_box, None)

    def _composite_frames(
        self,
        run: _Run,
        patch: PatchFiles,
        texture: torch.Tensor,
        condition: Condition,
        request: SimRenderRequest,
    ) -> _Frames:
        """A held-out COCO scene, staged exactly as the benchmark stages it."""
        train = run.train
        if self._dataset is None:
            self._dataset = SceneDataset(self.settings.coco_dir)
        if train.mode == "fni":
            scenes = self._dataset.load_fni_samples(
                train.target_class_id, "val", max_samples=_MAX_SCENES
            )
        else:
            scenes = self._dataset.load_fpi_backgrounds(
                train.target_class_id, "val", include_recorded=False, max_samples=_MAX_SCENES
            )
        if not scenes:
            raise SimUnavailableError(
                f"no COCO val scene for {train.target_class_name!r}; check YPF_COCO_DIR"
            )

        bench = Physical3DBenchmark(EvalConfig(seed=request.seed), self.settings, patch.calibration)
        order = np.random.default_rng([request.seed, 7]).permutation(len(scenes))
        # FNI needs a scene whose target is detected before the patch goes on.
        for attempt, index in enumerate(order[:_MAX_SCENE_TRIES]):
            background, placement, target = bench._stage(
                run, scenes[int(index)], condition, attempt
            )
            clean = bench._clean_frame(run, background, condition.pixel_seed)
            if target is None or bench._detected(run, clean, target):
                break

        patched, patch_box = run.simulator.composite_onto_background(
            texture,
            background,
            placement,
            condition.sample,
            calibration=patch.calibration,
            rng=torch.Generator().manual_seed(condition.pixel_seed),
            spp=request.spp,
        )

        return _Frames(clean, patched, patch_box, target)

    def _describe(
        self,
        request: SimRenderRequest,
        patch: PatchFiles,
        detector: DifferentiableYOLO,
        frames: _Frames,
    ) -> SimRenderResponse:
        class_id = patch.train_config.target_class_id
        encoded: dict[str, object] = {}
        shots = (("clean", frames.clean, None), ("patched", frames.patched, frames.patch_box))
        for prefix, frame, patch_box in shots:
            detections = detector.predict_nms(frame)[0]
            image = patch_to_image(frame)
            annotated = draw_detections_rgb(
                np.array(image), detections, patch_box, frames.target_box, class_id
            )
            encoded[f"{prefix}_image_b64"] = _png_data_url(image)
            encoded[f"{prefix}_annotated_b64"] = _png_data_url(Image.fromarray(annotated))
            encoded[f"{prefix}_detections"] = detections

        return SimRenderResponse.model_validate(
            request.model_dump(exclude={"seed"})
            | encoded
            | {
                "elapsed_ms": 0.0,
                "patch_box": list(frames.patch_box),
                "target_box": None if frames.target_box is None else list(frames.target_box),
            }
        )


class SimService:
    """Runs engine work one job at a time on a dedicated GPU thread and unloads it when idle."""

    def __init__(
        self,
        engine: RenderEngine,
        idle_unload_seconds: float,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.engine = engine
        self.idle_unload_seconds = idle_unload_seconds
        self._clock = clock
        self._lock = asyncio.Lock()
        # PyTorch and Dr.Jit keep GPU memory per thread, so every GPU job shares one thread.
        self._gpu_thread = ThreadPoolExecutor(max_workers=1, thread_name_prefix="ypf-gpu")
        self._jobs: set[asyncio.Task] = set()
        self._last_used = clock()

    @property
    def busy(self) -> bool:
        return bool(self._jobs)

    async def render(self, request: SimRenderRequest, patch: PatchFiles) -> SimRenderResponse:
        if len(self._jobs) >= MAX_PENDING_JOBS:
            raise SimQueueFullError(f"{MAX_PENDING_JOBS} renders are already queued; retry shortly")

        return await self._run(partial(self.engine.render, request, patch))

    async def unload(self) -> bool:
        if self.busy:
            raise SimBusyError("a render is running; retry the unload after it finishes")

        return await self._run(self.engine.unload)

    async def unload_if_idle(self) -> bool:
        idle_for = self._clock() - self._last_used
        if self.busy or not self.engine.loaded or idle_for < self.idle_unload_seconds:
            return False

        return await self.unload()

    async def unload_when_idle_forever(self) -> None:
        while True:
            await asyncio.sleep(min(self.idle_unload_seconds, _IDLE_POLL_SECONDS))
            try:
                if await self.unload_if_idle():
                    logger.info("Unloaded the idle simulator")
            except Exception:
                logger.exception("Idle unload failed; retrying at the next poll")

    async def _run[T](self, work: Callable[[], T]) -> T:
        async def locked() -> T:
            async with self._lock:
                try:
                    loop = asyncio.get_running_loop()
                    return await loop.run_in_executor(self._gpu_thread, work)
                finally:
                    self._last_used = self._clock()

        job = asyncio.create_task(locked())
        self._jobs.add(job)
        job.add_done_callback(self._jobs.discard)

        # A cancelled request must not free the lock while its thread still holds the GPU.
        return await asyncio.shield(job)
