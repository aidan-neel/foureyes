"""One-job-at-a-time GPU queue with a per-job timeout and idle unload, plus VRAM readout."""

from __future__ import annotations

import asyncio
import logging
import subprocess
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from typing import NamedTuple, Protocol

import torch

logger = logging.getLogger(__name__)

MAX_PENDING_JOBS = 4
_IDLE_POLL_SECONDS = 5.0


class BusyError(RuntimeError):
    """The GPU is rendering, so its models cannot be released."""


class QueueFullError(RuntimeError):
    """Too many renders are already waiting for the GPU."""


class UnavailableError(RuntimeError):
    """The renderer lacks GPU memory or a file it needs."""


class RenderTimeoutError(RuntimeError):
    """A render ran past its time budget."""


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


class Engine(Protocol):
    @property
    def loaded(self) -> bool: ...

    def unload(self) -> bool: ...


class GpuQueue:
    """Runs engine work one job at a time on a dedicated thread and unloads it when idle."""

    def __init__(
        self,
        engine: Engine,
        idle_unload_seconds: float,
        timeout_seconds: float,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.engine = engine
        self.idle_unload_seconds = idle_unload_seconds
        self.timeout_seconds = timeout_seconds
        self._clock = clock
        self._lock = asyncio.Lock()
        # PyTorch keeps GPU memory per thread, so every GPU job shares one thread.
        self._gpu_thread = ThreadPoolExecutor(max_workers=1, thread_name_prefix="ypf-gpu")
        self._jobs: set[asyncio.Task] = set()
        self._last_used = clock()

    @property
    def busy(self) -> bool:
        return bool(self._jobs)

    async def submit[T](self, work: Callable[[], T]) -> T:
        """Queue `work`, failing fast when the queue is full or the job overruns its budget."""
        if len(self._jobs) >= MAX_PENDING_JOBS:
            raise QueueFullError(f"{MAX_PENDING_JOBS} renders are already queued; retry shortly")

        try:
            return await asyncio.wait_for(self._run(work), self.timeout_seconds)
        except TimeoutError as error:
            raise RenderTimeoutError(
                f"the render did not finish within {self.timeout_seconds:g} s; the GPU may be "
                "busy with training, so retry later or use a smaller photo"
            ) from error

    async def unload(self) -> bool:
        if self.busy:
            raise BusyError("a render is running; retry the unload after it finishes")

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
                    logger.info("Unloaded the idle patch tester models")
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

        # A cancelled or timed-out request must not free the lock while its thread holds the GPU.
        return await asyncio.shield(job)
