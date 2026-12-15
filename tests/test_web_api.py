import asyncio
import threading
import time
from pathlib import Path

import pytest
import torch
from fastapi.testclient import TestClient
from PIL import Image
from pydantic import ValidationError

from yolo_patch_forge.config import ForgeSettings
from yolo_patch_forge.web import gpu
from yolo_patch_forge.web.app import WebSettings, create_app
from yolo_patch_forge.web.gpu import BusyError, GpuQueue, RenderTimeoutError

SUITE = "defense_v2"


class IdleBackend:
    loaded = False

    def unload(self) -> bool:
        return False


@pytest.fixture(autouse=True)
def _hermetic(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    info = gpu.GpuInfo(True, "Fake GPU", 100, 1000)
    monkeypatch.setattr("yolo_patch_forge.web.app.read_gpu_info", lambda: info)


@pytest.fixture
def client(tmp_path: Path):
    runs = tmp_path / "runs"
    (runs / SUITE).mkdir(parents=True)
    Image.new("RGB", (8, 8)).save(runs / SUITE / "chart.png")
    (runs / SUITE / "pack.zip").write_bytes(b"PK\x05\x06" + b"\x00" * 18)
    (runs / SUITE / "weights.pt").write_bytes(b"secret")
    (tmp_path / "pyproject.toml").write_text("secret")
    (runs / SUITE / "escape.json").symlink_to(tmp_path / "pyproject.toml")
    dist = tmp_path / "dist"
    (dist / "assets").mkdir(parents=True)
    (dist / "index.html").write_text("<main>spa</main>")
    (dist / "assets" / "app.js").write_text("console.log(1)")
    web = WebSettings(
        web_dist_dir=dist, tester_cache_dir=tmp_path / "cache", patch_dataset_dir=tmp_path / "v1"
    )
    forge = ForgeSettings(runs_dir=runs, coco_dir=tmp_path / "coco", device="cpu")

    with TestClient(create_app(web, forge, IdleBackend())) as test_client:
        yield test_client


def test_healthz_reports_gpu_and_idle_models(client):
    assert client.get("/healthz").json() == {
        "status": "ok",
        "gpu_available": True,
        "gpu_name": "Fake GPU",
        "vram_used_mb": 100,
        "vram_total_mb": 1000,
        "models_loaded": False,
        "busy": False,
    }


def test_gpu_info_falls_back_to_cpu_without_nvidia_smi_or_cuda(monkeypatch):
    def missing(*args, **kwargs):
        raise FileNotFoundError("nvidia-smi")

    monkeypatch.setattr(gpu.subprocess, "run", missing)

    assert gpu.read_gpu_info() == (False, "cpu", 0, 0)


@pytest.mark.parametrize(
    "url",
    [
        f"/api/artifacts/{SUITE}/%2E%2E%2F%2E%2E%2Fpyproject.toml",
        f"/api/artifacts/{SUITE}/../../pyproject.toml",
        "/api/artifacts/%2E%2E/pyproject.toml",
        f"/api/artifacts/{SUITE}/%2Fetc%2Fpasswd",
        f"/api/artifacts/{SUITE}/escape.json",
        f"/api/artifacts/{SUITE}/weights.pt",
        f"/api/artifacts/{SUITE}/" + "a" * 300 + ".png",
        "/%2E%2E%2Fpyproject.toml",
    ],
)
def test_file_routes_reject_escapes_and_unlisted_types(client, url):
    response = client.get(url)

    assert response.status_code in (400, 404) or "spa" in response.text
    assert "secret" not in response.text


def test_artifacts_serve_listed_types(client):
    assert client.get(f"/api/artifacts/{SUITE}/chart.png").headers["content-type"] == "image/png"
    zip_resp = client.get(f"/api/artifacts/{SUITE}/pack.zip")
    assert zip_resp.status_code == 200
    assert zip_resp.headers["content-type"] == "application/zip"


@pytest.mark.parametrize(
    "url", ["/api/sim/render", "/api/patches", "/api/benchmarks", "/api/dataset", "/api/fpi"]
)
def test_removed_legacy_routes_answer_404(client, url):
    assert client.get(url).status_code == 404


def test_spa_serves_assets_and_index_but_never_masks_api_404s(client):
    assert client.get("/assets/app.js").text == "console.log(1)"
    assert "spa" in client.get("/photoreal/anything").text
    assert client.get("/api/unknown").status_code == 404
    assert client.get("/healthz/extra").status_code == 404


class SlowEngine:
    def __init__(self):
        self.loaded = True
        self.active = self.peak = 0
        self.release = threading.Event()

    def work(self, value):
        self.active += 1
        self.peak = max(self.peak, self.active)
        self.release.wait(2)
        time.sleep(0.01)
        self.active -= 1
        return value

    def unload(self):
        was_loaded, self.loaded = self.loaded, False
        return was_loaded


def test_jobs_are_serialized_and_block_unload_even_after_cancellation():
    async def scenario():
        engine = SlowEngine()
        queue = GpuQueue(engine, idle_unload_seconds=60, timeout_seconds=10)
        first = asyncio.create_task(queue.submit(lambda: engine.work("a")))
        second = asyncio.create_task(queue.submit(lambda: engine.work("b")))
        await asyncio.sleep(0.05)
        first.cancel()
        await asyncio.sleep(0.05)
        assert queue.busy
        with pytest.raises(BusyError):
            await queue.unload()

        engine.release.set()
        assert await second == "b"
        assert engine.peak == 1

    asyncio.run(scenario())


def test_a_job_over_its_budget_fails_with_a_timeout_that_says_what_to_do():
    async def scenario():
        engine = SlowEngine()
        queue = GpuQueue(engine, idle_unload_seconds=60, timeout_seconds=0.05)
        with pytest.raises(RenderTimeoutError, match="retry later"):
            await queue.submit(lambda: engine.work("slow"))
        engine.release.set()

    asyncio.run(scenario())


def test_idle_unload_waits_for_the_configured_quiet_period():
    async def scenario():
        now = [0.0]
        queue = GpuQueue(SlowEngine(), 300, 10, clock=lambda: now[0])
        now[0] = 299.0
        assert not await queue.unload_if_idle()
        now[0] = 300.0
        assert await queue.unload_if_idle()
        assert not queue.engine.loaded

    asyncio.run(scenario())


def test_web_settings_default_to_loopback_and_refuse_public_binds():
    assert (WebSettings().web_host, WebSettings().web_port) == ("127.0.0.1", 8097)
    with pytest.raises(ValidationError):
        WebSettings(web_host="0.0.0.0")
