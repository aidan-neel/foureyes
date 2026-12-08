import asyncio
import base64
import io
import json
import threading
import time
import zipfile
from pathlib import Path
from typing import Any, cast

import pytest
import torch
from fastapi.testclient import TestClient
from PIL import Image
from pydantic import ValidationError

from yolo_patch_forge.config import ForgeSettings, TrainConfig
from yolo_patch_forge.models.yolo_adapter import Detection
from yolo_patch_forge.web import sim_service
from yolo_patch_forge.web.app import WebSettings, create_app
from yolo_patch_forge.web.sim_service import MitsubaEngine, SimBusyError, SimService

HERO = "suite_v2_hero"
PATCH_ID = f"{HERO}:person_fni_3d_world"


def _png(path: Path, value: int = 128) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (16, 16), (value, value, value)).save(path)


def _report(name: str, tv: float) -> dict:
    metrics = {
        "samples_evaluated": 4,
        "clean_detection_rate": 1.0,
        "patched_detection_rate": 0.5,
        "attack_success_rate": 0.5,
        "mean_clean_conf": 0.8,
        "mean_patched_conf": 0.4,
        "mean_conf_delta": -0.4,
    }
    return {
        "patch_name": name,
        "patch_path": f"runs/x/{name}/patch_raw.png",
        "mode": "fni",
        "target_class_name": "person",
        "target_class_id": 0,
        "tv_loss": tv,
        "nps_loss": 0.2,
        "per_model": {"yolo11n.pt": {"model_name": "yolo11n.pt", **metrics}},
        "by_surface": {},
        "by_distance": {},
        "by_lighting": {},
    }


def _suite(runs: Path, suite: str) -> None:
    for backend in ("2d_eot", "3d_world"):
        name = f"person_fni_{backend}"
        config = TrainConfig(name=name, mode="fni", backend=backend)
        _png(runs / suite / name / "patch_raw.png", 60)
        (runs / suite / name / "train_config.json").write_text(config.model_dump_json())
    _png(runs / suite / "person_fni_3d_world" / "patch_print_ready.png", 200)

    proof = runs / suite / "proof_pack"
    for chart in ("patch_gallery", "person_fni_3d_grid", "person_fni_side_by_side_1"):
        _png(proof / f"{chart}.png")
    comparison = {
        "preset_name": "person_fni",
        "mode": "fni",
        "baseline_2d": _report("person_fni_2d_eot", 0.3),
        "trained_3d": _report("person_fni_3d_world", 0.1),
        "primary_model": "yolo11n.pt",
        "asr_gain_3d_over_2d": 0.0,
        "conf_delta_gain_3d_over_2d": 0.0,
    }
    summary = {
        "seed": 42,
        "train_steps": 450,
        "batch_size": 8,
        "train_models": ["yolo11n.pt"],
        "eval_models": ["yolo11n.pt"],
        "eval_samples": 4,
        "eval_spp": 2,
        "calibration": None,
        "training": [],
        "comparisons": [comparison],
    }
    (proof / "suite_summary.json").write_text(json.dumps(summary))


def _scene(split: str, label: str, mode: str | None) -> str:
    adversarial = label == "adversarial_patch"
    return json.dumps(
        {
            "sample_id": f"{split}_{label}",
            "split": split,
            "is_adversarial": adversarial,
            "label": label,
            "patch_id": None,
            "attack_mode": mode,
            "target_class_name": "person" if adversarial else None,
            "source_scene_id": "coco:1",
            "world_scene": "composite_world",
            "surface_type": None,
            "lighting": "indoor",
            "distance_m": 2.0,
            "azimuth_deg": 0.0,
            "elevation_deg": 0.0,
            "image_path": f"images/{split}/a.png",
            "clean_path": None,
            "mask_path": None,
            "patch_box_xyxy": None,
            "patch_area_frac": 0.0,
            "clean_target_dets": 0,
            "patched_target_dets": 0,
            "attack_succeeded": None,
        }
    )


def _dataset(root: Path) -> None:
    manifest = {
        "dataset_name": "tiny",
        "version": "1.0.0",
        "created_at": "2026-01-01T00:00:00+00:00",
        "patch_count": 0,
        "benign_texture_count": 0,
        "scene_counts": {"train/adversarial_patch": 1},
        "split_disjoint_verified": True,
        "patches": [],
    }
    _png(root / "images" / "train" / "a.png")
    (root / "manifest.json").write_text(json.dumps(manifest))
    (root / "scenes_train.jsonl").write_text(
        _scene("train", "adversarial_patch", "fni") + "\n" + _scene("train", "clean_scene", None)
    )
    (root / "scenes_val.jsonl").write_text(_scene("val", "clean_scene", None))
    (root / "scenes_test.jsonl").write_text("")


def _coco(root: Path) -> None:
    _png(root / "images" / "5.jpg")
    instances = {
        "images": [{"id": 5, "file_name": "5.jpg", "width": 100, "height": 100}],
        "annotations": [{"image_id": 5, "category_id": 1, "bbox": [20, 20, 60, 60]}],
        "categories": [{"id": 1, "name": "person"}],
    }
    with zipfile.ZipFile(root / "annotations_trainval2017.zip", "w") as archive:
        archive.writestr("annotations/instances_val2017.json", json.dumps(instances))


class FakeSimulator:
    calls: list = []

    def __init__(self, cfg, device):
        self.cfg = cfg

    def render_full_world(self, patch, sample, img_size, **kwargs):
        FakeSimulator.calls.append(sample)
        return torch.full((1, 3, img_size, img_size), float(patch.mean())), (10.0, 10.0, 90.0, 90.0)

    def composite_onto_background(self, patch, background, box, sample, **kwargs):
        FakeSimulator.calls.append(sample)
        return background.clone(), box


class FakeDetector:
    def __init__(self, name):
        self.model_name = name

    def predict_nms(self, images, conf_threshold=0.25, iou_threshold=0.45):
        box = {"x1": 200.0, "y1": 200.0, "x2": 440.0, "y2": 440.0}
        return [[Detection(**box, confidence=0.9, class_id=0, class_name=self.model_name)]]


class FakeEnsemble:
    def __init__(self, names, weights_dir, device):
        self.models = [FakeDetector(name) for name in names]


@pytest.fixture(autouse=True)
def _hermetic(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    gpu = sim_service.GpuInfo(True, "Fake GPU", 100, 1000)
    monkeypatch.setattr("yolo_patch_forge.web.app.read_gpu_info", lambda: gpu)
    FakeSimulator.calls = []


@pytest.fixture
def web(tmp_path: Path) -> WebSettings:
    runs = tmp_path / "runs"
    for suite in ("suite_final", HERO):
        _suite(runs, suite)
    (runs / "hillclimb").mkdir()
    (runs / "hillclimb" / "decision.tsv").write_text(
        "round\tsubsystem\tverdict\tnote\n1b\tlosses\tkept\n"
    )
    (runs / HERO / "weights.pt").write_bytes(b"secret")
    (tmp_path / "pyproject.toml").write_text("secret")
    (runs / HERO / "escape.json").symlink_to(tmp_path / "pyproject.toml")
    _dataset(tmp_path / "dataset")
    _coco(tmp_path / "coco")
    dist = tmp_path / "dist"
    (dist / "assets").mkdir(parents=True)
    (dist / "index.html").write_text("<main>spa</main>")
    (dist / "assets" / "app.js").write_text("console.log(1)")

    return WebSettings(web_dataset_dir=tmp_path / "dataset", web_dist_dir=dist)


@pytest.fixture
def client(web: WebSettings, tmp_path: Path):
    forge = ForgeSettings(runs_dir=tmp_path / "runs", coco_dir=tmp_path / "coco", device="cpu")
    engine = MitsubaEngine(forge, cast(Any, FakeSimulator), cast(Any, FakeEnsemble))
    with TestClient(create_app(web, forge, engine)) as test_client:
        yield test_client


def test_healthz_reports_gpu_and_idle_simulator(client):
    assert client.get("/healthz").json() == {
        "status": "ok",
        "gpu_available": True,
        "gpu_name": "Fake GPU",
        "vram_used_mb": 100,
        "vram_total_mb": 1000,
        "sim_loaded": False,
        "busy": False,
    }


def test_gpu_info_falls_back_to_cpu_without_nvidia_smi_or_cuda(monkeypatch):
    def missing(*args, **kwargs):
        raise FileNotFoundError("nvidia-smi")

    monkeypatch.setattr(sim_service.subprocess, "run", missing)

    assert sim_service.read_gpu_info() == (False, "cpu", 0, 0)


def test_patches_lists_hero_suite_first_with_scores_and_links(client):
    patches = client.get("/api/patches").json()["patches"]

    assert [p["suite_label"] for p in patches[::2]] == [
        "v2 Hero (Ensemble + Pyramid)",
        "v1 Baseline",
    ]
    baseline, trained = patches[0], patches[1]
    assert trained["id"] == PATCH_ID
    assert trained["printability"] == 86.0
    assert trained["asr_yolo11n"] == 0.5 and trained["asr_yolov8n"] is None
    assert trained["grid_url"].endswith("person_fni_3d_grid.png")
    assert len(trained["side_by_side_urls"]) == 1 and trained["full_world_grid_url"] is None
    assert baseline["side_by_side_urls"] == [] and not baseline["has_print_ready"]
    assert client.get(trained["grid_url"]).status_code == 200


def test_print_download_is_an_attachment_and_falls_back_to_raw(client):
    printed = client.get(f"/api/patches/{PATCH_ID}/print")
    fallback = client.get(f"/api/patches/{HERO}:person_fni_2d_eot/print")
    raw = client.get(f"/api/patches/{HERO}:person_fni_2d_eot/raw")

    assert printed.headers["content-disposition"] == (
        'attachment; filename="person_fni_3d_world_print_ready.png"'
    )
    assert fallback.content == raw.content != printed.content
    assert client.get("/api/patches/nope:missing/print").status_code == 404
    assert client.get("/api/patches/nope:missing/raw").status_code == 404


@pytest.mark.parametrize(
    "url",
    [
        f"/api/artifacts/{HERO}/%2E%2E%2F%2E%2E%2Fpyproject.toml",
        f"/api/artifacts/{HERO}/../../pyproject.toml",
        "/api/artifacts/%2E%2E/pyproject.toml",
        f"/api/artifacts/{HERO}/%2Fetc%2Fpasswd",
        f"/api/artifacts/{HERO}/escape.json",
        f"/api/artifacts/{HERO}/weights.pt",
        "/api/dataset/file/%2E%2E%2Fpyproject.toml",
        "/api/dataset/file/../pyproject.toml",
        "/%2E%2E%2Fpyproject.toml",
        "/api/dataset/file/" + "a" * 300 + ".png",
    ],
)
def test_file_routes_reject_escapes_and_unlisted_types(client, url):
    response = client.get(url)

    assert response.status_code in (400, 404) or "spa" in response.text
    assert "secret" not in response.text


def test_benchmarks_reports_existing_charts_and_hillclimb_rows(client):
    body = client.get("/api/benchmarks").json()

    assert list(body["suites"][0]["charts"]) == ["gallery"]
    assert body["suites"][0]["comparisons"][0]["preset_name"] == "person_fni"
    assert body["hillclimb_log"][0]["round"] == "1b"
    assert body["hillclimb_log"][0]["note"] == ""


def test_dataset_filters_pages_and_serves_files(client):
    everything = client.get("/api/dataset", params={"page_size": 500}).json()
    filtered = client.get(
        "/api/dataset", params={"split": "train", "mode": "fni", "target_class": "person"}
    ).json()

    assert everything["available"] and everything["total"] == 3
    assert everything["page_size"] == 60
    assert [item["sample_id"] for item in filtered["items"]] == ["train_adversarial_patch"]
    assert filtered["items"][0]["clean_url"] is None
    assert client.get(filtered["items"][0]["image_url"]).headers["content-type"] == "image/png"
    assert client.get("/api/dataset", params={"split": "bogus"}).status_code == 422


def test_dataset_is_unavailable_when_files_are_missing(client, web):
    (web.web_dataset_dir / "manifest.json").unlink()

    body = client.get("/api/dataset").json()

    assert body["available"] is False and body["items"] == []


def test_spa_serves_assets_and_index_but_never_masks_api_404s(client):
    assert client.get("/assets/app.js").text == "console.log(1)"
    assert "spa" in client.get("/gallery/anything").text
    assert client.get("/api/unknown").status_code == 404
    assert client.get("/healthz/extra").status_code == 404


def _decode(data_url: str) -> Image.Image:
    prefix, payload = data_url.split(",", 1)
    assert prefix == "data:image/png;base64"

    return Image.open(io.BytesIO(base64.b64decode(payload)))


def test_full_world_render_uses_benchmark_lighting_and_loads_once(client):
    request = {"patch_id": PATCH_ID, "lighting": "oblique_shadow", "model": "yolov8n.pt"}

    body = client.post("/api/sim/render", json=request).json()

    sample = FakeSimulator.calls[-1]
    assert (sample.sun_irradiance, sample.ambient_radiance) == (3.2, 0.35)
    assert (sample.color_temp_kelvin, sample.sun_elevation_deg) == (5000.0, 28.0)
    assert sample.has_occluder_shadow and sample.sun_azimuth_deg == 15.0 - 55.0
    assert sample.world_scene == "outdoor_street" and sample.surface_type == "cloth_fold"
    assert body["target_box"] is None
    assert body["patched_detections"][0]["class_name"] == "yolov8n.pt"
    assert _decode(body["clean_image_b64"]).getpixel((0, 0)) == (128, 128, 128)
    assert _decode(body["patched_image_b64"]).getpixel((0, 0)) == (60, 60, 60)
    assert _decode(body["patched_annotated_b64"]).size == (640, 640)
    assert client.get("/healthz").json()["sim_loaded"] is True
    assert client.post("/api/sim/unload").json() == {"unloaded": True}
    assert client.post("/api/sim/unload").json() == {"unloaded": False}


def test_composite_render_stages_a_val_scene_deterministically(client):
    request = {"patch_id": PATCH_ID, "world_scene": "composite_world", "seed": 7}

    first = client.post("/api/sim/render", json=request).json()
    again = client.post("/api/sim/render", json=request).json()

    assert FakeSimulator.calls[-1].world_scene == "composite_world"
    assert first["target_box"] is not None and len(first["patch_box"]) == 4
    assert first["patch_box"] == again["patch_box"]
    assert first["clean_image_b64"] == again["clean_image_b64"]


@pytest.mark.parametrize(
    ("override", "status"),
    [({"spp": 17}, 422), ({"distance_m": 0.1}, 422), ({"patch_id": "x:y"}, 404)],
)
def test_render_rejects_out_of_range_and_unknown_requests(client, override, status):
    response = client.post("/api/sim/render", json={"patch_id": PATCH_ID} | override)

    assert response.status_code == status


class SlowEngine:
    def __init__(self):
        self.loaded = True
        self.active = self.peak = 0
        self.release = threading.Event()

    def render(self, request, patch):
        self.active += 1
        self.peak = max(self.peak, self.active)
        self.release.wait(2)
        time.sleep(0.01)
        self.active -= 1
        return request

    def unload(self):
        was_loaded, self.loaded = self.loaded, False
        return was_loaded


def test_renders_are_serialized_and_block_unload_even_after_cancellation():
    async def scenario():
        engine = SlowEngine()
        service = SimService(engine, idle_unload_seconds=60)
        render = cast(Any, service.render)
        first = asyncio.create_task(render("a", None))
        second = asyncio.create_task(render("b", None))
        await asyncio.sleep(0.05)
        first.cancel()
        await asyncio.sleep(0.05)
        assert service.busy
        with pytest.raises(SimBusyError):
            await service.unload()

        engine.release.set()
        assert await second == "b"
        assert engine.peak == 1

    asyncio.run(scenario())


def test_idle_unload_waits_for_the_configured_quiet_period():
    async def scenario():
        now = [0.0]
        service = SimService(SlowEngine(), idle_unload_seconds=300, clock=lambda: now[0])
        now[0] = 299.0
        assert not await service.unload_if_idle()
        now[0] = 300.0
        assert await service.unload_if_idle()
        assert not service.engine.loaded

    asyncio.run(scenario())


def test_web_settings_default_to_loopback_and_refuse_public_binds():
    assert (WebSettings().web_host, WebSettings().web_port) == ("127.0.0.1", 8097)
    with pytest.raises(ValidationError):
        WebSettings(web_host="0.0.0.0")
