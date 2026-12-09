import json
from pathlib import Path
from typing import Any, cast

import pytest
import torch
from fastapi.testclient import TestClient
from PIL import Image

from yolo_patch_forge.config import ForgeSettings, TrainConfig
from yolo_patch_forge.models.yolo_adapter import Detection
from yolo_patch_forge.web import sim_service
from yolo_patch_forge.web.app import WebSettings, create_app
from yolo_patch_forge.web.sim_service import MitsubaEngine

SUITE = "suite_v2_hero"
PATCH = "person_fpi_3d_world"
PATCH_ID = f"{SUITE}:{PATCH}"


def _png(path: Path, value: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (16, 16), (value, value, value)).save(path)


def _report(name: str) -> dict:
    metrics = {
        "model_name": "yolo11n.pt",
        "samples_evaluated": 4,
        "clean_detection_rate": 0.0,
        "patched_detection_rate": 1.0,
        "attack_success_rate": 1.0,
        "mean_clean_conf": 0.0,
        "mean_patched_conf": 0.9,
        "mean_conf_delta": 0.9,
    }
    return {
        "patch_name": name,
        "patch_path": f"runs/{SUITE}/{name}/patch_raw.png",
        "mode": "fpi",
        "target_class_name": "person",
        "target_class_id": 0,
        "tv_loss": 0.1,
        "nps_loss": 0.2,
        "per_model": {"yolo11n.pt": metrics},
        "by_surface": {},
        "by_distance": {},
        "by_lighting": {},
    }


def _bench(patch: str, hit: float) -> str:
    models = ("yolo11n.pt", "yolov8n.pt", "yolo11m.pt")
    return json.dumps(
        {
            "patch": patch,
            "class_id": 0,
            "scenes": 30,
            "spp": 32,
            "elapsed_s": 1.0,
            "primary_hit_rate_trained": hit,
            "hit_rate": dict.fromkeys(models, hit),
            "control_hit_rate": dict.fromkeys(models, 0.0),
            "gray_scene_any_target_rate": dict.fromkeys(models, 0.0),
            "mean_on_poster_conf": dict.fromkeys(models, 0.8),
            "per_callout_hits": {},
            "per_mount_hits": {"easel_flat": dict.fromkeys(models, 10)},
            "tv_loss": 0.06,
            "nps_loss": 0.15,
            "sample_misses": [],
        }
    )


@pytest.fixture
def runs(tmp_path: Path) -> Path:
    runs = tmp_path / "runs"
    for backend in ("2d_eot", "3d_world"):
        name = f"person_fpi_{backend}"
        config = TrainConfig(name=name, mode="fpi", backend=backend)
        _png(runs / SUITE / name / "patch_raw.png", 90)
        (runs / SUITE / name / "train_config.json").write_text(config.model_dump_json())
    (runs / SUITE / PATCH / "patch_print_sheet_letter_4x4.pdf").write_bytes(b"%PDF-1.4")

    comparison = {
        "preset_name": "person_fpi",
        "mode": "fpi",
        "baseline_2d": _report("person_fpi_2d_eot"),
        "trained_3d": _report(PATCH),
        "primary_model": "yolo11n.pt",
        "asr_gain_3d_over_2d": 0.0,
        "conf_delta_gain_3d_over_2d": 0.0,
    }
    summary = {
        "seed": 1,
        "train_steps": 1,
        "batch_size": 1,
        "train_models": ["yolo11n.pt"],
        "eval_models": ["yolo11n.pt"],
        "eval_samples": 4,
        "eval_spp": 2,
        "calibration": None,
        "training": [],
        "comparisons": [comparison],
    }
    (runs / SUITE / "proof_pack").mkdir()
    (runs / SUITE / "proof_pack" / "suite_summary.json").write_text(json.dumps(summary))

    evals = runs / "fpi" / "evals"
    evals.mkdir(parents=True)
    raw = f"runs/{SUITE}/{PATCH}/patch_raw.png"
    (evals / "r0_hero_far.json").write_text(_bench(raw, 0.9))
    (evals / "r0_hero_near.json").write_text(_bench(raw, 1.0))
    (evals / "gray_near.json").write_text(_bench("gray_control", 0.0))
    (evals / "notes.json").write_text(json.dumps({"patch": raw}))

    return runs


class FakePoster:
    instances: list["FakePoster"] = []

    def __init__(self, cfg, device):
        self.cfg = cfg
        self.calls: list[tuple] = []
        FakePoster.instances.append(self)

    def render_poster_world(self, patch, sample, mount, *, img_size, spp):
        self.calls.append((patch is None, sample, mount.name, spp))
        value = 0.5 if patch is None else float(patch.mean())
        return torch.full((1, 3, img_size, img_size), value), (100.0, 100.0, 300.0, 300.0)


class FakeDetector:
    def __init__(self, name):
        self.model_name = name

    def predict_nms(self, images, conf_threshold=0.25, iou_threshold=0.45):
        box = {"x1": 150.0, "y1": 150.0, "x2": 250.0, "y2": 250.0}
        return [[Detection(**box, confidence=0.8, class_id=0, class_name="person")]]


class FakeEnsemble:
    def __init__(self, names, weights_dir, device):
        self.models = [FakeDetector(name) for name in names]


@pytest.fixture
def client(runs: Path, tmp_path: Path, monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(sim_service, "Dust2PosterSimulator", FakePoster)
    FakePoster.instances = []
    forge = ForgeSettings(runs_dir=runs, device="cpu")
    engine = MitsubaEngine(forge, cast(Any, FakePoster), cast(Any, FakeEnsemble))
    web = WebSettings(web_dataset_dir=tmp_path / "dataset", web_dist_dir=tmp_path / "dist")
    with TestClient(create_app(web, forge, engine)) as test_client:
        yield test_client


def test_fpi_patch_carries_near_then_far_poster_bench_and_print_sheets(client):
    patches = {p["id"]: p for p in client.get("/api/patches").json()["patches"]}

    trained = patches[PATCH_ID]
    assert trained["mode"] == "fpi" and trained["target_class"] == "person"
    assert [bench["range"] for bench in trained["fpi_bench"]] == ["near", "far"]
    near = trained["fpi_bench"][0]
    assert near["hit_rate"]["yolo11m.pt"] == 1.0 and near["control_hit_rate"]["yolo11n.pt"] == 0.0
    assert near["per_mount_hits"]["easel_flat"]["yolov8n.pt"] == 10
    assert client.get(near["json_url"]).json()["scenes"] == 30
    assert patches[f"{SUITE}:person_fpi_2d_eot"]["fpi_bench"] == []
    assert patches[f"{SUITE}:person_fpi_2d_eot"]["print_sheet_urls"] == []
    sheet = trained["print_sheet_urls"][0]
    assert sheet.endswith("patch_print_sheet_letter_4x4.pdf")
    assert client.get(sheet).content == b"%PDF-1.4"


def test_poster_render_uses_gray_control_then_patch_on_the_chosen_mount(client):
    request = {
        "patch_id": PATCH_ID,
        "world_scene": "dust2_catwalk",
        "staging": "poster",
        "mount": "wall_lean",
        "spp": 4,
    }

    body = client.post("/api/sim/render", json=request).json()

    poster = FakePoster.instances[-1]
    assert poster.cfg.printer.profile == "epson_enhanced_matte"
    assert [(gray, mount, spp) for gray, _, mount, spp in poster.calls] == [
        (True, "wall_lean", 24),
        (False, "wall_lean", 24),
    ]
    assert poster.calls[0][1].world_scene == "dust2_catwalk"
    assert poster.calls[0][1].roll_deg == 0.0
    assert body["staging"] == "poster" and body["mount"] == "wall_lean"
    assert body["patch_box"] == [100.0, 100.0, 300.0, 300.0] and body["target_box"] is None
    assert client.post("/api/sim/unload").json() == {"unloaded": True}


def test_poster_staging_outside_dust2_is_rejected(client):
    request = {"patch_id": PATCH_ID, "world_scene": "outdoor_street", "staging": "poster"}

    response = client.post("/api/sim/render", json=request)

    assert response.status_code == 422
    assert "Dust II" in response.text
