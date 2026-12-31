import io
import json
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient
from PIL import Image

from yolo_patch_forge.config import ForgeSettings
from yolo_patch_forge.models.yolo_adapter import Detection
from yolo_patch_forge.web.app import WebSettings, create_app
from yolo_patch_forge.web.defense_live import LiveDefenseEngine
from yolo_patch_forge.web.defense_live_render import LiveDetection, LiveModels, diff_detections
from yolo_patch_forge.web.defense_live_rtsp import (
    RtspStreamManager,
    redact_rtsp_url,
    validate_rtsp_url,
)
from yolo_patch_forge.web.gpu import UnavailableError


def _jpeg() -> bytes:
    image = Image.frombytes("RGB", (96, 64), bytes(range(256)) * 72)
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=90)
    return buffer.getvalue()


class FakeSegmenter:
    def __init__(self, score: float, zone: tuple | None = None) -> None:
        self.score = score
        self.config = SimpleNamespace(cascade_gray_zone=zone)
        self.cascade_secondary_calls = 0

    def __call__(self, images: torch.Tensor):
        self.cascade_secondary_calls += 1
        batch, _, height, width = images.shape
        probs = torch.full((batch, 1, height, width), 0.05)
        probs[:, :, 200:320, 200:360] = 0.9
        logits = torch.logit(probs.clamp(1e-4, 1 - 1e-4))
        return probs, logits, torch.full((batch,), self.score)


class FakeYolo:
    def detect(self, _rgb):
        box = dict(x1=100, y1=120, x2=220, y2=360, confidence=0.9, class_id=0, class_name="cat")
        return [Detection(**box)]


def _fake_models() -> LiveModels:
    cascade = FakeSegmenter(0.0, (None, 4.0))
    return LiveModels(cascade=cascade, fast=FakeSegmenter(0.0), yolo=FakeYolo())


class IdleBackend:
    loaded = False

    def unload(self) -> bool:
        return False


def _settings(tmp_path: Path):
    runs, weights = tmp_path / "runs", tmp_path / "weights"
    forge = ForgeSettings(
        runs_dir=runs, weights_dir=weights, coco_dir=tmp_path / "coco", device="cpu"
    )
    web = WebSettings(
        web_dist_dir=tmp_path / "dist",
        tester_cache_dir=tmp_path / "cache",
        patch_dataset_dir=tmp_path / "v1",
    )
    return web, forge


@pytest.fixture
def setup(tmp_path: Path):
    runs, weights = tmp_path / "runs", tmp_path / "weights"
    _write_version_frozen(runs, weights, "v3")
    loads: list[str] = []

    def loader(config, _weights_dir, device):
        loads.append(device)
        return _fake_models()

    engine = LiveDefenseEngine(runs, weights, device="cpu", loader=loader)
    web, forge = _settings(tmp_path)
    with TestClient(create_app(web, forge, IdleBackend(), engine)) as client:
        yield client, loads


def _frame(c: TestClient, q: str = "", data: bytes | None = None, mime: str = "image/jpeg"):
    return c.post(
        f"/api/defense/live/frame{q}", content=data or _jpeg(), headers={"Content-Type": mime}
    )


def test_live_status_ready_reports_frozen_thresholds_and_defaults(setup):
    client, loads = setup
    body = client.get("/api/defense/live/status").json()

    assert body["ready"] is True and body["error"] is None
    assert body["thr_at_1"] == pytest.approx(0.4)
    assert body["thr_at_5"] == pytest.approx(-2.0)
    assert body["default_gate"] == "recall" and body["default_fill"] == "gray"
    assert body["default_dilation_px"] == 12 and body["default_pixel_threshold"] == 0.15
    assert body["models_loaded"] is False and body["device"] == "cpu"
    assert loads == []


def test_live_status_missing_frozen_is_not_ready_and_frame_is_503(tmp_path: Path):
    engine = LiveDefenseEngine(tmp_path / "runs", tmp_path / "weights", device="cpu")
    web, forge = _settings(tmp_path)
    with TestClient(create_app(web, forge, IdleBackend(), engine)) as client:
        status = client.get("/api/defense/live/status").json()
        response = _frame(client)

    assert status["ready"] is False and "missing frozen operating points" in status["error"]
    assert response.status_code == 503


def test_live_frame_recall_flags_and_applies_gray_and_svd80(setup):
    client, loads = setup
    gray = _frame(client, "?fill=gray").json()
    svd = _frame(client, "?fill=svd80").json()
    plain = _frame(client, "?fill=gray&draw_boxes=false").json()

    assert len(loads) == 1
    assert plain["before_detections"] == gray["before_detections"]
    assert plain["before_jpeg_b64"] != gray["before_jpeg_b64"]
    assert plain["after_jpeg_b64"] != gray["after_jpeg_b64"]
    assert gray["flagged"] is True and gray["mode"] == "cascade"
    assert gray["threshold"] == pytest.approx(-2.0) and gray["gate"] == "recall"
    assert gray["fill"] == "gray" and gray["mask_pixels"] > 0 and 0 < gray["mask_frac"] < 1
    assert gray["latency_ms"] >= 0
    for key in ("before_jpeg_b64", "heatmap_jpeg_b64", "after_jpeg_b64"):
        assert gray[key].startswith("data:image/jpeg;base64,") and len(gray[key]) > 100
    assert len(gray["before_detections"]) == 1
    assert gray["before_detections"][0]["class_name"] == "cat"
    assert len(gray["after_detections"]) == 1
    assert svd["flagged"] is True and svd["fill"] == "svd80"
    assert svd["after_jpeg_b64"] != gray["after_jpeg_b64"]


def test_live_strict_gate_clears_mid_score_and_fast_mode_skips_yolo(setup):
    client, _ = setup
    strict = _frame(client, "?gate=strict&fill=telea").json()
    fast = _frame(
        client, "?mode=fast&run_yolo=false&fill=blur&dilation_px=0&pixel_threshold=0.2"
    ).json()

    assert strict["flagged"] is False and strict["threshold"] == pytest.approx(0.4)
    assert strict["pixel_threshold"] == 0.15 and strict["mask_pixels"] == 0
    for body in (strict, fast):
        assert body["rescued_detections"] == body["suppressed_detections"] == []
    assert strict["cascade_used_secondary"] is True and fast["cascade_used_secondary"] is None
    assert fast["mode"] == "fast" and fast["flagged"] is True
    assert fast["dilation_px"] == 0 and fast["pixel_threshold"] == pytest.approx(0.2)
    assert fast["before_detections"] == [] and fast["after_detections"] == []


@pytest.mark.parametrize(
    ("query", "data", "mime", "status"),
    [
        ("?fill=median", None, "image/jpeg", 422),
        ("?gate=loose", None, "image/jpeg", 422),
        ("?mode=turbo", None, "image/jpeg", 422),
        ("?pixel_threshold=1.5", None, "image/jpeg", 422),
        ("?dilation_px=-1", None, "image/jpeg", 422),
        ("", b"GIF89a", "image/gif", 415),
        ("", b"not an image", "image/png", 400),
    ],
)
def test_live_frame_validates_options_and_media(setup, query, data, mime, status):
    client, _ = setup
    assert _frame(client, query, data, mime).status_code == status


def test_live_unload_releases_models_and_reloads_on_next_frame(setup):
    client, loads = setup
    assert _frame(client).status_code == 200
    assert client.get("/api/defense/live/status").json()["models_loaded"] is True
    assert client.post("/api/defense/live/unload").json() == {"unloaded": True}
    assert client.get("/api/defense/live/status").json()["models_loaded"] is False
    assert client.post("/api/defense/live/unload").json() == {"unloaded": False}
    assert _frame(client).status_code == 200
    assert len(loads) == 2


def test_live_downloads_serve_allowlisted_checkpoints_and_reject_unknown(setup):
    client, _ = setup
    status = client.get("/api/defense/live/status").json()
    downloads = {item["id"]: item for item in status["downloads"]}

    assert {"yolo11n", "config"} <= downloads.keys()
    assert len(downloads) == 4
    yolo_resp = client.get(downloads["yolo11n"]["url"])
    assert yolo_resp.status_code == 200
    assert yolo_resp.content == b"fake"
    assert 'filename="yolo11n.pt"' in yolo_resp.headers["content-disposition"]

    cfg_resp = client.get(downloads["config"]["url"])
    assert cfg_resp.status_code == 200
    assert json.loads(cfg_resp.content)["git_head"] == "head-v3"

    assert client.get("/api/defense/live/downloads/not_a_real_id").status_code == 404
    assert client.get("/api/defense/live/downloads/..").status_code == 404


def _write_version_frozen(
    runs: Path,
    weights: Path,
    version: str,
    *,
    with_fast: bool = False,
    with_torchscript: bool = False,
) -> None:
    defense = runs / f"defense_{version}"
    defense.mkdir(parents=True, exist_ok=True)
    weights.mkdir(parents=True, exist_ok=True)
    (weights / "yolo11n.pt").write_bytes(b"fake")
    names = {
        "convnext": f"ckpt_{version}_convnext.pt",
        "swinv2": f"ckpt_{version}_swinv2.pt",
    }
    for name in names.values():
        (defense / name).write_bytes(b"fake")
    thresholds = {"v3": (0.4, -2.0), "v4": (1.4, -1.0), "v5": (2.4, 0.5)}[version]
    frozen: dict = {
        "version": f"defense_{version}",
        "frozen_utc": f"2026-12-17T00:00:0{version[-1]}+00:00",
        "git_head": f"head-{version}",
        "inference": {
            "checkpoints": [
                f"runs/defense_{version}/{names['convnext']}",
                f"runs/defense_{version}/{names['swinv2']}",
            ],
            "weights": [0.5, 0.5],
            "scales": [1.0],
            "score_rule": {"kind": "pool12"},
            "fusion_mode": "prob",
            "cascade_gray_zone": [-6.0, 4.0],
        },
        "val": {"thr_at_1": thresholds[0], "thr_at_5": thresholds[1]},
    }
    if with_fast:
        fast_name = f"ckpt_{version}_fast_convnext.pt"
        (defense / fast_name).write_bytes(b"fake")
        frozen["fast_inference"] = {
            "checkpoints": [f"runs/defense_{version}/{fast_name}"],
            "weights": [1.0],
            "scales": [1.0],
            "score_rule": {"kind": "pool12"},
            "fusion_mode": "prob",
            "cascade_gray_zone": None,
            "input_size": 512,
        }
        frozen["val"]["fast_thr_at_1"] = thresholds[0] + 0.1
        frozen["val"]["fast_thr_at_5"] = thresholds[1] + 0.1
    if with_torchscript:
        exports = defense / "exports"
        exports.mkdir(parents=True, exist_ok=True)
        (exports / "last_ema_512.pt").write_bytes(b"fake")
    (defense / "frozen_operating_points.json").write_text(json.dumps(frozen))


@pytest.fixture
def multi_setup(tmp_path: Path):
    runs, weights = tmp_path / "runs", tmp_path / "weights"
    _write_version_frozen(runs, weights, "v3")
    _write_version_frozen(runs, weights, "v4", with_fast=True)
    _write_version_frozen(runs, weights, "v5", with_fast=True, with_torchscript=True)
    loads: list[str] = []
    observed_models: list[object] = []
    holder: dict[str, LiveDefenseEngine] = {}

    def loader(config, _weights_dir, device):
        loads.append(Path(config.checkpoints[0]).name)
        observed_models.append(holder["engine"]._models)
        return _fake_models()

    engine = LiveDefenseEngine(runs, weights, device="cpu", loader=loader)
    holder["engine"] = engine
    web, forge = _settings(tmp_path)
    with TestClient(create_app(web, forge, IdleBackend(), engine)) as client:
        yield client, engine, loads, observed_models


def test_live_status_discovers_all_versions_and_switches_cleanly(multi_setup):
    client, engine, loads, observed_models = multi_setup
    status = client.get("/api/defense/live/status").json()

    assert status["ready"] is True and status["error"] is None
    assert status["default_version"] == "v5" and status["active_version"] is None
    assert [item["id"] for item in status["available_versions"]] == ["v5", "v4", "v3"]
    assert status["thr_at_1"] == pytest.approx(2.4)
    assert status["thr_at_5"] == pytest.approx(0.5)
    assert status["available_versions"][0]["label"] == "v5 (Webcam)"
    assert status["available_versions"][1]["label"] == "v4 (Physical)"
    assert status["available_versions"][2]["label"] == "v3 (Legacy)"

    responses = []
    for version in ("v5", "v4", "v3", "v5"):
        response = _frame(client, f"?version={version}").json()
        responses.append(response)
        assert response["version"] == version
        active = client.get("/api/defense/live/status").json()["active_version"]
        assert active == version
    assert [item["threshold"] for item in responses] == pytest.approx([0.5, -1.0, -2.0, 0.5])
    assert len(loads) == 4
    for load, version in zip(loads, ("v5", "v4", "v3", "v5"), strict=True):
        assert version in load
    assert observed_models == [None, None, None, None]


def test_live_unavailable_requested_version_returns_503(setup):
    client, loads = setup
    response = _frame(client, "?version=v5")
    assert response.status_code == 503
    assert "defense v5 is not available" in response.json()["detail"]
    assert _frame(client, "?version=v2").status_code == 422
    assert loads == []


def test_live_downloads_include_v5_v4_and_v3_ids(multi_setup):
    client, _, _, _ = multi_setup
    status = client.get("/api/defense/live/status").json()
    downloads = {item["id"]: item for item in status["downloads"]}
    expected = {"foureyes_v5_fast", "foureyes_v5_fast_ts", "foureyes_v5_cascade_primary"}
    expected |= {"foureyes_v5_cascade_secondary", "foureyes_v5_config", "v4_fast_convnext_t"}
    expected |= {"v4_convnext_s", "v4_swinv2_t", "v4_config"}
    expected |= {"convnext", "swinv2", "yolo11n", "config"}
    assert expected <= downloads.keys()
    assert downloads["foureyes_v5_fast"]["filename"] == "v5_opus_90_142fps.pt"
    cfg = client.get(downloads["foureyes_v5_config"]["url"])
    assert cfg.status_code == 200 and json.loads(cfg.content)["git_head"] == "head-v5"


@pytest.mark.parametrize(
    "raw",
    [
        "",
        "   ",
        "http://cam.local/stream",
        "file:///etc/passwd",
        "rtsp:///stream",
        "rtsp://cam.local/a\nb",
        "rtsp://cam.local/" + "a" * 600,
    ],
)
def test_validate_rtsp_url_rejects_bad_urls(raw: str):
    with pytest.raises(ValueError):
        validate_rtsp_url(raw)


def test_redact_rtsp_url_hides_credentials():
    redacted = redact_rtsp_url("rtsp://user:secret@cam.local:554/live?x=1")
    assert redacted == "rtsp://***@cam.local:554/live?x=1" and "user" not in redacted
    assert redact_rtsp_url("rtsp://cam.local/live") == "rtsp://cam.local/live"


class FakeRtspCapture:
    def __init__(self, url: str) -> None:
        self.url = url
        self.released = False

    def isOpened(self) -> bool:
        return True

    def read(self):
        if self.released:
            return False, None
        return True, np.full((240, 320, 3), (10, 20, 30), dtype=np.uint8)

    def release(self) -> None:
        self.released = True


@pytest.fixture
def rtsp_setup(tmp_path: Path):
    runs, weights = tmp_path / "runs", tmp_path / "weights"
    _write_version_frozen(runs, weights, "v3")
    captures: list[FakeRtspCapture] = []

    def factory(url: str) -> FakeRtspCapture:
        capture = FakeRtspCapture(url)
        captures.append(capture)
        return capture

    engine = LiveDefenseEngine(
        runs,
        weights,
        device="cpu",
        loader=lambda config, _weights_dir, device: _fake_models(),
    )
    web, forge = _settings(tmp_path)
    manager = RtspStreamManager(capture_factory=factory, idle_timeout_s=60.0)
    with TestClient(create_app(web, forge, IdleBackend(), engine, manager)) as client:
        yield client, captures, manager


@pytest.mark.parametrize(
    "url",
    ["http://cam.local/stream", "file:///etc/passwd", "", "rtsp://cam.local/a\nb"],
)
def test_rtsp_start_rejects_invalid_url_with_400(rtsp_setup, url):
    client, captures, _ = rtsp_setup
    response = client.post("/api/defense/live/rtsp/start", json={"url": url})
    assert response.status_code == 400
    assert captures == []


def test_rtsp_start_frame_stop_flow_and_redaction(rtsp_setup):
    client, captures, _ = rtsp_setup
    initial = client.get("/api/defense/live/rtsp/status").json()
    assert initial == {"active": False, "url_redacted": None, "frame_count": 0, "error": None}
    url = "rtsp://user:secret@cam.local:554/live"
    started = client.post("/api/defense/live/rtsp/start", json={"url": url})
    assert started.status_code == 200
    body = started.json()
    assert body["active"] is True and body["error"] is None
    assert body["url_redacted"] == "rtsp://***@cam.local:554/live"
    assert "secret" not in json.dumps(body)
    assert captures[0].url == url and body["frame_count"] >= 1

    frame = client.post("/api/defense/live/rtsp/frame?version=v3&fill=bleed&heatmap_style=phosphor")
    assert frame.status_code == 200
    payload = frame.json()
    assert payload["version"] == "v3" and payload["flagged"] is True
    assert payload["heatmap_style"] == "phosphor" and payload["fill"] == "bleed"
    assert payload["before_jpeg_b64"].startswith("data:image/jpeg;base64,")
    assert payload["before_detections"][0]["class_name"] == "cat"

    fast = client.post("/api/defense/live/rtsp/frame?mode=fast&run_yolo=false").json()
    assert fast["mode"] == "fast" and fast["before_detections"] == []

    stopped = client.post("/api/defense/live/rtsp/stop")
    assert stopped.json() == {"stopped": True}
    assert captures[0].released is True
    status = client.get("/api/defense/live/rtsp/status").json()
    assert status["active"] is False and status["frame_count"] == 0
    assert client.post("/api/defense/live/rtsp/stop").json() == {"stopped": False}
    assert client.post("/api/defense/live/rtsp/frame").status_code == 503
    assert "secret" not in json.dumps(client.get("/api/defense/live/rtsp/status").json())


def test_rtsp_idle_reaper_stops_stream():
    captures: list[FakeRtspCapture] = []

    def factory(url: str) -> FakeRtspCapture:
        capture = FakeRtspCapture(url)
        captures.append(capture)
        return capture

    manager = RtspStreamManager(capture_factory=factory, idle_timeout_s=0.05)
    manager.start("rtsp://cam.local/live")
    deadline = time.monotonic() + 2.0
    while manager.status().active and time.monotonic() < deadline:
        time.sleep(0.01)
    status = manager.status()
    assert status.active is False and status.error and "idle" in status.error
    assert captures[0].released is True
    with pytest.raises(UnavailableError):
        manager.latest_frame()


def test_live_diff_prioritizes_iou_over_order_and_matches_once():
    a = LiveDetection(**FakeYolo().detect(None)[0].model_dump())
    b = a.model_copy(update={"x1": 150, "x2": 270})
    c = a.model_copy(update={"class_id": 1})
    assert diff_detections([b, a], [a, c]) == ([c], [b])
    assert diff_detections([a], [b, a], iou_thr=1) == ([b], [])
    assert diff_detections([a], [b, a]) == ([b], [])
    assert diff_detections([a], [c]) == ([c], [a])


def test_live_bleed_phosphor_and_changes(setup, monkeypatch):
    client, _ = setup
    a = FakeYolo().detect(None)[0]
    b = a.model_copy(update={"class_id": 1, "class_name": "dog"})
    monkeypatch.setattr(FakeYolo, "detect", Mock(side_effect=[[a], [b]]))
    body = _frame(client, "?fill=bleed&heatmap_style=phosphor&temporal=true").json()
    assert body["rescued_detections"] == body["after_detections"]
    assert body["suppressed_detections"] == body["before_detections"]
    assert body["rescued_detections"][0]["class_name"] == "dog"


def test_live_callouts_ignore_boxes_the_smoother_hides(setup, monkeypatch):
    client, _ = setup
    a = FakeYolo().detect(None)[0]
    blip = a.model_copy(update={"class_id": 1, "class_name": "dog", "confidence": 0.26})
    weak = a.model_copy(update={"confidence": 0.35})
    for session, frames in (("blip", [[a, blip], [a]]), ("weak", [[a], [weak]])):
        monkeypatch.setattr(FakeYolo, "detect", Mock(side_effect=frames))
        body = _frame(client, f"?temporal=true&session_id={session}").json()
        assert body["rescued_detections"] == body["suppressed_detections"] == []
