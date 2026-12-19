"""CPU tests for Forge v6 live discovery, downloads, and temporal motion tracking."""

import io
import json
import threading
import time
from pathlib import Path

import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient
from PIL import Image

from yolo_patch_forge.config import ForgeSettings
from yolo_patch_forge.defense.v10_stabilizer import V10StabilizerConfig
from yolo_patch_forge.web.app import WebSettings, create_app
from yolo_patch_forge.web.defense_live import LiveDefenseEngine
from yolo_patch_forge.web.defense_live_render import (
    DisplayBoxSmoother,
    LiveDetection,
    LiveModels,
    SessionBoxSmoother,
)
from yolo_patch_forge.web.defense_live_rtsp import RtspStreamManager


def _jpeg() -> bytes:
    image = Image.frombytes("RGB", (96, 64), bytes(range(256)) * 72)
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=90)
    return buffer.getvalue()


class ScriptedSegmenter:
    def __init__(self) -> None:
        self.mode = "hit"

    def __call__(self, images: torch.Tensor):
        batch, _, height, width = images.shape
        probs = torch.full((batch, 1, height, width), 0.05)
        if self.mode == "hit":
            probs[:, :, 200:320, 200:360] = 0.9
            score = 2.5
        elif self.mode == "mid":
            probs[:, :, 200:320, 200:360] = 0.9
            score = 0.5
        else:
            probs[:, :, 200:320, 200:360] = 0.48
            score = -0.5
        logits = torch.logit(probs.clamp(1e-4, 1 - 1e-4))
        return probs, logits, torch.full((batch,), score)


class IdleBackend:
    loaded = False

    def unload(self) -> bool:
        return False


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
    thresholds = {
        "v6": (1.0, 0.0),
        "v5": (2.4, 0.5),
        "v4": (1.4, -1.0),
        "v3": (0.4, -2.0),
    }[version]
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


def _client(
    tmp_path: Path,
    versions: tuple[str, ...] = ("v6",),
    rtsp: RtspStreamManager | None = None,
) -> tuple[TestClient, ScriptedSegmenter]:
    runs, weights = tmp_path / "runs", tmp_path / "weights"
    for version in versions:
        _write_version_frozen(
            runs,
            weights,
            version,
            with_fast=True,
            with_torchscript=True,
        )
    segmenter = ScriptedSegmenter()
    engine = LiveDefenseEngine(
        runs,
        weights,
        device="cpu",
        loader=lambda config, _weights_dir, device: LiveModels(
            cascade=segmenter, fast=segmenter, yolo=None
        ),
    )
    engine._stabilizer_config = V10StabilizerConfig(
        recall_max_hold_ms=10_000.0,
        strict_max_hold_ms=10_000.0,
        max_unsupported_coast_ms=10_000.0,
        max_gap_ms=10_000.0,
    )
    forge = ForgeSettings(
        runs_dir=runs, weights_dir=weights, coco_dir=tmp_path / "coco", device="cpu"
    )
    web = WebSettings(
        web_dist_dir=tmp_path / "dist",
        tester_cache_dir=tmp_path / "cache",
        patch_dataset_dir=tmp_path / "v1",
    )
    client = TestClient(create_app(web, forge, IdleBackend(), engine, rtsp))
    return client, segmenter


def _frame(client: TestClient, query: str = ""):
    return client.post(
        f"/api/defense/live/frame{query}",
        content=_jpeg(),
        headers={"Content-Type": "image/jpeg"},
    )


@pytest.fixture
def v6_setup(tmp_path: Path):
    client, segmenter = _client(tmp_path)
    with client:
        yield client, segmenter


def test_v6_discovery_order_labels_and_foureyes_downloads(tmp_path: Path):
    client, _ = _client(tmp_path, ("v3", "v4", "v5", "v6"))
    with client:
        status = client.get("/api/defense/live/status").json()
        assert status["ready"] is True and status["error"] is None
        assert status["default_version"] == "v6"
        assert [item["id"] for item in status["available_versions"]] == ["v6", "v5", "v4", "v3"]
        labels = [item["label"] for item in status["available_versions"]]
        assert labels[0] == "v6 (Motion)" and labels[1] == "v5 (Webcam)"
        downloads = {item["id"]: item for item in status["downloads"]}
        expected = {
            "foureyes_v6_fast",
            "foureyes_v6_fast_ts",
            "foureyes_v6_cascade_primary",
            "foureyes_v6_cascade_secondary",
            "foureyes_v6_config",
        }
        assert expected <= downloads.keys()
        assert downloads["foureyes_v6_fast"]["filename"] == "v6_opus_89_142fps.pt"
        assert "v6_opus_89_142fps" in downloads["foureyes_v6_fast"]["label"]
        assert downloads["foureyes_v6_fast_ts"]["filename"] == "v6_opus_89_142fps_ts.pt"
        assert downloads["foureyes_v6_cascade_primary"]["filename"] == "v6_fable_91_30fps_p1.pt"
        config = client.get(downloads["foureyes_v6_config"]["url"])
        assert config.status_code == 200
        assert json.loads(config.content)["git_head"] == "head-v6"


def test_v6_temporal_coasts_across_dropped_frame_with_metadata(v6_setup):
    client, segmenter = v6_setup
    query = "?version=v6&temporal=true&session_id=tab-1"
    first = _frame(client, query).json()
    assert first["version"] == "v6" and first["flagged"] is True
    assert first["raw_flagged"] is True and first["raw_score"] == pytest.approx(2.5)
    assert first["track_state"] == "tentative"
    assert len(first["tracked_boxes"]) == 1 and first["tracked_boxes"][0]["state"] == "tentative"
    second = _frame(client, query).json()
    assert second["track_state"] == "confirmed"
    assert second["tracked_boxes"][0]["state"] == "confirmed"
    segmenter.mode = "miss"
    dropped = _frame(client, query).json()
    assert dropped["raw_flagged"] is False and dropped["raw_score"] == pytest.approx(-0.5)
    assert dropped["flagged"] is True and dropped["mask_pixels"] > 0
    assert dropped["track_state"] == "coasting"
    assert dropped["tracked_boxes"][0]["state"] == "coasting"


def test_v6_temporal_disabled_is_stateless_and_photos_ignore_tracking(v6_setup):
    client, segmenter = v6_setup
    query = "?version=v6&temporal=false&session_id=tab-stateless"
    hit = _frame(client, query).json()
    assert hit["flagged"] is True and hit["track_state"] == "clean" and hit["tracked_boxes"] == []
    segmenter.mode = "miss"
    miss = _frame(client, query).json()
    assert miss["flagged"] is False and miss["raw_flagged"] is False
    assert miss["track_state"] == "clean" and miss["tracked_boxes"] == []
    default = _frame(client, "?version=v6").json()
    assert default["track_state"] == "clean" and default["tracked_boxes"] == []


def test_v6_temporal_reset_endpoint_clears_session_and_all_trackers(v6_setup):
    client, segmenter = v6_setup
    query = "?version=v6&temporal=true&session_id=tab-reset"
    _frame(client, query)
    _frame(client, query)
    assert client.post("/api/defense/live/reset?session_id=tab-reset").json() == {"reset": True}
    assert client.post("/api/defense/live/reset?session_id=tab-reset").json() == {"reset": False}
    segmenter.mode = "miss"
    dropped = _frame(client, query).json()
    assert dropped["flagged"] is False and dropped["track_state"] == "clean"

    segmenter.mode = "hit"
    _frame(client, "?version=v6&temporal=true&session_id=other")
    assert client.post("/api/defense/live/reset").json() == {"reset": True}
    assert client.post("/api/defense/live/reset").json() == {"reset": False}
    assert _frame(client, "?session_id=" + "x" * 65).status_code == 422


def test_v6_temporal_session_isolation(v6_setup):
    client, segmenter = v6_setup
    query_a = "?version=v6&temporal=true&session_id=session-a"
    query_b = "?version=v6&temporal=true&session_id=session-b"
    _frame(client, query_a)
    _frame(client, query_a)
    segmenter.mode = "miss"
    isolated_b = _frame(client, query_b).json()
    assert isolated_b["flagged"] is False and isolated_b["raw_flagged"] is False
    assert isolated_b["track_state"] == "clean" and isolated_b["tracked_boxes"] == []
    coast_a = _frame(client, query_a).json()
    assert coast_a["flagged"] is True and coast_a["track_state"] == "coasting"
    still_b = _frame(client, query_b).json()
    assert still_b["flagged"] is False and still_b["track_state"] == "clean"


def test_haiku_sibling_discovery_downloads_and_mode(tmp_path: Path):
    runs, weights = tmp_path / "runs", tmp_path / "weights"
    _write_version_frozen(runs, weights, "v6", with_fast=True, with_torchscript=True)
    haiku_dir = runs / "defense_v6_haiku"
    haiku_dir.mkdir(parents=True, exist_ok=True)
    (haiku_dir / "haiku.pt").write_bytes(b"fake-haiku")
    (haiku_dir / "exports").mkdir(exist_ok=True)
    (haiku_dir / "exports" / "last_ema_512_folded.pt").write_bytes(b"fake-folded")
    (haiku_dir / "exports" / "last_ema_512_folded_ts.pt").write_bytes(b"fake-ts")
    (haiku_dir / "frozen_operating_points.json").write_text(
        json.dumps(
            {
                "version": "v6_haiku",
                "inference": {
                    "checkpoints": ["runs/defense_v6_haiku/haiku.pt"],
                    "weights": [1.0],
                    "scales": [1.0],
                    "score_rule": {"kind": "pool12"},
                    "input_size": 512,
                },
                "val": {"thr_at_1": 5.0, "thr_at_5": 1.3},
            }
        )
    )
    seg = ScriptedSegmenter()
    engine = LiveDefenseEngine(
        runs,
        weights,
        device="cpu",
        loader=lambda config, _w, device: LiveModels(cascade=seg, fast=seg, haiku=seg, yolo=None),
    )
    forge = ForgeSettings(
        runs_dir=runs, weights_dir=weights, coco_dir=tmp_path / "coco", device="cpu"
    )
    web = WebSettings(
        web_dist_dir=tmp_path / "dist",
        tester_cache_dir=tmp_path / "cache",
        patch_dataset_dir=tmp_path / "v1",
    )
    with TestClient(create_app(web, forge, IdleBackend(), engine)) as client:
        status = client.get("/api/defense/live/status").json()
        assert status["available_versions"][0]["has_haiku"] is True
        downloads = {item["id"]: item for item in status["downloads"]}
        assert downloads["foureyes_v6_haiku"]["filename"] == "v6_haiku_64_571fps.pt"
        assert downloads["foureyes_v6_haiku_ts"]["filename"] == "v6_haiku_64_571fps_ts.pt"
        resp = _frame(client, "?version=v6&mode=haiku&gate=recall").json()
        assert resp["mode"] == "haiku" and resp["threshold"] == pytest.approx(1.3)
        assert resp["flagged"] is True


def test_v10_strict_gate_never_flags_score_between_thr5_and_thr1(v6_setup):
    client, segmenter = v6_setup
    segmenter.mode = "mid"
    for seq in range(1, 5):
        query = f"?version=v6&temporal=true&gate=strict&session_id=strict&source_seq={seq}"
        body = _frame(client, f"{query}&capture_ms={1000 + 33 * seq}").json()
        assert body["threshold"] == pytest.approx(1.0)
        assert body["raw_flagged"] is False and body["flagged"] is False
        assert body["alert_confirmed"] is False and body["mask_pixels"] == 0
        assert body["track_state"] == "clean" and body["pixel_threshold"] == 0.15
    recall = _frame(client, "?version=v6&temporal=true&session_id=recall&source_seq=1").json()
    assert recall["raw_flagged"] is True and recall["flagged"] is True
    assert recall["stabilizer_ms"] >= 0.0


def test_v10_duplicate_source_seq_does_not_confirm_one_frame_blip(v6_setup):
    client, segmenter = v6_setup
    base = "?version=v6&temporal=true&session_id=dup"
    first = _frame(client, f"{base}&source_seq=5&capture_ms=1000").json()
    again = _frame(client, f"{base}&source_seq=5&capture_ms=1000").json()
    assert first["track_state"] == again["track_state"] == "tentative"
    segmenter.mode = "miss"
    after = _frame(client, f"{base}&source_seq=6&capture_ms=1033").json()
    assert after["flagged"] is False and after["track_state"] == "clean"
    assert after["mask_pixels"] == 0 and after["alert_confirmed"] is False


class SteppedRtspCapture:
    """Decodes one frame per `step()` so a test controls when the RTSP sequence advances."""

    def __init__(self, url: str) -> None:
        self.url = url
        self.released = False
        self._next = threading.Event()
        self._next.set()

    def isOpened(self) -> bool:
        return True

    def step(self) -> None:
        self._next.set()

    def read(self):
        self._next.wait()
        self._next.clear()
        if self.released:
            return False, None
        return True, np.full((240, 320, 3), (10, 20, 30), dtype=np.uint8)

    def release(self) -> None:
        self.released = True
        self._next.set()


def _stepped_factory(captures: list[SteppedRtspCapture]):
    def factory(url: str) -> SteppedRtspCapture:
        captures.append(SteppedRtspCapture(url))
        return captures[-1]

    return factory


def _wait_frames(manager: RtspStreamManager, count: int) -> None:
    deadline = time.monotonic() + 2.0
    while manager.status().frame_count < count and time.monotonic() < deadline:
        time.sleep(0.005)
    assert manager.status().frame_count >= count


def test_rtsp_latest_frame_meta_sequence_only_advances_on_fresh_decode():
    captures: list[SteppedRtspCapture] = []
    manager = RtspStreamManager(capture_factory=_stepped_factory(captures))
    manager.start("rtsp://cam.local/live")
    rgb, seq, captured = manager.latest_frame_meta()
    assert rgb.shape == (240, 320, 3) and seq >= 1 and captured > 0.0
    assert manager.latest_frame_meta()[1:] == (seq, captured)
    assert np.array_equal(manager.latest_frame(), rgb)
    captures[0].step()
    _wait_frames(manager, 2)
    _, seq2, captured2 = manager.latest_frame_meta()
    assert seq2 == seq + 1 and captured2 >= captured
    captures[0].release()
    manager.stop()


def test_rtsp_duplicate_sequence_does_not_confirm_until_fresh_frame(tmp_path: Path):
    captures: list[SteppedRtspCapture] = []
    manager = RtspStreamManager(capture_factory=_stepped_factory(captures))
    client, _ = _client(tmp_path, rtsp=manager)
    with client:
        assert client.post("/api/defense/live/rtsp/start", json={"url": "rtsp://cam/x"}).is_success
        query = "/api/defense/live/rtsp/frame?version=v6&temporal=true&session_id=rtsp"
        first = client.post(query).json()
        stale = client.post(query).json()
        assert first["flagged"] is True and first["track_state"] == "tentative"
        assert stale["track_state"] == "tentative"
        captures[0].step()
        _wait_frames(manager, 2)
        fresh = client.post(query).json()
        assert fresh["track_state"] == "confirmed" and fresh["alert_confirmed"] is True
        captures[0].release()


def _det(conf: float, x: float = 100.0) -> LiveDetection:
    box = dict(x1=x, y1=50.0, x2=x + 100.0, y2=150.0)
    return LiveDetection(**box, confidence=conf, class_id=0, class_name="person")


def test_display_box_smoother_confirms_weak_boxes_holds_once_and_resets_after_flip():
    smoother = DisplayBoxSmoother()
    assert smoother.update([_det(0.30)], 0.0) == []
    shown = smoother.update([_det(0.30, 110.0)], 33.0)
    assert len(shown) == 1 and shown[0].x1 == pytest.approx(0.55 * 110.0 + 0.45 * 100.0)
    assert len(smoother.update([], 66.0)) == 1
    assert smoother.update([], 99.0) == []
    assert len(DisplayBoxSmoother().update([_det(0.9)], 0.0)) == 1
    session = SessionBoxSmoother()
    session.update([_det(0.9)], [_det(0.9)], False, 0.0)
    before, after = session.update([], [], True, 33.0)
    assert len(before) == 1 and after == []
