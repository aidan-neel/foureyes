"""CPU unit tests for the standalone local Foureyes runner and folded Haiku loading."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest
import torch

from yolo_patch_forge.defense.detectors.segnet_v3 import (
    PatchSegNetV3,
    load_v3_checkpoint,
    load_v3_models,
    save_v3_checkpoint,
)
from yolo_patch_forge.defense.detectors.v6_haiku import fold_bn_eval
from yolo_patch_forge.defense.local_catalog import (
    MODEL_SPECS,
    resolve_checkpoints,
    resolve_model_spec,
)
from yolo_patch_forge.defense.local_runner import (
    LocalPatchDetector,
    apply_fill,
    dilate_mask,
    run_frame_pipeline,
    save_cascade_bundle,
)
from yolo_patch_forge.defense.v6_temporal import TemporalPatchTracker
from yolo_patch_forge.defense.v10_stabilizer import V10Stabilizer


def _make_folded_haiku_ckpt(tmp_path: Path) -> tuple[PatchSegNetV3, Path]:
    torch.manual_seed(0)
    model = PatchSegNetV3("resnet18_tinyfpn", pretrained_backbone=False).eval()
    folded = fold_bn_eval(model)
    assert isinstance(folded, PatchSegNetV3)
    ckpt = tmp_path / "v6_haiku_64_571fps.pt"
    save_v3_checkpoint(ckpt, folded, {"folded_bn": True, "input_size": 512})
    return model, ckpt


def test_load_v3_checkpoint_supports_folded_bn(tmp_path: Path) -> None:
    unfolded, ckpt = _make_folded_haiku_ckpt(tmp_path)
    reloaded = load_v3_checkpoint(ckpt, "cpu")
    sample = torch.rand(1, 3, 128, 128)
    with torch.inference_mode():
        diff = float((unfolded(sample) - reloaded(sample)).abs().max().item())
    assert diff < 1e-4


def test_resolve_model_spec_aliases_and_errors() -> None:
    assert resolve_model_spec("haiku").name == "v6_haiku"
    assert resolve_model_spec("opus").name == "v13_opus"
    assert resolve_model_spec("sonnet").name == "v13_opus"
    assert resolve_model_spec("fable").name == "v13_fable"
    for name in MODEL_SPECS:
        assert resolve_model_spec(name).name == name
    with pytest.raises(ValueError, match="unknown model"):
        resolve_model_spec("nonexistent_tier")


def test_resolve_checkpoints_local_and_cache(tmp_path: Path) -> None:
    spec = resolve_model_spec("v6_haiku")
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()
    with pytest.raises(FileNotFoundError):
        resolve_checkpoints(spec, repo_root=tmp_path, cache_dir=cache_dir, auto_download=False)

    cached = cache_dir / spec.assets[0].cache_name
    cached.write_bytes(b"cached")
    found = resolve_checkpoints(spec, repo_root=tmp_path, cache_dir=cache_dir, auto_download=False)
    assert found == (cached,)

    local = tmp_path / spec.assets[0].local_rel
    local.parent.mkdir(parents=True)
    local.write_bytes(b"local")
    found_local = resolve_checkpoints(
        spec, repo_root=tmp_path, cache_dir=cache_dir, auto_download=False
    )
    assert found_local == (local,)


def test_local_detector_pipeline_and_fills(tmp_path: Path) -> None:
    _, ckpt = _make_folded_haiku_ckpt(tmp_path)
    spec = resolve_model_spec("v6_haiku")
    detector = LocalPatchDetector(spec, (ckpt,), device="cpu", cuda_graph=False)

    rgb = np.full((360, 640, 3), 120, dtype=np.uint8)
    tracker = TemporalPatchTracker()
    display, heatmap, mitigated, pred, rect = run_frame_pipeline(
        detector, rgb, gate="recall", fill_method="gray", dilation_px=6, tracker=tracker
    )
    assert display.shape == heatmap.shape == mitigated.shape
    assert rect[2] == display.shape[1] and rect[3] == display.shape[0]
    assert pred.model_ms > 0.0
    assert pred.prob_canvas.shape == (640, 640)

    mask = np.zeros((64, 64), dtype=bool)
    mask[16:48, 16:48] = True
    dilated = dilate_mask(mask, 4)
    assert dilated.sum() > mask.sum()
    img = np.random.default_rng(0).integers(0, 255, size=(64, 64, 3), dtype=np.uint8)
    gray_out = apply_fill(img, mask, "gray")
    assert np.all(gray_out[mask] == 114)
    svd_out = apply_fill(img, mask, "svd80")
    assert svd_out.shape == img.shape
    assert np.array_equal(svd_out[~mask], img[~mask])


def test_cli_headless_image_and_bench(tmp_path: Path) -> None:
    _, ckpt = _make_folded_haiku_ckpt(tmp_path)
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()
    (cache_dir / "v6_haiku_64_571fps.pt").write_bytes(ckpt.read_bytes())

    img_path = tmp_path / "frame.png"
    cv2.imwrite(str(img_path), np.full((240, 320, 3), 100, dtype=np.uint8))
    out_png = tmp_path / "preview.png"
    script = Path(__file__).resolve().parents[1] / "scripts" / "foureyes_local.py"

    proc = subprocess.run(
        [
            sys.executable,
            str(script),
            "--model",
            "v6_haiku",
            "--source",
            str(img_path),
            "--device",
            "cpu",
            "--cache-dir",
            str(cache_dir),
            "--no-download",
            "--headless",
            "--heatmap",
            "phosphor",
            "--fill",
            "bleed",
            "--save-out",
            str(out_png),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    payload = json.loads(proc.stdout)
    assert payload["model"] == "v6_haiku"
    assert payload["heatmap_style"] == "phosphor" and payload["fill"] == "bleed"
    assert out_png.is_file()

    bench = subprocess.run(
        [
            sys.executable,
            str(script),
            "--model",
            "v6_haiku",
            "--bench",
            "--warmup",
            "1",
            "--iters",
            "2",
            "--device",
            "cpu",
            "--cache-dir",
            str(cache_dir),
            "--no-download",
            "--json",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    rows = json.loads(bench.stdout)
    assert len(rows) == 1 and rows[0]["model"] == "v6_haiku" and rows[0]["fps"] > 0


def test_single_file_fable_cascade_bundle_parity(tmp_path: Path) -> None:
    torch.manual_seed(0)
    m1 = PatchSegNetV3("resnet18_tinyfpn", pretrained_backbone=False).eval()
    m2 = PatchSegNetV3("resnet18_tinyfpn", pretrained_backbone=False).eval()
    p1 = tmp_path / "p1.pt"
    p2 = tmp_path / "p2.pt"
    save_v3_checkpoint(p1, m1, {})
    save_v3_checkpoint(p2, m2, {})

    bundle = tmp_path / "v6_fable_91_30fps.pt"
    save_cascade_bundle(bundle, (p1, p2), version="v6", label="v6_fable_91_30fps")
    unpacked = load_v3_models((bundle,), "cpu")
    assert len(unpacked) == 2

    sample = torch.rand(1, 3, 128, 128)
    with torch.inference_mode():
        assert float((m1(sample) - unpacked[0](sample)).abs().max().item()) == 0.0
        assert float((m2(sample) - unpacked[1](sample)).abs().max().item()) == 0.0

    spec = resolve_model_spec("v6_fable")
    det = LocalPatchDetector(spec, (bundle,), device="cpu", cuda_graph=False, disable_roi=True)
    canvas = np.full((640, 640, 3), 114, dtype=np.uint8)
    prob, score, ms = det.predict_canvas(canvas)
    assert prob.shape == (640, 640) and np.isfinite(score) and ms > 0.0


class _ScriptedDetector:
    """Duck-typed LocalPatchDetector: fixed high-confidence blob plus a scripted image score."""

    def __init__(self, score: float) -> None:
        self.spec = resolve_model_spec("v6_haiku")
        self.score = score
        self._engine = None

    def threshold(self, gate: str) -> float:
        return self.spec.thr_at_5 if gate == "recall" else self.spec.thr_at_1

    def predict_canvas(self, canvas: np.ndarray) -> tuple[np.ndarray, float, float]:
        prob = np.full(canvas.shape[:2], 0.02, dtype=np.float32)
        prob[260:380, 260:380] = 0.999
        return prob, self.score, 0.1


def _run_v10(detector: _ScriptedDetector, tracker: V10Stabilizer, gate: str, seq: int):
    rgb = np.full((480, 640, 3), 120, dtype=np.uint8)
    return run_frame_pipeline(
        detector,
        rgb,
        gate=gate,
        dilation_px=4,
        tracker=tracker,
        source_seq=seq,
        capture_ms=1000.0 + 33.0 * seq,
    )[3]


@pytest.mark.parametrize("gate", ["recall", "strict"])
def test_run_frame_pipeline_v10_gate_between_thr5_and_thr1(gate: str) -> None:
    spec = resolve_model_spec("v6_haiku")
    detector = _ScriptedDetector(0.5 * (spec.thr_at_5 + spec.thr_at_1))
    tracker = V10Stabilizer()
    expected = gate == "recall"
    for seq in range(1, 5):
        pred = _run_v10(detector, tracker, gate, seq)
        assert pred.raw_flagged is expected and pred.flagged is expected
        assert (pred.masked_pixels > 0) is expected
    assert pred.alert_confirmed is expected
    assert pred.track_state == ("confirmed" if expected else "clean")


def test_run_frame_pipeline_v10_strict_hit_confirms_only_on_fresh_seq() -> None:
    spec = resolve_model_spec("v6_haiku")
    detector = _ScriptedDetector(spec.thr_at_1 + 1.0)
    tracker = V10Stabilizer()
    first = _run_v10(detector, tracker, "strict", 7)
    duplicate = _run_v10(detector, tracker, "strict", 7)
    assert first.flagged and first.track_state == duplicate.track_state == "tentative"
    fresh = _run_v10(detector, tracker, "strict", 8)
    assert fresh.flagged and fresh.track_state == "confirmed" and fresh.masked_pixels > 0


def test_hud_comparison_and_clean_phosphor():
    from unittest.mock import Mock

    from yolo_patch_forge.defense.v14_hud import render_hud
    from yolo_patch_forge.web.defense_live_render import LiveDetection

    detector = _ScriptedDetector(8.0)
    detector.backend_label = "CPU"
    image = np.full((360, 640, 3), 130, np.uint8)
    image[130:230, 270:370] = 0
    frame = run_frame_pipeline(detector, image, fill_method="bleed", heatmap_style="phosphor")
    a = LiveDetection(x1=100, y1=180, x2=300, y2=350, confidence=0.8, class_id=1, class_name="car")
    yolo = Mock()
    yolo.detect.side_effect = [[a], [a.model_copy(update={"class_id": 2, "class_name": "dog"})]]
    hud = render_hud(
        *frame,
        detector=detector,
        gate="strict",
        fill_method="bleed",
        heatmap_style="phosphor",
        loop_fps=30,
        model_fps_ema=50,
        yolo=yolo,
    )
    assert frame[3].rescued_count == frame[3].suppressed_count == 1
    assert hud.shape[1] == 3 * image.shape[1]
    assert frame[1][175, 325, 1] > frame[1][175, 325, 2]
    detector.score = -9
    clean = run_frame_pipeline(detector, image, heatmap_style="phosphor")
    assert np.array_equal(clean[0], clean[1])


def test_stream_controls_and_recording(tmp_path: Path, monkeypatch):
    from unittest.mock import Mock

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import foureyes_local as cli

    detector = _ScriptedDetector(8.0)
    detector.backend_label, detector.device, detector.warmup = "CPU", "cpu", Mock()
    image = np.full((360, 640, 3), 130, np.uint8)
    frame = run_frame_pipeline(detector, image)
    pipeline = Mock(return_value=frame)
    reader = Mock()
    reader.read.return_value = image, 1, 0
    keys = iter("RHHHMMV][Xq")
    panels = []
    monkeypatch.setattr(cli, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(cli, "_LatestFrameCapture", lambda source: reader)
    monkeypatch.setattr(cli, "run_frame_pipeline", pipeline)
    monkeypatch.setattr(cv2, "waitKey", lambda delay: ord(next(keys)))
    monkeypatch.setattr(cv2, "imshow", lambda name, bgr: panels.append(bgr))
    monkeypatch.setattr(cv2, "destroyAllWindows", lambda: None)

    assert cli._run_stream(detector, cli.build_parser().parse_args([])) == 0
    reader.close.assert_called_once()
    assert pipeline.call_args.kwargs["fill_method"] == "bleed"
    assert pipeline.call_args.kwargs["heatmap_style"] == "phosphor"
    assert pipeline.call_args.kwargs["xray"]
    assert panels[0].shape != panels[-1].shape
    assert not np.array_equal(panels[7][76:], panels[8][76:])
    assert np.array_equal(panels[7][76:], panels[9][76:])
    (path,) = (tmp_path / "runs" / "recordings").glob("foureyes_*.mp4")
    video = cv2.VideoCapture(str(path))
    try:
        assert video.isOpened()
        assert int(video.get(cv2.CAP_PROP_FRAME_COUNT)) >= 1
        assert video.read()[1].shape == panels[0].shape
    finally:
        video.release()


def test_recorder_keeps_wall_clock_speed_when_loop_rate_changes(tmp_path: Path):
    from yolo_patch_forge.defense.v14_hud import DemoRecorder

    panel = np.zeros((48, 64, 3), np.uint8)
    recorder = DemoRecorder(tmp_path)
    recorder.toggle(panel, 30.0, now=0.0)
    for i in range(20):  # 2 s at 10 FPS
        recorder.write(panel, now=i / 10)
    for i in range(120):  # 2 s at 60 FPS
        recorder.write(panel, now=2 + i / 60)
    assert abs(recorder.frames - 4 * 30) <= 1
    recorder.write(panel, now=64.0)  # a one-minute stall adds one second, not sixty
    assert abs(recorder.frames - 5 * 30) <= 1
    recorder.write(panel, now=64.1)
    assert abs(recorder.frames - 5.1 * 30) <= 1
    recorder.close()
    video = cv2.VideoCapture(str(next(tmp_path.glob("*.mp4"))))
    assert int(video.get(cv2.CAP_PROP_FRAME_COUNT)) == recorder.frames
    video.release()
