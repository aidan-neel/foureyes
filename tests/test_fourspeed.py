"""CPU tests and optional Apple Silicon integration tests for FourSpeed."""

from __future__ import annotations

import ctypes
import json
import shutil
import subprocess
import sys
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from yolo_patch_forge.fourspeed.bench import compute_parity
from yolo_patch_forge.fourspeed.coco_eval import letterbox_rgb, rescale_boxes_xyxy
from yolo_patch_forge.fourspeed.py_opt import FoldedBottleneckC3k2, FusedC3k


def test_letterbox_and_rescale_roundtrip() -> None:
    for h, w in [(480, 640), (640, 480), (427, 640), (375, 500), (640, 640)]:
        img = np.full((h, w, 3), 128, dtype=np.uint8)
        lb, ratio, pad = letterbox_rgb(img, new_shape=640)
        assert lb.shape == (640, 640, 3)
        assert lb.dtype == np.uint8
        boxes_lb = np.array([[pad[0], pad[1], pad[0] + w * ratio, pad[1] + h * ratio]], np.float32)
        boxes_orig = rescale_boxes_xyxy(boxes_lb, (h, w), ratio, pad)
        np.testing.assert_allclose(boxes_orig, [[0.0, 0.0, float(w), float(h)]], atol=1e-2)


def test_compute_parity_identity() -> None:
    raw = torch.randn(2, 84, 16)
    dets = [
        np.array([[10.0, 20.0, 100.0, 200.0, 0.9, 0.0]], dtype=np.float32),
        np.empty((0, 6), dtype=np.float32),
    ]
    p = compute_parity(raw, raw.clone(), dets, [d.copy() for d in dets])
    assert p.box_max_abs_diff == 0.0
    assert p.cls_max_abs_diff == 0.0
    assert p.det_matched_rate == 1.0
    assert p.det_mean_iou == 1.0
    assert p.ref_total_boxes == 1
    assert p.cand_total_boxes == 1


def test_native_shared_library_exports() -> None:
    so = Path("src/yolo_patch_forge/fourspeed/native/fourspeed_engine.so")
    if not so.exists():
        return
    lib = ctypes.CDLL(str(so))
    for sym in (
        "fs_create",
        "fs_prepare",
        "fs_run",
        "fs_get_io_ptrs",
        "fs_run_static",
        "fs_run_e2e_sparse",
        "fs_run_e2e_rgb",
        "fs_memory_stats",
        "fs_fusion_stats",
        "fs_profile_ops",
        "fs_last_error",
        "fs_destroy",
    ):
        assert hasattr(lib, sym), f"missing C ABI symbol {sym}"


def test_ir_v2_schema_if_present() -> None:
    ir_path = Path("runs/fourspeed/yolo11s_ir_v2.json")
    if not ir_path.exists():
        return
    ir = json.loads(ir_path.read_text())
    assert ir["model"] == "yolo11s"
    assert ir["num_ops"] == 116
    assert ir["num_tensors"] == 121
    assert ir["ops"][-1]["op"] == "detect_decode"
    assert Path(ir["weights_file"]).exists()


def test_algebraic_fusion_classes_importable() -> None:
    assert FoldedBottleneckC3k2 is not None
    assert FusedC3k is not None


def test_coreml_preallocated_io_if_present() -> None:
    from yolo_patch_forge.fourspeed.coreml_engine import BUILD, ROOT, CoreML

    if not (BUILD / "fourspeed_metal.dylib").exists():
        return
    rng = np.random.default_rng(42)
    for version in (6, 7):
        if not (ROOT / f"yolo11s_r{version}_b1.mlmodelc").exists():
            continue
        with CoreML(version) as engine:
            for h, w in ((427, 640), (307, 288), (302, 500)):
                rgb = rng.integers(0, 256, (h, w, 3), dtype=np.uint8)
                expected = letterbox_rgb(rgb)[0]
                actual = engine.letterbox(rgb)[0].transpose(1, 2, 0)
                np.testing.assert_array_equal(np.rint(actual.astype(np.float32) * 255), expected)

            def snapshot():
                out = engine.output
                return [x.copy() for x in (out if isinstance(out, tuple) else (out,))]

            engine.run_e2e_rgb(rgb)
            first = snapshot()
            x = engine.input.copy()
            engine.input.fill(0)
            engine.run_fp16(x)
            for before, after in zip(first, snapshot(), strict=True):
                assert np.isfinite(before).all()
                np.testing.assert_array_equal(before, after)
            with np.testing.assert_raises(ValueError):
                engine.run_fp16(x.astype(np.float32))
            with np.testing.assert_raises(ValueError):
                engine.letterbox(rgb[:, ::-1])


def test_standalone_mac_buffers_and_color(monkeypatch) -> None:
    from yolo_patch_forge.fourspeed import standalone_mac

    bundle = Path("runs/fourspeed/fourspeed-yolo11s-macos-arm64").resolve()
    if not (bundle / "fourspeed_metal.dylib").exists():
        return
    import cv2

    monkeypatch.setattr(standalone_mac, "_ROOT", bundle)
    bgr = cv2.imread(str(bundle / "sample_bus.jpg"))
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    for backend in ("ane", "metal"):
        with standalone_mac.FourSpeedDetector(backend) as detector:
            saved = detector(rgb)
            assert len(saved) > 1 and saved.flags.owndata
            view = detector.detect_bgr(bgr, copy=False)
            assert np.shares_memory(view, detector._out)
            np.testing.assert_array_equal(view, saved)
            np.testing.assert_array_equal(detector(bgr[:, :, ::-1], max_det=1), saved[:1])
            np.testing.assert_array_equal(detector(rgb, max_det=301), saved)
            for limit in (0, 8401):
                with np.testing.assert_raises(ValueError):
                    detector(rgb, max_det=limit)
        with np.testing.assert_raises(RuntimeError):
            detector(rgb)


def test_yolovfast_sparse_nms_and_strides():
    from yolo_patch_forge.fourspeed.yolovfast_pkg.detector import decode

    # Core ML may pad each output row to a multiple of 32 elements.
    heads = [
        np.full((c, side, (side + 31) // 32 * 32), -20, np.float16)[:, :, :side]
        for c in (64, 80, 1)
        for side in (80, 40, 20)
    ]
    out = np.empty((3, 6), np.float32)
    assert decode(heads, 0.25, 0.45, out, 640, 480).shape == (0, 6)
    for x, label in ((10, 0), (11, 0), (12, 3)):
        heads[5][label, 10, x] = heads[8][0, 10, x] = 2
    rows = decode(heads, 0.25, 0.45, out, 640, 480)
    np.testing.assert_array_equal(rows[:, 5], [0, 3])
    np.testing.assert_array_equal(rows[0, :4], [96, 16, 576, 480])
    assert len(decode(heads, 1, 0.45, out, 640, 480)) == 0
    assert len(decode(heads, 0.25, 0.45, out[:1], 640, 480)) == 1


def test_yolovfast_resize_rounds_each_axis():
    from yolo_patch_forge.fourspeed.yolovfast_pkg._coreml import _resize as resize

    pixels = np.array([[0, 1], [0, 0]], np.uint8)
    rgb = np.repeat(pixels[:, :, None], 3, axis=2)
    np.testing.assert_array_equal(resize(rgb, 1, 1), np.ones((1, 1, 3), np.uint8))
    large = np.arange(18 * 12 * 3, dtype=np.uint16).astype(np.uint8).reshape(18, 12, 3)
    np.testing.assert_array_equal(resize(large, 4, 6), large[1::3, 1::3])
    constant = np.full((37, 57, 3), 114, np.uint8)
    np.testing.assert_array_equal(resize(constant, 640, 415), np.full((415, 640, 3), 114))


def test_yolovfast_metadata_and_legacy_inference(tmp_path):
    from yolo_patch_forge.fourspeed.yolovfast_pkg import detector

    shapes = [(1, c, n, n) for c in (4, 3, 1) for n in (12, 6)]
    meta = detector.load_meta(tmp_path, 96, shapes)
    assert meta["strides"] == [8, 16]
    assert meta["names"] == ["0", "1", "2"]
    assert meta["end2end"] and meta["reg_max"] == 1
    meta.update(names=["fox", "owl", "bird"], end2end=False)
    path = tmp_path / detector.FILENAME
    path.write_text(json.dumps(meta))
    assert detector.load_meta(tmp_path, 96, shapes) == meta
    for bad in (dict(nc=1), dict(grid_sizes=[12]), dict(format_version=1), dict(imgsz=95)):
        path.write_text(json.dumps(meta | bad))
        with np.testing.assert_raises(ValueError):
            detector.load_meta(tmp_path, 96, shapes)
    path.write_text(json.dumps(meta))
    with np.testing.assert_raises(ValueError):
        detector.load_meta(tmp_path, 96, shapes[:-1])


@torch.no_grad()
def test_yolovfast_topk_matches_detect():
    from ultralytics.nn.modules import Detect

    from yolo_patch_forge.fourspeed.yolovfast_pkg.detector import decode

    rng = np.random.default_rng(7)
    for nc in (1, 3, 80):
        head = Detect(nc=nc, ch=(16, 32))
        head.max_det = 5
        boxes = [np.full((4, n, n), 0.25, np.float16) for n in (4, 2)]
        logits = [rng.uniform(-8, -1, (nc, n, n)).astype(np.float16) for n in (4, 2)]
        logits[0][0, 0, 0] = 8
        if nc > 1:
            logits[0][1, 0, 0] = 7
        logits[1][0, 1, 1] = 6
        gates = [x.max(0, keepdims=True) for x in logits]
        xyxy = [
            [(x + 0.25) * s, (y + 0.25) * s, (x + 0.75) * s, (y + 0.75) * s]
            for s in (8, 16)
            for y in range(32 // s)
            for x in range(32 // s)
        ]
        scores = torch.from_numpy(np.concatenate([x.reshape(nc, -1) for x in logits], 1).T).float()
        preds = torch.cat((torch.tensor(xyxy), scores.sigmoid()), 1)[None]
        for agnostic in (True, False):
            head.agnostic_nms = agnostic
            expected = head.postprocess(preds)[0].numpy()
            for conf in (0, 0.25, 0.5, 1):
                rows = decode(
                    boxes + logits + gates,
                    conf,
                    0,
                    np.empty((5, 6), np.float32),
                    32,
                    32,
                    imgsz=32,
                    strides=(8, 16),
                    reg_max=1,
                    end2end=True,
                    agnostic_nms=agnostic,
                )
                np.testing.assert_allclose(rows, expected[expected[:, 4] > conf], atol=1e-7)


def test_yolovfast_stable_ties_and_custom_dfl():
    from yolo_patch_forge.fourspeed.yolovfast_pkg.detector import decode

    logits = np.ones((3, 2, 2), np.float16)
    gate = logits[:1]
    out = np.empty((2, 6), np.float32)
    heads = [np.full((4, 2, 2), 0.5, np.float16), logits, gate]
    rows = decode(heads, 0, 0, out, 32, 32, imgsz=32, strides=(16,), reg_max=1, end2end=True)
    np.testing.assert_array_equal(rows[:, :4], [[0, 0, 16, 16]] * 2)
    np.testing.assert_array_equal(rows[:, 5], [0, 1])
    heads[0] = np.zeros((8, 2, 2), np.float16)
    rows = decode(heads, 0, 0, out, 32, 32, imgsz=32, strides=(16,), reg_max=2)
    np.testing.assert_array_equal(rows[:, :4], [[0, 0, 16, 16], [16, 0, 32, 16]])


@torch.no_grad()
def test_yolovfast_rewrites_every_block_and_selects_one_to_one():
    from ultralytics.nn.tasks import DetectionModel

    from yolo_patch_forge.fourspeed.yolovfast_pkg.export import _metadata, _prepare

    cfg = {
        "nc": 3,
        "reg_max": 1,
        "end2end": True,
        "backbone": [
            [-1, 1, "Conv", [16, 3, 2]],
            [-1, 1, "Conv", [32, 3, 2]],
            [-1, 1, "Conv", [128, 3, 2]],
            [-1, 2, "C3k2", [128, True]],
            [-1, 2, "C2PSA", [128]],
            [-1, 1, "Conv", [128, 3, 2]],
        ],
        "head": [[[4, 5], 1, "Detect", ["nc"]]],
    }
    model = DetectionModel(cfg, verbose=False)
    model.names = {0: "fox", 1: "owl", 2: "bird"}
    with np.testing.assert_raises(ValueError):
        _metadata(model, "tiny", 99, "auto", True)
    head = model.model[-1]
    if hasattr(head, "_end2end"):
        del head._end2end
    meta = _metadata(model, "tiny", 96, "auto", None)
    assert meta["end2end"]
    assert not _metadata(model, "tiny", 96, (), False)["end2end"]
    meta = _metadata(model, "tiny", 96, "auto", True)
    assert meta["tanh_modules"] == [0, 4] and meta["names"][2] == "bird"
    assert meta["grid_sizes"] == [12, 6]
    branch = model.model[-1].one2one_cv2
    x = torch.rand(1, 3, 96, 96)
    layers = _prepare(model, meta, x).model
    assert layers[-1].cv2 is branch
    assert all(type(m).__name__ == "FusedC3k" for m in layers[3].m)
    assert all(type(m.attn).__name__ == "SpatialAttention" for m in layers[4].m)
    outputs = model(x)
    assert len(outputs) == 6
    for i in range(2):
        torch.testing.assert_close(outputs[i + 4], outputs[i + 2].amax(1, keepdim=True))
    with np.testing.assert_raises_regex(ValueError, "Detect head"):
        _metadata(model, "invalid", 96, (), None)


@torch.no_grad()
def test_yolovfast_area_attention_and_single_residual():
    from ultralytics.nn.tasks import DetectionModel

    from yolo_patch_forge.fourspeed.yolovfast_pkg.export import _metadata, _prepare

    cfg = {
        "nc": 1,
        "backbone": [
            [-1, 1, "Conv", [32, 3, 2]],
            [-1, 1, "Conv", [64, 3, 2]],
            [-1, 1, "C3k2", [64, False]],
            [-1, 1, "Conv", [128, 3, 2]],
            [-1, 1, "A2C2f", [128, True, 4]],
        ],
        "head": [[[2, 4], 1, "Detect", ["nc"]]],
    }
    model = DetectionModel(cfg, verbose=False)
    with np.testing.assert_raises_regex(ValueError, "one-to-one"):
        _metadata(model, "area", 96, (), True)
    with np.testing.assert_raises_regex(ValueError, "indices"):
        _metadata(model, "area", 96, (-1,), None)
    meta = _metadata(model, "area", 96, (), None)
    assert not meta["tanh_modules"] and not meta["end2end"]
    x = torch.rand(1, 3, 96, 96)
    layers = _prepare(model, meta, x).model
    assert type(layers[2]).__name__ == "FoldedBottleneckC3k2"
    assert all(type(block.attn).__name__ == "SpatialAttention" for block in layers[4].m[0])
    outputs = model(x)
    torch.testing.assert_close(outputs[2], outputs[4])


def test_yolovfast_export_cli_activation_selection():
    from yolo_patch_forge.fourspeed.yolovfast_pkg.export import _parse_args

    assert _parse_args(["model.pt"]).tanh_modules == "auto"
    assert _parse_args(["model.pt", "--tanh-modules"]).tanh_modules == []
    args = _parse_args(["model.pt", "--tanh-modules", "0", "10", "--imgsz", "416", "--end2end"])
    assert args.tanh_modules == [0, 10] and args.imgsz == 416 and args.end2end


def test_yolovfast_cache_and_local_resolution(monkeypatch, tmp_path):
    from yolo_patch_forge.fourspeed.yolovfast_pkg import YOLO, detector, export, speedup

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("YOLOVFAST_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setattr(detector, "_MODELS", tmp_path / "_models")
    calls = []
    meta = detector.metadata("local", 640, 1, 1, [8], ["cat"], True, False, [])

    def compile_model(model, dest, **options):
        dest.mkdir(parents=True, exist_ok=True)
        (dest / detector.FILENAME).write_text(json.dumps(meta))
        (dest / "coremldata.bin").touch()
        calls.append((model, dest, options))
        return dest

    def load(path, *args):
        assert path.is_dir()
        return SimpleNamespace(meta=meta, resources=ExitStack())

    monkeypatch.setattr(export, "export_weights", compile_model)
    monkeypatch.setattr(detector._coreml, "Model", load)
    with pytest.raises(FileNotFoundError, match="local"):
        speedup("unavailable", backend="coreml")
    pt = tmp_path / "local.pt"
    pt.write_bytes(b"first")
    with speedup(pt, cache_dir=tmp_path / "cache", backend="coreml") as det:
        assert det.names == ("cat",)
    with YOLO("local", conf=0.5, backend="coreml"):
        assert len(calls) == 1
    assert calls[0][0] == pt and calls[0][2]["imgsz"] == 640
    # This fixture must still resolve to the bundle compiled by yolovfast 1.1.
    assert calls[0][1].name == "local-27c81363aecc.mlmodelc"
    pt.write_bytes(b"second")
    for options in ({}, {"tanh_modules": ()}, {"end2end": True}):
        speedup(pt, backend="coreml", **options).close()
    assert len({dest for _, dest, _ in calls}) == 4
    with pytest.raises(ValueError, match="imgsz"):
        speedup(calls[0][1], imgsz=416, backend="coreml")


def test_yolovfast_live_cache_identity():
    from ultralytics.nn.tasks import DetectionModel

    from yolo_patch_forge.fourspeed.yolovfast_pkg import export_weights
    from yolo_patch_forge.fourspeed.yolovfast_pkg.export import fingerprint

    cfg = {"nc": 1, "backbone": [[-1, 1, "Conv", [16, 3, 2]]], "head": [[[0], 1, "Detect", ["nc"]]]}
    raw = DetectionModel(cfg, verbose=False)
    with pytest.raises(ValueError, match="out_dir"):
        export_weights(raw)

    def digest(size=640):
        return fingerprint(raw, imgsz=size, tanh_modules="auto", end2end=None)[1].hexdigest()

    initial = digest()
    assert digest() == initial != digest(320)
    raw.names[0] = "fox"
    renamed = digest()
    assert renamed != initial
    with torch.no_grad():
        next(raw.parameters()).add_(1)
    assert digest() != renamed


_RUNS = Path("runs/fourspeed").resolve()
_BUNDLE = _RUNS / "models/yolo11s_ane.mlmodelc"
_on_mac = pytest.mark.skipif(
    sys.platform != "darwin" or not _BUNDLE.is_dir(), reason="needs M2 bundle"
)


@_on_mac
def test_yolovfast_numpy_only(tmp_path, monkeypatch):
    from yolo_patch_forge.fourspeed import yolovfast_pkg
    from yolo_patch_forge.fourspeed.yolovfast_pkg import detector, export

    src = Path(yolovfast_pkg.__file__).parent
    package = tmp_path / "yolovfast"
    shutil.copytree(src, package, ignore=shutil.ignore_patterns("__pycache__"))
    (package / "_models").symlink_to(_BUNDLE.parent, target_is_directory=True)
    script = """
import sys
sys.path.insert(0, sys.argv[1])

class Block:
    def find_spec(self, name, *args):
        if name.split('.')[0] in {'torch', 'ultralytics', 'coremltools', 'cv2', 'PIL'}:
            raise AssertionError(name)
sys.meta_path.insert(0,Block())
import numpy as np
from yolovfast import YOLO, speedup
frame = np.zeros((480, 640, 3), np.uint8)
for det in (YOLO(), speedup(), speedup("yolo11s"), speedup(sys.argv[2]), speedup("cold.pt")):
    with det:
        assert det.meta['model_name'] == 'yolo11s'
        np.testing.assert_array_equal(det(frame), det.detect_bgr(frame))
assert 'yolovfast.export' not in sys.modules
"""
    pt = tmp_path / "cold.pt"
    pt.write_bytes(b"cached")

    def compile_once(model, dest, **options):
        dest.symlink_to(_BUNDLE, target_is_directory=True)
        return dest

    monkeypatch.setenv("YOLOVFAST_CACHE_DIR", str(tmp_path))
    monkeypatch.setattr(export, "export_weights", compile_once)
    detector._resolve_model(pt, None, backend="coreml")
    subprocess.run(
        [sys.executable, "-I", "-c", script, tmp_path, _BUNDLE], cwd=tmp_path, check=True
    )


@_on_mac
@torch.no_grad()
def test_yolovfast_live_and_checkpoint_parity(tmp_path, monkeypatch):
    pytest.importorskip("coremltools")
    import cv2
    from ultralytics import YOLO
    from ultralytics.utils import ASSETS

    from yolo_patch_forge.fourspeed.yolovfast_pkg import export, speedup

    pt = _RUNS / "yolo11s.pt"
    if not pt.is_file():
        pytest.skip("needs local YOLO11s checkpoint")
    u = YOLO(pt)
    x = torch.rand(1, 3, 320, 320)
    before = u.model(x)
    rgb = cv2.imread(str(ASSETS / "bus.jpg"))[..., ::-1]
    with pytest.raises(ValueError, match="imgsz"):
        speedup(_BUNDLE, imgsz=320)
    with speedup(_BUNDLE) as ref:
        expected = ref(rgb)
        assert len(expected) > 1
    for model in (pt, u):
        with speedup(model, cache_dir=tmp_path) as det:
            np.testing.assert_array_equal(det(rgb), expected)
    assert type(u.model.model[-1]).__name__ == "Detect"
    torch.testing.assert_close(before, u.model(x), atol=0, rtol=0)
    monkeypatch.setattr(export, "export_weights", lambda *_a, **_kw: pytest.fail("recompiled"))
    for model in (pt, u, u.model):
        with speedup(model, cache_dir=tmp_path) as det:
            np.testing.assert_array_equal(det(rgb), expected)
