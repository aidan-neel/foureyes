"""Fast CPU unit tests for FourSpeed YOLO11s optimization pipeline."""

from __future__ import annotations

import ctypes
import json
from pathlib import Path

import numpy as np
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
