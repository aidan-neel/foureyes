"""Cross-platform (CUDA/CPU) end-to-end tests for yolovfast."""

import sys

import numpy as np
import pytest
import torch

from yolo_patch_forge.fourspeed.yolovfast_pkg import speedup


def _tiny_model(head="Detect"):
    from ultralytics.nn.tasks import DetectionModel

    cfg = {
        "nc": 2,
        "backbone": [
            [-1, 1, "Conv", [16, 3, 2]],
            [-1, 1, "Conv", [32, 3, 2]],
            [-1, 1, "Conv", [32, 3, 2]],
        ],
        "head": [[[1, 2], 1, head, ["nc"]]],
    }
    if head == "v10Detect":
        cfg["end2end"] = True
    model = DetectionModel(cfg, verbose=False)
    model.names = {0: "fox", 1: "owl"}
    return model


def test_yolovfast_torch_cpu_end_to_end(tmp_path):
    raw = _tiny_model()
    rgb = np.full((64, 96, 3), 114, np.uint8)
    with speedup(raw, imgsz=64, backend="cpu", cache_dir=tmp_path) as det:
        assert det.backend == "cpu" and det.names == ("fox", "owl")
        assert type(raw.model[-1]).__name__ == "Detect"
        boxes_rgb = det(rgb)
        boxes_bgr = det.detect_bgr(rgb[:, :, ::-1])
        assert boxes_rgb.ndim == 2 and boxes_rgb.shape[1] == 6
        np.testing.assert_array_equal(boxes_rgb, boxes_bgr)
    cached = list(tmp_path.glob("*.torch"))
    assert len(cached) == 1 and (cached[0] / "model.ts").is_file()
    with speedup(cached[0], backend="cpu") as det2:
        assert det2.backend == "cpu"
        np.testing.assert_array_equal(det2(rgb), boxes_rgb)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA GPU")
def test_yolovfast_torch_cuda_end_to_end(tmp_path):
    raw = _tiny_model()
    rgb = np.full((64, 96, 3), 114, np.uint8)
    with speedup(raw, imgsz=64, backend="cuda", cache_dir=tmp_path) as det:
        assert det.backend == "cuda"
        boxes_rgb = det(rgb)
        boxes_bgr = det.detect_bgr(rgb[:, :, ::-1])
        np.testing.assert_array_equal(boxes_rgb, boxes_bgr)


def test_v10_one_to_one_dfl(tmp_path):
    raw = _tiny_model("v10Detect")
    with speedup(raw, imgsz=64, conf=0, max_det=10, backend="cpu", cache_dir=tmp_path) as det:
        assert det.end2end and det.meta["reg_max"] == 16
        rows = det(np.zeros((64, 64, 3), np.uint8))
        assert rows.shape == (10, 6) and np.isfinite(rows).all()
        assert np.all(np.diff(rows[:, 4]) <= 0)
    assert raw.model[-1].cv2 is not None


@pytest.mark.parametrize("agnostic", [False, True])
def test_block_nms_preserves_greedy_order_across_blocks(agnostic):
    from yolo_patch_forge.fourspeed.yolovfast_pkg.detector import _nms

    # Box 63 suppresses 64, but 64 must never suppress 65.
    x = np.arange(140, dtype=np.float32) * 20
    x[64:66] = x[63] + np.array([3, 6])
    x[129] = x[2]
    boxes = np.stack((x, x * 0, x + 10, x * 0 + 10), axis=1)
    labels = np.zeros(len(x), dtype=np.int64)
    labels[129] = 1
    expected = [i for i in range(len(x)) if i != 64 and not (agnostic and i == 129)]
    for limit in (1, 65, 300):
        kept = _nms(boxes, labels, np.arange(len(x)), 0.5, agnostic, limit)
        assert kept == expected[:limit]


@pytest.mark.parametrize("scale", [2, 3, 4, 5, 6, 7, 8])
def test_integer_resize_matches_rounded_pairs_and_center_samples(scale):
    from yolo_patch_forge.fourspeed.yolovfast_pkg._coreml import _resize

    image = np.random.default_rng(123).integers(
        256, size=(67 * scale, 89 * scale, 3), dtype=np.uint8
    )
    mid = scale // 2
    if scale % 2 == 0:
        a, b = slice(mid - 1, None, scale), slice(mid, None, scale)
        x = (image[:, a].astype(np.uint16) + image[:, b] + 1) // 2
        expected = ((x[a] + x[b] + 1) // 2).astype(np.uint8)
    else:
        expected = image[mid::scale, mid::scale]
    np.testing.assert_array_equal(_resize(image, 89, 67), expected)


@pytest.mark.skipif(sys.platform != "darwin", reason="requires Accelerate")
@pytest.mark.parametrize("scale", [2, 3])
def test_apple_planes_match_portable_resize_with_padding(scale):
    from yolo_patch_forge.fourspeed.yolovfast_pkg._coreml import (
        Buffer,
        _half_planes,
        _resize,
        _sample_planes,
    )

    rng = np.random.default_rng(21)
    for h, w in [(1, 1), (31, 17), (360, 640), (640, 360)]:
        image = rng.integers(256, size=(scale * h, scale * w, 3), dtype=np.uint8)
        out = np.full((3, h, w + 16), 127, dtype=np.uint8)
        buffers = [Buffer(p.ctypes.data, h, w, w + 16) for p in out]
        if scale == 2:
            _half_planes(image, buffers)
        else:
            _sample_planes(image.ctypes.data + 9 * w + 3, buffers, 27 * w, 9)
        np.testing.assert_array_equal(out[:, :, :w], _resize(image, w, h).transpose(2, 0, 1))
        assert (out[:, :, w:] == 127).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA GPU")
@pytest.mark.parametrize("layout", [torch.contiguous_format, torch.channels_last])
def test_cuda_exact_letterbox_changing_shapes(layout):
    from types import SimpleNamespace

    from yolo_patch_forge.fourspeed.yolovfast_pkg._coreml import _resize
    from yolo_patch_forge.fourspeed.yolovfast_pkg._torch import Letterbox

    size = 96
    transform = Letterbox(size, True)
    tensor = torch.empty(1, 3, size, size, device="cuda", dtype=torch.float16, memory_format=layout)
    model = SimpleNamespace(input=tensor)
    rng = np.random.default_rng(123)
    for h, w in [(61, 80), (79, 55), (144, 192), (216, 288), (73, 96), (410, 600), (324, 576)]:
        nh, nw = (round(v * size / max(h, w)) for v in (h, w))
        top, left = (size - nh) // 2, (size - nw) // 2
        for bgr in (True, False):
            image = rng.integers(256, size=(h, w, 3), dtype=np.uint8)
            canvas = np.full((size, size, 3), 114, np.uint8)
            resized = _resize(image, nw, nh)
            canvas[top : top + nh, left : left + nw] = resized[..., ::-1] if bgr else resized
            transform(model, image, bgr)
            expected = torch.from_numpy(canvas).cuda().permute(2, 0, 1).half() * (1 / 255)
            torch.testing.assert_close(model.input[0], expected, rtol=0, atol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA GPU")
@pytest.mark.parametrize("head", ["Detect", "v10Detect"])
def test_cuda_sparse_overflow_matches_dense_decode(tmp_path, head):
    from yolo_patch_forge.fourspeed.yolovfast_pkg.detector import decode

    rgb = np.random.default_rng(23).integers(256, size=(64, 64, 3), dtype=np.uint8)
    with speedup(_tiny_model(head), imgsz=64, backend="cuda", conf=0, cache_dir=tmp_path) as det:
        sparse = det(rgb)
        # At zero confidence all 320 anchors pass the gate, exceeding the graph's 128 slots.
        heads = det._ctx.forward()
        assert sum(m.size for m in heads[4:]) == 320
        dense = decode(heads, 0, 0.45, np.empty((300, 6), np.float32), 64, 64, **det._params)
        assert len(dense) > 0
        np.testing.assert_array_equal(sparse, dense)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA GPU")
def test_cuda_dynamic_fallback_without_static_nonzero(tmp_path, monkeypatch):
    def unavailable(*args, **kwargs):
        raise NotImplementedError

    rgb = np.full((64, 64, 3), 114, np.uint8)
    raw = _tiny_model()
    with speedup(raw, backend="cuda", imgsz=64, conf=0, cache_dir=tmp_path) as det:
        expected = det(rgb)
    monkeypatch.setattr(torch, "nonzero_static", unavailable, raising=False)
    with speedup(raw, backend="cuda", imgsz=64, conf=0, cache_dir=tmp_path) as det:
        assert det._ctx._ids is None
        np.testing.assert_array_equal(det(rgb), expected)
    with speedup(raw, backend="cuda", imgsz=64, conf=1, fast=False, cache_dir=tmp_path) as det:
        assert det(rgb).shape == (0, 6)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA GPU")
def test_cuda_bias_silu_matches_torch_half_rounding():
    from yolo_patch_forge.fourspeed.yolovfast_pkg._cuda import _kernel

    pytest.importorskip("cuda.bindings")
    bits = torch.arange(65536, device="cuda", dtype=torch.int32)
    x = bits.short().view(torch.float16).reshape(256, 256)
    activate = _kernel(x.get_device())
    for bias in (torch.zeros_like(x[0]), torch.linspace(-2, 2, 256, device="cuda").half()):
        actual = x.clone()
        activate(actual, bias)
        expected = torch.nn.functional.silu(x + bias)
        torch.testing.assert_close(actual, expected, atol=0, rtol=0, equal_nan=True)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA GPU")
def test_cuda_graph_and_optional_kernel_fallback_match_original(tmp_path, monkeypatch):
    from yolo_patch_forge.fourspeed.yolovfast_pkg import _cuda

    raw = _tiny_model()
    image = np.random.default_rng(30).integers(256, size=(85, 117, 3), dtype=np.uint8)
    options = dict(imgsz=64, backend="cuda", cache_dir=tmp_path, conf=0)
    with speedup(raw, fast=False, **options) as det:
        expected = det(image)
        heads = det._ctx.forward()
    with speedup(raw, **options) as det:
        np.testing.assert_array_equal(det(image), expected)
        for out, ref in zip(det._ctx.forward(), heads, strict=True):
            np.testing.assert_array_equal(out, ref)

    def missing(*args):
        raise ImportError("CUDA bindings unavailable")

    monkeypatch.setattr(_cuda, "_launcher", missing)
    with speedup(raw, **options) as det:
        assert det._ctx._fusion is None
        assert det._letterbox._resize_kernel is None
        np.testing.assert_array_equal(det(image), expected)
        for out, ref in zip(det._ctx.forward(), heads, strict=True):
            np.testing.assert_array_equal(out, ref)


@torch.inference_mode()
def test_layout_mismatch_rolls_back_before_capture():
    from yolo_patch_forge.fourspeed.yolovfast_pkg._cuda import prepare

    layer = torch.nn.Conv2d(3, 8, 3)
    image = torch.ones((1, 3, 8, 8)).contiguous(memory_format=torch.channels_last)
    model = torch.jit.trace(layer.eval(), image)
    original = model.weight.data_ptr(), model.weight.stride()
    layouts = []

    def forward(x):
        layouts.append(model.weight.is_contiguous(memory_format=torch.channels_last))
        return (model(x),)

    assert prepare(forward, image, (model(image) + 1,)) is None
    assert layouts == [False, True]
    assert (model.weight.data_ptr(), model.weight.stride()) == original


@pytest.mark.skipif(sys.platform != "darwin", reason="requires Core ML and Metal")
def test_apple_metal_matches_portable_pixels_and_resets_padding():
    import ctypes as c
    from pathlib import Path

    from yolo_patch_forge.fourspeed.yolovfast_pkg import _coreml as bridge

    bundle = Path("runs/fourspeed/models/yolo11s_ane.mlmodelc")
    if not bundle.is_dir():
        pytest.skip("needs M2 bundle")
    rng = np.random.default_rng(219)
    with speedup(bundle) as det:
        model, size = det._ctx, det.imgsz
        for h, w in [(480, 640), (720, 1280), (480, 640), (935, 600), (1080, 1920), (1, 2)]:
            image = rng.integers(256, size=(h, w, 3), dtype=np.uint8)
            nh, nw = (round(d * (size / max(w, h))) for d in (h, w))
            top, left = (size - nh) // 2, (size - nw) // 2
            canvas = np.full((size, size, 3), 114, np.uint8)
            canvas[top : top + nh, left : left + nw] = bridge._resize(image, nw, nh)
            for swap in (False, True):
                (det.detect_bgr if swap else det.detect_rgb)(image)
                if w == 1280:
                    assert det._letterbox.metal
                bridge.check(bridge.lock(model.pixel, 0))
                try:
                    data = c.string_at(bridge.base(model.pixel), 3 * size * model.row)
                finally:
                    bridge.check(bridge.unlock(model.pixel, 0))
                actual = np.frombuffer(data, np.float16).reshape(3, size, -1)[:, :, :size]
                expected = bridge.table[canvas].transpose(2, 0, 1)
                np.testing.assert_array_equal(actual, expected[::-1] if swap else expected)
