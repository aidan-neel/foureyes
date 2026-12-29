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
    sizes = [(61, 80), (79, 55), (144, 192), (216, 288), (73, 96), (410, 600)]
    # The last three use identical upload dimensions with different vertical weights.
    for h, w in sizes + [(324, 576), (323, 576), (325, 576)]:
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
        for boxes in det.detect_many([rgb, rgb]):
            np.testing.assert_array_equal(boxes, expected)
    with speedup(raw, backend="cuda", imgsz=64, conf=1, fast=False, cache_dir=tmp_path) as det:
        assert det(rgb).shape == (0, 6)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA GPU")
def test_cuda_bias_silu_matches_torch_half_rounding():
    from yolo_patch_forge.fourspeed.yolovfast_pkg._cuda import _kernel

    pytest.importorskip("cuda.bindings")
    bits = torch.arange(65536, device="cuda", dtype=torch.int32)
    x = bits.short().view(torch.float16).reshape(256, 256)
    activate, _ = _kernel(x.get_device())
    for bias in (torch.zeros_like(x[0]), torch.linspace(-2, 2, 256, device="cuda").half()):
        actual = x.clone()
        activate(actual, bias)
        expected = torch.nn.functional.silu(x + bias)
        torch.testing.assert_close(actual, expected, atol=0, rtol=0, equal_nan=True)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA GPU")
def test_cuda_activation_rejects_inexact_math(monkeypatch):
    from yolo_patch_forge.fourspeed.yolovfast_pkg import _cuda

    pytest.importorskip("cuda.bindings")
    launch = _cuda._launcher

    def faulty(device, name):
        if name == b"direct":
            return lambda tensors, *_: tensors[0].zero_()
        return launch(device, name)

    monkeypatch.setattr(_cuda, "_launcher", faulty)
    x = torch.randn(16, 16, dtype=torch.half, device="cuda")
    bias = x[0].clone()
    ref = torch.nn.functional.silu(x + bias)
    _cuda._kernel(x.get_device())[0](x, bias)
    assert torch.equal(x, ref)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA GPU")
def test_cuda_gather_preserves_anchor_order_and_level_boundaries():
    from yolo_patch_forge.fourspeed.yolovfast_pkg import _cuda

    pytest.importorskip("cuda.bindings")
    device = torch.cuda.current_device()
    gather = _cuda.gather_kernel(device)
    for sizes in [(7,), (7, 3), (9, 5, 2), (12, 6, 3, 1), (12, 6, 3, 2, 1)]:
        heads = [
            torch.randn(1, s, s, c, device=device, dtype=torch.half).permute(0, 3, 1, 2)
            for c in (4, 13, 1)
            for s in sizes
        ]
        n = len(sizes)
        rows = torch.cat(
            [torch.cat([t[0].flatten(1).T for t in heads[k : k + n]]) for k in (0, n)], dim=1
        )
        ids = torch.arange(len(rows), device=device).flip(0)
        if n > 4:
            assert gather(heads, ids) is None
            continue
        assert torch.equal(gather(heads, ids), rows[ids])
        assert gather(heads, ids[:0]).shape == (0, 17)
        assert gather(heads, ids.new_full((128,), -1)).count_nonzero() == 0
        heads[0] = heads[0].contiguous()
        assert gather(heads, ids) is None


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
    original = model.weight.clone()
    layouts = []

    def forward(x):
        layouts.append(model.weight.is_contiguous(memory_format=torch.channels_last))
        return (model(x),)

    assert prepare(forward, image, (model(image) + 1,)) is None
    assert layouts == [False, True]
    torch.testing.assert_close(model.weight, original, rtol=0, atol=0, check_stride=True)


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
        sizes = [(480, 640), (720, 1280), (480, 640), (935, 600), (1080, 1920)]
        for h, w in sizes + [(1440, 2560), (2160, 3840), (2159, 3840), (480, 640), (1, 2)]:
            image = rng.integers(256, size=(h, w, 3), dtype=np.uint8)
            nh, nw = (round(d * (size / max(w, h))) for d in (h, w))
            top, left = (size - nh) // 2, (size - nw) // 2
            canvas = np.full((size, size, 3), 114, np.uint8)
            canvas[top : top + nh, left : left + nw] = bridge._resize(image, nw, nh)
            for swap in (False, True):
                (det.detect_bgr if swap else det.detect_rgb)(image)
                if w == 1280:
                    assert det._letterbox.metal
                if w >= 2560:
                    metal = det._letterbox.metal
                    assert metal.last == (h, w) and metal.capacity <= 24 * size**2
                    assert len(metal.rows) == 2 * nh
                bridge.check(bridge.lock(model.pixel, 0))
                try:
                    data = c.string_at(bridge.base(model.pixel), 3 * size * model.row)
                finally:
                    bridge.check(bridge.unlock(model.pixel, 0))
                actual = np.frombuffer(data, np.float16).reshape(3, size, -1)[:, :, :size]
                expected = bridge.table[canvas].transpose(2, 0, 1)
                np.testing.assert_array_equal(actual, expected[::-1] if swap else expected)


def test_capture_cuda_requires_eval_and_cuda_input():
    from yolo_patch_forge.fourspeed.yolovfast_pkg import capture_cuda

    module = torch.nn.Identity()
    image = torch.zeros(1, 3, 16, 16)
    with pytest.raises(ValueError, match="eval-mode"):
        capture_cuda(module, image)
    with pytest.raises(ValueError, match="CUDA FP16"):
        capture_cuda(module.eval(), image)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA GPU")
def test_capture_cuda_frozen_grayscale_model():
    from yolo_patch_forge.fourspeed.yolovfast_pkg import capture_cuda

    x = torch.randn(1, 1, 32, 32, device="cuda")
    module = torch.nn.Conv2d(1, 8, kernel_size=3).eval().cuda()
    frozen = torch.jit.freeze(torch.jit.trace(module, x))
    fast = capture_cuda(frozen, x)
    torch.testing.assert_close(fast(x + 1), frozen(x + 1), rtol=0, atol=0)


@pytest.mark.parametrize("height,nh", [(217, 41), (600, 100), (2161, 360)])
def test_compact_upload_preserves_vertical_samples(height, nh):
    from yolo_patch_forge.fourspeed.yolovfast_pkg._coreml import _axis, _row_pairs

    image = np.arange(height * 3, dtype=np.int32).reshape(height, 3)
    indices, (top, bottom, fractions) = _row_pairs(height, nh)
    a, b, weights = _axis(height, nh, False)
    assert len(indices) == 2 * nh
    np.testing.assert_array_equal(image[indices][top], image[a])
    np.testing.assert_array_equal(image[indices][bottom], image[b])
    np.testing.assert_array_equal(fractions, weights)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA GPU")
def test_spatial_kernels_match_torch_with_splits_and_padding():
    from torch.nn import functional as F

    from yolo_patch_forge.fourspeed.yolovfast_pkg import _cuda

    pytest.importorskip("cuda.bindings")
    for h, w in [(1, 1), (2, 7), (13, 19), (80, 80)]:
        x = torch.randn((1, h, w, 64), device="cuda", dtype=torch.half).permute(0, 3, 1, 2)
        x[0, 0, 0, 0] = torch.nan
        x[:, 1] = -torch.inf
        x[:, 2] = -torch.arange(w, device="cuda").half() - 1
        a, b, c = x.split([8, 24, 32], 1)

        def exact(out, expected):
            torch.testing.assert_close(out, expected, rtol=0, atol=0, equal_nan=True)
            assert out.is_contiguous(memory_format=torch.channels_last)

        exact(_cuda._expand(x), F.interpolate(x, scale_factor=2))
        for parts in ([c, b], [a, x, b], [a, b, c, x]):
            exact(_cuda._join(parts), torch.cat(parts, 1))
        if torch.cuda.get_device_capability()[0] >= 8:
            for k, p in (([1, 5], [0, 2]), ([5, 1], [2, 0]), ([5, 5], [2, 2])):
                exact(_cuda._pool(x, k, [1, 1], p), F.max_pool2d(x, k, 1, p))

    assert _cuda._expand(x.float()) is None
    assert _cuda._join([x[:, 1:9], x]) is None
    assert _cuda._join([x, x[..., :-1]]) is None
    assert _cuda._join([x] * 5) is None
    assert _cuda._pool(x, [7, 7], [1, 1], [3, 3]) is None


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA GPU")
@pytest.mark.parametrize("dtype", [torch.half, torch.float32])
def test_capture_cuda_raw_head_preserves_structure_and_owned_results(dtype):
    from yolo_patch_forge.fourspeed.yolovfast_pkg import capture_cuda

    class Raw(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = torch.nn.Conv2d(3, 24, 1)

        def forward(self, x):
            y = self.conv(x)
            a, b = y.split([8, 16], dim=1)
            return {"level": (torch.cat([b, a], dim=1),), "skip": [x + 1]}

    module = Raw().eval().to(device="cuda", dtype=dtype)
    x = torch.rand((1, 3, 9, 11), device="cuda", dtype=dtype).to(memory_format=torch.channels_last)
    before = module.conv.weight.detach().clone()
    fast = capture_cuda(module, x)
    owned = fast(x)
    for image in (x + 1, x / 2, x - 1):
        raw = fast(image, copy=False)
        torch.testing.assert_close(raw, module(image), rtol=0, atol=0)
    torch.testing.assert_close(owned, module(x), rtol=0, atol=0)
    torch.testing.assert_close(before, module.conv.weight, rtol=0, atol=0, check_stride=True)
    with pytest.raises(ValueError, match="shape"):
        fast(x[:, :, :-1])
    with pytest.raises(ValueError, match="dtype"):
        fast(x.double())
    with torch.cuda.stream(torch.cuda.Stream()), pytest.raises(RuntimeError, match="stream"):
        fast(x)


def _check_many(det):
    rng = np.random.default_rng(941)
    sizes = [(96, 104), (96, 104), (64, 64), (79, 133), (96, 104)]
    frames = [rng.integers(256, size=(*size, 3), dtype=np.uint8) for size in sizes]
    expected = [det(frame) for frame in frames]
    assert det.detect_many([]) == []
    actual = det.detect_many((x[:, :, ::-1] for x in frames), bgr=True)
    with pytest.raises(TypeError):
        det.detect_many([frames[0], frames[0].astype(np.float32)])
    np.testing.assert_array_equal(det.detect_many(frames[:1])[0], expected[0])
    for a, b in zip(actual, expected, strict=True):
        np.testing.assert_array_equal(a, b)
        assert not np.shares_memory(a, det._out)


@pytest.mark.parametrize("backend", ["cpu", "cuda"])
@pytest.mark.parametrize("conf", [0.0, 1.0])
def test_ordered_frames_across_empty_and_overflow_results(tmp_path, backend, conf):
    if backend == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    with speedup(_tiny_model(), backend=backend, conf=conf, imgsz=64, cache_dir=tmp_path) as det:
        _check_many(det)
    with pytest.raises(RuntimeError, match="closed"):
        det.detect_many([])


def test_cpu_frame_pairs_and_sequential_fallback(tmp_path, monkeypatch):
    from yolo_patch_forge.fourspeed.yolovfast_pkg import _torch

    with speedup(_tiny_model(), backend="cpu", imgsz=64, conf=0, cache_dir=tmp_path) as det:
        threads = torch.get_num_threads()
        for count, enabled in [(4 * threads, True), (2 * threads, False)]:
            monkeypatch.setattr(
                _torch.os, "sched_getaffinity", lambda _, n=count: range(n), raising=False
            )
            assert det._ctx.can_pair() == enabled
            _check_many(det)
            assert torch.get_num_threads() == threads


@pytest.mark.skipif(sys.platform != "darwin", reason="requires Core ML")
@pytest.mark.parametrize("backings", [False, True])
def test_coreml_ordered_frames(backings):
    from pathlib import Path

    bundle = Path("runs/fourspeed/models/yolo11s_ane.mlmodelc")
    if not bundle.is_dir():
        pytest.skip("needs M2 bundle")
    with speedup(bundle, conf=0.01, backings=backings) as det:
        _check_many(det)
        assert det._ctx.spare[0].pixel.value != det._ctx.pixel.value
