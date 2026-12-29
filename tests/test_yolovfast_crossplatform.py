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


@pytest.mark.parametrize("scale", [2, 3])
def test_integer_resize_matches_rounded_pairs_and_center_samples(scale):
    from yolo_patch_forge.fourspeed.yolovfast_pkg._coreml import _resize

    image = np.random.default_rng(123).integers(
        256, size=(67 * scale, 89 * scale, 3), dtype=np.uint8
    )
    if scale == 2:
        x = (image[:, ::2].astype(np.uint16) + image[:, 1::2] + 1) // 2
        expected = ((x[::2] + x[1::2] + 1) // 2).astype(np.uint8)
    else:
        expected = image[1::3, 1::3]
    np.testing.assert_array_equal(_resize(image, 89, 67), expected)


@pytest.mark.skipif(sys.platform != "darwin", reason="requires Accelerate")
def test_apple_half_planes_match_portable_resize_with_padding():
    from yolo_patch_forge.fourspeed.yolovfast_pkg._coreml import Buffer, _half_planes, _resize

    rng = np.random.default_rng(21)
    for h, w in [(1, 1), (31, 17), (360, 640), (640, 360)]:
        image = rng.integers(256, size=(2 * h, 2 * w, 3), dtype=np.uint8)
        out = np.full((3, h, w + 16), 127, dtype=np.uint8)
        _half_planes(image, [Buffer(p.ctypes.data, h, w, w + 16) for p in out])
        np.testing.assert_array_equal(out[:, :, :w], _resize(image, w, h).transpose(2, 0, 1))
        assert (out[:, :, w:] == 127).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA GPU")
def test_cuda_exact_letterbox_changing_shapes():
    from types import SimpleNamespace

    from yolo_patch_forge.fourspeed.yolovfast_pkg._coreml import _resize
    from yolo_patch_forge.fourspeed.yolovfast_pkg._torch import Letterbox

    size = 96
    transform = Letterbox(size, True)
    model = SimpleNamespace(input=torch.empty(1, 3, size, size, device="cuda", dtype=torch.float16))
    rng = np.random.default_rng(123)
    for h, w in [(61, 80), (79, 55), (144, 192), (216, 288), (73, 96), (410, 600)]:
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
