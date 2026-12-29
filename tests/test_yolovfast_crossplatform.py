"""Cross-platform (CUDA/CPU) end-to-end tests for yolovfast."""

import numpy as np
import pytest
import torch

from yolo_patch_forge.fourspeed.yolovfast_pkg import speedup


def _tiny_model():
    from ultralytics.nn.tasks import DetectionModel

    cfg = {
        "nc": 2,
        "backbone": [
            [-1, 1, "Conv", [16, 3, 2]],
            [-1, 1, "Conv", [32, 3, 2]],
            [-1, 1, "Conv", [32, 3, 2]],
        ],
        "head": [[[1, 2], 1, "Detect", ["nc"]]],
    }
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
