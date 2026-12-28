"""Apple Silicon integration checks after running native_metal/build.sh."""

import numpy as np
import pytest

from yolo_patch_forge.fourspeed.coco_eval import letterbox_rgb
from yolo_patch_forge.fourspeed.metal_engine import BUILD, IR, MetalEngine

pytestmark = pytest.mark.skipif(
    not (BUILD / "fourspeed_metal.dylib").exists(), reason="Metal engine not built"
)


@pytest.mark.parametrize("nhwc", [False, True])
def test_letterbox(nhwc):
    with MetalEngine(None, nhwc=nhwc) as engine:
        for h, w in [(427, 640), (500, 375), (320, 240), (640, 640)]:
            rgb = np.random.default_rng(91).integers(256, size=(h, w, 3), dtype=np.uint8)
            x = engine.letterbox(rgb)[0]
            actual = np.rint((x if nhwc else x.transpose(1, 2, 0)).astype(np.float32) * 255)
            diff = np.abs(actual - letterbox_rgb(rgb)[0])
            assert diff.max() <= 1 and np.mean(diff == 0) >= 0.98
        with pytest.raises(ValueError):
            engine.letterbox(rgb[:, ::-1])


def test_class_aware_filter_and_nms():
    raw = np.zeros((1, 84, 8400), np.float32)
    raw[0, :4, :4] = np.array([320, 320, 160, 160])[:, None]
    raw[0, 4, :4] = [0.9, 0.8, 0.7, 0.25]
    raw[0, 5, 2] = 0.85
    with MetalEngine(None) as engine:
        for engine.gpu in (True, False):
            np.testing.assert_allclose(
                engine.post(raw, (240, 320)),
                [[120, 80, 200, 160, 0.9, 0], [120, 80, 200, 160, 0.85, 1]],
            )
        with pytest.raises(RuntimeError):
            engine.run_static()


@pytest.mark.skipif(not IR.exists(), reason="Requires YOLO11s IR v2")
def test_native_replay():
    with MetalEngine() as engine:
        rgb = np.full((320, 640, 3), 114, np.uint8)
        engine.run_e2e_rgb(rgb)
        expected = engine.output.copy()
        assert np.isfinite(expected).all() and expected.max() > 0
        np.testing.assert_array_equal(engine.run_static(), expected)
        np.testing.assert_array_equal(engine.run_fp16(engine.input.copy()), expected)
