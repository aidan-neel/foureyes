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


@pytest.mark.skipif(not IR.exists(), reason="Requires YOLO11s IR v2")
def test_sparse_matches_dense_with_overflow():
    from yolo_patch_forge.fourspeed.metal_rounds import PROMOTE

    rgb = np.random.default_rng(10).integers(256, size=(321, 487, 3), dtype=np.uint8)
    with MetalEngine(raw_heads=True, optimization=1, promote=PROMOTE) as e:
        for threshold in (1, 0, 0.001, 0.25):
            sparse = e.run_e2e_rgb(rgb, threshold).copy()
            dense = e.run_static()
            assert np.isfinite(dense).all()
            if threshold == 0:
                assert (dense[0, 4:].max(axis=0) > 0).sum() > 512
            expected = e.post(dense, rgb.shape[:2], threshold)
            np.testing.assert_allclose(sparse, expected, atol=2e-4, rtol=1e-5)
        with pytest.raises(RuntimeError):
            e.run_e2e_rgb(rgb, -0.1)


@pytest.mark.skipif(not IR.exists(), reason="Requires YOLO11s IR v2")
def test_prefix_graph():
    with MetalEngine(tap=43) as e:
        e.input.fill(0.5)
        result = e.run_static()
        assert result.shape == (1, 512, 20, 20)
        assert np.isfinite(result).all()
        with pytest.raises(RuntimeError):
            e.run_e2e_rgb(np.zeros((640, 640, 3), np.uint8))


@pytest.mark.skipif(not IR.exists(), reason="Requires YOLO11s IR v2")
def test_neon_raw_heads():
    from yolo_patch_forge.fourspeed.coreml_rounds import dense
    from yolo_patch_forge.fourspeed.round8_eval import METAL

    rgb = np.random.default_rng(91).integers(256, size=(427, 640, 3), dtype=np.uint8)
    with MetalEngine(**METAL) as e, MetalEngine(None) as post:
        for conf in (0.001, 0.25, 1):
            actual = e.run_e2e_rgb(rgb, conf).copy()
            pixels = np.rint(e.input[0].transpose(1, 2, 0).astype(np.float32) * 255)
            np.testing.assert_array_equal(pixels, letterbox_rgb(rgb)[0])
            heads = tuple(x.copy() for x in e.output)
            for x, y in zip(heads, e.run_static(), strict=True):
                np.testing.assert_array_equal(x, y)
            expected = post.post(dense(heads), rgb.shape[:2], conf)
            np.testing.assert_allclose(actual, expected, atol=2e-4, rtol=1e-5)
    with pytest.raises(ValueError):
        MetalEngine(**METAL, nhwc=True)


def test_round8_ane_replay():
    from yolo_patch_forge.fourspeed.coreml_engine import ROOT, CoreML

    if not (ROOT / "yolo11s_r8_b1.mlmodelc").exists():
        pytest.skip("Requires the R8 compiled MLProgram")
    rgb = np.random.default_rng(11).integers(256, size=(427, 640, 3), dtype=np.uint8)
    with CoreML(8) as e:
        e.run_e2e_rgb(rgb)
        expected = tuple(x.copy() for x in e.output)
        assert len(expected) == 6
        for a, b in zip(expected, e.run_fp16(e.input.copy()), strict=True):
            assert np.isfinite(a).all()
            np.testing.assert_array_equal(a, b)
