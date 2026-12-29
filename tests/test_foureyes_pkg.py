"""CPU reference tests for the standalone NumPy runtime."""

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
import torch
from torch.nn import functional as functional

from yolo_patch_forge.defense.detectors import v3_roi_refine as roi
from yolo_patch_forge.defense.detectors import v3_scoring
from yolo_patch_forge.defense.foureyes_pkg import Guard, Stabilizer, mitigate
from yolo_patch_forge.defense.foureyes_pkg import _ops as ops
from yolo_patch_forge.defense.foureyes_pkg._names import MODEL_NAMES, source_tier
from yolo_patch_forge.defense.mitigate import dilate, fill
from yolo_patch_forge.defense.v3_letterbox import letterbox_rgb


@pytest.mark.parametrize(
    "shape", [(480, 640), (640, 640), (1080, 1920), (720, 1280), (1080, 810), (333, 500)]
)
def test_letterbox(shape):
    rgb = np.random.default_rng(4).integers(256, size=(*shape, 3), dtype=np.uint8)
    expected, rect = letterbox_rgb(rgb)
    actual, region = ops.letterbox_rgb(rgb)
    assert rect == region
    # Older OpenCV builds use a different integer rounding path for upscaling.
    tolerance = 1 if max(shape) < 640 else 0
    np.testing.assert_allclose(actual, expected, atol=tolerance)
    np.testing.assert_array_equal(ops.letterbox_rgb(rgb[..., ::-1], bgr=True)[0], actual)


@pytest.mark.parametrize("source,target", [(640, 576), (144, 640), (320, 173), (1, 12)])
def test_bilinear(source, target):
    image = np.random.default_rng(1).random((source, source), dtype=np.float32)
    expected = functional.interpolate(
        torch.from_numpy(image)[None, None],
        size=(target, target),
        mode="bilinear",
        align_corners=False,
    )
    np.testing.assert_allclose(
        ops.resize_bilinear(image, target, target), expected[0, 0], atol=6e-5
    )


def test_pool12():
    logits = np.random.default_rng(7).normal(size=(640, 640)).astype(np.float32)
    logits[-12:, -12:] += 5
    expected = functional.avg_pool2d(torch.from_numpy(logits)[None, None], 12, 1).amax()
    assert ops.pool12_score(logits) == pytest.approx(expected.item(), abs=3e-6)


@pytest.mark.parametrize("mode", ["prob", "soft_or", "logit"])
def test_fusion_fade(mode):
    first, second = np.random.default_rng(7).normal(size=(2, 32, 32)).astype(np.float32)
    weights = (0.55, 0.45)
    inputs = [torch.from_numpy(logits)[None, None] for logits in (first, second)]
    expected = v3_scoring._fuse_logits(inputs, weights, mode)
    fused = ops.fuse_logits(first, second, weights, mode)
    np.testing.assert_allclose(fused, expected[0, 0], atol=5e-6)
    for score in (1.0, 2.5, 2.8, 3.25, 4.0, 5.0):
        faded = v3_scoring.apply_cascade_fade(inputs[0], expected, torch.tensor([score]), 4.0, 1.5)
        np.testing.assert_allclose(
            ops.apply_cascade_fade(first, fused, score, 4.0, 1.5), faded[0, 0], atol=5e-6
        )


def test_proposals_and_blending():
    logits = np.full((640, 640), -12, np.float32)
    logits[4:34, 0:28] = 2
    logits[80:100, 90:124] = 1
    logits[384:604, 400:620] = 3
    pooled = functional.avg_pool2d(torch.from_numpy(logits)[None].sigmoid(), 4)[0].numpy()
    expected = roi._proposals(pooled, 640, 640, roi.RoiRefineConfig())
    windows = ops.roi_proposals(logits)
    assert windows == [(window.top, window.left, window.size) for window in expected]
    assert len(windows) == 2
    for top, left, size in windows:
        weight = roi._window(size, "flat_top", torch.device("cpu")).numpy()
        np.testing.assert_allclose(ops.flat_top_window(size), weight, atol=2e-6)
        before = logits[top : top + size, left : left + size].copy()
        ops.blend_roi(logits, np.ones((320, 320), np.float32), (top, left, size), 0.3)
        np.testing.assert_allclose(
            logits[top : top + size, left : left + size],
            before + (1 - before) * weight * 0.3,
            atol=1e-5,
        )


def test_components_and_dilation():
    rng = np.random.default_rng(411)
    prob = rng.random((54, 120), dtype=np.float32)
    mask = prob > 0.74
    for radius in (0, 1, 3, 12):
        np.testing.assert_array_equal(ops.dilate_ellipse(mask, radius), dilate(mask, radius))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
    expected = []
    for label in range(1, count):
        left, top, width, height, area = stats[label]
        values = prob[labels == label]
        expected.append([left, top, left + width, top + height, values.max(), values.mean(), area])
    np.testing.assert_allclose(
        sorted(ops.extract_boxes(mask, prob).tolist()), sorted(expected), atol=2e-6
    )
    assert ops.extract_boxes(~np.ones_like(mask), prob).shape == (0, 7)


@pytest.mark.parametrize("mode", ["gray", "bleed", "svd80"])
def test_mitigation(mode):
    image = np.random.default_rng(6).integers(256, size=(96, 128, 3), dtype=np.uint8)
    image[:10] = 114
    mask = np.zeros(image.shape[:2], bool)
    mask[25:66, 31:90] = True
    result = mitigate(image, mask, mode)
    np.testing.assert_array_equal(result[~mask], image[~mask])
    np.testing.assert_allclose(
        result, fill(image, mask, mode, margin=12), atol=int(mode == "bleed")
    )
    if mode == "bleed":
        changed = image.copy()
        changed[mask] = 0
        interior = np.s_[30:60, 36:84]
        np.testing.assert_array_equal(result[interior], mitigate(changed, mask, mode)[interior])


def update(tracker, seq, score, *, gate="recall", stamp=None, offset=0):
    prob = np.zeros((100, 100), np.float32)
    prob[32:64, 30 + offset : 62 + offset] = ops.sigmoid(score)
    return tracker.update(
        prob,
        score,
        thr_5=0,
        thr_1=4,
        source_seq=seq,
        gate=gate,
        capture_ms=seq * 30 if stamp is None else stamp,
    )


def test_hold_without_latching():
    tracker = Stabilizer()
    initial = update(tracker, 1, 0.5)
    assert initial.flagged and not initial.alert_confirmed
    np.testing.assert_array_equal(initial.mask, initial.prob_map >= 0.15)
    assert update(tracker, 1, 0.5).duplicate_frame
    assert update(tracker, 2, 0.5, stamp=30).duplicate_frame
    assert not update(tracker, 2, -0.1).flagged
    update(tracker, 3, 0.5)
    assert update(tracker, 4, 0.5, offset=6).alert_confirmed
    for age in (1, 2, 3):
        frame = update(tracker, 4 + age, -0.1)
        assert frame.flagged and frame.coast_age == age
    assert not update(tracker, 8, -0.1).flagged
    assert all(not update(tracker, index, -9).flagged for index in range(9, 41))


def test_strict_gate_and_time_limit():
    tracker = Stabilizer()
    assert not update(tracker, 1, 3, gate="strict").flagged
    update(tracker, 2, 4.2, gate="strict")
    assert update(tracker, 3, 4.2, gate="strict").alert_confirmed
    assert not update(tracker, 4, 3.9, gate="strict", stamp=200).flagged
    update(tracker, 5, 1, stamp=220)
    assert update(tracker, 6, 1, stamp=250).alert_confirmed
    assert update(tracker, 7, -9, stamp=280).flagged
    assert not update(tracker, 8, -9, stamp=310).flagged


@pytest.mark.parametrize(
    "name,source",
    [
        ("foureyes_v1", "v13_fable"),
        ("foureyes_nano_v1", "v6_haiku"),
    ],
)
def test_model_aliases(name, source):
    assert source_tier(name) == source_tier(source) == source
    assert MODEL_NAMES[source] == name


@pytest.mark.parametrize("source,name", [("v8_fable", "foureyes_v1")])
def test_legacy_export_names(source, name):
    assert MODEL_NAMES[source_tier(source)] == name


def test_bundle_and_scan(tmp_path: Path, monkeypatch):
    class FakeModel:
        def __init__(self, path, function, fast, shared, *, gpu):
            assert path.name == "primary.mlmodelc" and function == "full"
            self.inputs = {"rgb": np.empty((1, 3, 32, 32), np.float32)}

        def forward(self):
            return {"logits_s4": self.inputs["rgb"][:, :1, ::4, ::4].copy()}

        def close(self):
            pass

    monkeypatch.setitem(
        sys.modules,
        Guard.__module__.rsplit(".", 1)[0] + "._coreml",
        SimpleNamespace(Model=FakeModel),
    )
    meta = dict(
        label="v13_fable_single",
        weights=[1],
        input_size=32,
        stages=[{"name": "primary"}],
        roi=None,
        thr_at_5=0.5,
        thr_at_1=2,
        flagged_pixel_threshold=0.15,
        dilation_px=12,
    )
    path = tmp_path / "foureyes_meta.json"
    path.write_text(json.dumps(meta))
    image = np.zeros((40, 50, 3), np.uint8)
    image[..., 0] = 255
    with Guard(tmp_path, backend="coreml") as guard:
        assert guard.model_name == "v13_fable_single"
        result = guard(image)
        assert result.flagged and result.stage == "single"
        assert result.mask.shape == (40, 50) and result.boxes.shape == (1, 7)
        np.testing.assert_array_equal(result.mask, guard.scan_bgr(image[..., ::-1]).mask)
        assert np.all(guard.mitigate(image, result) == 114)
    with pytest.raises(RuntimeError):
        guard(image)
    path.write_text(json.dumps({**meta, "model": "foureyes_v1"}))
    with Guard(tmp_path, "strict", backend="coreml") as guard:
        assert guard.model_name == "foureyes_v1"
        assert not guard(image).flagged
    path.write_text(json.dumps({**meta, "stages": [{"name": "../outside"}]}))
    with pytest.raises(ValueError):
        Guard(tmp_path)


def test_nano_area_rounding():
    image = np.random.default_rng(10).integers(256, size=(640, 640, 3), dtype=np.uint8)
    expected = cv2.resize(image, (512, 512), interpolation=cv2.INTER_AREA)
    np.testing.assert_array_equal(ops._area(image, 512, 512), expected)


def test_cascade_uses_shared_inputs_and_refines_before_exit(tmp_path, monkeypatch):
    calls = []
    primary = np.full((1, 1, 640, 640), -8, np.float32)

    class Stage:
        def __init__(self, path, function, fast, shared=None, *, gpu=False):
            self.name = path.stem
            self.function = function
            size = 640 if function == "full" else 320
            if self.name == "secondary" and function == "full":
                assert shared.name == "primary"
                self.inputs = shared.inputs
            else:
                self.inputs = {"rgb": np.empty((1, 3, size, size), np.float32)}

        def forward(self):
            calls.append((self.name, self.function))
            if self.function == "roi":
                logits = np.full((1, 1, 320, 320), 8, np.float32)
            else:
                logits = primary.copy() if self.name == "primary" else np.full_like(primary, -8)
            return {"logits": logits}

        def close(self):
            pass

    monkeypatch.setitem(
        sys.modules, Guard.__module__.rsplit(".", 1)[0] + "._coreml", SimpleNamespace(Model=Stage)
    )
    meta = dict(
        model="foureyes_v1",
        input_size=640,
        weights=[0.55, 0.45],
        fusion_mode="prob",
        cascade_gray_zone=[None, 4.0],
        cascade_fade_width=1.5,
        thr_at_5=-0.8,
        thr_at_1=6.5,
        flagged_pixel_threshold=0.15,
        dilation_px=12,
        stages=[{"name": "primary"}, {"name": "secondary"}],
        roi=dict(
            trigger_prob=0.06,
            max_rois=2,
            crop_size=160,
            roi_input_size=320,
            blend_alpha=0.3,
            skip_above_logit=4.0,
        ),
    )
    (tmp_path / "foureyes_meta.json").write_text(json.dumps(meta))
    image = np.zeros((640, 640, 3), np.uint8)
    with Guard(tmp_path, backend="coreml") as guard:
        assert guard.model_name == "foureyes_v1"
        assert guard(image).stage == "cascade"
        assert calls == [("primary", "full"), ("secondary", "full")]
        calls.clear()
        primary[:, :, 200:240, 300:340] = 3
        assert guard(image).stage == "primary"
        assert calls == [("primary", "full"), ("primary", "roi")]
        calls.clear()
        primary[:, :, 200:240, 300:340] = -1
        assert guard(image).stage == "cascade+roi"
        assert calls == [("primary", "full"), ("primary", "roi"), ("secondary", "full")]
        calls.clear()
        primary[:, :, 200:240, 300:340] = 9
        assert guard(image).stage == "primary"
        assert calls == [("primary", "full")]


def test_torch_backend_cascade_and_single(tmp_path):
    class Primary(torch.nn.Module):
        def full(self, rgb):
            logits = rgb[:, :1, ::4, ::4] * 16.0 - 11.0
            ev = rgb[:, :1, ::8, ::8]
            return logits, ev

        def roi(self, rgb):
            return rgb[:, :1, ::4, ::4] * 16.0 - 11.0

    class Secondary(torch.nn.Module):
        def full(self, rgb, ev):
            return rgb[:, :1, ::4, ::4] * 14.0 - 10.0 + ev.mean() * 0.0

        def roi(self, rgb):
            return rgb[:, :1, ::4, ::4] * 14.0 - 10.0

    x_full = torch.zeros(1, 3, 64, 64)
    x_roi = torch.zeros(1, 3, 32, 32)
    x_ev = torch.zeros(1, 1, 8, 8)
    torch.jit.trace_module(Primary().eval(), {"full": (x_full,), "roi": (x_roi,)}).half().save(
        str(tmp_path / "primary.ts")
    )
    torch.jit.trace_module(
        Secondary().eval(), {"full": (x_full, x_ev), "roi": (x_roi,)}
    ).half().save(str(tmp_path / "secondary.ts"))

    meta = dict(
        model="foureyes_v1",
        input_size=64,
        weights=[0.55, 0.45],
        fusion_mode="prob",
        cascade_gray_zone=[None, 4.0],
        cascade_fade_width=1.5,
        thr_at_5=-0.8,
        thr_at_1=6.5,
        flagged_pixel_threshold=0.15,
        dilation_px=12,
        stages=[{"name": "primary"}, {"name": "secondary"}],
        roi=dict(
            trigger_prob=0.06,
            max_rois=2,
            crop_size=160,
            roi_input_size=32,
            blend_alpha=0.3,
            skip_above_logit=4.0,
        ),
    )
    (tmp_path / "foureyes_meta.json").write_text(json.dumps(meta))
    clean = np.zeros((48, 64, 3), np.uint8)
    hit = np.full((48, 64, 3), 255, np.uint8)
    with Guard(tmp_path, backend="cpu") as guard:
        assert guard.backend == "cpu"
        r_clean = guard(clean)
        r_hit = guard(hit)
        assert not r_clean.flagged and r_clean.stage == "cascade"
        assert r_hit.flagged and r_hit.stage == "primary" and r_hit.mask.shape == (48, 64)
        np.testing.assert_array_equal(r_hit.mask, guard.scan_bgr(hit[..., ::-1]).mask)


def test_split_hetero_defaults_concurrent_and_gpu_backbone(tmp_path, monkeypatch):
    monkeypatch.delenv("FOUREYES_CONCURRENT", raising=False)
    monkeypatch.delenv("FOUREYES_UNITS", raising=False)
    loaded = {}

    class FakeModel:
        def __init__(self, path, function, fast, shared=None, *, gpu=False, compute_units=None):
            loaded[path.stem] = (function, gpu, compute_units)
            self.inputs = {"rgb": np.empty((1, 3, 64, 64), np.float16)}

        def forward(self):
            return {"logits_s4": np.full((1, 1, 16, 16), -8.0, np.float32)}

        def close(self):
            pass

    monkeypatch.setitem(
        sys.modules,
        Guard.__module__.rsplit(".", 1)[0] + "._coreml",
        SimpleNamespace(Model=FakeModel),
    )
    meta = dict(
        model="foureyes_v1",
        input_size=64,
        compression="fp16",
        weights=[0.55, 0.45],
        fusion_mode="prob",
        cascade_gray_zone=[None, 4.0],
        cascade_fade_width=1.5,
        thr_at_5=-0.8,
        thr_at_1=6.5,
        flagged_pixel_threshold=0.15,
        dilation_px=12,
        stages=[
            {
                "name": "primary",
                "layout": "standalone",
                "files": {"full": "primary_full.mlmodelc", "roi": "primary_roi.mlmodelc"},
            },
            {
                "name": "secondary",
                "layout": "standalone",
                "files": {"roi": "secondary_roi.mlmodelc"},
                "split_files": {
                    "backbone": "secondary_backbone_full.mlmodelc",
                    "head": "secondary_head_full.mlmodelc",
                },
            },
        ],
        roi=dict(
            trigger_prob=0.06,
            max_rois=2,
            crop_size=160,
            roi_input_size=32,
            blend_alpha=0.3,
            skip_above_logit=4.0,
        ),
    )
    (tmp_path / "foureyes_meta.json").write_text(json.dumps(meta))
    with Guard(tmp_path, backend="coreml") as guard:
        assert guard._concurrent is True and guard._pool is not None
        assert loaded == {
            "primary_full": (None, False, None),
            "primary_roi": (None, False, None),
            "secondary_backbone_full": (None, True, None),
            "secondary_head_full": (None, False, None),
            "secondary_roi": (None, False, None),
        }
        res = guard(np.zeros((64, 64, 3), np.uint8))
        assert not res.flagged and res.stage == "cascade"
