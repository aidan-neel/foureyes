"""CPU parity checks for spatial packing, selective export and 1080p host kernels."""

import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch
from torch import nn

from yolo_patch_forge.defense.detectors.segnet_v3 import load_v3_models
from yolo_patch_forge.defense.detectors.v7_fpn_collapse import collapse_fpn_eval
from yolo_patch_forge.defense.foureyes_pkg import Guard
from yolo_patch_forge.defense.foureyes_pkg import _accelerate as accel
from yolo_patch_forge.defense.foureyes_pkg import _ane_rewrites as ane
from yolo_patch_forge.defense.foureyes_pkg import _export_opt as export
from yolo_patch_forge.defense.foureyes_pkg import _ops as ops

BUNDLE = Path("runs/defense_v13/exports/v13_fable.pt")


@pytest.fixture(scope="module", autouse=True)
def cpu():
    threads = torch.get_num_threads()
    torch.set_num_threads(min(threads, 4))
    try:
        with torch.no_grad():
            yield
    finally:
        torch.set_num_threads(threads)


@pytest.mark.skipif(not BUNDLE.is_file(), reason="v13_fable.pt unavailable")
def test_packed_primary():
    base = collapse_fpn_eval(load_v3_models([BUNDLE], "cpu")[0])
    rgb = torch.rand(1, 3, 576, 576, generator=torch.Generator().manual_seed(13))
    reference, _ = export.prepare(base, None, False, 576, export.ExportOpt.from_spec("r6,r7"))
    expected = export.coarse_grid(reference, rgb, 144)
    del reference
    packed, _ = export.prepare(base, None, False, 576, export.ExportOpt.from_spec("r6_pack"))
    features = torch.rand(1, 384, 36, 36, generator=torch.Generator().manual_seed(13))
    original = base.net.backbone["5"][0](features)
    rewritten = packed.net.backbone["5"][0](features)
    assert (original - rewritten).abs().max().item() < 1e-6
    ane.rewrite_convnext_norm_and_stems(packed)
    blocks = [b for b in packed.net.backbone.modules() if isinstance(b, ane._PackedCNBlock)]
    assert len(blocks) == 36
    assert all(b.block[1].weight is None for b in blocks)
    assert sum(b.block[2].in_channels >= 384 for b in blocks) == 30
    shapes = []
    handle = (
        blocks[-1]
        .block[2]
        .register_forward_pre_hook(lambda layer, args: shapes.append(tuple(args[0].shape)))
    )
    actual = export.coarse_grid(packed, rgb, 144)
    handle.remove()
    assert shapes == [(1, 768, 1, 324)]
    assert (actual - expected).abs().max().item() < 1e-6


class _Shared(nn.Module):
    def forward(self, rgb, shared):
        return rgb, shared


@pytest.mark.parametrize("dtype", [np.float16, np.float32])
def test_raw_resize_trace(dtype):
    frame = np.random.default_rng(13).integers(256, size=(1080, 1920, 3), dtype=np.uint8)
    canvas, rect = ops.letterbox_rgb(frame)
    raw = np.empty((3, 640, 648), dtype=dtype)[:, :, :640]
    accel.copy_raw_chw(canvas, raw, {})
    np.testing.assert_array_equal(raw, canvas.transpose(2, 0, 1))
    expected = np.empty((3, 576, 576), np.float32)
    ops.prepare_feed(canvas, 576, expected, rect, {})
    stage = export._ResizedInputWrapper(_Shared(), 576).eval()
    inputs = (torch.from_numpy(raw).float().unsqueeze(0), torch.rand(1, 7, 144, 144))
    traced = torch.jit.trace(stage, inputs, check_trace=False)
    actual, shared = traced(*inputs)
    assert torch.equal(shared, inputs[1])
    assert np.max(np.abs(actual[0].numpy() - expected)) < 1e-5


@pytest.mark.parametrize(
    "alias,mode,bits",
    [
        ("r17_w8_sym", "w8_sym_late", None),
        ("r17_lut8_g32", "lut8_g32", 8),
        ("r17_lut6_g32", "lut6_g32", 6),
    ],
)
def test_conversion_options(monkeypatch, alias, mode, bits):
    opt = export.ExportOpt.from_spec(f"r14_resize,r14_rgb_fp16,{alias}")
    assert opt.r17_compress == mode
    ct, optimize = Mock(), Mock()
    monkeypatch.setitem(sys.modules, "coremltools", ct)
    monkeypatch.setitem(sys.modules, "coremltools.optimize", SimpleNamespace(coreml=optimize))
    op = SimpleNamespace(op_type="conv", params_name_mapping={"weight": "late"})
    optimize.get_weights_metadata.return_value = {
        "late": SimpleNamespace(val=SimpleNamespace(shape=(384, 1536, 1, 1)), child_ops=[op]),
        "early": SimpleNamespace(val=SimpleNamespace(shape=(192, 768, 1, 1)), child_ops=[op]),
    }
    stage = nn.Identity()
    stage.model = SimpleNamespace(arch="convnext_small_fpn")
    inputs = {"rgb": torch.rand(1, 3, 576, 576)}
    export.convert(stage, inputs, ["logits"], "fp16", opt)
    ct.TensorType.assert_any_call(name="rgb", shape=(1, 3, 640, 640), dtype=np.float16)
    assert inputs["rgb"].shape == (1, 3, 640, 640)
    assert ct.convert.call_args.args[0](inputs["rgb"]).shape == (1, 3, 576, 576)
    if bits:
        config = optimize.OpPalettizerConfig
        config.assert_called_once_with(
            mode="kmeans",
            nbits=bits,
            granularity="per_grouped_channel",
            group_size=32,
            channel_axis=0,
            cluster_dim=1,
        )
    else:
        config = optimize.OpLinearQuantizerConfig
        config.assert_called_once_with(
            mode="linear_symmetric", dtype="int8", granularity="per_channel"
        )
    optimize.OptimizationConfig.assert_called_once_with(
        op_name_configs={"late": config.return_value}
    )
    stage.model.arch = "swinv2_t_fpn"
    for size in (576, 320):
        inputs = {"rgb": torch.rand(1, 3, size, size)}
        export.convert(stage, inputs, ["logits"], "fp16", opt)
        assert inputs["rgb"].size(-1) == (640 if size == 576 else 320)
    optimize.get_weights_metadata.assert_called_once()


def _masks():
    mask = np.zeros((360, 640), bool)
    yield mask
    yield ~mask
    mask[0, 0] = mask[-1, -1] = mask[0, -1] = mask[-1, 0] = True
    yield mask
    mask[[0, -1]] = True
    mask[:, [0, -1]] = True
    yield mask
    yield np.eye(*mask.shape, dtype=bool)
    yield np.fliplr(np.eye(*mask.shape, dtype=bool))
    mask[35:300, 91:538] = True
    mask[37:280, 95:520] = False
    mask[60:120, 132:301] = True
    yield mask
    mask.fill(False)
    mask[100:200, 300:350:3] = True
    mask[200, 299:351] = True
    yield mask
    rng = np.random.default_rng(131)
    for count in (1, 5, 40, 120):
        for size in (1, 12, 79):
            mask.fill(False)
            for top, left in rng.integers(mask.shape, size=(count, 2)):
                mask[top : top + size, left : left + size] = True
            yield mask


def test_expand_and_extract_boxes_3x():
    prob = np.random.default_rng(13).random((1080, 1920), dtype=np.float32)
    count = 0
    for mask in _masks():
        count += 1
        expanded, boxes = accel.expand_and_extract_boxes_3x(mask, prob)
        expected = mask.repeat(3, 0).repeat(3, 1)
        np.testing.assert_array_equal(expanded, expected)
        reference = ops.extract_boxes(expected, prob)
        assert boxes.shape == reference.shape and boxes.dtype == reference.dtype
        np.testing.assert_array_equal(boxes.view(np.uint32), reference.view(np.uint32))
    assert count == 20


def test_pool12_composed():
    rng = np.random.default_rng(13)
    grid = rng.standard_normal((144, 144), dtype=np.float32)
    corner = np.zeros_like(grid)
    corner[0, -1] = 80
    scratch = {}
    errors = []
    for source in (grid, grid.T * 8, grid.astype(np.float16), grid - 32, corner, grid * 0 + 4):
        logits = ops.resize_composed(source, 576, 640, scratch, "logits")
        expected = ops._pool12_score(logits, scratch)
        errors.append(abs(accel.pool12_composed_amx(source, scratch) - expected))
    assert max(errors) < 1e-4


def test_guard_rechecks_boundaries(monkeypatch):
    guard = Guard.__new__(Guard)
    guard._scratch = {}
    guard.roi = {"skip_above_logit": 7.0}
    guard.threshold = -0.8
    guard.meta = dict(input_size=576, cascade_gray_zone=(-3, 4), cascade_fade_width=1.5)
    monkeypatch.setattr(ops, "LEVEL", 5)
    monkeypatch.setattr(accel, "AVAILABLE", True)
    fast = Mock()
    exact = Mock(return_value=99.0)
    monkeypatch.setattr(accel, "pool12_composed_amx", fast)
    monkeypatch.setattr(ops, "_pool12_score", exact)
    grid = np.zeros((144, 144), np.float32)
    logits = np.zeros((640, 640), np.float32)
    for boundary in (-3, -0.8, 2.5, 4, 7):
        for delta in (-0.02, 0.019, 0.02):
            fast.return_value = boundary + delta
            assert guard._stage_score(grid, logits) == 99.0
    fast.return_value = 8.0
    assert guard._stage_score(grid, logits) == 8.0
    fast.reset_mock()
    assert guard._stage_score(None, logits) == 99.0
    assert guard._stage_score(grid[:80, :80], logits) == 99.0
    monkeypatch.setattr(ops, "LEVEL", 4)
    assert guard._stage_score(grid, logits) == 99.0
    fast.assert_not_called()


def test_guard_raw_feed_and_1080p_output(monkeypatch):
    monkeypatch.setattr(ops, "LEVEL", 5)
    guard = Guard.__new__(Guard)
    guard.lookup = guard._pool = guard.tracker = guard.roi = None
    guard._scratch = {}
    guard.threshold = 0.0
    guard.meta = dict(input_size=576, stages=[{}], flagged_pixel_threshold=0.5, dilation_px=0)
    raw = np.empty((1, 3, 640, 640), np.float16)
    grid = np.ones((1, 1, 144, 144), np.float32)
    guard.models = {
        (0, "full"): SimpleNamespace(inputs={"rgb": raw}, forward=lambda: {"logits_s4": grid})
    }
    paint = Mock(wraps=accel.expand_and_extract_boxes_3x)
    monkeypatch.setattr(accel, "expand_and_extract_boxes_3x", paint)
    frame = np.full((1080, 1920, 3), (17, 77, 251), np.uint8)
    result = guard.scan(frame)
    paint.assert_called_once()
    np.testing.assert_array_equal(raw[0], ops.letterbox_rgb(frame)[0].transpose(2, 0, 1))
    assert result.flagged and result.mask.all()
    np.testing.assert_array_equal(result.boxes, ops.extract_boxes(result.mask, result.prob_map))
