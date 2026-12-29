"""Frozen v13 full-frame GPU export parity and macOS 15 MIL structure."""

import sys
from collections import Counter
from pathlib import Path
from unittest.mock import Mock

import pytest
import torch

from yolo_patch_forge.defense.detectors.segnet_v3 import load_v3_models
from yolo_patch_forge.defense.detectors.v7_fpn_collapse import collapse_fpn_eval
from yolo_patch_forge.defense.detectors.v11_yolo_features import (
    YOLO_WEIGHTS,
    _load_v11_yolo_detector,
)
from yolo_patch_forge.defense.foureyes_pkg import export
from yolo_patch_forge.defense.foureyes_pkg._ane_rewrites import _WindowAttention
from yolo_patch_forge.defense.foureyes_pkg._export_opt import ExportOpt, _SecondaryBackbone, convert
from yolo_patch_forge.defense.foureyes_pkg._gpu_rewrites import build_hetero_secondary
from yolo_patch_forge.defense.foureyes_pkg.export import EVIDENCE, _Stage, _StaticAttention

BUNDLE = Path("runs/defense_v13/exports/v13_fable.pt")
SPEC = "r8,r9,r10_broadcast,r10_split,r14_rgb_fp16,r15_split,r15_gpu_bb="


@pytest.mark.parametrize("mode", ["native", "batched", "sdpa"])
def test_gpu_mode(mode):
    opt = ExportOpt.from_spec(SPEC + mode)
    assert opt.r15_gpu_backbone == mode
    assert not opt.use_swin_ane(False) and opt.use_swin_ane(True)
    assert ExportOpt.from_spec("r9,r15_gpu_bb=none").use_swin_ane(False)


@pytest.mark.parametrize(
    "spec",
    [
        "r15_gpu_bb",
        "r15_gpu_bb=true",
        "r15_gpu_bb=sdpa,r15_gpu_bb=native",
        "r16_hetero",
        "r16_hetero=4",
        "r16_hetero=0,r16_hetero=1",
    ],
)
def test_invalid_mode(spec):
    with pytest.raises(ValueError):
        ExportOpt.from_spec(spec)


@pytest.fixture(scope="module")
def secondary():
    if not BUNDLE.is_file():
        pytest.skip("Frozen v13_fable.pt unavailable")
    previous = torch.get_num_threads()
    # Fix the CPU reduction order when comparing Swin and fused attention on flat images.
    torch.set_num_threads(1)
    try:
        with torch.no_grad():
            yield collapse_fpn_eval(load_v3_models([BUNDLE], "cpu")[1])
    finally:
        torch.set_num_threads(previous)


def _backbone(secondary, opt):
    stage = _Stage(secondary, None, False, False, 576, opt=opt)
    return _SecondaryBackbone(stage.model, 576).eval()


@pytest.mark.parametrize(
    "spec,attention", [("r15_gpu_bb=sdpa", _StaticAttention), (SPEC + "batched", _WindowAttention)]
)
def test_gpu_mode_preserves_roi(secondary, spec, attention):
    stage = _Stage(secondary, None, False, True, 320, opt=ExportOpt.from_spec(spec))
    assert isinstance(stage.model.net.backbone["1"][0].attn, attention)


def test_fp16_cosine_extremes(secondary):
    module = _backbone(secondary, ExportOpt.from_spec("r15_gpu_bb=sdpa"))
    attention = module.net.backbone["1"][0].attn
    values = torch.tensor([0, 2**-14, 1e-4, 1e-3, 256, 65504], dtype=torch.float16)
    x = torch.zeros(6, 32, dtype=torch.float16)
    x[:, 0] = values
    expected = torch.nn.functional.normalize(x.float(), dim=-1, eps=1e-4)
    torch.testing.assert_close(attention._normalize(x).float(), expected, rtol=1e-3, atol=1e-4)


@pytest.fixture(scope="module")
def samples(secondary):
    noise = torch.rand(1, 3, 576, 576, generator=torch.Generator().manual_seed(13))
    tile = torch.arange(576) // 8
    checker = ((tile[:, None] + tile) % 2).expand_as(noise).float()
    images = (noise, torch.full_like(noise, 114 / 255), checker)
    reference = _backbone(secondary, ExportOpt())
    return [(x, reference(x)) for x in images]


def _compare(module, samples, dtype, limit):
    errors = []
    for image, reference in samples:
        output = module(image.to(dtype))
        assert output.shape == reference.shape and output.dtype == dtype
        assert output.isfinite().all()
        errors.append((output.float() - reference).abs().max().item())
    print(f"{dtype} max_abs_diff (noise, gray, checker) = {errors}")
    assert max(errors) <= limit


@pytest.mark.parametrize("mode", ["batched", "sdpa"])
def test_gpu_backbone(secondary, samples, mode):
    module = _backbone(secondary, ExportOpt.from_spec(SPEC + mode))
    traced = torch.jit.trace(module, samples[0][0], check_trace=False)
    for node in traced.inlined_graph.nodes():
        assert node.kind() not in {"aten::roll", "aten::tile", "aten::expand_as"}
        for value in node.outputs():
            if isinstance(value.type(), torch.TensorType):
                assert (value.type().dim() or 0) <= 4, node
    _compare(module, samples, torch.float32, 3e-5)
    _compare(traced, samples, torch.float32, 3e-5)
    _compare(traced.half(), samples, torch.float16, 0.06)


@pytest.mark.parametrize("mode", ["batched", "sdpa"])
def test_gpu_mil(secondary, samples, mode):
    pytest.importorskip("coremltools")
    opt = ExportOpt.from_spec(SPEC + mode)
    model = convert(_backbone(secondary, opt), {"rgb": samples[0][0]}, ["coarse_s4"], "fp16", opt)
    ops = model._mil_program.functions["main"].operations
    counts = Counter(op.op_type for op in ops)
    print(f"{mode} MIL operations = {counts}")
    assert not {"roll", "tile", "slice_update", "l2_norm", "reduce_l2_norm"}.intersection(counts)
    assert max(out.rank for op in ops for out in op.outputs) <= 4
    assert counts["scaled_dot_product_attention"] == (12 if mode == "sdpa" else 0)
    assert counts["matmul"] == (0 if mode == "sdpa" else 24)
    assert counts["softmax"] == (0 if mode == "sdpa" else 12)


@pytest.fixture(scope="module")
def full_samples(secondary, samples):
    if not YOLO_WEIGHTS.is_file():
        pytest.skip("Frozen YOLO11n weights unavailable")
    detector = _load_v11_yolo_detector(YOLO_WEIGHTS).eval()
    reference = _Stage(secondary, None, False, False, opt=ExportOpt()).eval()
    cases = []
    for rgb, _ in samples:
        features, scores = detector(rgb)
        stats = reference.stats(features, scores)
        shared = (*features, stats, secondary.forensic_branch.extractor(rgb))
        cases.append((rgb, shared, reference(rgb, *shared)))
    return cases


@pytest.mark.parametrize("k", ["0", "1", "2", "3"])
def test_hetero_secondary(secondary, full_samples, k):
    opt = ExportOpt.from_spec(f"r16_hetero={k}")
    front, names, tail, inputs = build_hetero_secondary(secondary, 576, opt)
    assert opt.split_secondary and not opt.r15_split_secondary
    assert names == ["lat0", "lat1", "rgb_out", "x3_nchw"]
    assert set(inputs) == set(names) | set(EVIDENCE)
    assert len(front.stage3[1]) == int(k) and len(tail.stage3) == 6 - int(k)
    assert inputs["rgb_out"].shape == (1, 1, 288, 288)
    assert inputs["x3_nchw"].shape == (1, 384, 36, 36)
    assert secondary.net.swin
    for dtype, limit in ((torch.float32, 3e-5), (torch.float16, 0.06)):
        front.to(dtype)
        tail.to(dtype)
        errors = []
        for rgb, shared, reference in full_samples:
            outputs = dict(zip(names, front(rgb.to(dtype)), strict=True))
            outputs.update(zip(EVIDENCE, (x.to(dtype) for x in shared), strict=True))
            actual = tail(*(outputs[name] for name in inputs))
            assert actual.dtype == dtype and actual.shape == reference.shape
            assert actual.isfinite().all()
            errors.append((actual.float() - reference).abs().max().item())
        print(f"k={k} {dtype} max_abs_diff (noise, gray, checker) = {errors}")
        assert max(errors) <= limit


def test_hetero_mil(secondary, samples):
    pytest.importorskip("coremltools")
    opt = ExportOpt.from_spec(
        "r9,r10_broadcast,r10_split,r11_gn=explicit,r14_resize,r16_hetero=2,r17_w8_sym_all"
    )
    assert opt.r17_compress == "w8_sym_all"
    front, names, tail, inputs = build_hetero_secondary(secondary, 576, opt)
    rgb = {"rgb": samples[0][0]}
    for part, module, args, outputs in (
        ("front", front, rgb, names),
        ("tail", tail, inputs, ["logits_s4"]),
    ):
        model = convert(module, args, outputs, "fp16", opt)
        main = model._mil_program.functions["main"]
        ops = main.operations
        counts = Counter(op.op_type for op in ops)
        print(f"{part} MIL operations ({sum(counts.values())}) = {counts}")
        assert set(main.inputs) == set(args)
        assert {out.name for out in main.outputs} == set(outputs)
        assert "roll" not in counts
        assert max(out.rank for op in ops for out in op.outputs) <= 4
        quantized = [op for op in ops if op.op_type == "constexpr_blockwise_shift_scale"]
        if part == "front":
            assert main.inputs["rgb"].shape == (1, 3, 640, 640)
            assert counts["scaled_dot_product_attention"] == 6
            assert not quantized
        else:
            assert counts["scaled_dot_product_attention"] == 0
            assert len(quantized) == 12
            for op in quantized:
                assert op.data.val.dtype.name == "int8"
                assert op.scale.shape == (op.data.shape[0], 1, 1, 1)
                assert op.offset is None or not op.offset.val.any()
            assert Counter(op.outputs[0].shape for op in quantized) == {
                (1536, 384, 1, 1): 4,
                (384, 1536, 1, 1): 4,
                (3072, 768, 1, 1): 2,
                (768, 3072, 1, 1): 2,
            }


def test_hetero_layout_and_roi(secondary, monkeypatch, tmp_path):
    monkeypatch.setitem(sys.modules, "coremltools", Mock())
    monkeypatch.setattr(export, "convert", Mock())
    monkeypatch.setattr(export, "_compile", lambda path, target: path.with_suffix(".mlmodelc").name)
    opt = ExportOpt.from_spec("r9,r10_broadcast,r10_split,r15_gpu_bb=batched,r16_hetero=1")
    meta = export._compile_coreml(
        secondary, None, "secondary", export.MODEL_SPECS["v13_fable"], "fp16", tmp_path, opt
    )
    assert meta["split_files"] == {
        "backbone": "secondary_backbone_full.mlmodelc",
        "head": "secondary_head_full.mlmodelc",
    }
    assert meta["files"] == {"roi": "secondary_roi.mlmodelc"}
    front, tail, roi = (call.args for call in export.convert.call_args_list)
    assert not front[0].stage1[1][0].attn.use_sdpa
    assert list(tail[1]) == [*front[2], *EVIDENCE]
    assert roi[0].roi and roi[0].size == 320
    assert list(roi[1]) == ["rgb"] and roi[2] == ["logits_s4"]
    attention = [m for m in roi[0].modules() if isinstance(m, _WindowAttention)]
    assert len(attention) == 12 and all(m.split and m.broadcast for m in attention)
