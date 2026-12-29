"""CPU checks against the frozen v13 cascade. Run with -s to print worst absolute errors."""

from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

import pytest
import torch
import torch.nn.functional as F
from torch import nn
from torchvision.models.convnext import CNBlock

from yolo_patch_forge.defense.detectors.segnet_v3 import load_v3_models
from yolo_patch_forge.defense.detectors.v7_fpn_collapse import collapse_fpn_eval
from yolo_patch_forge.defense.detectors.v11_yolo_features import (
    YOLO_WEIGHTS,
    V11YoloRaw,
    _load_v11_yolo_detector,
)
from yolo_patch_forge.defense.foureyes_pkg import _ane_rewrites as ane
from yolo_patch_forge.defense.foureyes_pkg.export import (
    _resize,
    _specialize_swin,
    _Stage,
    _Statistics,
)

BUNDLE = Path("runs/defense_v13/exports/v13_fable.pt")


@pytest.fixture(scope="module", autouse=True)
def cpu():
    previous = torch.get_num_threads()
    torch.set_num_threads(min(4, previous))
    with torch.no_grad():
        yield
    torch.set_num_threads(previous)


@pytest.fixture(scope="module")
def models():
    if not BUNDLE.is_file():
        pytest.skip("v13_fable.pt unavailable")
    return tuple(collapse_fpn_eval(m) for m in load_v3_models([BUNDLE], "cpu"))


@pytest.fixture(scope="module")
def detector():
    if not YOLO_WEIGHTS.is_file():
        pytest.skip("YOLO11n weights unavailable")
    return _load_v11_yolo_detector(YOLO_WEIGHTS).eval()


def _images(size):
    x = torch.rand(1, 3, size, size, generator=torch.Generator().manual_seed(13))
    bars = x.clone()
    bars[:, :, : size // 4] = bars[:, :, -size // 4 :] = 114 / 255
    grid = torch.arange(size) // 8
    checker = ((grid[:, None] + grid) % 2).expand_as(x).float()
    return x, torch.full_like(x, 114 / 255), bars, checker


def _half(x):
    return x.half().contiguous(memory_format=torch.channels_last)


def _error(actual, expected):
    assert actual.shape == expected.shape
    assert actual.isfinite().all() and expected.isfinite().all()
    return (actual.float() - expected.float()).abs().max().item()


def _report(name, fp32, fp16):
    print(f"{name} FP32={max(fp32)!r} FP16={max(fp16)!r}")
    assert max(fp32) < 1e-4


def _appearance(model, x):
    return _resize(model.net((x - model.mean) / model.std), (x.size(-1) // 4,) * 2)


@pytest.fixture(scope="module")
def reference(models):
    cache = {}

    def get(index, size):
        if (index, size) not in cache:
            base = deepcopy(models[index])
            if index:
                _specialize_swin(base, size)
            cache[index, size] = [_appearance(base, x) for x in _images(size)]
        return cache[index, size]

    return get


def _check_net(name, model, size, expected):
    images = _images(size)
    fp32 = [_error(_appearance(model, x), y) for x, y in zip(images, expected, strict=True)]
    model.half().to(memory_format=torch.channels_last)
    fp16 = [_error(_appearance(model, _half(x)), y) for x, y in zip(images, expected, strict=True)]
    _report(name, fp32, fp16)


@pytest.mark.parametrize("variant", ["R6", "R7", "R6+R7", "R7-swin"])
def test_convnext_and_stems(models, reference, variant):
    index = int("swin" in variant)
    base = models[index]
    model = deepcopy(base)
    if "R6" in variant:
        ane.rewrite_convnext_pointwise(model)
        blocks = [m for m in model.modules() if isinstance(m, CNBlock)]
        assert len(blocks) == 36 and all(m.layer_scale.ndim == 4 for m in blocks)
        assert not any(isinstance(m, nn.Linear) for m in model.net.backbone.modules())
    if "R7" in variant:
        ane.rewrite_convnext_norm_and_stems(model, fp16_safe_eps=variant != "R7")
        assert not model.mean.any() and model.std.eq(1).all()
        assert all(
            m.weight is None
            for m in model.net.backbone.modules()
            if isinstance(m, ane._ChannelNorm) and not m.guard
        )
        for x in _images(320):
            normalized = (x - base.mean) / base.std
            stem = base.net.backbone["0"][0](normalized)
            assert _error(model.net.backbone["0"][0](x), stem) < 1e-5
            old = base.net.rgb[0][0](normalized)
            assert _error(model.net.rgb[0][0](x), old) < 1e-5
    if index:
        _specialize_swin(model, 320)
    _check_net(variant, model, 320, reference(index, 320))


def _trace(module, *inputs):
    trace = torch.jit.trace(module, inputs, check_trace=False, strict=False)
    graph = trace.inlined_graph
    for node in graph.nodes():
        for value in node.outputs():
            if isinstance(value.type(), torch.TensorType):
                assert (value.type().dim() or 0) <= 4, node
    return {n.kind() for n in graph.nodes()}


@pytest.mark.parametrize(
    "size,broadcast,split",
    [(576, False, False), (320, True, False), (320, False, True), (576, True, True)],
)
def test_swin(models, reference, size, broadcast, split):
    model = deepcopy(models[1])
    if split and broadcast:
        ane.rewrite_convnext_norm_and_stems(model)
    ane.rewrite_swin_ane(model, size, broadcast_norm=broadcast, split_heads=split)
    assert not model.net.swin
    merge = models[1].net.backbone["2"]
    pixels = _images(320)[0][:, :1, :16, :16].repeat(1, 96, 1, 1)
    # A channel-dependent ramp distinguishes both spatial ordering and channel ordering.
    pixels *= torch.linspace(-1, 1, 96).reshape(1, 96, 1, 1)
    expected = merge(pixels.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
    assert _error(model.net.backbone["2"](pixels), expected) < 1e-4
    if broadcast:
        ops = _trace(model.net.backbone, _images(size)[0])
        assert not ops.intersection({"aten::roll", "aten::tile", "aten::linear", "aten::expand_as"})
    _check_net(f"Swin {size} {broadcast=} {split=}", model, size, reference(1, size))


@pytest.mark.parametrize("mode", ["explicit", "instance_norm"])
def test_groupnorm(models, detector, reference, mode):
    size = 320
    model = ane.rewrite_groupnorm_rank4(deepcopy(models[0]), mode)
    assert not any(isinstance(m, nn.GroupNorm) for m in model.modules())
    half = deepcopy(model).half()
    fp32, fp16, seen = [], [], set()

    def check(name):
        def verify(layer, args, y):
            seen.add(name)
            fp32.append(_error(model.get_submodule(name)(*args), y))
            fp16.append(_error(half.get_submodule(name)(args[0].half()), y))

        return verify

    base = models[0]
    expected = reference(0, size)
    hooks = [
        m.register_forward_hook(check(n))
        for n, m in base.named_modules()
        if isinstance(m, nn.GroupNorm)
    ]
    try:
        for x, coarse in zip(_images(size), expected, strict=True):
            base.net((x - base.mean) / base.std)
            f, s = detector(x)
            yolo, aux = base.yolo_branch(V11YoloRaw(*f, _Statistics()(f, s)))
            forensic, logit = base.forensic_branch(x)
            base.fusion(coarse, [yolo, (aux / 4).tanh(), forensic, (logit / 4).tanh()])
    finally:
        for handle in hooks:
            handle.remove()
    assert len(seen) == len(hooks) > 10
    _report(f"GroupNorm {mode}", fp32, fp16)


@pytest.mark.parametrize("index", [0, 1])
def test_roi_fusion(models, reference, index):
    base = models[index]
    fusion = ane.prune_roi_fusion(deepcopy(base)).fusion
    assert fusion.conv[0].weight.shape[1] == 18
    half = deepcopy(fusion).half()
    fp32, fp16 = [], []
    for x, coarse in zip(_images(320), reference(index, 320), strict=True):
        f, aux = base.forensic_branch(x)
        data = [f, (aux / 4).tanh()]
        expected = base.fusion(coarse, [f.new_zeros(1, 33, 80, 80), *data])
        fp32.append(_error(fusion(coarse, data), expected))
        fp16.append(_error(half(coarse.half(), [t.half() for t in data]), expected))
    _report(f"RoI {index}", fp32, fp16)


@pytest.mark.parametrize("tanh", [False, True])
def test_yolo(detector, tanh):
    opt = ane.rewrite_yolo11n_ane(deepcopy(detector), tanh_silu=tanh)
    types = {type(m).__name__ for m in opt.modules()}
    assert {"FusedC3k", "FoldedBottleneckC3k2", "_SpatialAttention"} <= types
    assert ("_TanhSiLU" in types) == tanh
    half = deepcopy(opt).half().to(memory_format=torch.channels_last)
    fp32, fp16 = [], []
    for x in _images(576):
        f, s = detector(x)
        for module, sample, errors in [(opt, x, fp32), (half, _half(x), fp16)]:
            features, scores = module(sample)
            assert len(features) == len(scores) == 3
            errors.extend(_error(a, b) for a, b in zip(features + scores, f + s, strict=True))
    _report(f"YOLO {tanh=}", fp32, fp16)


def test_stats(detector):
    opt = ane.ANEStatistics(576)
    half = deepcopy(opt).half()
    fp32, fp16 = [], []
    for x in _images(576):
        features, scores = detector(x)
        expected = _Statistics()(features, scores)
        fp32.append(_error(opt(features, scores), expected))
        fp16.append(
            _error(half([t.half() for t in features], [t.half() for t in scores]), expected)
        )
    assert "aten::topk" not in _trace(opt, tuple(features), tuple(scores))
    _report("Statistics", fp32, fp16)


def test_statistics_extremes():
    features = [
        torch.full((1, c, 320 // s, 320 // s), 300.0) for c, s in [(64, 8), (128, 16), (256, 32)]
    ]
    scores = [torch.full((1, 80, *x.shape[-2:]), -20.0) for x in features]
    scores[0][:, (0, 79)] = 30
    scores[1][:, 67] = -10
    stats = ane.ANEStatistics(320)
    assert _error(stats(features, scores), _Statistics()(features, scores)) < 1e-4
    assert stats.half()([x.half() for x in features], [x.half() for x in scores]).isfinite().all()


@pytest.mark.parametrize("fp32_moments,scale", [(True, 1), (True, 4), (False, 4)])
def test_forensic(models, fp32_moments, scale):
    opt = ane.ANESafeForensicBranch(576, fp32_moments=fp32_moments, ratio_scale=scale)
    half = deepcopy(opt).half()
    fp32, fp16 = [], []
    for x in _images(576):
        expected = models[0].forensic_branch.extractor(x)
        fp32.append(_error(opt(x), expected))
        fp16.append(_error(half(x.half()), expected))
    assert "aten::unflatten" not in _trace(opt, x)
    _report(f"Forensic {fp32_moments=} {scale=}", fp32, fp16)


def test_forensic_pixel_checkerboard(models):
    # A one-pixel checker makes the high/low ratio nearly constant at 1000.
    # The legacy FP32 variance loses precision here, so accumulate its 121 terms in FP64.
    size = 320
    axis = torch.arange(size)
    x = ((axis[:, None] + axis) % 2).float().expand(1, 3, size, size).contiguous()
    base = models[0].forensic_branch.extractor
    pool = F.avg_pool2d

    def precise_pool(t, width, *args, **kwargs):
        return pool(t.double() if width == 11 else t, width, *args, **kwargs)

    with patch.object(F, "avg_pool2d", precise_pool):
        expected = base(x)
    opt = ane.ANESafeForensicBranch(size)
    print(f"Pixel checkerboard vs legacy FP32={_error(opt(x), base(x))!r}")
    _report(
        "Pixel checkerboard vs FP64 pool",
        [_error(opt(x), expected)],
        [_error(opt.half()(x.half()), expected)],
    )


@pytest.mark.parametrize("index", [0, 1])
def test_composed_roi(models, index):
    size = 320
    base = deepcopy(models[index])
    model = deepcopy(base)
    if index:
        _specialize_swin(base, size)
        ane.rewrite_swin_ane(model, size, broadcast_norm=True)
    else:
        ane.rewrite_convnext_pointwise(model)
    ane.rewrite_convnext_norm_and_stems(model)
    ane.rewrite_groupnorm_rank4(model)
    ane.prune_roi_fusion(model)
    model.forensic_branch.extractor = ane.ANESafeForensicBranch(size)
    original = _Stage(base, None, False, True, size).eval()
    opt = _Stage(model, None, False, True, size).eval()
    images = _images(size)
    expected = [original(x) for x in images]
    fp32 = [_error(opt(x), y) for x, y in zip(images, expected, strict=True)]
    assert "aten::new_zeros" not in _trace(opt, images[0])
    opt.half().to(memory_format=torch.channels_last)
    fp16 = [_error(opt(_half(x)), y) for x, y in zip(images, expected, strict=True)]
    _report(f"Composed RoI {index}", fp32, fp16)
