"""CUDA checks for the RGB projection and normalization path."""

import pytest
import torch
from torch import nn

from yolo_patch_forge.fourspeed.yolovfast_pkg import _raw, _spatial, capture_cuda


@pytest.fixture
def device():
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    pytest.importorskip("cuda.bindings")
    return torch.cuda.current_device()


@torch.inference_mode()
@pytest.mark.parametrize("channels", [16, 32, 64, 80, 96])
@pytest.mark.parametrize("packed", [False, True])
@pytest.mark.parametrize("layout", ["planes", "pixels"])
def test_rgb_preserves_edges_and_rounding(device, channels, packed, layout):
    x = torch.randn(64, 96, 3, device=device, dtype=torch.half).permute(2, 0, 1)[None]
    if layout == "planes":
        x = x.contiguous()
    w = torch.randn(channels, 3, 3, 3, device=device, dtype=x.dtype)
    stats = torch.randn(channels, 4, device=device)
    for scale, act in ((1.0, 1), (16.0, 2), (1e-4, 0)):
        image = x * scale
        # Use explicit row-major FP32 FMAs independently of cuDNN dispatch.
        mat = nn.functional.unfold(image, 3, padding=1, stride=2)[0]
        y = torch.zeros(channels, mat.size(1), device=device)
        for k in range(27):
            y.addcmul_(w.flatten(1)[:, k, None].float(), mat[k].float())
        ref = _raw._normalize(y.half().view(1, channels, 32, 48), stats, act)
        result = _spatial._rgb(image, w, stats, act, packed)
        fmt = torch.channels_last if packed else torch.contiguous_format
        assert result.is_contiguous(memory_format=fmt)
        assert torch.equal(result.view(torch.short), ref.view(torch.short))


@torch.inference_mode()
@pytest.mark.parametrize("case", ["plain", "kept", "odd", "stride", "layout", "reuse", "fault"])
def test_rgb_graph_guards(device, case, monkeypatch):
    class Stem(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = nn.Conv2d(
                3, 32, 3, stride=1 if case == "stride" else 2, padding=1, bias=False
            )
            self.conv.weight.zero_()
            self.conv.weight[:, 2, 0, 1] = 1
            self.bn = nn.BatchNorm2d(32)
            self.act = nn.SiLU(inplace=True)

        def forward(self, x):
            if case == "kept":
                y = self.conv(x)
                return self.act(self.bn(y)), y
            z = self.act(self.bn(self.conv(x)))
            if case == "reuse":
                return z, self.conv(x)
            return (z,)

    model = Stem().eval().to(device=device, dtype=torch.half)
    side = 63 if case == "odd" else 64
    x = torch.zeros(1, 3, side, side, device=device, dtype=torch.half)
    if case == "layout":
        x = x.to(memory_format=torch.channels_last)
    if case == "fault":
        monkeypatch.setattr(_spatial, "_rgb", lambda *args: x.new_zeros((1, 32, 32, 32)))
    mode = _raw.RawMode(model, x)
    pixels = case == "layout" and torch.cuda.get_device_capability(device)[0] >= 8
    assert len(mode.rgb) == int(case == "plain" or pixels)
    assert (model.conv.weight in mode.stems) == pixels
    cap = capture_cuda(model, x)
    for _ in range(3):
        x.normal_()
        for actual, ref in zip(cap(x), model(x), strict=True):
            assert actual.stride() == ref.stride()
            assert torch.equal(actual.view(torch.short), ref.view(torch.short))


@torch.inference_mode()
@pytest.mark.parametrize("side,channels", [(20, 128), (40, 64), (80, 128), (160, 16)])
@pytest.mark.parametrize("act", [0, 1, 2])
def test_depthwise_half_rounding_and_border(device, side, channels, act):
    conv = (
        nn.Conv2d(channels, channels, 3, 1, 1, groups=channels, bias=False).eval().half().to(device)
    )
    stats = torch.randn(channels, 4, device=device)
    x = torch.empty(1, channels, side, side, device=device, dtype=torch.half)
    args = (x, conv.weight, None, [1, 1], [1, 1], [1, 1], channels)
    assert _raw._plane_conv(args) is None
    for scale in (0.0, 1.0, 16.0):
        x.normal_(std=scale)
        y = _raw._plane_conv(args, (stats, act))
        ref = _raw._normalize(conv(x), stats, act)
        assert y.stride() == ref.stride()
        assert torch.equal(y.view(torch.short), ref.view(torch.short))


@torch.inference_mode()
@pytest.mark.parametrize("case", ["private", "returned", "bias", "stride", "packed"])
def test_depthwise_half_fuses_only_private_inputs(device, case):
    class Block(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = nn.Conv2d(
                64, 64, 3, 2 if case == "stride" else 1, 1, groups=64, bias=case == "bias"
            )
            self.norm = nn.BatchNorm2d(64)
            self.act = nn.ReLU(inplace=True)

        def forward(self, x):
            if case == "returned":
                y = self.conv(x)
                return self.act(self.norm(y)), y
            return (self.act(self.norm(self.conv(x))),)

    model = Block().eval().half().to(device)
    if case == "packed":
        model.to(memory_format=torch.channels_last)
    x = torch.zeros(1, 64, 40, 40, device=device, dtype=torch.half)
    mode = _raw.RawMode(model, x)
    assert (model.conv.weight in mode.joined) == (case == "private")
    cap = capture_cuda(model, x)
    for _ in range(4):
        x.normal_()
        for actual, ref in zip(cap(x), model(x), strict=True):
            assert actual.stride() == ref.stride()
            assert torch.equal(actual.view(torch.short), ref.view(torch.short))


@torch.inference_mode()
@pytest.mark.parametrize(
    "case", ["left", "right", "alpha", "retained", "reuse", "alias", "broadcast"]
)
@pytest.mark.parametrize("side", [20, 80])
@pytest.mark.parametrize("dtype", [torch.half, torch.float])
def test_residual_fusion_checks_every_consumer(device, case, side, dtype):
    class Block(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = nn.Conv2d(32, 32, 3, 1, 1, bias=False)
            self.conv.weight.zero_()
            self.conv.weight[:, 0, 1, 1] = 1
            self.norm = nn.BatchNorm2d(32)
            self.act = nn.SiLU(inplace=True)

        def forward(self, x):
            y = self.act(self.norm(self.conv(x)))
            if case == "alpha":
                return (torch.add(x, y, alpha=2),)
            if case == "broadcast":
                return (x[:, :1] + y,)
            if case == "retained":
                return x + y, y
            if case == "reuse":
                return ((x + y) + y,)
            if case == "alias":
                return x + y, y.view_as(y)
            return (x + y if case == "left" else y + x,)

    model = Block().eval().to(device=device, dtype=dtype)
    x = torch.zeros(1, 32, side, side, device=device, dtype=dtype)
    mode = _raw.RawMode(model, x)
    sites = mode.float_skips if dtype == torch.float else mode.skips
    assert len(sites) == int(case in ("left", "right"))
    cap = capture_cuda(model, x)
    for scale in (0.0, 1.0, 16.0, 1e-4):
        x.normal_(std=scale)
        with mode:
            trial = model(x)
        assert mode.residual is None
        for direct, actual, ref in zip(trial, cap(x), model(x), strict=True):
            assert ref.stride() == actual.stride() == direct.stride()
            assert torch.equal(direct.view(torch.short), ref.view(torch.short))
            assert torch.equal(actual.view(torch.short), ref.view(torch.short))
