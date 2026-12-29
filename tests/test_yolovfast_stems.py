"""Fused Tensor Core RGB stems retain exact outputs and observable intermediates."""

import pytest
import torch
from torch import nn

from yolo_patch_forge.fourspeed.yolovfast_pkg import _raw, _spatial, capture_cuda


@pytest.fixture
def device(monkeypatch):
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 8:
        pytest.skip("requires SM80 or newer")
    pytest.importorskip("cuda.bindings")
    # The image API enables autotuning, which can select a different reduction order.
    monkeypatch.setattr(torch.backends.cudnn, "benchmark", False)
    return torch.cuda.current_device()


def pixels(device, h, w):
    return torch.randn(1, h, w, 3, device=device, dtype=torch.half).permute(0, 3, 1, 2)


@torch.inference_mode()
@pytest.mark.parametrize("h,w", [(2, 32), (50, 96), (416, 416), (448, 448)])
@pytest.mark.parametrize("pooled", [True, False])
def test_rgb_leaky_pool_replay(device, h, w, pooled):
    c = 16 if pooled else 32
    layer = nn.Conv2d(3, c, 3, stride=1 if pooled else 2, padding=1)
    model = nn.Sequential(layer, nn.LeakyReLU(0.1), nn.MaxPool2d(2) if pooled else nn.Identity())
    model.eval().to(device=device, dtype=torch.half, memory_format=torch.channels_last)
    x = pixels(device, h, w)
    rng = torch.cuda.get_rng_state(device)
    fast = capture_cuda(model, x)
    assert torch.equal(torch.cuda.get_rng_state(device), rng)
    key = layer.weight, layer.bias
    packed = fast._packed[key][0]
    assert packed.shape == (c, 32)
    for scale in (0.0, 1.0, 16.0, 0.001):
        x.normal_(std=scale)
        direct = _spatial._stem(x, packed, layer.bias, probe=True)
        for actual, ref in ((direct, layer(x)), (fast(x), model(x))):
            assert actual.stride() == ref.stride()
            assert torch.equal(actual.view(torch.short), ref.view(torch.short))


@torch.inference_mode()
@pytest.mark.parametrize(
    "case", ["pre", "activated", "reuse", "stride", "odd", "width", "layout", "offset"]
)
def test_rgb_stem_keeps_visible_or_unsupported_values(device, case):
    class Block(nn.Module):
        def __init__(self):
            super().__init__()
            self.layer = nn.Conv2d(3, 16, 3, 2 if case == "stride" else 1, 1)
            self.act = nn.LeakyReLU(0.1)
            self.pool = nn.MaxPool2d(2)

        def forward(self, x):
            pre = self.layer(x)
            y = self.act(pre)
            z = self.pool(y)
            if case == "pre":
                return z, pre
            if case == "activated":
                return z, y
            if case == "reuse":
                return (z + y[:, :, ::2, ::2],)
            return (z,)

    m = Block().eval().to(device=device, dtype=torch.half, memory_format=torch.channels_last)
    x = pixels(device, 65 if case == "odd" else 64, 60 if case == "width" else 64)
    if case == "layout":
        x = x.contiguous()
    if case == "offset":
        x = x.new_empty(x.numel() + 1)[1:].view(1, 64, 64, 3).permute(0, 3, 1, 2).normal_()
    mode = _raw.RawMode(m, x)
    with mode:
        actual = m(x)
    assert all(v is None for v in mode.stems.values())
    for a, b in zip(actual, m(x), strict=True):
        assert a.stride() == b.stride()
        assert torch.equal(a.view(torch.short), b.view(torch.short))


@torch.inference_mode()
@pytest.mark.parametrize("shape", [(2, 128), (32, 48), (64, 96), (416, 416)])
@pytest.mark.parametrize("planes", [True, False])
@pytest.mark.parametrize("activation", [nn.SiLU, nn.ReLU])
def test_planar_rgb_pool(device, shape, planes, activation):
    model = (
        nn.Sequential(
            nn.Conv2d(3, 16, 3, padding=1, bias=False),
            nn.BatchNorm2d(16),
            activation(inplace=True),
            nn.MaxPool2d(2),
        )
        .eval()
        .to(device=device, dtype=torch.half)
    )
    x = pixels(device, *shape)[0].unsqueeze(0)
    if planes:
        x = x.contiguous()
    mode = _raw.RawMode(model, x)
    with mode:
        y = model(x)
    assert mode.rgb_pool and mode.ready_pool is None
    assert torch.equal(y.view(torch.short), model(x).view(torch.short))
    fast = capture_cuda(model, x)
    for scale in (0.0, 0.01, 1.0, 16.0):
        x.normal_(std=scale)
        result = fast(x)
        reference = model(x)
        assert result.stride() == reference.stride()
        assert torch.equal(result.view(torch.short), reference.view(torch.short))


@torch.inference_mode()
@pytest.mark.parametrize("keep", ["activation", "view", "reuse", "conv", "other_pool"])
def test_planar_rgb_pool_ignores_shared_inputs(device, keep):
    class Block(nn.Module):
        def __init__(self):
            super().__init__()
            self.c = nn.Conv2d(3, 16, 3, padding=1, bias=False)
            self.bn = nn.BatchNorm2d(16)
            self.act = nn.SiLU(inplace=True)
            self.pool = nn.MaxPool2d(3, 2, 1) if keep == "other_pool" else nn.MaxPool2d(2)

        def forward(self, x):
            c = self.c(x)
            a = self.act(self.bn(c))
            y = self.pool(a)
            if keep == "activation":
                return y, a
            if keep == "view":
                return y, a.view_as(a)
            if keep == "reuse":
                return (y + a[:, :, ::2, ::2],)
            if keep == "conv":
                return y, c
            return (y,)

    model = Block().eval().to(device=device, dtype=torch.half)
    x = pixels(device, 64, 64).contiguous()
    mode = _raw.RawMode(model, x)
    assert not mode.rgb_pool
    fast = capture_cuda(model, x)
    for a, b in zip(fast(x), model(x), strict=True):
        assert torch.equal(a.view(torch.short), b.view(torch.short))


@torch.inference_mode()
@pytest.mark.parametrize("channels", [16, 32, 48, 64, 80, 96])
@pytest.mark.parametrize("activation", [nn.Identity, nn.SiLU, nn.ReLU])
def test_rgb_pixels_filters_and_normalization(device, channels, activation):
    layer = nn.Conv2d(3, channels, 3, stride=2, padding=1, bias=False)
    model = nn.Sequential(layer, nn.BatchNorm2d(channels), activation(inplace=True)).eval()
    model.to(device=device, dtype=torch.half)
    x = pixels(device, 64, 96)
    cap = capture_cuda(model, x)
    packed = cap._packed[layer.weight][0]
    assert packed.shape == (channels, 32)
    for scale in (0.001, 1.0, 16.0):
        x.normal_(std=scale)
        before = _spatial._stem(x, packed, probe=True)
        for actual, ref in ((before, layer(x)), (cap(x), model(x))):
            assert actual.stride() == ref.stride()
            assert torch.equal(actual.view(torch.short), ref.view(torch.short))


@torch.inference_mode()
def test_rgb_pixels_probe_rejects_fault_on_zero_example(device, monkeypatch):
    layer = nn.Conv2d(3, 32, 3, stride=2, padding=1, bias=False)
    model = nn.Sequential(layer, nn.BatchNorm2d(32), nn.SiLU(inplace=True)).eval()
    model.to(device=device, dtype=torch.half)
    x = pixels(device, 64, 64).zero_()
    original = _spatial._stem
    calls = []

    def fault(*args, **kwargs):
        calls.append(kwargs["probe"])
        return original(*args, **kwargs).zero_()

    monkeypatch.setattr(_spatial, "_stem", fault)
    mode = _raw.RawMode(model, x)
    assert calls == [True, True] and not mode.stems
    cap = capture_cuda(model, x)
    x.normal_()
    assert torch.equal(cap(x), model(x))
