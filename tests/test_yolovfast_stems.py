"""Fused Tensor Core RGB stems retain exact outputs and observable intermediates."""

import pytest
import torch
from torch import nn

from yolo_patch_forge.fourspeed.yolovfast_pkg import _leaky, _raw, capture_cuda


@pytest.fixture
def device():
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 8:
        pytest.skip("requires SM80 or newer")
    pytest.importorskip("cuda.bindings")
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
        direct = _leaky._stem(x, packed, layer.bias, probe=True)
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
