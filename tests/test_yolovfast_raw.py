"""Exact CUDA graph replay for native YOLO blocks."""

import pytest
import torch
from torch import nn

from yolo_patch_forge.fourspeed.yolovfast_pkg import _raw, capture_cuda

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")


@pytest.fixture
def device():
    pytest.importorskip("cuda.bindings")
    return torch.cuda.current_device()


def _bits(x):
    return x.view(torch.int16 if x.dtype == torch.half else torch.int32)


def _norm(channels, dtype, device):
    norm = nn.BatchNorm2d(channels, eps=0.001).eval().to(device=device, dtype=dtype)
    norm.weight.normal_()
    norm.bias.normal_()
    norm.running_mean.normal_()
    norm.running_var.uniform_(0, 2)
    return norm


@torch.inference_mode()
@pytest.mark.parametrize("grid", [(7, 7), (7, 10), (7, 12), (20, 20), (80, 80)])
@pytest.mark.parametrize("activation", [None, nn.SiLU, nn.ReLU])
@pytest.mark.parametrize("layout", ["plane", "pixel", "float"])
def test_raw_norm_preserves_rounding(grid, activation, layout, device):
    dtype = torch.float32 if layout == "float" else torch.float16
    x = torch.randn((1, 24, *grid), device=device, dtype=dtype)
    if layout == "pixel":
        x = x.to(memory_format=torch.channels_last)
    norm = _norm(24, dtype, device)
    m = nn.Sequential(norm, activation(inplace=True) if activation else nn.Identity()).eval()
    weights = [(t.data_ptr(), t.clone()) for t in m.state_dict().values()]
    rng = torch.cuda.get_rng_state(device)
    cap = capture_cuda(m, x)
    assert torch.equal(rng, torch.cuda.get_rng_state(device))
    if layout != "float" or grid[0] * grid[1] % 4 == 0:
        assert len(cap._norms) == 1
    else:
        assert not getattr(cap, "_norms", {})
    expected = m(x)
    owned = cap(x)
    for scale in [0.0, 1.0, 1e-4, 16.0]:
        image = torch.randn_like(x) * scale
        result = cap(image, copy=False)
        ref = m(image)
        assert torch.equal(_bits(result), _bits(ref))
        assert result.stride() == ref.stride()
    assert torch.equal(owned, expected)
    for (ptr, before), after in zip(weights, m.state_dict().values(), strict=True):
        assert ptr == after.data_ptr() and torch.equal(before, after)


@torch.inference_mode()
@pytest.mark.parametrize("kind", ["leaky", "nonmutating", "reuse", "other_slope"])
def test_raw_fusion_preserves_all_consumers(kind, device):
    class Block(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = nn.Conv2d(8, 32, 3, padding=1)
            self.norm = nn.BatchNorm2d(32)
            self.act = nn.LeakyReLU(0.1 if kind != "other_slope" else 0.2)

        def forward(self, x):
            y = self.conv(x)
            if kind == "reuse":
                return self.norm(y), self.norm(y + 1)
            if kind == "nonmutating":
                y = self.norm(y)
                return y, nn.functional.silu(y)
            return y, self.act(y)

    model = Block().eval().to(device=device, dtype=torch.half, memory_format=torch.channels_last)
    x = torch.randn((1, 13, 17, 8), device=device, dtype=torch.half).permute(0, 3, 1, 2)
    cap = capture_cuda(model, x)
    assert getattr(cap, "_leaky_count", 0) == int(kind == "leaky")
    assert len(getattr(cap, "_norms", {})) == int(kind == "nonmutating")
    for _ in range(8):
        x.normal_()
        actual = cap(x, copy=False)
        for a, b in zip(actual, model(x), strict=True):
            assert torch.equal(_bits(a), _bits(b))
            assert a.stride() == b.stride()
        assert actual[0].data_ptr() != actual[1].data_ptr()


@torch.inference_mode()
def test_unsupported_float_layout_and_mixed_precision(device):
    for dtype in (torch.float32, torch.float16):
        norm = nn.BatchNorm2d(16, device=device).eval()
        x = torch.rand(1, 8, 8, 16, device=device, dtype=dtype).permute(0, 3, 1, 2)
        cap = capture_cuda(norm, x)
        assert not getattr(cap, "_norms", {})
        assert torch.equal(cap(x + 1), norm(x + 1))


@torch.inference_mode()
@pytest.mark.parametrize("fault", ["mismatch", "unavailable"])
def test_raw_normalization_rejects_bad_kernel_on_zero_warmup(fault, device, monkeypatch):
    def broken(*args):
        if fault == "unavailable":
            raise ImportError
        return lambda tensors, *args: tensors[-1].zero_()

    monkeypatch.setattr(_raw, "_launcher", broken)
    m = (
        nn.Sequential(nn.BatchNorm2d(16), nn.SiLU(inplace=True))
        .eval()
        .to(device=device, dtype=torch.half)
    )
    x = torch.zeros(1, 16, 16, 16, device=device, dtype=torch.half)
    cap = capture_cuda(m, x)
    assert not getattr(cap, "_norms", {})
    assert torch.equal(cap(x + 1), m(x + 1))
