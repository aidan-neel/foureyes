"""Arithmetic and capture guards for FP32 input projections."""

import pytest
import torch
from torch import nn

from yolo_patch_forge.fourspeed.yolovfast_pkg import _point, _raw, capture_cuda


@pytest.fixture
def device(monkeypatch):
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 8:
        pytest.skip("requires SM80 or newer")
    pytest.importorskip("cuda.bindings")
    monkeypatch.setattr(torch.backends.cudnn, "benchmark", False)
    return torch.cuda.current_device()


@torch.inference_mode()
@pytest.mark.parametrize("k,c,side", [(64, 32, 80), (48, 64, 160), (96, 128, 80), (64, 80, 80)])
@pytest.mark.parametrize("activation", [nn.Identity, nn.ReLU, nn.SiLU])
def test_float_point_replay(device, k, c, side, activation):
    model = (
        nn.Sequential(nn.Conv2d(k, c, 1, bias=False), nn.BatchNorm2d(c), activation(inplace=True))
        .eval()
        .to(device)
    )
    model[0].weight.zero_()
    model[0].weight[:, 0] = 1
    x = torch.zeros(1, k, side, side, device=device)
    rng = torch.cuda.get_rng_state(device)
    mode = _raw.RawMode(model, x)
    with mode:
        model(x)
    if torch.backends.cudnn.allow_tf32:
        assert model[0].weight in mode.points
    cap = capture_cuda(model, x)
    assert torch.equal(torch.cuda.get_rng_state(device), rng)
    for scale in (1.0, 16.0, 1e-4):
        x.normal_(std=scale)
        y = cap(x)
        ref = model(x)
        assert y.stride() == ref.stride()
        assert torch.equal(y.view(torch.int), ref.view(torch.int))


@torch.inference_mode()
@pytest.mark.parametrize(
    "case", ["precision", "layout", "visible", "reuse", "offset", "fault", "odd"]
)
def test_float_point_fallback(device, case, monkeypatch):
    class Layer(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = nn.Conv2d(64, 64, 1, bias=False)
            self.bn = nn.BatchNorm2d(64)

        def forward(self, x):
            y = self.conv(x)
            z = self.bn(y)
            if case == "reuse":
                return z, self.conv(x * 2)
            return (z, y) if case == "visible" else (z,)

    if case == "precision":
        monkeypatch.setattr(torch.backends.cudnn, "allow_tf32", False)
    model = Layer().eval().to(device)
    side = 81 if case == "odd" else 80
    x = torch.zeros(64 * side * side + 1, device=device)[int(case == "offset") :][
        : 64 * side * side
    ].view(1, 64, side, side)
    if case == "layout":
        x = x.contiguous(memory_format=torch.channels_last)
    calls = []
    if case == "fault":
        model.bn.weight.zero_()

        def zero(op, x, w, act):
            calls.append(act)
            return x.new_zeros(op.shape)

        monkeypatch.setattr(_point.Pointwise, "_run", zero)
    mode = _raw.RawMode(model, x)
    with mode:
        model(x)
    assert not mode.points
    if case == "fault" and torch.backends.cudnn.allow_tf32:
        assert calls == [-1]
    cap = capture_cuda(model, x)
    x.normal_()
    ref_outputs = model(x.clone() if case == "offset" else x)
    for y, ref in zip(cap(x), ref_outputs, strict=True):
        assert y.stride() == ref.stride()
        assert torch.equal(y.view(torch.int), ref.view(torch.int))


@torch.inference_mode()
@pytest.mark.parametrize("split", [(7, 57), (16, 16, 32), (1, 15, 20, 28)])
@pytest.mark.parametrize("shared", [True, False])
def test_float_join(device, split, shared):
    class Join(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = nn.Conv2d(64, 64, 1, bias=False)
            self.bn = nn.BatchNorm2d(64)
            self.conv.weight[:, :, 0, 0].copy_(torch.eye(64))

        def forward(self, x):
            z = torch.cat(x.split(split, 1)[::-1], 1)
            y = self.bn(self.conv(z))
            return (y, z) if shared else (y,)

    model = Join().eval().to(device)
    x = torch.randn(1, 64, 80, 80, device=device)
    mode = _raw.RawMode(model, x)
    with mode:
        model(x)
    if torch.backends.cudnn.allow_tf32:
        assert mode.points[model.conv.weight].sizes == (None if shared else split[::-1])
    cap = capture_cuda(model, x)
    for scale in (1.0, 16.0):
        x.normal_(std=scale)
        for y, ref in zip(cap(x), model(x), strict=True):
            assert y.stride() == ref.stride()
            assert torch.equal(y.view(torch.int), ref.view(torch.int))
