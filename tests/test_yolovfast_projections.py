"""Partial tiles for YOLO pointwise outputs."""

import pytest
import torch
from torch import nn

from yolo_patch_forge.fourspeed.yolovfast_pkg import _projection, _raw, capture_cuda


@pytest.fixture
def device(monkeypatch):
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 8:
        pytest.skip("requires SM80 or newer")
    pytest.importorskip("cuda.bindings")
    monkeypatch.setattr(torch.backends.cudnn, "benchmark", False)
    return torch.cuda.current_device()


@torch.inference_mode()
@pytest.mark.parametrize("k,c", [(16, 4), (64, 15), (128, 51), (96, 64), (128, 80), (256, 80)])
@pytest.mark.parametrize("side", [20, 40, 80])
def test_projection_replay(device, k, c, side):
    model = nn.Conv2d(k, c, 1).eval().half().to(device)
    x = torch.randn(1, k, side, side, device=device, dtype=torch.half)
    rng = torch.cuda.get_rng_state(device)
    mode = _raw.RawMode(model, x)
    key = model.weight, model.bias
    op = mode.heads[key]
    assert op.weight.shape[0] % 32 == op.weight.shape[1] % 32 == 0
    cap = capture_cuda(model, x)
    assert (key in cap._packed) == (c % 32 != 0 or k % 32 != 0)
    assert torch.equal(torch.cuda.get_rng_state(device), rng)
    for scale in (0.0, 0.001, 1.0, 16.0):
        x.normal_(std=scale)
        ref = model(x)
        assert _projection.exact(op(x, -1), nn.functional.conv2d(x, model.weight))
        assert _projection.exact(op(x), ref)
        assert _projection.exact(cap(x), ref)


@torch.inference_mode()
@pytest.mark.parametrize(
    "case", ["offset", "pixels", "batch", "reuse", "angle", "stride", "group", "fault"]
)
def test_projection_fallback(device, case, monkeypatch):
    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.layer = nn.Conv2d(
                64,
                1 if case == "angle" else 80,
                1,
                stride=2 if case == "stride" else 1,
                groups=2 if case == "group" else 1,
            )

        def forward(self, x):
            y = self.layer(x)
            if case == "reuse":
                return y, self.layer(2 * x)
            return (y,)

    model = Model().eval().to(device).half()
    x = torch.zeros(2 if case == "batch" else 1, 64, 40, 40, device=device, dtype=torch.half)
    if case == "pixels":
        x = x.to(memory_format=torch.channels_last)
    if case == "offset":
        x = x.new_zeros(x.numel() + 1)[1:].view_as(x)
    calls = []
    if case == "fault":
        original = _projection.Projection.__call__

        def corrupt(self, x, act=0):
            calls.append(act)
            return original(self, x, act).zero_() if act < 0 else original(self, x, act)

        monkeypatch.setattr(_projection.Projection, "__call__", corrupt)
    mode = _raw.RawMode(model, x)
    assert not mode.heads
    if case == "fault":
        assert calls == [-1, 0, -1]
    cap = capture_cuda(model, x)
    for _ in range(3):
        x.normal_()
        if case == "offset":
            with mode:
                unaligned = model(x)
            assert _projection.exact(unaligned[0], model(x)[0])
        # Replay copies into an aligned clone. cuDNN can change algorithms for an offset view.
        for actual, expected in zip(cap(x), model(x.clone()), strict=True):
            assert _projection.exact(actual, expected)
