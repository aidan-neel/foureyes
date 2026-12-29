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
@pytest.mark.parametrize(
    "k,c", [(16, 4), (64, 15), (128, 51), (80, 80), (96, 64), (128, 80), (256, 80)]
)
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


@torch.inference_mode()
@pytest.mark.parametrize(
    "k,c,side",
    [
        (16, 16, 80),
        (32, 16, 160),
        (96, 48, 160),
        (48, 48, 80),
        (80, 80, 80),
        (120, 60, 80),
        (120, 120, 20),
    ],
)
@pytest.mark.parametrize("act", [nn.Identity, nn.ReLU, nn.SiLU])
def test_partial_normalized_projection(device, k, c, side, act):
    conv = nn.Conv2d(k, c, 1, bias=False)
    model = nn.Sequential(conv, nn.BatchNorm2d(c), act(inplace=True)).eval().to(device).half()
    x = torch.randn(1, k, side, side, device=device, dtype=torch.half)
    saved = conv.weight.clone()
    rng = torch.cuda.get_rng_state(device)
    mode = _raw.RawMode(model, x)
    with mode:
        y = model(x)
    op = mode.points[conv.weight].partial
    assert op is not None and _projection.exact(y, model(x))
    cap = capture_cuda(model, x)
    assert (conv.weight in cap._packed) == (op.weight is not conv.weight)
    assert torch.equal(conv.weight, saved) and torch.equal(torch.cuda.get_rng_state(device), rng)
    for scale in (0.0, 0.001, 1.0, 16.0):
        x.normal_(std=scale)
        assert _projection.exact(op(x, -1), conv(x))
        assert _projection.exact(cap(x), model(x))


@torch.inference_mode()
def test_partial_rejects_mismatch_before_activation(device, monkeypatch):
    conv = nn.Conv2d(48, 48, 1, bias=False)
    norm = nn.BatchNorm2d(48)
    norm.weight.zero_()
    model = nn.Sequential(conv, norm, nn.ReLU(inplace=True)).eval().to(device).half()
    x = torch.zeros(1, 48, 80, 80, device=device, dtype=torch.half)
    original = _projection.Projection.__call__
    calls = []

    def fault(self, x, act=0):
        calls.append(self.rotate)
        return original(self, x, act).zero_()

    monkeypatch.setattr(_projection.Projection, "__call__", fault)
    mode = _raw.RawMode(model, x)
    with mode:
        y = model(x)
    assert _projection.exact(y, model(x))
    assert calls == [False, True] and not mode.points


@torch.inference_mode()
@pytest.mark.parametrize(
    "sizes,c,side", [((7, 41), 64, 56), ((9, 13, 26), 32, 160), ((17, 25, 39, 39), 120, 80)]
)
@pytest.mark.parametrize("share", [False, True])
def test_joined_partial_tiles(device, sizes, c, side, share):
    class Block(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = nn.Conv2d(sum(sizes), c, 1, bias=False)
            self.norm = nn.BatchNorm2d(c)
            self.act = nn.SiLU(inplace=True)

        def forward(self, x):
            pieces = tuple(t.clone() for t in x.split(sizes, dim=1))
            if share:
                joined = torch.cat(pieces, 1)
                return self.act(self.norm(self.conv(joined))), joined.view_as(joined)
            return (self.act(self.norm(self.conv(torch.cat(pieces, 1)))),)

    model = Block().eval().to(device).half()
    x = torch.randn(1, sum(sizes), side, side, device=device, dtype=torch.half)
    mode = _raw.RawMode(model, x)
    with mode:
        model(x)
    op = mode.points[model.conv.weight].partial
    assert op.sizes == (None if share else sizes)
    assert mode.joins.pending is None
    cap = capture_cuda(model, x)
    for scale in (0.0, 1.0, 16.0, 0.001):
        x.normal_(std=scale)
        for actual, expected in zip(cap(x), model(x), strict=True):
            assert _projection.exact(actual, expected)


@torch.inference_mode()
@pytest.mark.parametrize(
    "h,w,c",
    [(80, 80, 96), (160, 160, 32), (40, 40, 320), (40, 40, 512), (76, 80, 114), (81, 81, 96)],
)
@pytest.mark.parametrize("act", [0, 1, 2])
def test_packed_normalization_rows(device, h, w, c, act, monkeypatch):
    from yolo_patch_forge.fourspeed.yolovfast_pkg import _layout

    seen = []
    original = _layout._launcher

    def record(index, name):
        seen.append(name)
        return original(index, name)

    monkeypatch.setattr(_layout, "_launcher", record)
    x = torch.randn(1, h, w, c, dtype=torch.half, device=device).permute(0, 3, 1, 2)
    stats = torch.randn(c, 4, device=device)
    y = _layout._normalize(x, stats, act)
    assert seen == [b"norm_rows" if h * w % 4 == 0 else b"norm_pixel"]
    expected = _layout._normalize(x.contiguous(), stats, act)
    assert y.stride() == x.stride()
    assert torch.equal(y.view(torch.short), expected.view(torch.short))
