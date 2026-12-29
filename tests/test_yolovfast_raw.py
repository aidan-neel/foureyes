"""Exact CUDA graph replay for native YOLO blocks."""

import pytest
import torch
from torch import nn

from yolo_patch_forge.fourspeed.yolovfast_pkg import _layout, _leaky, _raw, capture_cuda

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

    monkeypatch.setattr(_layout, "_launcher", broken)
    m = (
        nn.Sequential(nn.BatchNorm2d(16), nn.SiLU(inplace=True))
        .eval()
        .to(device=device, dtype=torch.half)
    )
    x = torch.zeros(1, 16, 16, 16, device=device, dtype=torch.half)
    cap = capture_cuda(m, x)
    assert not getattr(cap, "_norms", {})
    assert torch.equal(cap(x + 1), m(x + 1))


@pytest.mark.parametrize(
    "channels,h,w",
    [(16, 160, 160), (32, 83, 80), (8, 1, 4), (24, 7, 12), (64, 8, 8), (72, 12, 28), (256, 80, 80)],
)
def test_tiled_transpose_edges_and_all_half_patterns(device, channels, h, w):
    x = torch.arange(channels * h * w, device=device, dtype=torch.int32).short().view(torch.half)
    x = x.reshape(1, channels, h, w)
    packed = _raw._transpose(x, True)
    assert packed.is_contiguous(memory_format=torch.channels_last)
    assert torch.equal(_bits(x), _bits(packed))
    restored = _raw._transpose(packed, False)
    assert restored.is_contiguous() and torch.equal(_bits(restored), _bits(x))


@torch.inference_mode()
@pytest.mark.parametrize("layout", ["planes", "pixels", "reuse", "odd", "fault"])
def test_packed_filters_preserve_model_and_graph_outputs(device, layout, monkeypatch):
    class Layer(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = nn.Conv2d(32, 32, 3, padding=1, bias=False)

        def forward(self, x):
            out = self.conv(x)
            return (out, self.conv(x * 2)) if layout == "reuse" else (out,)

    if layout == "fault":
        original = _raw._convolve

        def zero(args, plan):
            return original(args, plan).zero_()

        monkeypatch.setattr(_layout, "_convolve", zero)
    m = Layer().eval().to(device=device, dtype=torch.half)
    # A single nonzero coefficient makes even a different reduction order exact.
    w = m.conv.weight
    w.zero_()
    w[:, 0, 1, 1] = 1
    address = w.data_ptr()
    snapshot = w.clone()
    side = 7 if layout == "odd" else 40
    x = torch.zeros((1, 32, side, side), device=device, dtype=torch.half)
    if layout == "pixels":
        x = x.contiguous(memory_format=torch.channels_last)
    rng = torch.cuda.get_rng_state(device)
    cap = capture_cuda(m, x)
    assert torch.equal(rng, torch.cuda.get_rng_state(device))
    assert w.data_ptr() == address and torch.equal(w, snapshot)
    assert w.is_contiguous()
    assert len(getattr(cap, "_packed", {})) == int(layout in ("planes", "pixels"))
    for _ in range(5):
        x.normal_()
        for observed, ref in zip(cap(x), m(x), strict=True):
            assert observed.stride() == ref.stride()
            assert torch.equal(_bits(observed), _bits(ref))


@pytest.mark.parametrize("dtype", [torch.half, torch.float])
@pytest.mark.parametrize("size", [(1, 4), (7, 12), (20, 20), (160, 160)])
def test_contiguous_nearest_exact_and_fallback(device, dtype, size):
    h, w = size
    x = torch.randn((1, 16, h, w), device=device, dtype=dtype)
    x[:, 0, 0, :4] = torch.tensor([-0.0, float("inf"), float("-inf"), float("nan")], device=device)
    ref = nn.functional.interpolate(x, scale_factor=2)
    for args in [([h * 2, w * 2], None), (None, [2.0, 2.0])]:
        assert torch.equal(_bits(_raw._expand2(x, *args)), _bits(ref))
    for t in (x[:, :, :, 1:], x[..., ::2], x.to(memory_format=torch.channels_last)):
        assert _raw._expand2(t, None, [2.0, 2.0]) is None
    assert _raw._expand2(x, [h * 2, w * 2 + 1], None) is None
    assert _raw._expand2(x, None, [2.0, 3.0]) is None


@pytest.mark.parametrize(
    "kind,h,w,args",
    [
        ("avg", 2, 6, ([2, 2], [1, 1])),
        ("avg", 80, 160, ([2, 2], [2, 2])),
        ("max", 1, 2, ([5, 5], [1, 1], [2, 2])),
        ("max", 20, 20, ([5, 5], [1, 1], [2, 2])),
        ("max", 160, 320, ([2, 2], [2, 2])),
        ("max", 79, 159, ([3, 3], [2, 2], [1, 1])),
        ("max", 1, 3, ([3, 3], [2, 2], [1, 1])),
    ],
)
def test_raw_pool_order_and_rounding(device, kind, h, w, args):
    op = _raw._AVG if kind == "avg" else _raw._POOL
    if kind == "max" and torch.cuda.get_device_capability(device)[0] < 8:
        pytest.skip("requires FP16 comparison instructions")
    x = torch.randint(-32768, 32768, (1, 8, h, w), device=device, dtype=torch.int16).view(
        torch.float16
    )
    x[:, 0].zero_()
    x[:, 0, :, ::2] = -0.0
    x[:, 1] = float("-inf")
    x[:, 2] = -0.0
    x[:, 3].zero_()
    x[:, 3, 0, 0] = -(2**-24)
    for data in (x, x.nan_to_num(), torch.randn_like(x)):
        expected = op(data, *args)
        assert torch.equal(_bits(_raw._pool(op, data, args)), _bits(expected))
    assert _raw._pool(op, x.float(), args) is None
    assert _raw._pool(op, x.expand(2, -1, -1, -1), args) is None
    assert _raw._pool(op, x, ([3, 3], [1, 1])) is None


@pytest.mark.parametrize("side,channels", [(8, 32), (64, 32), (128, 12)])
def test_wide_leaky_keeps_both_results(device, side, channels, monkeypatch):
    launcher = _leaky._launcher
    calls = []

    def observe(index, name):
        calls.append(name)
        return launcher(index, name)

    monkeypatch.setattr(_leaky, "_launcher", observe)
    x = torch.randn(1, side, side, 8, device=device, dtype=torch.half).permute(0, 3, 1, 2)
    w = torch.randn(channels, 8, 1, 1, device=device, dtype=x.dtype)
    bias = torch.randn(channels, device=device, dtype=x.dtype)
    expected = nn.functional.conv2d(x, w, bias)
    pre, post = _leaky._bias_leaky((x, w, bias))
    assert torch.equal(_bits(pre), _bits(expected))
    assert torch.equal(_bits(post), _bits(nn.functional.leaky_relu(expected, 0.1)))
    assert calls == [b"bias_leaky8" if side == 64 else b"bias_leaky"]


@torch.inference_mode()
@pytest.mark.parametrize(
    "h,channels,bias",
    [(20, 32, True), (40, 128, False), (40, 192, True), (80, 32, False), (160, 16, False)],
)
def test_depthwise_plane_conv_preserves_half_bits_at_edges(device, h, channels, bias):
    model = (
        nn.Conv2d(channels, channels, 7, padding=3, groups=channels, bias=bias)
        .eval()
        .to(device=device, dtype=torch.half)
    )
    x = torch.zeros(1, channels, h, h, device=device, dtype=torch.half)
    cap = capture_cuda(model, x)
    for frame in (x, torch.randn_like(x), torch.randn_like(x) * 16):
        ref = model(frame)
        y = _raw._plane_conv((frame, model.weight, model.bias, [1, 1], [3, 3], [1, 1], channels))
        assert ref.stride() == y.stride()
        assert torch.equal(_bits(ref), _bits(y))
        assert torch.equal(_bits(ref), _bits(cap(frame)))


@torch.inference_mode()
def test_depthwise_plane_conv_keeps_other_layouts_on_pytorch(device):
    x = torch.randn(1, 32, 40, 40, device=device, dtype=torch.half)
    w = torch.randn(32, 1, 7, 7, device=device, dtype=torch.half)
    b = torch.randn(32, device=device, dtype=torch.half)
    args = (b, [1, 1], [3, 3], [1, 1], 32)
    packed = w.to(memory_format=torch.channels_last)
    assert packed.stride(1) == 1 and packed.is_contiguous()
    assert _raw._plane_conv((x, packed, *args)) is None
    assert _raw._plane_conv((x.to(memory_format=torch.channels_last), w, *args)) is None
    assert _raw._plane_conv((x.expand(2, -1, -1, -1), w, *args)) is None
    assert _raw._plane_conv((x, w, b, [2, 2], *args[2:])) is None
    assert _raw._plane_conv((x[:, :, ::2, :].contiguous(), w, *args)) is None
    b[0] = -0.0
    inputs = (x, w, *args)
    ref = nn.functional.conv2d(*inputs)
    assert not _raw._matches_plane_conv(inputs, ref, torch.Generator(device=device))


@pytest.mark.parametrize("activation", [0, 1, 2])
@pytest.mark.parametrize(
    "shape",
    [(16, 164, 160), (24, 160, 160), (32, 160, 160), (8, 1, 4), (48, 20, 20), (128, 40, 40)],
)
def test_transpose_norm_preserves_planes(device, shape, activation):
    channels, h, w = shape
    x = torch.randn(1, h, w, channels, device=device, dtype=torch.half).permute(0, 3, 1, 2)
    stats = torch.randn(channels, 4, device=device)
    out = _raw._transpose(x, False, (stats, activation))
    planes = x.contiguous()
    ref = _raw._normalize(planes, stats, activation)
    skip = torch.randn_like(planes)
    summed = _raw._transpose(x, False, (stats, activation), skip)
    assert torch.equal(_bits(summed), _bits(ref + skip))
    packed = _raw._transpose(planes, True, (stats, activation))
    assert packed.is_contiguous(memory_format=torch.channels_last)
    assert torch.equal(_bits(packed), _bits(ref))
    assert out.stride() == ref.stride()
    assert torch.equal(_bits(out), _bits(ref))


@torch.inference_mode()
@pytest.mark.parametrize("skip", [False, True])
def test_transpose_norm_only_replaces_dead_storage(device, skip):
    class Block(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = nn.Conv2d(32, 32, 3, padding=1, bias=False)
            self.bn = nn.BatchNorm2d(32)
            self.act = nn.SiLU(inplace=True)

        def forward(self, x):
            if skip:
                y = self.conv(x)
                return self.act(self.bn(y)), y
            return (self.act(self.bn(self.conv(x))),)

    model = Block().eval().to(device=device, dtype=torch.half)
    model.conv.weight.zero_()
    model.conv.weight[:, 0, 1, 1] = 1
    x = torch.zeros(1, 32, 20, 20, device=device, dtype=torch.half)
    mode = _raw.RawMode(model, x)
    assert len(mode.packed) == 1
    assert len(mode.joined) == int(not skip)
    cap = capture_cuda(model, x)
    for _ in range(8):
        x.normal_()
        for observed, ref in zip(cap(x), model(x), strict=True):
            assert ref.stride() == observed.stride()
            assert torch.equal(_bits(ref), _bits(observed))


@torch.inference_mode()
@pytest.mark.parametrize("skip", [False, True])
@pytest.mark.parametrize("first", [1, 3])
def test_norm_to_packed_conv_preserves_live_input(device, skip, first):
    def block(k):
        conv = nn.Conv2d(32, 32, k, padding=k // 2, bias=False)
        conv.weight.zero_()
        conv.weight[:, 0, k // 2, k // 2] = 1
        return nn.Sequential(conv, nn.BatchNorm2d(32), nn.SiLU(inplace=True))

    class Chain(nn.Module):
        def __init__(self):
            super().__init__()
            self.first = block(first)
            self.second = block(3)

        def forward(self, x):
            if skip:
                a = self.first(x)
                return self.second(a) + 1, a
            return (self.second(self.first(x)) + 1,)

    model = Chain().eval().to(device=device, dtype=torch.half)
    x = torch.zeros(1, 32, 20, 20, device=device, dtype=torch.half)
    mode = _raw.RawMode(model, x)
    assert len(mode.joined) == 1 + int(first == 3)
    assert len(mode.links) == int(not skip)
    cap = capture_cuda(model, x)
    for scale in (0, 1, 16):
        frame = torch.randn_like(x) * scale
        for observed, ref in zip(cap(frame), model(frame), strict=True):
            assert ref.stride() == observed.stride()
            assert torch.equal(_bits(ref), _bits(observed))


@torch.inference_mode()
@pytest.mark.parametrize("side", [20, 64])
@pytest.mark.parametrize("skip", [False, True])
def test_leaky_only_reuses_dead_input(device, side, skip):
    class Block(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = nn.Conv2d(8, 32, 1)
            self.act = nn.LeakyReLU(0.1)

        def forward(self, x):
            if skip:
                before = self.conv(x)
                return self.act(before) + 1, before
            return (self.act(self.conv(x)) + 1,)

    model = Block().eval().to(device=device, dtype=torch.half, memory_format=torch.channels_last)
    x = torch.randn(1, side, side, 8, device=device, dtype=torch.half).permute(0, 3, 1, 2)
    mode = _raw.RawMode(model, x)
    assert len(mode.leaky) == 1
    assert len(mode.disposable) == int(not skip)
    cap = capture_cuda(model, x)
    for _ in range(4):
        x.normal_()
        for observed, ref in zip(cap(x), model(x), strict=True):
            assert ref.stride() == observed.stride()
            assert torch.equal(_bits(ref), _bits(observed))


@torch.inference_mode()
@pytest.mark.parametrize("h,channels", [(20, 64), (40, 64), (40, 128), (80, 128)])
def test_depthwise_float_preserves_bits(device, h, channels):
    model = (
        nn.Conv2d(channels, channels, 3, padding=1, groups=channels, bias=False).eval().to(device)
    )
    x = torch.zeros(1, channels, h, h, device=device)
    args = (model.weight, None, [1, 1], [1, 1], [1, 1], channels)
    assert _raw._plane_conv((x.half(), model.weight.half(), *args[1:])) is None
    cap = capture_cuda(model, x)
    for frame in (x, torch.randn_like(x), torch.randn_like(x) * 16):
        ref = model(frame)
        y = _raw._plane_conv((frame, *args))
        assert ref.stride() == y.stride()
        assert torch.equal(_bits(ref), _bits(y))
        assert torch.equal(_bits(ref), _bits(cap(frame)))


@torch.inference_mode()
@pytest.mark.parametrize("skip", [False, True])
@pytest.mark.parametrize("activation", [nn.ReLU, nn.SiLU])
def test_depthwise_float_norm_respects_consumers(device, skip, activation):
    class Block(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = nn.Conv2d(128, 128, 3, padding=1, groups=128, bias=False)
            self.norm = nn.BatchNorm2d(128)
            self.act = activation(inplace=True)

        def forward(self, x):
            if skip:
                y = self.conv(x)
                return self.act(self.norm(y)), y
            return (self.act(self.norm(self.conv(x))),)

    model = Block().eval().to(device)
    x = torch.zeros(1, 128, 40, 40, device=device)
    mode = _raw.RawMode(model, x)
    assert len(mode.joined) == int(not skip)
    cap = capture_cuda(model, x)
    for scale in (0, 1, 16):
        frame = torch.randn_like(x) * scale
        for observed, ref in zip(cap(frame), model(frame), strict=True):
            assert observed.stride() == ref.stride()
            assert torch.equal(_bits(observed), _bits(ref))


@torch.inference_mode()
@pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
@pytest.mark.parametrize("case", ["join", "shared", "alias", "other", "small"])
def test_sigmoid_joins_only_private_scores(device, dtype, case):
    class Decoder(nn.Module):
        def __init__(self):
            super().__init__()
            self.layer = nn.BatchNorm2d(84)

        def forward(self, x):
            boxes, logits = self.layer(x).flatten(2).split((4, 80), 1)
            prob = logits.sigmoid()
            if case == "other":
                return (torch.cat((prob, boxes), 1),)
            joined = torch.cat((boxes, prob), 1)
            if case == "alias":
                return joined, prob[..., :5]
            return (joined, prob) if case == "shared" else (joined,)

    model = Decoder().eval().to(device=device, dtype=dtype)
    side = 20 if case == "small" else 80
    x = torch.zeros(1, 84, side, side, device=device, dtype=dtype)
    mode = _raw.RawMode(model, x)
    assert next(mode.joins.scores) == (4 if case == "join" else None)
    cap = capture_cuda(model, x)
    for scale in (1.0, 16.0):
        x.normal_(std=scale)
        for y, ref in zip(cap(x, copy=False), model(x), strict=True):
            assert y.stride() == ref.stride()
            assert torch.equal(_bits(y), _bits(ref))
