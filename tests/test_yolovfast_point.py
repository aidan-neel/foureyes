"""Replay, lifetime and arithmetic checks for the Tensor Core 1×1 path."""

import pytest
import torch
from torch import nn

from yolo_patch_forge.fourspeed.yolovfast_pkg import _point, _raw, capture_cuda


@pytest.fixture
def device():
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 8:
        pytest.skip("requires SM80 or newer")
    pytest.importorskip("cuda.bindings")
    return torch.cuda.current_device()


def point_layer(inputs, outputs, device, activation):
    conv = nn.Conv2d(inputs, outputs, 1, bias=False)
    conv.weight.zero_()
    conv.weight[:, 0] = 1
    bn = nn.BatchNorm2d(outputs, eps=0.001)
    layer = nn.Sequential(conv, bn, activation).eval().to(device=device, dtype=torch.half)
    bn.weight.normal_()
    bn.bias.normal_()
    bn.running_mean.normal_()
    bn.running_var.uniform_(0, 2)
    return layer


@torch.inference_mode()
@pytest.mark.parametrize(
    "side,k,c", [(40, 64, 32), (80, 128, 128), (80, 192, 256), (160, 128, 128)]
)
@pytest.mark.parametrize("activation", [nn.Identity, nn.ReLU, nn.SiLU])
def test_point_tiles_replay(device, side, k, c, activation):
    model = nn.Sequential(point_layer(k, c, device, activation(inplace=True)), nn.Flatten(2)).eval()
    x = torch.zeros(1, k, side, side, device=device, dtype=torch.half)
    rng = torch.cuda.get_rng_state(device)
    mode = _raw.RawMode(model, x)
    with mode:
        result = model(x)
    assert len(mode.points) == 1 and mode.expected is None
    assert torch.equal(result.view(torch.short), model(x).view(torch.short))
    cap = capture_cuda(model, x)
    assert torch.equal(rng, torch.cuda.get_rng_state(device))
    for scale in (1.0, 16.0, 1e-4):
        frame = torch.randn_like(x) * scale
        ref = model(frame)
        out = cap(frame)
        assert out.stride() == ref.stride()
        assert torch.equal(out.view(torch.short), ref.view(torch.short))


@torch.inference_mode()
@pytest.mark.parametrize("case", ["visible", "reuse", "odd", "batch", "fault", "offset"])
def test_point_fallback(device, case, monkeypatch):
    class Layer(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv, self.bn, self.act = point_layer(64, 64, device, nn.SiLU(inplace=True))

        def forward(self, x):
            if case == "visible":
                y = self.conv(x)
                return self.act(self.bn(y)), y
            out = self.act(self.bn(self.conv(x)))
            if case == "reuse":
                return out, self.conv(x * 2)
            return (out,)

    calls = []
    if case == "fault":

        def zero(op, x, w, act):
            calls.append(act)
            return x.new_zeros(op.shape)

        monkeypatch.setattr(_point.Pointwise, "_run", zero)
    n = 2 if case == "batch" else 1
    side = 41 if case == "odd" else 40
    x = torch.zeros(n * 64 * side * side + 1, device=device, dtype=torch.half)
    x = (x[1:] if case == "offset" else x[:-1]).view(n, 64, side, side)
    model = Layer().eval()
    mode = _raw.RawMode(model, x)
    with mode:
        model(x)
    assert not mode.points
    if case == "fault":
        assert calls == [-1, -1]
    cap = capture_cuda(model, x)
    x.normal_()
    for actual, ref in zip(cap(x), model(x), strict=True):
        assert actual.stride() == ref.stride()
        assert torch.equal(actual.view(torch.short), ref.view(torch.short))


@torch.inference_mode()
@pytest.mark.parametrize("skip", [True, False])
def test_point_packed_output_only_for_dead_storage(device, skip):
    class Block(nn.Module):
        def __init__(self):
            super().__init__()
            self.first = point_layer(96, 128, device, nn.SiLU(inplace=True))
            self.second = nn.Sequential(
                nn.Conv2d(128, 64, 3, padding=1, bias=False),
                nn.BatchNorm2d(64),
                nn.ReLU(inplace=True),
            )
            self.second[0].weight.zero_()
            self.second[0].weight[:, 0, 1, 1] = 1

        def forward(self, x):
            if skip:
                y = self.first(x)
                return self.second(y) + 1, y
            return (self.second(self.first(x)) + 1,)

    model = Block().eval().to(device=device, dtype=torch.half)
    x = torch.zeros((1, 96, 80, 80), device=device, dtype=torch.half)
    mode = _raw.RawMode(model, x)
    with mode:
        model(x)
    assert mode.points[model.first[0].weight].pack == (not skip)
    cap = capture_cuda(model, x)
    for _ in range(5):
        x.normal_()
        for observed, ref in zip(cap(x), model(x), strict=True):
            assert observed.stride() == ref.stride()
            assert torch.equal(observed.view(torch.short), ref.view(torch.short))


@torch.inference_mode()
@pytest.mark.parametrize("outputs", [32, 64, 96, 128])
@pytest.mark.parametrize("stride", [64, 128])
def test_channels_last_point_reads_split_input(device, outputs, stride):
    model = point_layer(64, outputs, device, nn.SiLU(inplace=True))
    x = torch.randn(1, 40, 40, stride, device=device, dtype=torch.half)
    x = x.permute(0, 3, 1, 2)[:, -64:]
    mode = _raw.RawMode(model, x)
    with mode:
        result = model(x)
    assert len(mode.points) == 1
    assert result.is_contiguous(memory_format=torch.channels_last)
    assert torch.equal(result.view(torch.short), model(x).view(torch.short))
    for _ in range(4):
        x.normal_()
        with mode:
            y = model(x)
        ref = model(x)
        assert y.stride() == ref.stride()
        assert torch.equal(y.view(torch.short), ref.view(torch.short))


@pytest.mark.parametrize("channels,h,w", [(8, 2, 2), (16, 416, 416), (64, 26, 52), (128, 8, 14)])
def test_channels_last_wide_pool(device, channels, h, w):
    x = torch.randint(-32768, 32768, (1, h, w, channels), device=device, dtype=torch.int16)
    x = x.view(torch.half).permute(0, 3, 1, 2)
    x[:, 0].zero_()
    x[:, 0, :, ::2] = -0.0
    args = ([2, 2], [2, 2])
    for a in (x, x.nan_to_num(), torch.randn_like(x)):
        result = _raw._pool(_raw._POOL, a, args)
        ref = _raw._POOL(a, *args)
        assert result.stride() == ref.stride()
        assert torch.equal(result.view(torch.short), ref.view(torch.short))
    assert _raw._pool(_raw._POOL, x[:, : channels // 2], args) is None
    assert _raw._pool(_raw._POOL, x[:, :, :-1], args) is None


@torch.inference_mode()
@pytest.mark.parametrize("skip", [True, False])
@pytest.mark.parametrize("dtype", [torch.half, torch.float])
@pytest.mark.parametrize("layout", [torch.contiguous_format, torch.channels_last])
def test_resize_join_private_use(device, layout, dtype, skip):
    class Merge(nn.Module):
        def __init__(self):
            super().__init__()
            self.up = nn.Upsample(scale_factor=2, mode="nearest")
            self.register_buffer("high", torch.randn(1, 24, 40, 40))

        def forward(self, x):
            if skip:
                y = self.up(x)
                return torch.cat((y, self.high), 1).clone(), y
            return (torch.cat((self.up(x), self.high), 1).clone(),)

    model = Merge().eval().to(device=device, dtype=dtype, memory_format=layout)
    x = torch.randn(1, 16, 20, 20, device=device, dtype=dtype).to(memory_format=layout)
    trace = _raw._Trace(model, x.device)
    with trace:
        model(x)
    assert trace.resize.sites == [not skip]
    cap = capture_cuda(model, x)
    for _ in range(5):
        x.normal_()
        for actual, ref in zip(cap(x), model(x), strict=True):
            assert actual.stride() == ref.stride()
            bits = torch.int32 if dtype == torch.float else torch.short
            assert torch.equal(actual.view(bits), ref.view(bits))


def test_resize_join_rejects_mixed_layout(device):
    x = torch.randn(1, 16, 1, 1, device=device, dtype=torch.half)
    high = torch.randn(1, 2, 2, 8, device=device, dtype=x.dtype).permute(0, 3, 1, 2)
    trace = _raw.ResizeTrace()
    up = _raw._UPSAMPLE(x, None, [2.0, 2.0])
    trace.record((x, None, [2.0, 2.0]), {}, up)
    trace.before(torch.ops.aten.cat.default, ([up, high], 1), {})
    assert trace.ref is None


@torch.inference_mode()
@pytest.mark.parametrize("skip", ["none", "returned", "used", "view", "pre", "other_window"])
def test_pool_rejects_observable_intermediates(device, skip):
    class Tiny(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = nn.Conv2d(8, 16, 3, padding=1)
            self.act = nn.LeakyReLU(0.1)
            self.pool = nn.MaxPool2d(3, 2, 1) if skip == "other_window" else nn.MaxPool2d(2, 2)

        def forward(self, x):
            if skip == "pre":
                z = self.conv(x)
                return self.pool(self.act(z)), z
            y = self.act(self.conv(x))
            pooled = self.pool(y)
            if skip == "returned":
                return pooled, y
            if skip == "used":
                return (pooled + y[:, :, ::2, ::2],)
            if skip == "view":
                return pooled, y.view_as(y)
            return (pooled,)

    model = Tiny().eval().to(device=device, dtype=torch.half, memory_format=torch.channels_last)
    x = torch.zeros(1, 40, 40, 8, device=device, dtype=torch.half).permute(0, 3, 1, 2)
    mode = _raw.RawMode(model, x)
    assert len(mode.pooled) == int(skip == "none")
    cap = capture_cuda(model, x)
    for _ in range(4):
        x.normal_()
        for actual, ref in zip(cap(x), model(x), strict=True):
            assert actual.stride() == ref.stride()
            assert torch.equal(actual.view(torch.short), ref.view(torch.short))


def test_bias_leaky_pool_half_patterns(device):
    data = torch.arange(65536, device=device, dtype=torch.int32).short().view(torch.half)
    x = data.reshape(1, 64, 64, 16).permute(0, 3, 1, 2)
    args = ([2, 2], [2, 2])
    for bias in (x.new_full((16,), -0.0), x.new_empty(16).normal_()):
        ref = _raw._POOL(nn.functional.leaky_relu(x + bias[None, :, None, None], 0.1), *args)
        result = _raw._pool(_raw._POOL, x, args, bias)
        assert result.stride() == ref.stride()
        assert torch.equal(result.view(torch.short), ref.view(torch.short))


@torch.inference_mode()
@pytest.mark.parametrize(
    "sizes,channels,side,packed",
    [
        ((9, 55), 32, 40, False),
        ((16, 24, 56), 64, 80, False),
        ((17, 63, 88, 24), 128, 80, False),
        ((32, 32, 32), 128, 80, True),
    ],
)
def test_join_point_reads_distinct_sources(device, sizes, channels, side, packed):
    class Join(nn.Module):
        def __init__(self):
            super().__init__()
            self.layer = point_layer(sum(sizes), channels, device, nn.SiLU(inplace=True))
            self.layer[0].weight.zero_()
            for i in range(channels):
                self.layer[0].weight[i, (i * 29 + 7) % sum(sizes)] = 1
            self.next = nn.Identity()
            if packed:
                self.next = nn.Conv2d(channels, 64, 3, padding=1, bias=False)
                self.next.weight.zero_()
                self.next.weight[:, 0, 1, 1] = 1
                self.next = nn.Sequential(self.next, nn.BatchNorm2d(64), nn.SiLU(inplace=True))

        def forward(self, x):
            pieces = [v.clone() for v in x.split(sizes, dim=1)]
            return self.next(self.layer(torch.cat(pieces, 1))).clone()

    model = Join().eval().to(device=device, dtype=torch.half)
    x = torch.randn(1, sum(sizes), side, side, dtype=torch.half, device=device)
    mode = _raw.RawMode(model, x)
    for _ in range(3):
        x.normal_()
        with mode:
            result = model(x)
        assert mode.joins.pending is None
        op = mode.points[model.layer[0].weight]
        assert op.sizes == sizes and op.pack == packed
        assert torch.equal(result.view(torch.short), model(x).view(torch.short))
    cap = capture_cuda(model, x)
    for _ in range(4):
        x.normal_()
        result, ref = cap(x), model(x)
        assert result.stride() == ref.stride()
        assert torch.equal(result.view(torch.short), ref.view(torch.short))


@torch.inference_mode()
@pytest.mark.parametrize(
    "case", ["returned", "reuse", "view", "pre_view", "offset", "other_dim", "many"]
)
def test_join_point_keeps_observable_storage(device, case):
    class Join(nn.Module):
        def __init__(self):
            super().__init__()
            self.layer = point_layer(64, 64, device, nn.SiLU(inplace=True))

        def forward(self, x):
            if case == "other_dim":
                y = torch.cat(x.chunk(2, dim=2), dim=2)
            else:
                y = torch.cat(x.chunk(8 if case == "many" else 2, dim=1), 1)
            if case == "pre_view":
                alias = y.view_as(y)
                return self.layer(y), alias
            out = self.layer(y)
            if case == "returned":
                return out, y
            if case == "reuse":
                return (out + y,)
            if case == "view":
                return out, y.view_as(y)
            return (out,)

    model = Join().eval()
    storage = torch.randn(1 + 64 * 40 * 40, device=device, dtype=torch.half)
    x = (storage[1:] if case == "offset" else storage[:-1]).view(1, 64, 40, 40)
    mode = _raw.RawMode(model, x)
    for _ in range(3):
        x.normal_()
        with mode:
            output = model(x)
        assert mode.points[model.layer[0].weight].sizes is None
        for actual, ref in zip(output, model(x), strict=True):
            assert actual.stride() == ref.stride()
            assert torch.equal(actual.view(torch.short), ref.view(torch.short))


@torch.inference_mode()
@pytest.mark.parametrize(
    "side,channels,out", [(40, 64, 32), (80, 64, 128), (80, 96, 128), (40, 384, 512)]
)
@pytest.mark.parametrize("reuse", [True, False])
def test_resize_join_projection(device, side, channels, out, reuse):
    class Block(nn.Module):
        def __init__(self):
            super().__init__()
            self.up = nn.Upsample(scale_factor=2, mode="nearest")
            self.layer = point_layer(2 * channels, out, device, nn.SiLU(inplace=True))
            self.layer[0].weight[1::2, 0] = 0
            self.layer[0].weight[1::2, channels] = 1
            self.register_buffer("high", torch.randn(1, channels, side, side))

        def forward(self, x):
            y = torch.cat((self.up(x), self.high), 1)
            result = self.layer(y)
            return (result, y) if reuse else (result,)

    model = Block().eval().to(device=device, dtype=torch.half)
    x = torch.randn(1, channels, side // 2, side // 2, device=device, dtype=torch.half)
    mode = _raw.RawMode(model, x)
    with mode:
        model(x)
    op = mode.points[model.layer[0].weight]
    assert op.expand == (not reuse)
    assert op.sizes == (None if reuse else (channels, channels))
    cap = capture_cuda(model, x)
    for _ in range(5):
        x.normal_()
        model.high.normal_()
        for actual, ref in zip(cap(x), model(x), strict=True):
            assert actual.stride() == ref.stride()
            assert torch.equal(actual.view(torch.short), ref.view(torch.short))


@torch.inference_mode()
@pytest.mark.parametrize("sizes,out", [((8, 56), 32), ((32, 16, 48), 64), ((8, 16, 32, 40), 128)])
@pytest.mark.parametrize("split", [True, False])
def test_join_pixels_with_independent_strides(device, sizes, out, split):
    class Block(nn.Module):
        def __init__(self):
            super().__init__()
            self.layer = point_layer(sum(sizes), out, device, nn.SiLU(inplace=True))
            self.layer[0].weight.zero_()
            for i in range(out):
                self.layer[0].weight[i, (29 * i + 3) % sum(sizes)] = 1

        def forward(self, x):
            parts = list(x.split(sizes, 1))
            for i in range(len(parts)):
                if not split or i % 2:
                    parts[i] = parts[i].contiguous(memory_format=torch.channels_last)
            return self.layer(torch.cat(parts, 1)).clone()

    model = Block().eval()
    x = torch.randn(1, 40, 40, sum(sizes), device=device, dtype=torch.half).permute(0, 3, 1, 2)
    mode = _raw.RawMode(model, x)
    with mode:
        model(x)
    op = mode.points[model.layer[0].weight]
    assert op.sizes == sizes
    assert op.strides == tuple(
        (sum(sizes) if split and i % 2 == 0 else s) // 8 for i, s in enumerate(sizes)
    )
    cap = capture_cuda(model, x)
    for _ in range(4):
        x.normal_()
        actual, ref = cap(x), model(x)
        assert actual.stride() == ref.stride()
        assert torch.equal(actual.view(torch.short), ref.view(torch.short))


@torch.inference_mode()
@pytest.mark.parametrize(
    "h,w,k,c",
    [
        (7, 7, 128, 64),
        (7, 7, 256, 128),
        (7, 7, 256, 1280),
        (14, 14, 128, 128),
        (14, 14, 64, 32),
        (28, 28, 128, 64),
        (20, 20, 64, 32),
        (17, 24, 128, 96),
        (20, 20, 128, 256),
        (16, 24, 256, 512),
        (20, 20, 1536, 768),
        (20, 20, 640, 320),
        (20, 20, 768, 384),
        (20, 20, 1280, 512),
        (20, 20, 1280, 640),
        (40, 40, 512, 128),
        (40, 40, 640, 320),
        (40, 40, 1600, 640),
        (40, 40, 768, 512),
    ],
)
@pytest.mark.parametrize("joined", [True, False])
def test_small_point_partial_tiles(device, h, w, k, c, joined):
    class Block(nn.Module):
        def __init__(self):
            super().__init__()
            self.layer = point_layer(k, c, device, nn.SiLU(inplace=True))
            weights = self.layer[0].weight
            weights.zero_()
            j = torch.arange(c, device=device)
            weights[j, (j * 29 + 3) % k] = 1

        def forward(self, x):
            if joined:
                a, b = x.split([17, k - 17], dim=1)
                x = torch.cat([a.clone(), b.clone()], 1)
            return self.layer(x).clone()

    x = torch.zeros(1, k, h, w, device=device, dtype=torch.half)
    model = Block().eval()
    mode = _raw.RawMode(model, x)
    with mode:
        model(x)
    op = mode.points[model.layer[0].weight]
    assert op.sizes == ((17, k - 17) if joined else None)
    cap = capture_cuda(model, x)
    for scale in (0.1, 1.0, 16.0):
        x.normal_(std=scale)
        actual = cap(x)
        expected = model(x)
        assert expected.stride() == actual.stride()
        assert torch.equal(actual.view(torch.short), expected.view(torch.short))
