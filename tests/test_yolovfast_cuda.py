"""Exact FP16 behavior for the packed CUDA graph paths."""

import pytest
import torch

from yolo_patch_forge.fourspeed.yolovfast_pkg import _cuda

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")


@pytest.fixture
def device():
    pytest.importorskip("cuda.bindings")
    return torch.cuda.current_device()


def exact(actual, expected):
    torch.testing.assert_close(actual, expected, rtol=0, atol=0, equal_nan=True)


@pytest.mark.parametrize("fault", [None, b"direct4", b"direct8"])
def test_vector_silu_and_fallback(device, monkeypatch, fault):
    launcher = _cuda._launcher
    calls = []

    def instrument(device, name):
        run = launcher(device, name)

        def call(tensors, *args):
            calls.append(name)
            if name == fault:
                tensors[0].zero_()
            else:
                run(tensors, *args)

        return call

    monkeypatch.setattr(_cuda, "_launcher", instrument)
    op = _cuda._kernel(device)
    for n, offset, kernel in [
        (65536, 0, b"direct"),
        (98304, 0, b"direct4"),
        (393216, 0, b"direct8"),
        (393216, 2, b"direct"),
    ]:
        bits = torch.arange(n + offset, device=device, dtype=torch.int32).short()
        x = bits[offset:].view(torch.float16).reshape(-1, 64)
        bias = torch.linspace(-2, 2, 64, device=device).half()
        expected = torch.nn.functional.silu(x + bias)
        op(x, bias)
        assert calls[-1] == (b"activate" if fault else kernel)
        exact(x, expected)


def test_copy_one_convolution_slice(device):
    x = torch.randn((1, 17, 23, 96), device=device, dtype=torch.half).permute(0, 3, 1, 2)
    for part in x.split([16, 32, 48], 1):
        packed = _cuda._join((part,))
        assert packed.is_contiguous(memory_format=torch.channels_last)
        assert packed.data_ptr() != part.data_ptr()
        exact(packed, part)
    assert _cuda._join((x[:, 1:17],)) is None


@pytest.mark.parametrize("c", [8, 24, 80, 152, 600])
def test_packed_maxima_and_pooling(device, c):
    shape = (1, 7, 11, c)
    x = torch.randn(shape, device=device) * 2.0 ** torch.randint(-20, 14, shape, device=device)
    x = x.half().permute(0, 3, 1, 2)
    x[0, :, 0, 0] = -torch.inf
    x[0, -1, -1, -1] = torch.nan
    avg = _cuda._spatial(_cuda._AVG, (x, [2, 2], [1, 1]))
    exact(avg, torch.nn.functional.avg_pool2d(x, 2, 1))
    maximum = _cuda._spatial(_cuda._MAX, (x, [1], True))
    if torch.cuda.get_device_capability(device)[0] >= 8:
        exact(maximum, x.amax(1, keepdim=True))
    else:
        assert maximum is None
    for other in (x.float(), x.contiguous(), x[:, :, :, :-1]):
        assert _cuda._spatial(_cuda._MAX, (other, [1], True)) is None
        assert _cuda._spatial(_cuda._AVG, (other, [2, 2], [1, 1])) is None
    assert _cuda._spatial(_cuda._AVG, (x, [2, 2], [2, 2])) is None
    assert _cuda._spatial(_cuda._MAX, (x, [1], False)) is None


def test_sum_keeps_reduction_precision_and_output_layout(device):
    for levels in range(2, 7):
        shape = (levels, 1, 80, 80, 64)
        x = torch.randn(shape, device=device) * 2.0 ** torch.randint(-20, 14, shape, device=device)
        x = x.half().permute(0, 1, 4, 2, 3)
        result = _cuda._spatial(_cuda._SUM, (x, [0]))
        assert result.is_contiguous()
        exact(result, x.sum(0))
        assert _cuda._spatial(_cuda._SUM, (x.contiguous(), [0])) is None
        assert _cuda._spatial(_cuda._SUM, (x, [1])) is None


@pytest.mark.parametrize("width", [2, 24, 40, 80, 152, 600])
def test_bias_indexing_for_irregular_channels(device, width):
    run = _cuda._kernel(device)
    for n in (4096, 102400, 450560):
        x = torch.randn((n // width, width), device=device, dtype=torch.half)
        bias = torch.linspace(-4, 4, width, device=device, dtype=torch.half)
        expected = torch.nn.functional.silu(x + bias)
        run(x, bias)
        exact(x, expected)


@pytest.mark.parametrize("size", [2, 5, 9, 13])
def test_square_pool_keeps_first_tie_and_last_nan(device, size):
    shape = (1, 18, 26, 24)
    args = ([2, 2], [2, 2]) if size == 2 else ([size, size], [1, 1], [size // 2] * 2)
    x = torch.randn(shape, device=device, dtype=torch.half).permute(0, 3, 1, 2)
    x[:, :8].copy_(torch.copysign(torch.zeros_like(x[:, :8]), x[:, :8]))
    x[:, 8:16] = -torch.inf
    bits = x.view(torch.int16)
    bits[:, 16:, ::2, ::3] = 0x7E01
    bits[:, 16:, 1::2, ::2] = 0x7E02
    actual = _cuda._spatial(_cuda._POOL, (x, *args))
    if torch.cuda.get_device_capability(device)[0] < 8:
        assert actual is None
        return
    assert actual.is_contiguous(memory_format=torch.channels_last)
    ref = torch.nn.functional.max_pool2d(x, *args)
    assert torch.equal(actual.view(torch.int16), ref.view(torch.int16))
    assert _cuda._spatial(_cuda._POOL, (x.contiguous(), *args)) is None
    assert _cuda._spatial(_cuda._POOL, (x, *args, [1, 1], True)) is None


def test_square_pool_rejects_unsupported_geometry(device):
    x = torch.empty(1, 13, 13, 32, device=device, dtype=torch.half).permute(0, 3, 1, 2)
    for args in (
        ([2, 2], [2, 2]),
        ([2, 2], [1, 1]),
        ([5, 5], [1, 1], [1, 1]),
        ([9, 9], [2, 2], [4, 4]),
        ([13, 13], [1, 1], [6, 6], [2, 2]),
    ):
        assert _cuda._spatial(_cuda._POOL, (x, *args)) is None


@pytest.mark.parametrize("bgr", [False, True])
def test_compact_color_words_match_portable_resize(device, bgr):
    from types import SimpleNamespace

    import numpy as np

    from yolo_patch_forge.fourspeed.yolovfast_pkg._coreml import _resize
    from yolo_patch_forge.fourspeed.yolovfast_pkg._torch import Letterbox

    op = Letterbox(96, True)
    assert op._resize_kernel
    model = SimpleNamespace(
        input=torch.empty(
            (1, 3, 96, 96), device=device, dtype=torch.half, memory_format=torch.channels_last
        )
    )
    rng = np.random.default_rng(55)
    for factor in (3, 4, 6, 5, 8, 2, 3):
        for h, w in ((57, 96), (96, 63), (1, 96), (96, 96)):
            x = rng.integers(256, size=(h * factor, w * factor, 3), dtype=np.uint8)
            x.flags.writeable = False
            op(model, x, bgr)
            expected = np.full((96, 96, 3), 114, dtype=np.uint8)
            y, z = (96 - h) // 2, (96 - w) // 2
            scaled = _resize(x, w, h)
            expected[y : y + h, z : z + w] = scaled[..., ::-1] if bgr else scaled
            ref = torch.from_numpy(expected).to(device).permute(2, 0, 1).half() * (1 / 255)
            exact(model.input[0], ref)
            pixels = 12 if factor == 2 else 4 if factor % 2 else 16
            assert op._pinned.nbytes == h * w * pixels
