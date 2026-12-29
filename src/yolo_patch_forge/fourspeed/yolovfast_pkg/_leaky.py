"""Bias and LeakyReLU fusion for channels-last CUDA graphs."""

import torch

from ._cuda import _launcher

_CONV = torch.ops.aten.conv2d.default
_LEAKY = torch.ops.aten.leaky_relu.default


def _bias_leaky(args, reuse=False):
    x, w, bias, *params = args
    before = _CONV(x, w, None, *params)
    if (
        not before.is_contiguous(memory_format=torch.channels_last)
        or before.data_ptr() % 8
        or before.dtype != torch.half
    ):
        raise RuntimeError("Expected aligned channels-last FP16 convolution output")
    after = before if reuse else torch.empty_like(before)
    wide = (
        before.numel() >= 131072
        and bias.numel() % 8 == 0
        and before.data_ptr() % 16 == bias.data_ptr() % 16 == 0
    )
    kernel, k = (b"bias_leaky8", 8) if wide else (b"bias_leaky", 4)
    width = bias.numel() // k
    _launcher(x.get_device(), kernel)(
        (before, bias, after), before.numel() // k, width, (2**31 - 1) // width
    )
    return before, after


def _leaky_matches(args, before, after, generator):
    bias = args[2]
    if (
        before.dtype != torch.half
        or not before.is_cuda
        or before.ndim != 4
        or not before.is_contiguous(memory_format=torch.channels_last)
        or not 0 < before.numel() < 2**31
        or bias is None
        or bias.dtype != torch.half
        or bias.numel() % 4
        or not bias.is_contiguous()
        or bias.data_ptr() % 4
    ):
        return False

    def exact(pair, left, right):
        return all(
            x.stride() == y.stride() and torch.equal(x.view(torch.int16), y.view(torch.int16))
            for x, y in zip(pair, (left, right), strict=True)
        )

    if not exact(_bias_leaky(args), before, after):
        return False
    probe = (torch.empty_like(args[0]).normal_(generator=generator), *args[1:])
    expected = _CONV(*probe)
    return exact(_bias_leaky(probe), expected, _LEAKY(expected, 0.1))


def _stem(x, packed, bias, probe=False):
    c = bias.numel()
    h, w = x.size(2) // 2, x.size(3) // 2
    scale = 2 if probe and c == 16 else 1
    out = x.new_empty((1, h * scale, w * scale, c)).permute(0, 3, 1, 2)
    _launcher(x.get_device(), f"dark{c}".encode())(
        (x, packed, bias, out), 2 * h * w, h * w, w, h, (2**31 - 1) // w, -1 if probe else 1
    )
    return out


def _stem_weights(args, pooled):
    x, w, bias, *params = args
    c = 16 if pooled else 32
    stride = 1 if pooled else 2
    if (
        w.shape != (c, 3, 3, 3)
        or params != [[stride, stride], [1, 1]]
        or x.ndim != 4
        or x.shape[:2] != (1, 3)
        or x.dtype != torch.half
        or w.dtype != torch.half
        or x.size(2) % 2
        or x.size(3) % 32
        or not 0 < x.numel() < 2**31
        or not x.is_contiguous(memory_format=torch.channels_last)
        or x.data_ptr() % 4
        or torch.cuda.get_device_capability(x.device)[0] < 8
        or not torch.isfinite(w).all()
    ):
        return None
    packed = torch.nn.functional.pad(w.permute(0, 2, 3, 1).reshape(c, 27), (0, 5))
    gen = torch.Generator(device=x.device).manual_seed(63)
    # Compare before the activation and the max pool, which could mask errors.
    for scale in (None, 1.0, 16.0):
        image = x if scale is None else torch.empty_like(x).normal_(std=scale, generator=gen)
        expected = _CONV(image, w, bias, *params)
        got = _stem(image, packed, bias, probe=True)
        if got.stride() != expected.stride() or not torch.equal(
            got.view(torch.short), expected.view(torch.short)
        ):
            return None
    return packed
