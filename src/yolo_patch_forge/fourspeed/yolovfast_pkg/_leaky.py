"""Bias and LeakyReLU fusion for channels-last CUDA graphs."""

import torch

from ._cuda import _launcher
from ._layout import _axis, _matches, _spatial

_CONV = torch.ops.aten.conv2d.default
_LEAKY = torch.ops.aten.leaky_relu.default


def _unbiased(args, axis):
    x, w, _, *params = args
    if axis:
        return _spatial(x, w.unsqueeze(axis), params[0])
    return _CONV(x, w, None, *params)


def _bias_leaky(args, reuse=False, axis=0):
    x, _, bias = args[:3]
    before = _unbiased(args, axis)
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


def _leaky_plan(args, before, after, generator):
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
        return None

    def exact(pair, left, right):
        return all(
            x.stride() == y.stride() and torch.equal(x.view(torch.int16), y.view(torch.int16))
            for x, y in zip(pair, (left, right), strict=True)
        )

    if not exact(_bias_leaky(args), before, after):
        return None
    probe = (torch.empty_like(args[0]).normal_(generator=generator), *args[1:])
    expected = _CONV(*probe)
    if not exact(_bias_leaky(probe), expected, _LEAKY(expected, 0.1)):
        return None

    # Zero keeps the original 2D bias fusion. Compare the unbiased bits as
    # well, since adding the bias could hide a change in reduction order.
    x, w, _, *params = args
    if (
        x.size(0) == 1
        and x.size(2) in (52, 56)
        and x.is_contiguous(memory_format=torch.channels_last)
        and w.is_contiguous(memory_format=torch.channels_last)
        and (axis := _axis(x, w, (None, *params))) is not None
    ):
        plain = x, w, None, *params
        try:
            if _matches(plain, _CONV(*plain), generator, (w.unsqueeze(axis), True)):
                return axis
        except RuntimeError:
            pass
    return 0
