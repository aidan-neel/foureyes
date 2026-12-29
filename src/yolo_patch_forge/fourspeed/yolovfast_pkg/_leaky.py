"""Bias and LeakyReLU fusion for channels-last CUDA graphs."""

import torch
from torch.multiprocessing.reductions import StorageWeakRef
from torch.utils._pytree import tree_leaves

from ._cuda import _POOL, _launcher, _packed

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


class PoolTrace:
    """Tiny models can cache every layer until forward returns, even without skips."""

    def __init__(self):
        self.last = None
        self.watched = {}

    def before(self, func, args, kwargs):
        # An extra consumer (including a view) disqualifies the activation.
        if self.watched:
            for t in tree_leaves((args, kwargs)):
                if isinstance(t, torch.Tensor):
                    self.watched.pop(StorageWeakRef(t.untyped_storage()), None)
        if self.last is None:
            return
        key, x = self.last
        self.last = None
        if (
            func is _POOL
            and not kwargs
            and args[0] is x
            and args[1:] == ([2, 2], [2, 2])
            and _packed(x)
            and x.stride(3) == x.size(1)
            and not x.size(2) % 2
            and not x.size(3) % 2
            and not key[1].data_ptr() % 16
            and torch.cuda.get_device_capability(x.device)[0] >= 8
        ):
            self.watched[StorageWeakRef(x.untyped_storage())] = key

    def private(self):
        return {key for ref, key in self.watched.items() if ref.expired()}
