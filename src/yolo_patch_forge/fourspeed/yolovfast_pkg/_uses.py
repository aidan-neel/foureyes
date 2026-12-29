"""Track private intermediates during the eager warmup of a CUDA graph."""

from itertools import cycle

import torch
from torch.multiprocessing.reductions import StorageWeakRef
from torch.utils._pytree import tree_leaves

from ._cuda import _CAT, _POOL, _packed

_CONV = torch.ops.aten.conv2d.default
_ADD = torch.ops.aten.add.Tensor
_SIGMOID = torch.ops.aten.sigmoid.default


def _scores(x):
    return (
        x.is_cuda
        and x.dtype in (torch.half, torch.float)
        and x.ndim == 3
        and x.size(0) == 1
        and x.is_contiguous()
        and x.numel() >= 65536
    )


def _prefix(args, kwargs, x):
    if kwargs or args[1:] != (1,) or len(args[0]) != 2 or args[0][1] is not x:
        return None
    boxes = args[0][0]
    if (
        boxes.ndim == 3
        and boxes.size(0) == 1
        and boxes.size(2) == x.size(2)
        and 0 < boxes.size(1) <= 16
        and boxes.dtype == x.dtype
        and boxes.device == x.device
        and boxes.is_contiguous()
    ):
        return boxes.size(1)
    return None


def residual_input(args, x):
    if len(args) != 2 or (args[0] is x) == (args[1] is x):
        return None
    side = int(args[0] is x)
    other = args[side]
    if (
        not isinstance(other, torch.Tensor)
        or x.shape != other.shape
        or x.dtype not in (torch.half, torch.float)
        or other.dtype != x.dtype
        or x.device != other.device
        or not other.is_contiguous()
        or not x.is_contiguous()
        or other.data_ptr() % (4 * x.element_size())
    ):
        return None
    return side


def _planes(parts, pixels):
    if not 2 <= len(parts) <= 4:
        return False
    first = parts[0]
    return all(
        x.is_cuda
        and x.dtype == first.dtype
        and x.dtype in (torch.half, torch.float)
        and x.ndim == 4
        and x.size(0) == 1
        and x.device == first.device
        and x.shape[2:] == first.shape[2:]
        and x.size(1) > 0
        and x.numel() > 0
        and (_packed(x) if pixels else x.is_contiguous() and not x.data_ptr() % 16)
        for x in parts
    )


class Consumers:
    """Keep a candidate only if no other operator or output uses its storage."""

    def __init__(self):
        self.last = None
        self.watched = {}
        self.cat = None
        self.sites = []
        self.scores = []
        self.prob = None
        self.pooled = {}
        self.skips = {}

    def residual(self, args, key, x):
        side = residual_input(args, x)
        if side is not None:
            self.watched[StorageWeakRef(x.untyped_storage())] = self.skips, key, side

    def pool_activation(self, args, key, x):
        if args[0] is x and args[1:] == ([2, 2], [2, 2]):
            self.watched[StorageWeakRef(x.untyped_storage())] = self.pooled, key, True

    def record(self, func, args, kwargs, out):
        if func is _SIGMOID:
            self.scores.append(None)
            if not kwargs and _scores(args[0]):
                self.prob = out
            return
        self.sites.append(None)
        if not kwargs and args[1:] == (1,) and _planes(args[0], not out.is_contiguous()):
            self.cat = out

    def release(self):
        for ref in tuple(self.watched):
            if ref.expired():
                table, site, value = self.watched.pop(ref)
                table[site] = value

    def before(self, func, args, kwargs):
        # An extra consumer (including a view) disqualifies the activation.
        if self.watched:
            self.release()
        if self.watched:
            for t in tree_leaves((args, kwargs)):
                if isinstance(t, torch.Tensor):
                    self.watched.pop(StorageWeakRef(t.untyped_storage()), None)
        if self.prob is not None:
            prob, self.prob = self.prob, None
            if func is _CAT and (n := _prefix(args, kwargs, prob)) is not None:
                self.watched[StorageWeakRef(prob.untyped_storage())] = (
                    self.scores,
                    len(self.scores) - 1,
                    n,
                )
        if self.cat is not None:
            x, self.cat = self.cat, None
            if func is _CONV and not kwargs and len(args) == 2 and args[0] is x:
                self.watched[StorageWeakRef(x.untyped_storage())] = (
                    self.sites,
                    len(self.sites) - 1,
                    args[1],
                )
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
            self.watched[StorageWeakRef(x.untyped_storage())] = self.pooled, key, True


def pitches(parts, pixels):
    return tuple(t.stride(3) // 8 for t in parts) if pixels else ()


class Joins:
    def __init__(self, trace):
        self.sites = cycle(trace.sites)
        self.scores = cycle(trace.scores)
        self.prediction = None
        self.pending = None

    def sigmoid(self, args, kwargs):
        n = next(self.scores, None)
        if n is None:
            return _SIGMOID(*args, **(kwargs or {}))
        x = args[0]
        if kwargs or not _scores(x):
            raise RuntimeError("Unexpected class score layout")
        # Keep the framework's sigmoid arithmetic. The next cat only needs
        # to copy the small box prefix into this result.
        out = x.new_empty((1, n + x.size(1), x.size(2)))
        prob = torch.sigmoid(x, out=out[:, n:])
        self.prediction = prob, out, n
        return prob

    def begin(self, args, kwargs, points, resize):
        w = next(self.sites, None)
        if self.prediction is not None:
            prob, out, n = self.prediction
            self.prediction = None
            if _prefix(args, kwargs, prob) != n:
                raise RuntimeError("Unexpected box prefix")
            out[:, :n].copy_(args[0][0])
            return out
        if w is None or w not in points:
            return None
        pixels = not args[0][0].is_contiguous()
        if kwargs or args[1:] != (1,) or not _planes(args[0], pixels):
            raise RuntimeError("Unexpected pointwise input planes")
        parts = tuple(args[0])
        op = points[w]
        if resize.pending is not None and (
            pixels or op.pack or parts[0].dtype == torch.float or parts[0].size(3) % 8
        ):
            return None
        sizes = tuple(x.size(1) for x in parts)
        # The trial needs the dense input for the cuDNN comparison. During
        # capture only its metadata is visible until the very next convolution.
        if op.launch is not None and (op.sizes != sizes or op.strides != pitches(parts, pixels)):
            raise RuntimeError("Unexpected pointwise channel split")
        if resize.pending is not None:
            parts = (resize.pending[0], parts[1])
            joined = resize.finish(_CAT, args, kwargs, defer=op.launch is not None)
        elif op.launch is None:
            joined = torch.cat(parts, 1)
        else:
            x = parts[0]
            fmt = torch.channels_last if pixels else torch.contiguous_format
            joined = torch.empty(
                (1, sum(sizes), *x.shape[2:]), dtype=x.dtype, device=x.device, memory_format=fmt
            )
        self.pending = joined, w, parts
        return joined

    def take(self, func, args, kwargs):
        if self.prediction is not None and func is not _CAT:
            raise RuntimeError("Unexpected consumer of class scores")
        if self.pending is None:
            return None
        joined, w, parts = self.pending
        self.pending = None
        if (
            func is not _CONV
            or kwargs
            or len(args) != 2
            or args[0] is not joined
            or args[1] is not w
        ):
            raise RuntimeError("Unexpected consumer of concatenated planes")
        return parts
