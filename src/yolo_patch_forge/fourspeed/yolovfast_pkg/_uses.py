"""Track private intermediates during the eager warmup of a CUDA graph."""

from itertools import cycle

import torch
from torch.multiprocessing.reductions import StorageWeakRef
from torch.utils._pytree import tree_leaves

from ._cuda import _POOL, _packed

_CONV = torch.ops.aten.conv2d.default


def _planes(parts):
    if not 2 <= len(parts) <= 4:
        return False
    first = parts[0]
    return all(
        x.is_cuda
        and x.dtype == torch.half
        and x.ndim == 4
        and x.size(0) == 1
        and x.device == first.device
        and x.shape[2:] == first.shape[2:]
        and x.size(1) > 0
        and x.numel() > 0
        and x.is_contiguous()
        and not x.data_ptr() % 16
        for x in parts
    )


class Consumers:
    """Keep a candidate only if no other operator or output uses its storage."""

    def __init__(self):
        self.last = None
        self.watched = {}
        self.cat = None
        self.sites = []
        self.pooled = set()

    def record(self, args, kwargs, out):
        self.sites.append(None)
        if not kwargs and args[1:] == (1,) and _planes(args[0]):
            self.cat = out

    def release(self):
        for ref in tuple(self.watched):
            if ref.expired():
                site, key = self.watched.pop(ref)
                if site is None:
                    self.pooled.add(key)
                else:
                    self.sites[site] = key

    def before(self, func, args, kwargs):
        # An extra consumer (including a view) disqualifies the activation.
        if self.watched:
            self.release()
        if self.watched:
            for t in tree_leaves((args, kwargs)):
                if isinstance(t, torch.Tensor):
                    self.watched.pop(StorageWeakRef(t.untyped_storage()), None)
        if self.cat is not None:
            x, self.cat = self.cat, None
            if func is _CONV and not kwargs and len(args) == 2 and args[0] is x:
                self.watched[StorageWeakRef(x.untyped_storage())] = (len(self.sites) - 1, args[1])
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
            self.watched[StorageWeakRef(x.untyped_storage())] = None, key


class Joins:
    def __init__(self, sites):
        self.sites = cycle(sites)
        self.pending = None

    def begin(self, args, kwargs, points):
        w = next(self.sites, None)
        if w is None or w not in points:
            return None
        if kwargs or args[1:] != (1,) or not _planes(args[0]):
            raise RuntimeError("Unexpected pointwise input planes")
        parts = tuple(args[0])
        op = points[w]
        sizes = tuple(x.size(1) for x in parts)
        # The trial needs the dense input for the cuDNN comparison. During
        # capture only its metadata is visible until the very next convolution.
        if op.launch is None:
            joined = torch.cat(parts, 1)
        else:
            if op.sizes != sizes:
                raise RuntimeError("Unexpected pointwise channel split")
            x = parts[0]
            joined = x.new_empty((1, sum(sizes), *x.shape[2:]))
        self.pending = joined, w, parts
        return joined

    def take(self, func, args, kwargs):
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
