"""Pointwise projections with partial channel tiles in a static CUDA graph."""

import torch

from ._cuda import _launcher

_CONV = torch.ops.aten.conv2d.default


def small_tile(c, k, joined):
    # Many layers run on distinct data. Cache-hot timings overstate the
    # gains from narrow output tiles on long reductions.
    if (k <= 192 and c < 256) or (joined and k == 256 and c == 128):
        return 32, 64, 256
    if c % 64:
        return None
    if (c >= 640 and k >= 1152) or (c == 512 and k >= 768 and not joined):
        return 64, 64, 128
    if c == 256 and k <= (512 if joined else 256):
        return 64, 32, 256
    if (320 <= c <= 512 and k <= 2 * c) or (joined and c == 512):
        return 64, 32, 256
    return None


def wide_tile(c, k, joined):
    if k <= 384 or c % 64:
        return False
    return (
        joined
        or (c >= 512 and k < 2 * c)
        or (c >= 640 and k >= 1600)
        or (c == 320 and k == 640)
        or (c == 128 and k >= 512)
    )


class Projection:
    def __init__(self, x, w, params, kernel, tile, span, threads=256):
        c, k = w.shape[:2]
        area = x.size(2) * x.size(3)
        rows = (c + tile - 1) // tile
        grids = (area + span - 1) // span
        self.launch = _launcher(x.get_device(), kernel, threads)
        self.weight = w
        # The same padded rows can be reused throughout the graph lifetime.
        if c % tile or k % 32:
            self.weight = torch.nn.functional.pad(w.view(c, k), (0, -k % 32, 0, -c % tile))
        self.shape = (1, c, *x.shape[2:])
        self.sizes = None
        self.params = params
        self.rotate = False
        self.args = (
            threads * grids * rows,
            self.weight.size(1) // 8,
            area,
            c,
            area // 8,
            grids,
            (2**31 - 1) // grids,
            k,
        )

    def __call__(self, x, act=0):
        images = x + (x[0],) * (4 - len(x)) if self.sizes else (x,)
        y = images[0].new_empty(self.shape)
        self.launch((*images, self.weight, self.params, y), *self.args, int(self.rotate), act)
        return y


def compatible(x, w):
    c, k = w.shape[:2]
    return (
        x.ndim == 4
        and x.size(0) == 1
        and x.is_cuda
        and torch.cuda.get_device_capability(x.device)[0] >= 8
        and x.size(1) == k
        and w.shape[2:] == (1, 1)
        and 16 <= k <= 384
        and 4 <= c <= 128
        and 256 <= x.size(2) * x.size(3) <= 25600
        and x.size(2) * x.size(3) % 8 == 0
        and all(
            t.dtype == torch.half and t.is_contiguous() and t.data_ptr() % 16 == 0 for t in (x, w)
        )
    )


def exact(actual, expected):
    return actual.stride() == expected.stride() and torch.equal(
        actual.view(torch.short), expected.view(torch.short)
    )


def head(args, out):
    if len(args) != 3 or args[2] is None:
        return None
    x, w, b = args
    # Single-channel angle projections may use scalar reductions even when
    # the small example and both probes happen to round identically.
    if not compatible(x, w) or not b.is_contiguous() or b.dtype != torch.half:
        return None
    c, k = w.shape[:2]
    area = x.size(2) * x.size(3)
    if area >= 6400 and c > 64:
        op = Projection(x, w, b, b"point_head128", 32, 128)
    elif area >= 6400 and 32 < c <= 64 and k >= 96:
        op = Projection(x, w, b, b"point_head64", 64, 64)
    else:
        op = Projection(x, w, b, b"point_head32", 32, 64)
    if _matches_head(op, x, w, b, out):
        return op
    if k > 32 and k % 32 and not k % 8 and c >= 32 and area >= 6400:
        rolled = Projection(x, w, b, b"point_rolled", 32, 128)
        if _matches_head(rolled, x, w, b, out):
            return rolled
    return None


def _matches_head(op, x, w, b, out):
    gen = torch.Generator(device=x.device).manual_seed(69)
    # Bias can hide rounding differences, so compare the contribution before it too.
    for scale in (None, 1.0, 16.0):
        z = x if scale is None else torch.empty_like(x).normal_(std=scale, generator=gen)
        if not exact(op(z, -1), _CONV(z, w)) or not exact(
            op(z), out if scale is None else _CONV(z, w, b)
        ):
            return False
    return True


def partial(x, w, stats, parts):
    c, k = w.shape[:2]
    if not compatible(x, w) or k % 8 or c < 16 or c % 4:
        return None
    area = x.size(2) * x.size(3)
    if parts:
        if parts[0].shape[2:] != x.shape[2:] or k > 256:
            return None
        tile = 64 if area >= 6400 and c > 32 else 32
        op = Projection(x, w, stats, f"point_parts{tile}".encode(), tile, 64)
        op.sizes = tuple(t.size(1) for t in parts)
        op.args += tuple(sum(op.sizes[:j]) for j in (1, 2, 3))
    elif c == 16 and k <= 32:
        op = Projection(x, w, stats, b"point_tail16", 16, 64, 128)
    elif 32 < c <= 128 and area >= 6400 and k <= 192:
        op = Projection(x, w, stats, b"point_tail64", 64, 64)
    elif k <= 256:
        op = Projection(x, w, stats, b"point_tail32", 32, 64)
    else:
        return None
    gen = torch.Generator(device=x.device).manual_seed(70)
    for rotate in (False, True) if k > 32 and k % 32 else (False,):
        op.rotate = rotate
        for scale in (1.0, 16.0, None):
            image = x if scale is None else torch.empty_like(x).normal_(std=scale, generator=gen)
            sources = image
            if parts:
                sources = parts if scale is None else image.split(op.sizes, dim=1)
            if not exact(op(sources, -1), _CONV(image, w)):
                break
        else:
            return op
    return None
