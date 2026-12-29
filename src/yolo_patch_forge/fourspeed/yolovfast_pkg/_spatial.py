"""Pooling, interpolation and feature concatenation for CUDA graphs."""

from itertools import cycle

import torch
from torch.multiprocessing.reductions import StorageWeakRef

from ._cuda import _AVG, _CAT, _POOL, _launcher, _packed, _plane_conv


def _plane(x):
    return (
        x.ndim == 4
        and x.size(0) == 1
        and x.is_cuda
        and x.dtype in (torch.half, torch.float)
        and x.is_contiguous()
        and x.stride(3) == 1
        and x.size(3) % 2 == 0
        and 0 < x.numel() < 2**31
        and x.data_ptr() % 4 == 0
    )


def _expand2(x, size, scale):
    if not _plane(x) or x.data_ptr() % 8 or x.size(3) * x.element_size() % 8:
        return None
    _, c, h, w = x.shape
    if (size, scale) not in ((None, [2.0, 2.0]), ([2 * h, 2 * w], None)) or x.numel() >= 2**29:
        return None
    out = x.new_empty((1, c, 2 * h, 2 * w))
    pitch = w * x.element_size() // 8
    _launcher(x.get_device(), b"plane2")(
        (x, out), x.nbytes // 8, pitch, (2**31 - 1) // pitch, int(x.dtype == torch.float)
    )
    return out


def _pool5(x):
    h, w = x.shape[2:]
    tmp = torch.empty_like(x)
    out = torch.empty_like(x)
    # Adjacent values share the vertical window, but not the horizontal one.
    _launcher(x.get_device(), b"horizontal5")((x, tmp), x.numel(), w, (2**31 - 1) // w)
    _launcher(x.get_device(), b"pool5")((tmp, out), x.numel() // 2, h, w // 2)
    return out


def _pool(func, x, args, bias=None):
    if (
        x.dtype != torch.half
        or not x.is_cuda
        or x.ndim != 4
        or x.size(0) != 1
        or not 0 < x.numel() < 2**31
    ):
        return None
    if func is _POOL and torch.cuda.get_device_capability(x.device)[0] < 8:
        return None
    _, c, h, w = x.shape
    if not x.is_contiguous():
        if (
            func is not _POOL
            or args != ([2, 2], [2, 2])
            or h % 2
            or w % 2
            or not _packed(x)
            or x.stride(3) != c
        ):
            return None
        out = x.new_empty((1, h // 2, w // 2, c)).permute(0, 3, 1, 2)
        width, pitch = c // 8, w * c // 8
        name = b"pool2_wide" if bias is None else b"pool2_leaky"
        tensors = (x, out) if bias is None else (x, out, bias)
        _launcher(x.get_device(), name)(
            tensors,
            out.numel() // 8,
            width,
            pitch,
            (2**31 - 1) // width,
            (2**31 - 1) // (pitch // 2),
        )
        return out
    if bias is not None:
        return None
    if func is _POOL and args == ([3, 3], [2, 2], [1, 1]) and h % 2 == w % 2 == 1:
        # ADown max-pools the odd grid produced by an unpadded moving average.
        oh, ow = (h + 1) // 2, (w + 1) // 2
        kernel, params = b"stride3", (ow, oh, (2**31 - 1) // ow, (2**31 - 1) // oh)
    elif not _plane(x):
        return None
    elif func is _POOL and args == ([5, 5], [1, 1], [2, 2]):
        return _pool5(x)
    elif func is _POOL and args == ([2, 2], [2, 2]) and not h % 2:
        oh, ow = h // 2, w // 2
        kernel, params = b"stride2", (ow, (2**31 - 1) // ow)
    elif func is _AVG and args in (([2, 2], [1, 1]), ([2, 2], [2, 2])) and not h % 2:
        step = args[1][0]
        oh, ow = (h - 2) // step + 1, (w - 2) // step + 1
        kernel, params = b"mean2", (w, h, (2**31 - 1) // ow, step)
    else:
        return None
    out = x.new_empty((1, c, oh, ow))
    _launcher(x.get_device(), kernel)((x, out), out.numel(), *params)
    return out


def _matches_plane_conv(args, expected, generator):
    # Validate the FP16 3×3 path before normalization, even on zero input.
    norm = (None, -1) if args[1].dtype == torch.half and args[1].size(2) == 3 else None
    candidate = _plane_conv(args, norm)
    if candidate is None or candidate.stride() != expected.stride():
        return False
    if not torch.equal(candidate.view(torch.short), expected.view(torch.short)):
        return False
    # Zero padding is safe only for finite weights. A negative-zero bias
    # can change sign when multiplied padding is added at an edge.
    if not torch.isfinite(args[1]).all():
        return False
    b = args[2]
    if b is not None and ((b == 0) & b.signbit()).any():
        return False
    probe = (torch.empty_like(args[0]).normal_(generator=generator), *args[1:])
    return torch.equal(
        _plane_conv(probe, norm).view(torch.short),
        torch.ops.aten.conv2d.default(*probe).view(torch.short),
    )


def _can_join(x, y):
    if (
        x.ndim != 4
        or y.ndim != 4
        or x.size(0) != 1
        or y.size(0) != 1
        or y.shape[2:] != (2 * x.size(2), 2 * x.size(3))
        or x.dtype not in (torch.float, torch.half)
        or not x.is_cuda
        or x.device != y.device
        or y.dtype != x.dtype
        or any(t.data_ptr() % 16 or t.size(1) % 8 or not 0 < t.numel() < 2**28 for t in (x, y))
    ):
        return False
    if x.is_contiguous():
        return y.is_contiguous() and x.size(3) * x.element_size() % 8 == 0
    return all(t.is_contiguous(memory_format=torch.channels_last) for t in (x, y))


def _same_cat(func, args, kwargs, expanded):
    return (
        func is _CAT
        and not kwargs
        and args[1:] == (1,)
        and len(args[0]) == 2
        and args[0][0] is expanded
        and args[0][1] is not expanded
    )


class ResizeTrace:
    def __init__(self):
        self.sites = []
        self.last = None
        self.ref = None

    def before(self, func, args, kwargs):
        if self.ref is not None:
            self.sites[-1] = self.ref.expired()
            self.ref = None
        if self.last is not None:
            x, expanded = self.last
            self.last = None
            if _same_cat(func, args, kwargs, expanded) and _can_join(x, args[0][1]):
                self.ref = StorageWeakRef(expanded.untyped_storage())

    def record(self, args, kwargs, out):
        self.sites.append(False)
        if not kwargs and args[1:] == (None, [2.0, 2.0]):
            self.last = args[0], out


class ResizeJoin:
    def __init__(self, sites):
        # Capture repeats the same static sequence as the trial run.
        self.sites = cycle(sites)
        self.pending = None

    def defer(self, args, kwargs):
        if not next(self.sites, False):
            return None
        if kwargs or args[1:] != (None, [2.0, 2.0]):
            raise RuntimeError("Unexpected upsampling parameters")
        x = args[0]
        fmt = torch.contiguous_format if x.is_contiguous() else torch.channels_last
        shape = (1, x.size(1), 2 * x.size(2), 2 * x.size(3))
        # The next cat is the only consumer. Preserve shape and strides until
        # both sources are available, without writing out a temporary image.
        placeholder = torch.empty(shape, device=x.device, dtype=x.dtype, memory_format=fmt)
        self.pending = x, placeholder, fmt
        return placeholder

    def finish(self, func, args, kwargs, *, defer=False):
        x, expanded, fmt = self.pending
        self.pending = None
        if not _same_cat(func, args, kwargs, expanded) or not _can_join(x, args[0][1]):
            raise RuntimeError("Unexpected consumer after 2x upsampling")
        y = args[0][1]
        _, c, h, w = x.shape
        out = torch.empty(
            (1, c + y.size(1), 2 * h, 2 * w), dtype=x.dtype, device=x.device, memory_format=fmt
        )
        if defer:
            return out
        if fmt == torch.channels_last:
            a, b = c * x.element_size() // 16, y.size(1) * x.element_size() // 16
            limit = x.nbytes // 16
            name = b"pixel_join"
            params = (limit, a, b, w, (2**31 - 1) // a, (2**31 - 1) // b, (2**31 - 1) // w)
        else:
            limit = x.nbytes // 8
            pitch = w * x.element_size() // 8
            name = b"expand_join"
            params = (limit, pitch, (2**31 - 1) // pitch, int(x.dtype == torch.float))
        _launcher(x.get_device(), name)((x, y, out), limit + y.nbytes // 16, *params)
        return out


def _rgb(x, w, stats=None, act=-1, pack=False, hwc=False):
    h, width = x.size(2) // 2, x.size(3) // 2
    channels, area = w.size(0), h * width
    m = 64 if not channels % 64 else 32 if not channels % 32 else 16
    groups = area // (128 if m == 64 else 256)
    fmt = torch.channels_last if pack else torch.contiguous_format
    out = torch.empty((1, channels, h, width), dtype=x.dtype, device=x.device, memory_format=fmt)
    name = f"rgb_hwc{m}" if hwc else f"rgb_pack{m}" if pack else f"rgb{m}"
    _launcher(x.get_device(), name.encode())(
        (x, w, stats if stats is not None else w, out),
        256 * (channels // m) * groups,
        width,
        channels,
        area,
        x.stride(3),
        x.stride(1),
        (2**31 - 1) // groups,
        (2**31 - 1) // width,
        act,
    )
    return out


def _rgb_pool(x, w, stats=None, act=-1):
    h, width = x.size(2) // 2, x.size(3) // 2
    out = x.new_empty((1, 16, 2 * h, 2 * width) if act < 0 else (1, 16, h, width))
    _launcher(x.get_device(), b"pool_rgb64")(
        (x, w, w if stats is None else stats, out),
        4 * h * width,
        width,
        4 * h * width,
        x.stride(3),
        x.stride(1),
        (2**31 - 1) // width,
        act,
    )
    return out


def _matches_rgb(args, expected):
    x, w = args[:2]
    pooled = args[2:] == (None, [1, 1], [1, 1])
    if pooled and (
        w.size(0) != 16 or not x.is_cuda or torch.cuda.get_device_capability(x.device)[0] < 8
    ):
        return False
    if (
        (not pooled and args[2:] != (None, [2, 2], [1, 1]))
        or w.shape[1:] != (3, 3, 3)
        or w.size(0) % 16
        or not w.is_contiguous()
        or x.ndim != 4
        or x.shape[:2] != (1, 3)
        or x.size(2) % 2
        or x.size(3) % 2
        or x.size(2) * x.size(3) % (256 if pooled else 1024)
        or not (x.is_contiguous() or x.is_contiguous(memory_format=torch.channels_last))
        or not expected.is_contiguous()
        or any(
            t.dtype != torch.half or not t.is_cuda or not 0 < t.numel() < 2**31
            for t in (x, w, expected)
        )
    ):
        return False
    # An implicit GEMM can accumulate the same taps in a different order.
    conv = _rgb_pool if pooled else _rgb
    if not torch.equal(conv(x, w).view(torch.short), expected.view(torch.short)):
        return False
    probe = torch.empty_like(x)
    generator = torch.Generator(device=x.device).manual_seed(58)
    for scale in (1.0, 16.0):
        probe.normal_(std=scale, generator=generator)
        y = torch.ops.aten.conv2d.default(probe, *args[1:])
        if not torch.equal(conv(probe, w).view(torch.short), y.view(torch.short)):
            return False
    return True


def _stem(x, packed, bias=None, *, probe=False, stats=None, act=1):
    c = packed.size(0)
    # Some channels-last convolutions use sequential FP32 FMAs in HWC
    # order instead of the grouped accumulation of a Tensor Core tile.
    if c in (48, 96):
        return _rgb(x, packed, stats, -1 if probe else act, pack=True, hwc=True)
    prefix = "dark" if bias is not None else "rgb_pixel"
    params = bias if bias is not None else stats if stats is not None else packed
    h, w = x.size(2) // 2, x.size(3) // 2
    scale = 2 if probe and c == 16 and bias is not None else 1
    out = x.new_empty((1, h * scale, w * scale, c)).permute(0, 3, 1, 2)
    _launcher(x.get_device(), f"{prefix}{c}".encode())(
        (x, packed, params, out), 2 * h * w, h * w, w, h, (2**31 - 1) // w, -1 if probe else act
    )
    return out


def _stem_weights(args, pooled):
    x, w, bias, *params = args
    c = w.size(0)
    if bias is None:
        if c not in (16, 32, 48, 64, 80, 96):
            return None
    elif c != (16 if pooled else 32):
        return None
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
        or x.size(2) * x.size(3) * (c if pooled else c // 4) >= 2**31
        or (c in (48, 96) and x.size(2) * x.size(3) % 1024)
        or not x.is_cuda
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
        expected = torch.ops.aten.conv2d.default(image, w, bias, *params)
        got = _stem(image, packed, bias, probe=True)
        if got.stride() != expected.stride() or not torch.equal(
            got.view(torch.short), expected.view(torch.short)
        ):
            return None
    return packed
