"""Convolution layout selection and fused normalization for raw CUDA graphs."""

import torch

from ._cuda import _launcher

_CONV = torch.ops.aten.conv2d.default


def _normalize(x, stats, activation=0, skip=None):
    if x.ndim != 4 or x.size(0) != 1 or not x.is_cuda or x.dtype not in (torch.half, torch.float):
        return None
    if not 0 < x.numel() < 2**31 or x.size(1) != len(stats) or stats.device != x.device:
        return None
    if x.dtype == torch.float:
        # The channels-last FP32 cuDNN path uses a different affine evaluation.
        area = x.size(2) * x.size(3)
        if (
            not x.is_contiguous()
            or x.is_contiguous(memory_format=torch.channels_last)
            or area % 4
            or x.data_ptr() % 16
        ):
            return None
        name, width, k = b"norm_float", area // 4, 4
    elif x.is_contiguous():
        # Keep every vector within one channel, including odd classification grids.
        area = x.size(2) * x.size(3)
        k = next(k for k in (8, 4, 2, 1) if area % k == 0 and x.data_ptr() % (2 * k) == 0)
        name, width = f"norm{k}".encode(), area // k
    elif (
        x.is_contiguous(memory_format=torch.channels_last)
        and x.size(1) % 2 == 0
        and x.data_ptr() % 4 == 0
    ):
        name, width, k = b"norm_pixel", x.size(1) // 2, 2
    else:
        return None
    result = torch.empty_like(x)
    tensors = (x, stats, result)
    if skip is not None:
        if name != b"norm_float":
            return None
        tensors += (skip,)
        name = b"norm_add"
    if name == b"norm_pixel" and x.numel() >= 327680 and (x.size(2) * x.size(3)) % 4 == 0:
        span = width * max(1, 256 // width)
        if (x.numel() // 8) % span:
            span = width
        _launcher(x.get_device(), b"norm_rows")(
            tensors, x.numel() // 8, width, span, (2**31 - 1) // span, activation
        )
    else:
        _launcher(x.get_device(), name)(
            tensors, x.numel() // k, width, (2**31 - 1) // width, activation
        )
    return result


def _transpose(x, to_pixels, norm=None, skip=None):
    _, c, h, w = x.shape
    rows, cols = (c, h * w) if to_pixels else (h * w, c)
    fmt = torch.channels_last if to_pixels else torch.contiguous_format
    out = torch.empty_like(x, memory_format=fmt)
    name = b"transpose64"
    tile_h, tile_w = 64, 64
    tensors, tail = (x, out), ()
    if norm is None:
        if to_pixels and c <= 32 and h * w >= 6400:
            name, tile_h = b"transpose_slim", 32
    else:
        stats, act = norm
        tensors, tail = (x, out, stats), (act,)
        name = b"norm_transpose" if to_pixels else b"transpose_norm"
        if skip is not None:
            tensors += (skip,)
            name = b"transpose_add"
        if not to_pixels and c <= (32 if skip is not None else 16) and h * w >= 25600:
            tile_w = 16
            name = b"transpose_slim_add" if skip is not None else b"transpose_slim_norm"
    threads = tile_h * tile_w // 16
    width = (cols + tile_w - 1) // tile_w
    tiles = width * ((rows + tile_h - 1) // tile_h)
    _launcher(x.get_device(), name, threads)(
        tensors, tiles * threads, rows // 4, cols // 4, width, (2**31 - 1) // width, *tail
    )
    return out


# A singleton spatial dimension exposes different cuDNN kernels without
# resampling pixels. Keys are (input side, input channels, output channels).
_DEPTH = {
    (14, 32, 32),
    (20, 16, 16),
    (20, 32, 32),
    (20, 64, 64),
    (20, 384, 64),
    (20, 512, 64),
    (28, 32, 32),
    (40, 64, 32),
    (52, 32, 32),
    (52, 128, 128),
    (80, 32, 32),
    (80, 128, 128),
    (80, 192, 192),
    (160, 64, 64),
}
_HEIGHT = {
    (20, 120, 120),
    (20, 240, 240),
    (56, 16, 8),
    (56, 16, 16),
    (56, 64, 128),
    (80, 16, 16),
    (80, 80, 80),
    (80, 160, 160),
    (80, 256, 256),
    (160, 16, 8),
}


_DOWN_DEPTH = {
    (28, 64, 128),
    (40, 512, 768),
    (40, 512, 1024),
    (40, 768, 768),
    (56, 64, 64),
    (112, 16, 32),
    (160, 32, 32),
    (160, 160, 320),
    (320, 16, 32),
    (320, 64, 128),
}
_DOWN_HEIGHT = {(80, 128, 256), (80, 256, 256), (80, 256, 512), (160, 128, 128)}


def _axis(x, w, params):
    if (
        len(params) != 3
        or params[0] is not None
        or params[2] != [1, 1]
        or w.shape[2:] != (3, 3)
        or x.size(2) != x.size(3)
        or x.size(1) != w.size(1)
    ):
        return None
    key = (x.size(2), w.size(1), w.size(0))
    if key == (160, 64, 64) and x.is_contiguous(memory_format=torch.channels_last):
        axis = 3 if params[1] == [1, 1] else 2 if params[1] == [2, 2] else None
    elif params[1] == [1, 1]:
        axis = 2 if key in _DEPTH else 3 if key in _HEIGHT else None
    elif params[1] == [2, 2]:
        axis = 2 if key in _DOWN_DEPTH else 3 if key in _DOWN_HEIGHT else None
    else:
        return None
    if (
        axis is None
        or torch.cuda.get_device_capability(x.device) != (8, 6)
        or torch.backends.cudnn.version() != 91900
        or not torch.backends.cudnn.enabled
        or torch.backends.cudnn.benchmark
    ):
        return None
    return axis


def _spatial(x, weight, stride):
    axis = 2 if weight.size(2) == 1 else 3
    step, pad = list(stride), [1, 1]
    # With a single tap on the new axis, stride two still reads element zero.
    step.insert(axis - 2, 2 if weight.size(0) == weight.size(1) == 80 else 1)
    pad.insert(axis - 2, 0)
    result = torch.ops.aten.conv3d.default(x.unsqueeze(axis), weight, None, step, pad)
    return result.squeeze(axis)


def _convolve(args, plan, norm=None, keep=False, defer=False):
    x, _, *params = args
    weight, direct = plan
    if weight.ndim == 5 and weight.is_contiguous():
        return _spatial(x, weight, params[1])
    if not direct and not x.is_contiguous(memory_format=torch.channels_last):
        x = _transpose(x, True)
    result = _spatial(x, weight, params[1]) if weight.ndim == 5 else _CONV(x, weight, *params)
    if not result.is_contiguous(memory_format=torch.channels_last):
        raise RuntimeError("Unexpected convolution layout")
    if defer:
        return result
    if keep:
        normalized = _normalize(result, *norm)
        if normalized is None:
            raise RuntimeError("Expected a supported channels-last layout")
        return normalized
    return result if direct else _transpose(result, False, norm)


def _pack(args, out, generator):
    x, w, *params = args
    if (
        x.ndim != 4
        or x.size(0) != 1
        or x.dtype != torch.half
        or not x.is_cuda
        or w.dtype != torch.half
        or w.size(1) % 8
        or w.size(0) % 8
        or w.size(2) < 3
        or w.size(3) < 3
        or not w.is_contiguous()
        or out.dtype != torch.half
    ):
        return None
    pixels = x.is_contiguous(memory_format=torch.channels_last) and out.is_contiguous(
        memory_format=torch.channels_last
    )
    if not pixels and any(
        not a.is_contiguous()
        or a.size(2) * a.size(3) % 4
        or a.data_ptr() % 8
        or not 0 < a.numel() < 2**31
        for a in (x, out)
    ):
        return None
    # Changing layout may change cuDNN's reduction order. Check preactivation
    # bits with the real weights before committing a private packed copy.
    axis = _axis(x, w, params)
    native = axis is not None and w.size(0) == w.size(1) == 160 and not pixels
    if axis is not None:
        # The 160-channel kernel consumes and returns planes directly. Exclude
        # it from the transpose, normalization and residual layout rewrites.
        weight = w if native else w.contiguous(memory_format=torch.channels_last)
        candidate = weight.unsqueeze(axis), native or pixels
        try:
            if _matches(args, out, generator, candidate):
                return candidate
        except RuntimeError:
            pass
    plan = w.contiguous(memory_format=torch.channels_last), pixels
    return plan if _matches(args, out, generator, plan) else None


def _matches(args, out, generator, plan):
    x, w, *params = args

    def exact(image, ref):
        y = _convolve((image, w, *params), plan)
        return y.stride() == ref.stride() and torch.equal(
            y.view(torch.int16), ref.view(torch.int16)
        )

    if not exact(x, out):
        return False
    probe = torch.empty_like(x)
    for scale in (1.0, 16.0):
        probe.normal_(std=scale, generator=generator)
        if not exact(probe, _CONV(probe, w, *params)):
            return False
    return True
