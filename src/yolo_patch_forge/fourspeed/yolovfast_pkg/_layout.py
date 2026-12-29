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
    width = (cols + 63) // 64
    tiles = width * ((rows + 63) // 64)
    params = tiles * 256, rows // 4, cols // 4, width, (2**31 - 1) // width
    if norm is None:
        _launcher(x.get_device(), b"transpose64")((x, out), *params)
    else:
        stats, act = norm
        kernel = b"norm_transpose" if to_pixels else b"transpose_norm"
        if skip is None:
            _launcher(x.get_device(), kernel)((x, out, stats), *params, act)
        else:
            _launcher(x.get_device(), b"transpose_add")((x, out, stats, skip), *params, act)
    return out


def _convolve(args, plan, norm=None, keep=False, defer=False):
    x, _, *params = args
    weight, pixels = plan
    if not pixels and not x.is_contiguous(memory_format=torch.channels_last):
        x = _transpose(x, True)
    result = _CONV(x, weight, *params)
    if not result.is_contiguous(memory_format=torch.channels_last):
        raise RuntimeError("Unexpected convolution layout")
    if defer:
        return result
    if keep:
        normalized = _normalize(result, *norm)
        if normalized is None:
            raise RuntimeError("Expected a supported channels-last layout")
        return normalized
    return result if pixels else _transpose(result, False, norm)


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
    plan = w.contiguous(memory_format=torch.channels_last), pixels

    def exact(image, ref):
        y = _convolve((image, w, *params), plan)
        return y.stride() == ref.stride() and torch.equal(
            y.view(torch.int16), ref.view(torch.int16)
        )

    if not exact(x, out):
        return None
    probe = torch.empty_like(x)
    for scale in (1.0, 16.0):
        probe.normal_(std=scale, generator=generator)
        if not exact(probe, _CONV(probe, w, *params)):
            return None
    return plan
