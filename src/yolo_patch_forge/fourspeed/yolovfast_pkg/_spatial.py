"""Contiguous plane pooling and interpolation for CUDA graphs."""

import torch

from ._cuda import _AVG, _POOL, _launcher, _packed, _plane_conv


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


def _pool(func, x, args):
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
        _launcher(x.get_device(), b"pool2_wide")(
            (x, out),
            out.numel() // 8,
            width,
            pitch,
            (2**31 - 1) // width,
            (2**31 - 1) // (pitch // 2),
        )
        return out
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
    candidate = _plane_conv(args)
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
        _plane_conv(probe).view(torch.short),
        torch.ops.aten.conv2d.default(*probe).view(torch.short),
    )
