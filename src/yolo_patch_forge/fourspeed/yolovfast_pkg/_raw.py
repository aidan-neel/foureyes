"""CUDA substitutions for the public raw PyTorch capture path."""

import torch
from torch.utils._python_dispatch import TorchDispatchMode

from ._cuda import _Fuse, _launcher

_BN = torch.ops.aten.batch_norm.default


def _key(args):
    if len(args) == 9 and not args[5]:
        return (*args[1:5], args[7])
    return None


def _normalize(x, stats):
    if x.ndim != 4 or x.size(0) != 1 or not x.is_cuda or x.dtype != torch.half:
        return None
    if not 0 < x.numel() < 2**31 or x.size(1) != len(stats) or stats.device != x.device:
        return None
    if x.data_ptr() % 4:
        return None
    if x.is_contiguous() and x.size(2) * x.size(3) % 2 == 0:
        name, width = b"norm_plane", x.size(2) * x.size(3) // 2
    elif x.is_contiguous(memory_format=torch.channels_last) and x.size(1) % 2 == 0:
        name, width = b"norm_pixel", x.size(1) // 2
    else:
        return None
    result = torch.empty_like(x)
    _launcher(x.get_device(), name)((x, stats, result), x.numel() // 2, width, (2**31 - 1) // width)
    return result


class _Trace(TorchDispatchMode):
    def __init__(self, model, device):
        super().__init__()
        self.registered = {
            (m.weight, m.bias, m.running_mean, m.running_var, m.eps)
            for m in model.modules()
            if isinstance(m, torch.nn.BatchNorm2d) and m.affine and m.track_running_stats
        }
        self.generator = torch.Generator(device=device).manual_seed(34)
        self.layers = {}
        self.seen = set()

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        out = func(*args, **(kwargs or {}))
        if func is not _BN or kwargs:
            return out
        key = _key(args)
        if key not in self.registered:
            return out
        if key in self.seen:
            self.layers.pop(key, None)
            return out
        self.seen.add(key)
        w, b, mean, var, eps = key
        x = args[0]
        if any(t is None or t.dtype != torch.half or t.ndim != 1 for t in key[:4]):
            return out
        stats = torch.stack((mean.float(), w.float(), (var.float() + eps).rsqrt(), b.float()), 1)
        # Compare before activation so saturation cannot hide a rounding change.
        trial = _normalize(x, stats)
        if trial is not None and torch.equal(trial, out):
            probe = torch.empty_like(x).normal_(generator=self.generator)
            if torch.equal(_normalize(probe, stats), func(probe, *args[1:])):
                self.layers[key] = stats
        return out


class RawMode(_Fuse):
    def __init__(self, model, image):
        super().__init__(set(), None)
        trace = _Trace(model, image.device)
        if trace.registered:
            with trace:
                model(image)
        self.layers = trace.layers

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        if func is _BN and not kwargs:
            stats = self.layers.get(_key(args))
            if stats is not None:
                out = _normalize(args[0], stats)
                if out is not None:
                    self.used = True
                    return out
        return super().__torch_dispatch__(func, types, args, kwargs)
