"""CUDA substitutions for the public raw PyTorch capture path."""

import torch
from torch.utils._python_dispatch import TorchDispatchMode

from ._cuda import _Fuse, _kernel, _launcher

_BN = torch.ops.aten.batch_norm.default
_ACT = {torch.ops.aten.silu_.default: 1, torch.ops.aten.relu_.default: 2}


def _key(args):
    if len(args) == 9 and not args[5]:
        return (*args[1:5], args[7])
    return None


def _normalize(x, stats, activation=0):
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
    _launcher(x.get_device(), name)(
        (x, stats, result), x.numel() // k, width, (2**31 - 1) // width, activation
    )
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
        self.last = None
        self.activations = {}

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        out = func(*args, **(kwargs or {}))
        # Only in-place activations replace the normalization result for every
        # consumer. An out-of-place call may also return the unactivated tensor.
        if self.last and func in _ACT and not kwargs and args[0] is self.last[0]:
            _, key, probe = self.last
            stats = self.layers[key]
            act = _ACT[func]
            if probe.dtype == torch.half or torch.equal(
                _normalize(probe, stats, act), func(_normalize(probe, stats))
            ):
                self.activations[key] = act
        self.last = None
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
        if any(t is None or t.dtype != x.dtype or t.ndim != 1 for t in key[:4]):
            return out
        stats = torch.stack((mean.float(), w.float(), (var.float() + eps).rsqrt(), b.float()), 1)
        # Compare before activation so saturation cannot hide a rounding change.
        trial = _normalize(x, stats)
        if trial is not None and torch.equal(trial, out):
            probe = torch.empty_like(x).normal_(generator=self.generator)
            if torch.equal(_normalize(probe, stats), func(probe, *args[1:])):
                self.layers[key] = stats
                self.last = out, key, probe
        return out


class RawMode(_Fuse):
    def __init__(self, model, image):
        super().__init__(set(), None)
        trace = _Trace(model, image.device)
        if trace.registered:
            with trace:
                model(image)
        self.layers = trace.layers
        self.activations = trace.activations
        self.expected = None
        if image.dtype == torch.half and self.activations and not _kernel(image.get_device())[1]:
            self.activations.clear()

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        if self.expected:
            x, activation = self.expected
            self.expected = None
            if _ACT.get(func) != activation or args[0] is not x or kwargs:
                raise RuntimeError("Unexpected operation after batch normalization")
            return x
        if func is _BN and not kwargs:
            key = _key(args)
            stats = self.layers.get(key)
            if stats is not None:
                activation = self.activations.get(key, 0)
                out = _normalize(args[0], stats, activation)
                if out is not None:
                    if activation:
                        self.expected = out, activation
                    self.used = True
                    return out
        return super().__torch_dispatch__(func, types, args, kwargs)
