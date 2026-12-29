"""CUDA substitutions for the public raw PyTorch capture path."""

import torch
from torch.utils._python_dispatch import TorchDispatchMode

from ._cuda import _Fuse, _kernel, _launcher

_BN = torch.ops.aten.batch_norm.default
_CONV = torch.ops.aten.conv2d.default
_LEAKY = torch.ops.aten.leaky_relu.default
_ACT = (None, torch.ops.aten.silu_.default, torch.ops.aten.relu_.default)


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


def _bias_leaky(args):
    x, w, bias, *params = args
    before = _CONV(x, w, None, *params)
    if (
        not before.is_contiguous(memory_format=torch.channels_last)
        or before.data_ptr() % 8
        or before.dtype != torch.half
    ):
        raise RuntimeError("Expected aligned channels-last FP16 convolution output")
    after = torch.empty_like(before)
    width = bias.numel() // 4
    _launcher(x.get_device(), b"bias_leaky")(
        (before, bias, after), before.numel() // 4, width, (2**31 - 1) // width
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
        self.convs = {
            (m.weight, m.bias)
            for m in model.modules()
            if isinstance(m, torch.nn.Conv2d) and m.bias is not None
        }
        self.leaky = set()
        self.conv = None
        self.last = None
        self.activations = {}

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        out = func(*args, **(kwargs or {}))
        conv, self.conv = self.conv, None
        if func is _CONV and not kwargs and args[1:3] in self.convs:
            if args[1:3] in self.seen:
                self.leaky.discard(args[1:3])
            else:
                self.seen.add(args[1:3])
                self.conv = args, out
        elif (
            conv
            and func is _LEAKY
            and not kwargs
            and args[1:] == (0.1,)
            and args[0] is conv[1]
            and _leaky_matches(*conv, out, self.generator)
        ):
            self.leaky.add(conv[0][1:3])
        # Only in-place activations replace the normalization result for every
        # consumer. An out-of-place call may also return the unactivated tensor.
        if self.last and func in _ACT and not kwargs and args[0] is self.last[0]:
            _, key, probe = self.last
            stats = self.layers[key]
            act = _ACT.index(func)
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
        self._check_norm(args, key, out)
        return out

    def _check_norm(self, args, key, out):
        w, b, mean, var, eps = key
        x = args[0]
        if any(t is None or t.dtype != x.dtype or t.ndim != 1 for t in key[:4]):
            return
        stats = torch.stack((mean.float(), w.float(), (var.float() + eps).rsqrt(), b.float()), 1)
        # Compare before activation so saturation cannot hide a rounding change.
        trial = _normalize(x, stats)
        if trial is not None and torch.equal(trial, out):
            probe = torch.empty_like(x).normal_(generator=self.generator)
            if torch.equal(_normalize(probe, stats), _BN(probe, *args[1:])):
                self.layers[key] = stats
                self.last = out, key, probe


class RawMode(_Fuse):
    def __init__(self, model, image):
        super().__init__(set(), None)
        trace = _Trace(model, image.device)
        if trace.registered or any(isinstance(m, torch.nn.LeakyReLU) for m in model.modules()):
            with trace:
                model(image)
        self.leaky = trace.leaky
        self.layers = trace.layers
        self.activations = trace.activations
        self.expected = None
        if (
            any(k[0].dtype == torch.half for k in self.activations)
            and not _kernel(image.get_device())[1]
        ):
            self.activations.clear()

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        if self.expected:
            x, op, out = self.expected
            self.expected = None
            if (
                func is not op
                or args[0] is not x
                or kwargs
                or (op is _LEAKY and args[1:] != (0.1,))
            ):
                raise RuntimeError("Unexpected operation after a fused layer")
            return out
        if func is _CONV and not kwargs and args[1:3] in self.leaky:
            before, after = _bias_leaky(args)
            self.expected = before, _LEAKY, after
            self.used = True
            return before
        if func is _BN and not kwargs:
            key = _key(args)
            stats = self.layers.get(key)
            if stats is not None:
                activation = self.activations.get(key, 0)
                out = _normalize(args[0], stats, activation)
                if out is not None:
                    if activation:
                        self.expected = out, _ACT[activation], out
                    self.used = True
                    return out
        return super().__torch_dispatch__(func, types, args, kwargs)
