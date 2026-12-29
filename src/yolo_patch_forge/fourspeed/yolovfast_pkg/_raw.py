"""CUDA substitutions for the public raw PyTorch capture path."""

import torch
from torch.multiprocessing.reductions import StorageWeakRef
from torch.utils._python_dispatch import TorchDispatchMode

from ._cuda import _AVG, _POOL, _UPSAMPLE, _Fuse, _kernel, _launcher, _plane7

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
        or not x.is_contiguous()
        or not 0 < x.numel() < 2**31
    ):
        return None
    if func is _POOL and torch.cuda.get_device_capability(x.device)[0] < 8:
        return None
    _, c, h, w = x.shape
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


def _transpose(x, to_pixels, norm=None):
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
        _launcher(x.get_device(), b"transpose_norm")((x, out, stats), *params, act)
    return out


def _convolve(args, plan, norm=None):
    x, _, *params = args
    weight, pixels = plan
    if not pixels:
        x = _transpose(x, True)
    result = _CONV(x, weight, *params)
    if not result.is_contiguous(memory_format=torch.channels_last):
        raise RuntimeError("Unexpected convolution layout")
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
    wide = (
        before.numel() >= 131072
        and bias.numel() % 8 == 0
        and before.data_ptr() % 16 == bias.data_ptr() % 16 == 0
    )
    kernel, k = (b"bias_leaky8", 8) if wide else (b"bias_leaky", 4)
    width = bias.numel() // k
    _launcher(x.get_device(), kernel)(
        (before, bias, after), before.numel() // k, width, (2**31 - 1) // width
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


def _matches_plane7(args, expected, generator):
    candidate = _plane7(args)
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
    return torch.equal(_plane7(probe).view(torch.short), _CONV(*probe).view(torch.short))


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
        self.filters = {
            m.weight
            for m in model.modules()
            if isinstance(m, torch.nn.Conv2d)
            and m.bias is None
            and m.groups == 1
            and min(m.kernel_size) >= 3
        }
        self.planes = {
            m.weight
            for m in model.modules()
            if isinstance(m, torch.nn.Conv2d) and m.groups > 1 and m.kernel_size == (7, 7)
        }
        self.depth7 = set()
        self.packed = {}
        self.leaky = set()
        self.conv = None
        self.last = None
        self.activations = {}
        self.transposed = None
        self.pending_norm = None
        self.joined = {}

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        # Only elide the intermediate if its storage (including any aliases)
        # died immediately after BatchNorm, before another operator ran.
        if self.pending_norm is not None:
            weight, key, ref = self.pending_norm
            if ref.expired():
                self.joined[weight] = key
            self.pending_norm = None
        pair, self.transposed = self.transposed, None
        out = func(*args, **(kwargs or {}))
        conv, self.conv = self.conv, None
        if func is _CONV and not kwargs and args[1] in self.filters:
            w = args[1]
            if w in self.seen:
                self.packed.pop(w, None)
            else:
                self.seen.add(w)
                plan = _pack(args, out, self.generator)
                if plan is not None:
                    self.packed[w] = plan
                    if not plan[1]:
                        self.transposed = w, out
        elif func is _CONV and not kwargs and args[1] in self.planes:
            w = args[1]
            if w in self.seen:
                self.depth7.discard(w)
            elif _matches_plane7(args, out, self.generator):
                self.depth7.add(w)
            self.seen.add(w)
        elif func is _CONV and not kwargs and args[1:3] in self.convs:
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
        if pair is not None and args[0] is pair[1] and key in self.layers:
            self.pending_norm = pair[0], key, StorageWeakRef(args[0].untyped_storage())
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
        if (
            trace.registered
            or trace.filters
            or trace.planes
            or any(isinstance(m, torch.nn.LeakyReLU) for m in model.modules())
        ):
            with trace:
                model(image)
        self.depth7 = trace.depth7
        self.packed = trace.packed
        self.leaky = trace.leaky
        self.layers = trace.layers
        self.joined = {
            w: k for w, k in trace.joined.items() if w in self.packed and k in self.layers
        }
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
            if op is _BN:
                if _key(args) != out:
                    raise RuntimeError("Unexpected normalization parameters")
                act = self.activations.get(out, 0)
                if act:
                    self.expected = x, _ACT[act], x
                return x
            return out
        if func in (_AVG, _POOL) and not kwargs:
            out = _pool(func, args[0], args[1:])
            if out is not None:
                self.used = True
                return out
        if func is _UPSAMPLE and not kwargs and len(args) == 3:
            out = _expand2(*args)
            if out is not None:
                self.used = True
                return out
        if func is _CONV and not kwargs and args[1] in self.depth7:
            result = _plane7(args)
            if result is not None:
                self.used = True
                return result
        if func is _CONV and not kwargs and args[1] in self.packed:
            self.used = True
            plan = self.packed[args[1]]
            key = self.joined.get(args[1])
            if key is None:
                return _convolve(args, plan)
            out = _convolve(args, plan, (self.layers[key], self.activations.get(key, 0)))
            self.expected = out, _BN, key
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
