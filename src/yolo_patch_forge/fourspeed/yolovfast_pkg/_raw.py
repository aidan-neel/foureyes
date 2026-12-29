"""CUDA substitutions for the public raw PyTorch capture path."""

import torch
from torch.multiprocessing.reductions import StorageWeakRef
from torch.utils._python_dispatch import TorchDispatchMode

from ._cuda import _AVG, _CAT, _POOL, _UPSAMPLE, _Fuse, _kernel, _launcher, _plane_conv
from ._leaky import _bias_leaky, _leaky_matches
from ._point import Pointwise
from ._spatial import (
    ResizeJoin,
    ResizeTrace,
    _expand2,
    _matches_plane_conv,
    _matches_rgb,
    _pool,
    _rgb,
)
from ._uses import Consumers, Joins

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
        kernel = b"norm_transpose" if to_pixels else b"transpose_norm"
        _launcher(x.get_device(), kernel)((x, out, stats), *params, act)
    return out


def _convolve(args, plan, norm=None, keep=False):
    x, _, *params = args
    weight, pixels = plan
    if not pixels and not x.is_contiguous(memory_format=torch.channels_last):
        x = _transpose(x, True)
    result = _CONV(x, weight, *params)
    if not result.is_contiguous(memory_format=torch.channels_last):
        raise RuntimeError("Unexpected convolution layout")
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
        self.resize = ResizeTrace()
        self.uses = Consumers()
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
            if isinstance(m, torch.nn.Conv2d) and m.groups > 1 and m.kernel_size in ((3, 3), (7, 7))
        }
        self.pointwise = {
            m.weight
            for m in model.modules()
            if isinstance(m, torch.nn.Conv2d)
            and m.kernel_size == (1, 1)
            and m.bias is None
            and m.groups == 1
            and m.weight.dtype == torch.half
        }
        self.rgb = set()
        self.depthwise = set()
        self.packed = {}
        self.leaky = set()
        self.disposable = set()
        self.leaky_ref = None
        self.conv = None
        self.last = None
        self.activations = {}
        self.pending_conv = None
        self.pending_norm = None
        self.joined = {}
        self.activated = None
        self.pending_input = None
        self.links = {}

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        # Skip a write only if the tensor and every storage alias died
        # immediately after the activation, before another operator ran.
        if self.leaky_ref is not None:
            key, ref = self.leaky_ref
            if ref.expired():
                self.disposable.add(key)
            self.leaky_ref = None
        # A module keeps its input alive through its own norm and activation.
        # Commit a link only after that exact sequence and release of the input.
        if self.pending_input is not None:
            key, weight, ref = self.pending_input
            if ref.expired():
                self.links[key] = weight
            self.pending_input = None
        link = None
        # The convolution output must already be dead after BatchNorm.
        if self.pending_norm is not None:
            weight, key, ref, link = self.pending_norm
            if ref.expired():
                self.joined[weight] = key
            self.pending_norm = None
        active, self.activated = self.activated, None
        pair, self.pending_conv = self.pending_conv, None
        self.resize.before(func, args, kwargs)
        self.uses.before(func, args, kwargs)
        out = func(*args, **(kwargs or {}))
        if func is _CAT:
            self.uses.record(args, kwargs, out)
        if func is _UPSAMPLE:
            self.resize.record(args, kwargs, out)
        conv, self.conv = self.conv, None
        if func is _CONV and not kwargs and args[1] in self.filters:
            w = args[1]
            if w in self.seen:
                self.packed.pop(w, None)
                self.rgb.discard(w)
            elif w.size(1) == 3 and _matches_rgb(args, out):
                self.seen.add(w)
                self.rgb.add(w)
                self.pending_conv = w, out, None
            else:
                self.seen.add(w)
                plan = _pack(args, out, self.generator)
                if plan is not None:
                    self.packed[w] = plan
                    if not plan[1]:
                        source = None
                        if active is not None and args[0] is active[1]:
                            source = active[0], w, StorageWeakRef(args[0].untyped_storage())
                        self.pending_conv = w, out, source
        elif func is _CONV and not kwargs and args[1] in self.pointwise:
            w = args[1]
            if w in self.seen:
                self.pointwise.discard(w)
            elif len(args) == 2:
                self.pending_conv = w, out, None
            self.seen.add(w)
        elif func is _CONV and not kwargs and args[1] in self.planes:
            w = args[1]
            if w in self.seen:
                self.depthwise.discard(w)
            elif _matches_plane_conv(args, out, self.generator):
                self.depthwise.add(w)
                if w.dtype == torch.float:
                    self.pending_conv = w, out, None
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
            key = conv[0][1:3]
            self.leaky.add(key)
            self.uses.last = key, out
            self.leaky_ref = key, StorageWeakRef(conv[1].untyped_storage())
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
                self.activated = key, out
                self.pending_input = link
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
            self.pending_norm = pair[0], key, StorageWeakRef(args[0].untyped_storage()), pair[2]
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
        outputs = None
        if (
            trace.registered
            or trace.filters
            or trace.planes
            or any(isinstance(m, (torch.nn.LeakyReLU, torch.nn.Upsample)) for m in model.modules())
        ):
            with trace:
                outputs = model(image)
        self.resize = ResizeJoin(trace.resize.sites)
        self.depthwise = trace.depthwise
        self.packed = trace.packed
        self.leaky = trace.leaky
        self.disposable = trace.disposable & self.leaky
        trace.uses.release()
        self.pooled = trace.uses.pooled & self.disposable
        self.joins = Joins(trace.uses.sites)
        del outputs
        self.layers = trace.layers
        self.joined = {
            w: k
            for w, k in trace.joined.items()
            if (w in self.packed or w in self.depthwise) and k in self.layers
        }
        self.activations = trace.activations
        self.expected = None
        if (
            any(k[0].dtype == torch.half for k in self.activations)
            and not _kernel(image.get_device())[1]
        ):
            self.activations.clear()
        self.links = {
            k: w
            for k, w in trace.links.items()
            if k in self.layers and k in self.activations and w in self.packed
        }

        self.rgb = {w: k for w, k in trace.joined.items() if w in trace.rgb and k in self.layers}
        self.points = {
            w: Pointwise(k, self.layers[k], self.activations.get(k, 0), k in self.links)
            for w, k in trace.joined.items()
            if w in trace.pointwise and k in self.layers
        }

    def _activated(self, key, value):
        act = self.activations.get(key, 0)
        if act:
            self.expected = value, _ACT[act], self.links.get(key)
        return value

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
                return self._activated(out, x)
            if op is _LEAKY:
                value, bias = out
                if bias is not None:
                    self.expected = x, _POOL, bias
                return value
            if op is _POOL:
                pooled = _pool(func, x, args[1:], out)
                if pooled is None:
                    raise RuntimeError("Unexpected pooling parameters")
                return pooled
            if op in _ACT:
                if out is not None:
                    self.expected = x, _CONV, out
                return x
            if args[1] is not out:
                raise RuntimeError("Unexpected convolution filter")
        parts = self.joins.take(func, args, kwargs)
        if func is _CAT:
            if self.resize.pending is not None:
                next(self.joins.sites, None)
            else:
                joined = self.joins.begin(args, kwargs, self.points)
                if joined is not None:
                    return joined
        if self.resize.pending is not None:
            self.used = True
            return self.resize.finish(func, args, kwargs)
        if func is _UPSAMPLE:
            placeholder = self.resize.defer(args, kwargs)
            if placeholder is not None:
                return placeholder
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
        if func is _CONV and not kwargs and args[1] in self.rgb:
            k = self.rgb[args[1]]
            out = _rgb(
                args[0], args[1], self.layers[k], self.activations.get(k, 0), k in self.links
            )
            self.expected = out, _BN, k
            self.used = True
            return out
        if func is _CONV and not kwargs and args[1] in self.points:
            op = self.points[args[1]]
            out = op(*args, parts)
            if out is not None:
                self.expected = out, _BN, op.key
                self.used = True
                return out
            del self.points[args[1]]
        if func is _CONV and not kwargs and args[1] in self.depthwise:
            key = self.joined.get(args[1])
            norm = (self.layers[key], self.activations.get(key, 0)) if key is not None else None
            result = _plane_conv(args, norm)
            if result is not None:
                if key is not None:
                    self.expected = result, _BN, key
                self.used = True
                return result
        if func is _CONV and not kwargs and args[1] in self.packed:
            self.used = True
            plan = self.packed[args[1]]
            key = self.joined.get(args[1])
            if key is None:
                return _convolve(args, plan)
            norm = self.layers[key], self.activations.get(key, 0)
            out = _convolve(args, plan, norm, key in self.links)
            self.expected = out, _BN, key
            return out
        if func is _CONV and not kwargs and args[1:3] in self.leaky:
            if args[1:3] in self.pooled:
                before = _CONV(args[0], args[1], None, *args[3:])
                after, bias = before, args[2]
            else:
                before, after = _bias_leaky(args, args[1:3] in self.disposable)
                bias = None
            self.expected = before, _LEAKY, (after, bias)
            self.used = True
            return before
        if func is _BN and not kwargs:
            key = _key(args)
            stats = self.layers.get(key)
            if stats is not None:
                activation = self.activations.get(key, 0)
                x = args[0]
                if key in self.links and x.is_contiguous() and x.data_ptr() % 8 == 0:
                    out = _transpose(x, True, (stats, activation))
                else:
                    out = _normalize(x, stats, activation)
                if out is not None:
                    self.used = True
                    return self._activated(key, out)
        return super().__torch_dispatch__(func, types, args, kwargs)
