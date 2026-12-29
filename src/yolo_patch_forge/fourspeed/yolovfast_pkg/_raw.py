"""CUDA substitutions for the public raw PyTorch capture path."""

import torch
from torch.multiprocessing.reductions import StorageWeakRef
from torch.utils._python_dispatch import TorchDispatchMode

from ._cuda import _AVG, _CAT, _POOL, _UPSAMPLE, _Fuse, _kernel, _plane_conv
from ._layout import _convolve, _normalize, _pack, _transpose
from ._leaky import _bias_leaky, _leaky_plan, _unbiased
from ._point import Pointwise
from ._projection import head
from ._spatial import (
    ResizeJoin,
    ResizeTrace,
    _expand2,
    _matches_plane_conv,
    _matches_rgb,
    _pool,
    _rgb,
    _rgb_pool,
    _stem,
    _stem_weights,
)
from ._uses import _ADD, _SIGMOID, Consumers, Joins, residual_input

_BN = torch.ops.aten.batch_norm.default
_CONV = torch.ops.aten.conv2d.default
_LEAKY = torch.ops.aten.leaky_relu.default
_ACT = (None, torch.ops.aten.silu_.default, torch.ops.aten.relu_.default)


def _key(args):
    if len(args) == 9 and not args[5]:
        return (*args[1:5], args[7])
    return None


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
        self.heads = {}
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
            and m.weight.dtype in (torch.half, torch.float)
        }
        self.rgb = set()
        self.rgb_pool = set()
        self.stems = {}
        self.depthwise = set()
        self.packed = {}
        self.leaky = {}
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

    def release_norm(self):
        link = None
        # The convolution output must already be dead after BatchNorm.
        if self.pending_norm is not None:
            weight, key, ref, link = self.pending_norm
            if ref.expired():
                self.joined[weight] = key
            self.pending_norm = None
        return link

    def release_leaky(self):
        # Skip a write only if the tensor and every storage alias died
        # immediately after the activation, before another operator ran.
        if self.leaky_ref is not None:
            key, ref = self.leaky_ref
            if ref.expired():
                self.disposable.add(key)
            self.leaky_ref = None

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        self.release_leaky()
        # A module keeps its input alive through its own norm and activation.
        # Commit a link only after that exact sequence and release of the input.
        if self.pending_input is not None:
            key, weight, ref = self.pending_input
            if ref.expired():
                self.links[key] = weight
            self.pending_input = None
        link = self.release_norm()
        active, self.activated = self.activated, None
        pair, self.pending_conv = self.pending_conv, None
        self.resize.before(func, args, kwargs)
        self.uses.before(func, args, kwargs)
        if func is _ADD and active is not None and not kwargs:
            self.uses.residual(args, *active)
        if func is _POOL and active is not None and not kwargs:
            self.uses.pool_activation(args, *active)
        out = func(*args, **(kwargs or {}))
        if func in (_CAT, _SIGMOID):
            self.uses.record(func, args, kwargs, out)
        if func is _UPSAMPLE:
            self.resize.record(args, kwargs, out)
        conv, self.conv = self.conv, None
        if func is _CONV and not kwargs and args[1] in self.filters:
            w = args[1]
            if w in self.seen:
                self.packed.pop(w, None)
                self.rgb.discard(w)
                self.rgb_pool.discard(w)
            elif w.size(1) == 3 and _matches_rgb(args, out):
                self.seen.add(w)
                if args[3] == [1, 1]:
                    self.rgb_pool.add(w)
                else:
                    self.rgb.add(w)
                self.pending_conv = w, out, None
            elif (
                w.size(1) == 3
                and len(args) == 5
                and args[2] is None
                and out.is_contiguous(memory_format=torch.channels_last)
                and (packed := _stem_weights(args, False)) is not None
            ):
                self.seen.add(w)
                self.stems[w] = packed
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
                if w.size(2) == 3:
                    self.pending_conv = w, out, None
            self.seen.add(w)
        elif func is _CONV and not kwargs and args[1:3] in self.convs:
            if args[1:3] in self.seen:
                self.leaky.pop(args[1:3], None)
                self.heads.pop(args[1:3], None)
            else:
                self.seen.add(args[1:3])
                if (op := head(args, out)) is not None:
                    self.heads[args[1:3]] = op
                self.conv = args, out
        elif (
            conv
            and func is _LEAKY
            and not kwargs
            and args[1:] == (0.1,)
            and args[0] is conv[1]
            and (axis := _leaky_plan(*conv, out, self.generator)) is not None
        ):
            key = conv[0][1:3]
            self.leaky[key] = axis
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
            or any(w.size(2) == 1 for w, _ in trace.convs)
            or trace.planes
            or any(isinstance(m, (torch.nn.LeakyReLU, torch.nn.Upsample)) for m in model.modules())
        ):
            with trace:
                outputs = model(image)
        self.resize = ResizeJoin(trace.resize.sites)
        self.depthwise = trace.depthwise
        self.packed = trace.packed
        self.heads = trace.heads
        trace.release_leaky()
        trace.release_norm()
        self.leaky = trace.leaky
        self.disposable = trace.disposable & self.leaky.keys()
        trace.uses.release()
        self.pooled = trace.uses.pooled.keys() & self.disposable
        self.joins = Joins(trace.uses)
        del outputs
        self.layers = trace.layers
        self.joined = {
            w: k
            for w, k in trace.joined.items()
            if (w in self.packed or w in self.depthwise) and k in self.layers
        }
        self.activations = trace.activations
        self.expected = None
        self.residual = None
        self.float_skips = {
            k: side
            for k, side in trace.uses.skips.items()
            if k in self.layers and k in self.activations and k[0].dtype == torch.float
        }
        self.skips = {
            k: trace.uses.skips[k]
            for w, k in self.joined.items()
            if w in self.packed and not self.packed[w][1] and k in trace.uses.skips
        }
        if (
            any(k[0].dtype == torch.half for k in self.activations)
            and not _kernel(image.get_device())[1]
        ):
            self.activations.clear()
            self.skips.clear()
        self.links = {
            k: w
            for k, w in trace.links.items()
            if k in self.layers and k in self.activations and w in self.packed
        }

        self.rgb = {w: k for w, k in trace.joined.items() if w in trace.rgb and k in self.layers}
        self.rgb_pool = {
            w: k
            for w, k in trace.joined.items()
            if w in trace.rgb_pool
            and k in self.layers
            and k in self.activations
            and k in trace.uses.pooled
        }
        self.stems = {w: f for w, f in trace.stems.items() if w in self.rgb}
        self.ready_pool = None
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
                value, bias, ready = out
                if bias is not None:
                    self.expected = x, _POOL, (bias, ready)
                return value
            if op is _POOL:
                bias, ready = out
                if ready is not None:
                    if args[1:] != ([2, 2], [2, 2]):
                        raise RuntimeError("Unexpected pooling after RGB stem")
                    return ready
                pooled = _pool(func, x, args[1:], bias)
                if pooled is None:
                    raise RuntimeError("Unexpected pooling parameters")
                return pooled
            if op in _ACT:
                if self.ready_pool is not None:
                    self.expected = x, _POOL, (None, self.ready_pool)
                    self.ready_pool = None
                elif out is not None:
                    self.expected = x, _CONV, out
                return x
            if args[1] is not out:
                raise RuntimeError("Unexpected convolution filter")
        if self.residual is not None:
            x, side, src, norm = self.residual
            self.residual = None
            if func is not _ADD or kwargs or residual_input(args, x) != side:
                raise RuntimeError("Unexpected residual connection")
            if src.dtype == torch.float:
                value = _normalize(src, *norm, skip=args[side])
                if value is None:
                    raise RuntimeError("Unexpected FP32 residual layout")
                return value
            return _transpose(src, False, norm, args[side])
        parts = self.joins.take(func, args, kwargs)
        if func is _SIGMOID:
            return self.joins.sigmoid(args, kwargs)
        if func is _CAT:
            joined = self.joins.begin(args, kwargs, self.points, self.resize)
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
        if func is _CONV and not kwargs and args[1] in self.rgb_pool:
            x, w = args[:2]
            k = self.rgb_pool[w]
            self.ready_pool = _rgb_pool(x, w, self.layers[k], self.activations[k])
            out = x.new_empty((1, 16, *x.shape[2:]))
            self.expected = out, _BN, k
            self.used = True
            return out
        if func is _CONV and not kwargs and args[1] in self.rgb:
            k = self.rgb[args[1]]
            stats, act = self.layers[k], self.activations.get(k, 0)
            if args[1] in self.stems:
                out = _stem(args[0], self.stems[args[1]], stats=stats, act=act)
            else:
                out = _rgb(args[0], args[1], stats, act, k in self.links)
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
            if key in self.skips:
                # Keep the packed pixels until the shortcut input is available.
                src = _convolve(args, plan, defer=True)
                out = torch.empty_like(src, memory_format=torch.contiguous_format)
                self.residual = out, self.skips[key], src, norm
            else:
                out = _convolve(args, plan, norm, key in self.links)
            self.expected = out, _BN, key
            return out
        if func is _CONV and not kwargs and args[1:3] in self.heads:
            self.used = True
            return self.heads[args[1:3]](args[0])
        if func is _CONV and not kwargs and args[1:3] in self.leaky:
            key = args[1:3]
            pool = key in self.pooled
            x, _, bias = args[:3]
            if key in self.disposable and key not in self.stems:
                self.stems[key] = _stem_weights(args, pool)
            packed = self.stems.get(key)
            ready = None
            if packed is not None:
                after = _stem(x, packed, bias)
                if pool:
                    ready = after
                    after = x.new_empty((1, *x.shape[2:], 16)).permute(0, 3, 1, 2)
                before = after
            elif pool:
                before = after = _unbiased(args, self.leaky[key])
            else:
                before, after = _bias_leaky(args, key in self.disposable, self.leaky[key])
            self.expected = before, _LEAKY, (after, bias if pool else None, ready)
            self.used = True
            return before
        if func is _BN and not kwargs:
            key = _key(args)
            stats = self.layers.get(key)
            if stats is not None:
                activation = self.activations.get(key, 0)
                x = args[0]
                if key in self.float_skips:
                    out = torch.empty_like(x)
                    self.residual = out, self.float_skips[key], x, (stats, activation)
                elif key in self.links and x.is_contiguous() and x.data_ptr() % 8 == 0:
                    out = _transpose(x, True, (stats, activation))
                else:
                    out = _normalize(x, stats, activation)
                if out is not None:
                    self.used = True
                    return self._activated(key, out)
        return super().__torch_dispatch__(func, types, args, kwargs)
