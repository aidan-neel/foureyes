"""Optional specializations for static FP16 CUDA graphs. No native build step."""

import ctypes as c
from contextlib import ExitStack
from functools import cache

import torch
from torch.utils._python_dispatch import TorchDispatchMode

from ._kernels import _SOURCE

_CONV = torch.ops.aten._convolution.default
_SILU = torch.ops.aten.silu_.default
_UPSAMPLE = torch.ops.aten.upsample_nearest2d.vec
_POOL = torch.ops.aten.max_pool2d.default
_AVG = torch.ops.aten.avg_pool2d.default
_CAT = torch.ops.aten.cat.default
_MAX = torch.ops.aten.amax.default
_SUM = torch.ops.aten.sum.dim_IntList


def _check(result):
    if int(result[0]):
        raise RuntimeError(str(result[0]))
    if len(result) > 1:
        return result[1]


@cache
def _module(device, point=False):
    from cuda.bindings import driver, nvrtc

    major, minor = torch.cuda.get_device_capability(device)
    source = _SOURCE
    if point:
        from ._kernels import _COMMON
        from ._point import SOURCE

        source = _COMMON + SOURCE
    program = _check(nvrtc.nvrtcCreateProgram(source, b"activate.cu", 0, [], []))
    try:
        arch = f"-arch=sm_{major}{minor}".encode()
        _check(nvrtc.nvrtcCompileProgram(program, 1, [arch]))
        binary = bytearray(_check(nvrtc.nvrtcGetCUBINSize(program)))
        _check(nvrtc.nvrtcGetCUBIN(program, binary))
    finally:
        nvrtc.nvrtcDestroyProgram(program)
    return _check(driver.cuModuleLoadData(binary))


@cache
def _launcher(device, name, threads=256):
    from cuda.bindings import driver

    module = _module(device, True) if name.startswith(b"point_") else _module(device)
    function = _check(driver.cuModuleGetFunction(module, name))

    def launch(tensors, n, *params):
        stream = torch.cuda.current_stream(device).cuda_stream
        args = (*[t.data_ptr() for t in tensors], n, *params)
        types = (c.c_void_p,) * len(tensors) + (c.c_int,) * (1 + len(params))
        _check(
            driver.cuLaunchKernel(
                function,
                (n + threads - 1) // threads,
                1,
                1,
                threads,
                1,
                1,
                0,
                stream,
                (args, types),
                0,
            )
        )

    return launch


def _kernel(device):
    # Check every possible rounded input. NVRTC and PyTorch can use different
    # exp implementations, so retain the exact lookup path on a mismatch.
    # Allocate first so a cold process has a CUDA context before module loading.
    bits = torch.arange(65536, device=device, dtype=torch.int32).short().repeat(3, 1)
    direct = {
        k: _launcher(device, name) for k, name in ((2, b"direct"), (4, b"direct4"), (8, b"direct8"))
    }
    values = bits.view(torch.float16)
    table = torch.nn.functional.silu(values[0])
    bias = values.new_full((8,), -0.0)
    for row, (k, launch) in zip(values, direct.items(), strict=True):
        launch((row, bias), row.numel() // k, 1, 2**31 - 1)
    same = (bits == table.view(torch.int16)) | (values.isnan() & table.isnan())
    if not same.all().item():
        lookup = _launcher(device, b"activate")
        return (lambda x, b: lookup((x, b, table), x.numel() // 2, b.numel() // 2)), False

    def activate(x, b):
        # Wide loads save address arithmetic but leave small layers with too few warps.
        n, c = x.numel(), b.numel()
        k = 2
        if n >= 98304 and c % 8 == 0 and x.data_ptr() % 16 == b.data_ptr() % 16 == 0:
            k = 8 if n >= 393216 else 4
        width = c // k
        direct[k]((x, b), n // k, width, (2**31 - 1) // width)

    return activate, True


def gather_kernel(device):
    launch = _launcher(device, b"gather")

    def gather(outputs, ids):
        levels = len(outputs) // 3
        heads = outputs[: 2 * levels]
        if not 1 <= levels <= 4 or any(
            not x.is_contiguous(memory_format=torch.channels_last)
            or x.dtype != torch.float16
            or x.numel() >= 2**31
            for x in heads
        ):
            return None
        box = heads[0].size(1)
        width = box + heads[levels].size(1)
        if ids.numel() * width >= 2**31:
            return None
        result = heads[0].new_empty((ids.numel(), width))
        if ids.numel():
            # The selected anchor indices already follow level order. Skip the
            # two dense concatenations, even on the overflow path.
            boxes = tuple(heads[:levels]) + (heads[0],) * (4 - levels)
            logits = tuple(heads[levels:]) + (heads[levels],) * (4 - levels)
            a, b, c = (x.size(2) * x.size(3) for x in boxes[:3])
            launch((ids, result, *boxes, *logits), result.numel(), box, width, a, a + b, a + b + c)
        return result

    return gather


def _packed(x):
    # A split may leave a gap between pixels. Each vector must still be 16-byte aligned.
    return (
        x.is_cuda
        and x.dtype == torch.float16
        and x.ndim == 4
        and x.size(0) == 1
        and x.stride(1) == 1
        and x.stride(2) == x.size(3) * x.stride(3)
        and x.size(1) % 8 == x.stride(3) % 8 == x.data_ptr() % 16 == 0
        and 0 < x.numel() <= x.size(2) * x.stride(2) < 2**31
    )


def _join(parts):
    if not 1 <= len(parts) <= 4 or not all(_packed(t) for t in parts):
        return None
    first = parts[0]
    if any(t.shape[2:] != first.shape[2:] or t.device != first.device for t in parts):
        return None
    channels = sum(t.size(1) for t in parts)
    out = first.new_empty((1, *first.shape[2:], channels)).permute(0, 3, 1, 2)
    # Unused pointers are never reached because the output width bounds the channel index.
    sources = (*parts, *([first] * (4 - len(parts))))
    widths = [t.size(1) // 8 for t in sources[:3]]
    steps = [t.stride(3) // 8 for t in sources]
    launch = _launcher(first.get_device(), b"join")
    width = channels // 8
    launch((*sources, out), out.numel() // 8, width, *widths, *steps, (2**31 - 1) // width)
    return out


def _expand(x):
    if not _packed(x) or not x.is_contiguous(memory_format=torch.channels_last):
        return None
    _, c, h, w = x.shape
    out = x.new_empty((1, h * 2, w * 2, c)).permute(0, 3, 1, 2)
    _launcher(x.get_device(), b"expand2")((x, out), x.numel() // 8, w * c // 8, c // 8)
    return out


def _pool(x, kernel, stride, padding=None):
    if not _packed(x) or not x.is_contiguous(memory_format=torch.channels_last):
        return None
    if torch.cuda.get_device_capability(x.device)[0] < 8:
        return None
    if kernel == stride == [2, 2] and padding is None:
        _, c, h, w = x.shape
        if h % 2 or w % 2:
            return None
        out = x.new_empty((1, h // 2, w // 2, c)).permute(0, 3, 1, 2)
        _launcher(x.get_device(), b"pool2")((x, out), out.numel() // 2, c // 2, w * c // 2)
        return out
    if stride != [1, 1] or padding is None:
        return None
    if (kernel, padding) in (([1, 5], [0, 2]), ([5, 1], [2, 0])):
        dim = 3 if kernel[1] == 5 else 2
        out = torch.empty_like(x)
        _launcher(x.get_device(), b"pool5")(
            (x, out), x.numel() // 2, x.size(dim), x.stride(dim) // 2
        )
        return out
    if kernel not in ([5, 5], [9, 9], [13, 13]) or padding != [kernel[0] // 2] * 2:
        return None
    # A horizontal pass followed by a vertical pass preserves row-major tie order.
    launch = _launcher(x.get_device(), b"scan")
    for dim in (3, 2):
        out = torch.empty_like(x)
        launch((x, out), x.numel() // 2, x.size(dim), x.stride(dim) // 2, padding[0])
        x = out
    return x


def _spatial(func, args):
    if func is _SUM and args[1:] == ([0],):
        # CBFuse stacks channels-last feature maps. Reduce in physical order
        # and transpose the result once to retain the next convolution's layout.
        x = args[0]
        if x.ndim == 5 and 2 <= x.size(0) <= 6 and _packed(x[0]):
            maps = x.permute(0, 1, 3, 4, 2)
            if maps.is_contiguous():
                return maps.sum(0).permute(0, 3, 1, 2).contiguous()
    if func is _AVG and args[1:] == ([2, 2], [1, 1]):
        x = args[0]
        if _packed(x) and x.stride(3) == x.size(1) and min(x.shape[2:]) >= 2:
            _, c, h, w = x.shape
            out = x.new_empty((1, h - 1, w - 1, c)).permute(0, 3, 1, 2)
            _launcher(x.get_device(), b"average")((x, out), out.numel() // 2, c // 2, w)
            return out
    if func is _MAX and args[1:] == ([1], True):
        x = args[0]
        if (
            _packed(x)
            and x.stride(3) == x.size(1)
            and torch.cuda.get_device_capability(x.device)[0] >= 8
        ):
            out = x.new_empty((1, 1, *x.shape[2:]))
            _launcher(x.get_device(), b"maximum")((x, out), out.numel() * 8, x.size(1) // 8)
            return out
    if func is _CAT and args[1:] == (1,):
        return _join(args[0])
    if func is _UPSAMPLE and args[1:] == (None, [2.0, 2.0]):
        return _expand(args[0])
    if func is _POOL and len(args) in (3, 4):
        return _pool(*args)
    return None


class _Profile(TorchDispatchMode):
    def __init__(self):
        super().__init__()
        self.layouts = {}
        self.pairs = set()
        self.last = None

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        result = func(*args, **(kwargs or {}))
        if self.last and func is _SILU and args[0] is self.last[0]:
            self.pairs.add(self.last[1])
        self.last = None
        if func is _CONV:
            x, weight, bias = args[:3]
            # Changing the format of an NCHW attention projection changes cuDNN math.
            if weight in self.layouts or x.ndim != 4 or x.stride(1) != 1:
                self.layouts[weight] = False
                self.pairs.discard(weight)
            else:
                self.layouts[weight] = True
                if (
                    bias is not None
                    and bias.is_contiguous()
                    and bias.data_ptr() % 4 == 0
                    and bias.dtype == result.dtype == torch.float16
                    and 0 < bias.numel() == result.shape[1]
                    and bias.numel() % 2 == 0
                    and 0 < result.numel() < 2**31
                ):
                    self.last = result, weight
        return result


def _plane_conv(args, norm=None):
    if len(args) != 7:
        return None
    x, w, bias, stride, pad, dilation, groups = args
    narrow = x.dtype == torch.half and w.ndim == 4 and w.size(2) == 3
    if narrow and (norm is None or bias is not None):
        return None
    k = 7 if x.dtype == torch.half and not narrow else 3
    # A singleton dimension can have stride 1 even on a contiguous
    # filter. cuDNN then rounds the convolution before adding the bias.
    if (
        x.ndim != 4
        or x.shape[:2] != (1, groups)
        or groups <= 1
        or not x.is_cuda
        or not x.is_contiguous()
        or x.size(2) != x.size(3)
        or x.size(2) % 20
        or not 0 < x.numel() < 2**31
        or x.dtype not in (torch.half, torch.float)
        or w.shape != (groups, 1, k, k)
        or w.stride() != (k * k, k * k, k, 1)
        or w.dtype != x.dtype
        or stride != [1, 1]
        or dilation != [1, 1]
        or pad != [k // 2] * 2
        or (bias is not None and (bias.dtype != x.dtype or not bias.is_contiguous()))
    ):
        return None
    h = x.size(2)
    if narrow:
        stats, act = norm
        rows = 1 if h == 20 else 2
        out = torch.empty_like(x)
        _launcher(x.get_device(), f"dw_norm{rows}".encode())(
            (x, w, stats if stats is not None else x, out),
            x.numel() // (4 * rows),
            h,
            (2**31 - 1) // (h // 4),
            (2**31 - 1) // (h // rows),
            act,
        )
        return out
    large = h % 40 == 0 and (h > 40 or groups > (128 if k == 7 else 64))
    grid = h // (40 if large else 20)
    out = torch.empty_like(x)
    name = f"plane{k}_large" if large else f"plane{k}_small"
    launch = _launcher(x.get_device(), name.encode())
    values = (x, w, w if bias is None else bias, out)
    params = (groups * grid * grid * 256, h, grid, (2**31 - 1) // grid, int(bias is not None))
    if k == 3:
        stats, act = norm if norm is not None else (x, -1)
        launch((*values, stats), *params, act)
    else:
        launch(values, *params)
    return out


def _depthwise(args, fuse):
    x, w, bias, stride, pad, dilation, transposed, _, groups = args[:9]
    k = w.size(2)
    if (
        not _packed(x)
        or x.size(1) != x.stride(3)
        or x.size(2) != x.size(3)
        or x.size(2) % 4
        or x.size(1) != groups
        or w.shape != (groups, 1, k, k)
        or k not in (3, 7)
        or transposed
        or stride != [1, 1]
        or dilation != [1, 1]
        or pad != [k // 2] * 2
        or bias is None
        or bias.shape != (groups,)
        or not bias.is_contiguous()
        or bias.data_ptr() % 4
        or w.dtype != torch.float16
        or bias.dtype != torch.float16
    ):
        return None
    packed = w.reshape(groups, -1).T.contiguous()
    launch = _launcher(x.get_device(), f"depth{k}".encode())

    def convolve(image, offset):
        out = torch.empty_like(image)
        launch(
            (image, packed, offset, out), image.numel() // 8, groups // 2, image.size(2), int(fuse)
        )
        return out

    # A flat warmup image may hide an accumulation-order difference. Also
    # probe this layer with varied data without advancing the caller's RNG.
    generator = torch.Generator(device=x.device).manual_seed(17)
    probe = torch.empty_like(x).normal_(generator=generator)
    for image in (probe, x):
        ref = _CONV(image, *args[1:])
        if fuse:
            ref = torch.nn.functional.silu(ref)
        if not torch.equal(convolve(image, bias), ref):
            return None
    return convolve


class _Fuse(TorchDispatchMode):
    def __init__(self, pairs, launch):
        super().__init__()
        self.pairs, self.launch = pairs, launch
        self.depthwise = {}
        self.pending = None
        self.used = False

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        if self.pending:
            x, bias = self.pending
            self.pending = None
            if func is not _SILU or args[0] is not x:
                raise RuntimeError("Unexpected operation after convolution")
            if bias is not None:
                self.launch(x, bias)
            self.used = True
            return x
        if func is _CONV and not kwargs and args[1] in self.depthwise:
            weight = args[1]
            fuse = weight in self.pairs
            if self.depthwise[weight] is None:
                self.depthwise[weight] = _depthwise(args, fuse)
            if self.depthwise[weight] is not None:
                out = self.depthwise[weight](args[0], args[2])
                if fuse:
                    self.pending = out, None
                self.used = True
                return out
            del self.depthwise[weight]
        if func is _CONV and args[1] in self.pairs:
            x, weight, bias, *rest = args
            # cuDNN needs dense input. Pack split channels in 16-byte vectors
            # before PyTorch falls back to a general strided copy.
            if not x.is_contiguous(memory_format=torch.channels_last):
                packed = _join((x,))
                if packed is not None:
                    x = packed
            out = func(x, weight, None, *rest)
            if not out.is_contiguous(memory_format=torch.channels_last) or out.data_ptr() % 4:
                raise RuntimeError("Expected channels-last activation")
            self.pending = out, bias
            return out
        if not kwargs:
            out = _spatial(func, args)
            if out is not None:
                self.used = True
                return out
        return func(*args, **(kwargs or {}))


def _restore_contiguous(weight):
    weight.set_(weight.contiguous())


def prepare(model, image, reference):
    def matches(outputs):
        return all(torch.equal(a, b) for a, b in zip(outputs, reference, strict=True))

    with _Profile() as profile:
        model(image)
    # Only repack the private loaded model. Roll back if this cuDNN build
    # chooses different arithmetic, even if the decoded boxes still agree.
    with ExitStack() as rollback:
        for weight, pack in profile.layouts.items():
            if pack and not weight.is_contiguous(memory_format=torch.channels_last):
                # Repacking is lossless. Recreate ordinary OIHW weights only on
                # rollback instead of keeping a second model in device memory.
                if weight.is_contiguous():
                    rollback.callback(_restore_contiguous, weight)
                else:
                    rollback.callback(weight.set_, weight.detach())
                weight.set_(weight.contiguous(memory_format=torch.channels_last))
        if not matches(model(image)):
            return None
        rollback.pop_all()
    launch, direct = _kernel(image.get_device()) if profile.pairs else (None, False)
    mode = _Fuse(profile.pairs, launch)
    if direct:
        # Only single-use static weights owned by the private detection graph.
        mode.depthwise = {w: None for w, pack in profile.layouts.items() if pack and w.size(1) == 1}

    with mode:
        outputs = model(image)
    if not mode.used or mode.pending or not matches(outputs):
        return None
    return mode
