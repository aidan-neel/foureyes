"""Optional specializations for static FP16 CUDA graphs. No native build step."""

import ctypes as c
from contextlib import ExitStack
from functools import cache

import torch
from torch.utils._python_dispatch import TorchDispatchMode

_CONV = torch.ops.aten._convolution.default
_SILU = torch.ops.aten.silu_.default
_UPSAMPLE = torch.ops.aten.upsample_nearest2d.vec
_POOL = torch.ops.aten.max_pool2d.default
_AVG = torch.ops.aten.avg_pool2d.default
_CAT = torch.ops.aten.cat.default
_MAX = torch.ops.aten.amax.default
_SUM = torch.ops.aten.sum.dim_IntList

_SOURCE = b"""
__device__ float as_float(unsigned short bits) {
    float x;
    asm("cvt.f32.f16 %0,%1;" : "=f"(x) : "h"(bits));
    return x;
}

__device__ unsigned as_half(float y) {
    unsigned short result;
    asm("cvt.rn.f16.f32 %0,%1;" : "=h"(result) : "f"(y));
    return result;
}

__device__ unsigned silu(unsigned short bits) {
    float x = as_float(bits);
    // The fast intrinsics round two half inputs differently on Ampere.
    // _kernel checks the corrected result exhaustively on the current device.
    unsigned y = as_half(__fdividef(x, 1.f + __expf(-x)));
    return bits == 0xc173 ? 0xb15d : bits == 0xc4ec ? 0xa88f : y;
}

__device__ unsigned pair(unsigned x, unsigned bias) {
    unsigned val;
    asm("add.rn.f16x2 %0,%1,%2;" : "=r"(val) : "r"(x), "r"(bias));
    return (silu(val >> 16) << 16) | silu(val & 65535);
}

// inv = floor((2^31-1)/width). For i < 2^31 the estimate can
// undershoot by at most one, including when width is one.
__device__ int quotient(unsigned i, int width, int inv) {
    unsigned q = __umulhi(2u*i, inv);
    return q + (i - q*width >= width);
}

extern "C" __global__ void direct(unsigned *x, const unsigned *bias, int n, int c, int inv) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] = pair(x[i], bias[i - quotient(i, c, inv)*c]);
}

extern "C" __global__ void direct4(uint2 *x, const uint2 *bias, int n, int c, int inv) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    uint2 v = x[i], b = bias[i - quotient(i, c, inv)*c];
    x[i] = make_uint2(pair(v.x,b.x), pair(v.y,b.y));
}

extern "C" __global__ void direct8(uint4 *x, const uint4 *bias, int n, int c, int inv) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    uint4 v = x[i], b = bias[i - quotient(i, c, inv)*c];
    x[i] = make_uint4(pair(v.x,b.x), pair(v.y,b.y), pair(v.z,b.z), pair(v.w,b.w));
}

extern "C" __global__ void activate(unsigned *x, const unsigned *bias,
                                    const unsigned short *table, int n, int c) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    unsigned val;
    asm("add.rn.f16x2 %0, %1, %2;" : "=r"(val) : "r"(x[i]), "r"(bias[i%c]));
    x[i] = (unsigned(table[val >> 16]) << 16) | table[val & 65535];
}

extern "C" __global__ void expand2(const uint4 *src, uint4 *dst, int n, int row, int channels) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    uint4 value = src[i];
    int pos = 2*i - i%channels + 2*(i/row)*row;
    dst[pos] = dst[pos + channels] = value;
    dst[pos + 2*row] = dst[pos + 2*row + channels] = value;
}

__device__ unsigned avg(unsigned short a, unsigned short b, unsigned short c, unsigned short d) {
    return as_half((as_float(a) + as_float(b) + as_float(c) + as_float(d)) * 0.25f);
}

extern "C" __global__ void average(const unsigned *x, unsigned *y, int n, int c, int w) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    int j = i + (i / ((w-1)*c))*c;
    unsigned a = x[j], b = x[j+c], d = x[j+w*c], e = x[j+(w+1)*c];
    y[i] = (avg(a>>16, b>>16, d>>16, e>>16) << 16) | avg(a, b, d, e);
}

#if __CUDA_ARCH__ >= 800
__device__ unsigned greater(unsigned a, unsigned b) {
    unsigned v;
    asm("max.NaN.f16x2 %0,%1,%2;" : "=r"(v) : "r"(a), "r"(b));
    return v;
}

extern "C" __global__ void maximum(const uint4 *x, unsigned short *out, int n, int c) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    int row = i / 8, lane = i % 8;
    unsigned v = 0xfc00fc00;  // Two negative infinities.
    for (int ch = lane; ch < c; ch += 8) {
        uint4 a = x[row*c + ch];
        v = greater(v, greater(greater(a.x, a.y), greater(a.z, a.w)));
    }
    #pragma unroll
    for (int k = 4; k > 0; k >>= 1) v = greater(v, __shfl_xor_sync(0xffffffff, v, k));
    if (!lane) out[row] = greater(v, v >> 16);
}

extern "C" __global__ void pool5(const unsigned *src, unsigned *dst, int n, int size, int step) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    int pos = (i / step) % size;
    unsigned value = src[i];
    #pragma unroll
    for (int d = 1; d <= 2; ++d) {
        unsigned a = src[pos >= d ? i - d*step : i];
        unsigned b = src[pos + d < size ? i + d*step : i];
        value = greater(greater(value, a), b);
    }
    dst[i] = value;
}
#endif

extern "C" __global__ void join(const uint4 *a, const uint4 *b, const uint4 *c, const uint4 *d,
        uint4 *dst, int n, int width, int ca, int cb, int cc, int sa, int sb, int sc, int sd, int inv) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    int pixel = quotient(i, width, inv), ch = i - pixel*width;
    const uint4 *src;
    if (ch < ca) src = a + pixel*sa + ch;
    else if (ch < ca+cb) src = b + pixel*sb + (ch-ca);
    else if (ch < ca+cb+cc) src = c + pixel*sc + (ch-ca-cb);
    else src = d + pixel*sd + (ch-ca-cb-cc);
    dst[i] = *src;
}

typedef unsigned short pixel;
extern "C" __global__ void gather(const long long *ids, pixel *dst,
        const pixel *a, const pixel *b, const pixel *c, const pixel *d,
        const pixel *e, const pixel *f, const pixel *g, const pixel *h,
        int n, int box, int width, int end0, int end1, int end2) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    int row = ids[i / width], ch = i % width;
    if (row < 0) { dst[i] = 0; return; }
    bool cls = ch >= box;
    const pixel *src;
    if (row < end0) src = cls ? e : a;
    else if (row < end1) { src = cls ? f : b; row -= end0; }
    else if (row < end2) { src = cls ? g : c; row -= end1; }
    else { src = cls ? h : d; row -= end2; }
    dst[i] = src[cls ? row * (width - box) + ch - box : row * box + ch];
}

__device__ int mix(int a, int b, int fraction) {
    return a + (((b - a) * fraction + 32768) >> 16);
}

extern "C" __global__ void compact(const unsigned char *src, unsigned short *dst,
        int n, int width, int rows, int stride, int swap) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    int row = i / width, col = i % width;
    int start = (row*rows*width + col)*rows*4;
    #pragma unroll
    for (int k = 0; k < 3; ++k) {
        int a = start + (swap ? 2-k : k), v = src[a];
        if (rows == 2) {
            int b = a + width*8;
            int top = (v + src[a+3] + 1) >> 1, bot = (src[b] + src[b+3] + 1) >> 1;
            v = (top + bot + 1) >> 1;
        }
        dst[row*stride + col*3 + k] = as_half(v * (1.f / 255.f));
    }
}

extern "C" __global__ void resize(const unsigned char *src, unsigned short *dst,
        const long long *a, const long long *b, const int *frac,
        const long long *y, const long long *z, const int *t,
        int n, int width, int pitch, int stride, int swap) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    int row = i / width, col = i % width;
    int x = swap ? col + 2 - 2 * (col % 3) : col;
    int u = y[row] * pitch, v = z[row] * pitch;
    int top = mix(src[u+a[x]], src[u+b[x]], frac[x]);
    int bot = mix(src[v+a[x]], src[v+b[x]], frac[x]);
    float pixel = mix(top, bot, t[row]) * (1.f / 255.f);
    dst[row * stride + col] = as_half(pixel);
}
"""


def _check(result):
    if int(result[0]):
        raise RuntimeError(str(result[0]))
    if len(result) > 1:
        return result[1]


@cache
def _module(device):
    from cuda.bindings import driver, nvrtc

    major, minor = torch.cuda.get_device_capability(device)
    program = _check(nvrtc.nvrtcCreateProgram(_SOURCE, b"activate.cu", 0, [], []))
    try:
        arch = f"-arch=sm_{major}{minor}".encode()
        _check(nvrtc.nvrtcCompileProgram(program, 1, [arch]))
        binary = bytearray(_check(nvrtc.nvrtcGetCUBINSize(program)))
        _check(nvrtc.nvrtcGetCUBIN(program, binary))
    finally:
        nvrtc.nvrtcDestroyProgram(program)
    return _check(driver.cuModuleLoadData(binary))


@cache
def _launcher(device, name):
    from cuda.bindings import driver

    function = _check(driver.cuModuleGetFunction(_module(device), name))

    def launch(tensors, n, *params):
        stream = torch.cuda.current_stream(device).cuda_stream
        args = (*[t.data_ptr() for t in tensors], n, *params)
        types = (c.c_void_p,) * len(tensors) + (c.c_int,) * (1 + len(params))
        _check(
            driver.cuLaunchKernel(
                function, (n + 255) // 256, 1, 1, 256, 1, 1, 0, stream, (args, types), 0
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
        return lambda x, b: lookup((x, b, table), x.numel() // 2, b.numel() // 2)

    def activate(x, b):
        # Wide loads save address arithmetic but leave small layers with too few warps.
        n, c = x.numel(), b.numel()
        k = 2
        if n >= 98304 and c % 8 == 0 and x.data_ptr() % 16 == b.data_ptr() % 16 == 0:
            k = 8 if n >= 393216 else 4
        width = c // k
        direct[k]((x, b), n // k, width, (2**31 - 1) // width)

    return activate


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


def _pool(x, kernel, stride, padding):
    if stride != [1, 1] or (kernel, padding) not in (([1, 5], [0, 2]), ([5, 1], [2, 0])):
        return None
    if not _packed(x) or not x.is_contiguous(memory_format=torch.channels_last):
        return None
    if torch.cuda.get_device_capability(x.device)[0] < 8:
        return None
    dim = 3 if kernel[1] == 5 else 2
    out = torch.empty_like(x)
    _launcher(x.get_device(), b"pool5")((x, out), x.numel() // 2, x.size(dim), x.stride(dim) // 2)
    return out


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
    if func is _POOL and len(args) == 4:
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


class _Fuse(TorchDispatchMode):
    def __init__(self, pairs, launch):
        super().__init__()
        self.pairs, self.launch = pairs, launch
        self.pending = None
        self.used = False

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        if self.pending:
            x, bias = self.pending
            self.pending = None
            if func is not _SILU or args[0] is not x:
                raise RuntimeError("Unexpected operation after convolution")
            self.launch(x, bias)
            self.used = True
            return x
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
    mode = _Fuse(profile.pairs, _kernel(image.get_device()) if profile.pairs else None)
    with mode:
        outputs = model(image)
    if not mode.used or mode.pending or not matches(outputs):
        return None
    return mode
