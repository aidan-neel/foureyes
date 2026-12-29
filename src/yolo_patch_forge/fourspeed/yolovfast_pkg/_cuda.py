"""Optional specializations for static FP16 CUDA graphs. No native build step."""

import ctypes as c
from contextlib import ExitStack
from functools import cache

import torch
from torch.utils._python_dispatch import TorchDispatchMode

_CONV = torch.ops.aten._convolution.default
_SILU = torch.ops.aten.silu_.default

# The add rounds to half before SiLU. Index PyTorch's own FP16 results by bit
# pattern so even borderline scores get exactly the same activation.
_SOURCE = b"""
extern "C" __global__ void activate(unsigned *x, const unsigned *bias,
                                    const unsigned short *table, int n, int c) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    unsigned val;
    asm("add.rn.f16x2 %0, %1, %2;" : "=r"(val) : "r"(x[i]), "r"(bias[i%c]));
    x[i] = (unsigned(table[val >> 16]) << 16) | table[val & 65535];
}

__device__ int mix(int a, int b, int fraction) {
    return a + (((b - a) * fraction + 32768) >> 16);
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
    unsigned short value;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(value) : "f"(pixel));
    dst[row * stride + col] = value;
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
    launch = _launcher(device, b"activate")
    bits = torch.arange(65536, device=device, dtype=torch.int32).short()
    table = torch.nn.functional.silu(bits.view(torch.float16))
    return lambda x, b: launch((x, b, table), x.numel() // 2, b.numel() // 2)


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

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        if self.pending:
            x, bias = self.pending
            self.pending = None
            if func is not _SILU or args[0] is not x:
                raise RuntimeError("Unexpected operation after convolution")
            self.launch(x, bias)
            return x
        if func is _CONV and args[1] in self.pairs:
            x, weight, bias, *rest = args
            out = func(x, weight, None, *rest)
            if not out.is_contiguous(memory_format=torch.channels_last) or out.data_ptr() % 4:
                raise RuntimeError("Expected channels-last activation")
            self.pending = out, bias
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
    if not profile.pairs:
        return None
    mode = _Fuse(profile.pairs, _kernel(image.get_device()))
    with mode:
        outputs = model(image)
    if mode.pending or not matches(outputs):
        return None
    return mode
