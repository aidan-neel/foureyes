"""Synchronous Apple Silicon FourSpeed ABI. Build with native_metal/build.sh."""

import ctypes as ct
import json
import os
import weakref
from pathlib import Path

import numpy as np

BUILD = Path(__file__).parent / "native_metal/build"
IR = Path("runs/fourspeed/fourspeed_ir_v2.json")


def _library():
    lib = ct.CDLL(str(BUILD / "fourspeed_metal.dylib"))
    ptr, integer, real, string = ct.c_void_p, ct.c_int, ct.c_float, ct.c_char_p
    post = [ptr, integer, integer, real, real, integer, integer, ptr]
    for name, result, args in [
        ("create", ptr, [string]),
        ("destroy", None, [ptr]),
        ("last_error", string, []),
        ("prepare_ex", integer, [ptr, string, integer, integer, integer, integer, ptr, integer]),
        ("stage", integer, [ptr, integer, integer, integer]),
        ("profile", integer, [ptr, ptr, ptr]),
        ("buffer", ptr, [ptr, integer]),
        ("run_fp16", integer, [ptr, ptr]),
        ("run_static", integer, [ptr]),
        ("letterbox", integer, [ptr, ptr, integer, integer]),
        ("post", integer, [ptr, *post]),
        ("run_e2e_rgb", integer, [ptr, *post, ptr]),
        ("memory_stats", integer, [ptr, ptr]),
    ]:
        fn = getattr(lib, "fs_metal_" + name)
        fn.restype, fn.argtypes = result, args
    return lib


def _data(x, dtype, shape):
    if x.dtype != dtype or x.shape != shape or not x.flags.c_contiguous:
        raise ValueError(f"Expected contiguous {dtype} {shape}")
    return x.ctypes.data


class MetalEngine:
    """Single-threaded. Copy borrowed arrays before reuse or closing the engine."""

    def __init__(
        self,
        manifest=IR,
        batch=1,
        nhwc=False,
        optimization=-1,
        *,
        raw_heads=False,
        neon=False,
        promote=(),
        tap=0,
    ):
        if neon and (not raw_heads or nhwc):
            raise ValueError("NEON requires NCHW raw heads")
        self.neon = neon
        self.lib = _library()
        self.ctx = self.lib.fs_metal_create(os.fsencode(BUILD / "fourspeed.metallib"))
        if not self.ctx:
            self._check(-1)
        self._release = weakref.finalize(self, self.lib.fs_metal_destroy, self.ctx)
        try:
            path = os.fsencode(manifest) if manifest is not None else None
            mask = np.zeros(121, np.uint8)
            for index in promote:
                if not 0 < index < 120:
                    raise ValueError("Invalid convolution tensor")
                mask[index] = 1
            self._check(
                self.lib.fs_metal_prepare_ex(
                    self.ctx,
                    path,
                    batch,
                    nhwc,
                    optimization,
                    2 if neon else raw_heads,
                    mask.ctypes.data,
                    tap,
                )
            )
            self.raw_heads = raw_heads
            self.tap = tap
            self.batch = batch
            shape = (batch, 640, 640, 3) if nhwc else (batch, 3, 640, 640)
            self.input = self._view(0, shape, np.float16)
            if neon:
                self.output = tuple(
                    self._view(i + 3, (batch, 64 if i < 3 else 80, s, s), np.float16)
                    for i, s in enumerate((80, 40, 20) * 2)
                )
            elif tap:
                t = json.loads(Path(manifest).read_text())["tensors"][tap]
                self.output = self._view(2, (batch, t["c"], t["h"], t["w"]), np.float16)
            else:
                self.output = self._view(1, (batch, 84, 8400), np.float32)
            self.dets = np.empty((300, 6), np.float32)
            self.ms = np.empty(3, np.float64)
            self.gpu = False
        except BaseException:
            self.close()
            raise

    def _view(self, index, shape, dtype):
        addr = self.lib.fs_metal_buffer(self.ctx, index)
        if not addr:
            raise RuntimeError("Metal buffer unavailable")
        size = int(np.prod(shape)) * np.dtype(dtype).itemsize
        return np.frombuffer((ct.c_byte * size).from_address(addr), dtype).reshape(shape)

    def _check(self, status):
        if status < 0:
            raise RuntimeError(self.lib.fs_metal_last_error().decode())
        return status

    def close(self):
        if self.ctx:
            self._release()
            self.ctx = None

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    def run_fp16(self, x):
        self._check(self.lib.fs_metal_run_fp16(self.ctx, _data(x, np.float16, self.input.shape)))
        return self.output

    def run_static(self):
        self._check(self.lib.fs_metal_run_static(self.ctx))
        return self.output

    def letterbox(self, rgb):
        h, w = rgb.shape[:2]
        self._check(self.lib.fs_metal_letterbox(self.ctx, _data(rgb, np.uint8, (h, w, 3)), w, h))
        return self.input

    def post(self, raw, hw, conf=0.25, iou=0.45):
        h, w = hw
        n = self.lib.fs_metal_post(
            self.ctx,
            _data(raw, np.float32, (1, 84, 8400)),
            w,
            h,
            conf,
            iou,
            len(self.dets),
            self.gpu,
            self.dets.ctypes.data,
        )
        return self.dets[: self._check(n)]

    def run_e2e_rgb(self, rgb, conf=0.25, iou=0.45):
        """NEON exposes raw heads. Metal sparse decode needs run_static for dense output."""
        h, w = rgb.shape[:2]
        n = self.lib.fs_metal_run_e2e_rgb(
            self.ctx,
            _data(rgb, np.uint8, (h, w, 3)),
            w,
            h,
            conf,
            iou,
            len(self.dets),
            self.gpu,
            self.dets.ctypes.data,
            self.ms.ctypes.data,
        )
        return self.dets[: self._check(n)]

    def stage(self, sparse, hw):
        """Profile raw heads or sparse decode separately on the current buffers."""
        h, w = hw
        self._check(self.lib.fs_metal_stage(self.ctx, sparse, w, h))

    def profile(self):
        ms, split = ct.c_double(), ct.c_int()
        self._check(self.lib.fs_metal_profile(self.ctx, ct.byref(ms), ct.byref(split)))
        return ms.value, bool(split.value)

    def memory(self):
        sizes = (ct.c_uint64 * 5)()
        self._check(self.lib.fs_metal_memory_stats(self.ctx, sizes))
        keys = ["device", "ir_weights", "input", "output", "scratch"]
        return {k: v / 1e6 for k, v in zip(keys, sizes, strict=True)}
