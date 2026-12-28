"""Synchronous CoreML ABI. Borrowed outputs are valid until reuse or close."""

import ctypes as ct
import os
import weakref
from pathlib import Path

import numpy as np

BUILD = Path(__file__).parent / "native_metal/build"
ROOT = Path("runs/fourspeed/coreml")
UNITS = ("ALL", "CPU_AND_NE", "CPU_AND_GPU")


def _library():
    lib = ct.CDLL(str(BUILD / "fourspeed_metal.dylib"))
    p, i, s, f = ct.c_void_p, ct.c_int, ct.c_char_p, ct.c_float
    for name, result, args in [
        ("create", p, [s, s, i, i, i]),
        ("destroy", None, [p]),
        ("last_error", s, []),
        ("buffer", p, [p, i]),
        ("run_static", i, [p]),
        ("run_fp16", i, [p, p]),
        ("letterbox", i, [p, p, i, i, i]),
        ("run_e2e_rgb", i, [p, p, i, i, i, f, f, p, p]),
        ("memory_stats", i, [p, p]),
    ]:
        fn = getattr(lib, "fs_coreml_" + name)
        fn.restype, fn.argtypes = result, args
    return lib


class CoreML:
    """Default to the compute policy that passed both sorted500 accuracy gates."""

    def __init__(self, version, units=None, batch=1):
        if version not in (6, 7, 8) or batch not in (1, 8):
            raise ValueError("Expected R6/R7/R8 and B1/B8")
        if units is None:
            units = "ALL" if version == 8 else "CPU_AND_GPU"
        self.batch = batch
        self.metal = False
        self.lib = _library()
        self.path = ROOT / f"yolo11s_r{version}_b{batch}.mlmodelc"
        self.ctx = self.lib.fs_coreml_create(
            os.fsencode(BUILD / "fourspeed.metallib"),
            os.fsencode(self.path),
            batch,
            version >= 7,
            UNITS.index(units),
        )
        if not self.ctx:
            self._check(-1)
        self.release = weakref.finalize(self, self.lib.fs_coreml_destroy, self.ctx)
        self.input = self._view(0, (batch, 3, 640, 640))
        self.output = (
            self._view(1, (batch, 84, 8400), np.float32)
            if version == 6
            else tuple(
                self._view(i + 1, (batch, 64 if i < 3 else 80, s, s))
                for i, s in enumerate((80, 40, 20) * 2)
            )
        )
        self.ms = np.empty(4, np.float64)
        self.dets = np.empty((300, 6), np.float32)

    def _view(self, i, shape, dtype=np.float16):
        addr = self.lib.fs_coreml_buffer(self.ctx, i)
        if not addr:
            raise RuntimeError("Missing CoreML buffer")
        size = int(np.prod(shape)) * np.dtype(dtype).itemsize
        return np.frombuffer((ct.c_byte * size).from_address(addr), dtype).reshape(shape)

    def _check(self, status):
        if status < 0:
            raise RuntimeError(self.lib.fs_coreml_last_error().decode())
        return status

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.release()
        self.ctx = None

    def run_static(self):
        self._check(self.lib.fs_coreml_run_static(self.ctx))
        return self.output

    def run_fp16(self, x):
        if x.shape != self.input.shape or x.dtype != np.float16 or not x.flags.c_contiguous:
            raise ValueError("Expected contiguous FP16 NCHW")
        self._check(self.lib.fs_coreml_run_fp16(self.ctx, x.ctypes.data))
        return self.output

    def _rgb(self, rgb):
        if (
            rgb.ndim != 3
            or rgb.shape[2] != 3
            or rgb.dtype != np.uint8
            or not rgb.flags.c_contiguous
        ):
            raise ValueError("Expected contiguous uint8 RGB")
        return self.ctx, rgb.ctypes.data, rgb.shape[1], rgb.shape[0], self.metal

    def letterbox(self, rgb):
        self._check(self.lib.fs_coreml_letterbox(*self._rgb(rgb)))
        return self.input

    def run_e2e_rgb(self, rgb, conf=0.25, iou=0.45):
        n = self.lib.fs_coreml_run_e2e_rgb(
            *self._rgb(rgb), conf, iou, self.dets.ctypes.data, self.ms.ctypes.data
        )
        return self.dets[: self._check(n)]

    def memory(self):
        buf = (ct.c_uint64 * 3)()
        self._check(self.lib.fs_coreml_memory_stats(self.ctx, buf))
        return {k: v / 1e6 for k, v in zip(("device", "input", "output"), buf, strict=True)}
