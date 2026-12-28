"""FourSpeed R8 for arm64 macOS. Keep this module next to the bundled dylib."""

import ctypes as ct
import os
from pathlib import Path

_ROOT = Path(__file__).resolve().parent

if __name__ == "__main__":
    import sys

    cli = str(_ROOT / "fourspeed_bench")
    os.execv(cli, [cli, *sys.argv[1:]])


def _bind(lib, name, result, *args):
    fn = getattr(lib, name)
    fn.argtypes = args
    fn.restype = result
    return fn


class FourSpeedDetector:
    """Use one detector per thread. The returned arrays own their memory."""

    _ctx = None

    def __init__(self, backend="ane"):
        if backend not in ("ane", "metal"):
            raise ValueError("backend must be 'ane' or 'metal'")
        self._ane = backend == "ane"
        lib = ct.CDLL(str(_ROOT / "fourspeed_metal.dylib"))
        models = _ROOT / "models"
        p, s, i, f = ct.c_void_p, ct.c_char_p, ct.c_int, ct.c_float
        prefix = "fs_coreml_" if self._ane else "fs_metal_"
        self._destroy = _bind(lib, prefix + "destroy", None, p)
        self._error = _bind(lib, prefix + "last_error", s)
        if self._ane:
            create = _bind(lib, prefix + "create", p, s, s, i, i, i)
            self._run = _bind(lib, prefix + "run_e2e_rgb", i, p, p, i, i, i, f, f, p, p)
            path = os.fsencode(models / "yolo11s_r8_ane_b1.mlmodelc")
            self._ctx = create(None, path, 1, 1, 0)
        else:
            create = _bind(lib, prefix + "create", p, s)
            prepare = _bind(lib, prefix + "prepare_ex", i, p, s, i, i, i, i, p, i)
            self._run = _bind(lib, prefix + "run_e2e_rgb", i, p, p, i, i, f, f, i, i, p, p)
            self._ctx = create(None)
            if self._ctx:
                mask = (ct.c_uint8 * 121)()
                for index in (43, 56, 72, 95):
                    mask[index] = 1
                path = os.fsencode(models / "fourspeed_ir_v2.json")
                if prepare(self._ctx, path, 1, 0, 1, 2, mask, 0) < 0:
                    error = self._error()
                    self.close()
                    raise RuntimeError(error.decode())
        if not self._ctx:
            raise RuntimeError(self._error().decode())

    def detect_rgb(self, rgb_u8, conf=0.25, iou=0.45):
        """Return float32 rows [x1, y1, x2, y2, confidence, COCO class ID]."""
        import numpy as np

        if not self._ctx:
            raise RuntimeError("detector is closed")
        if not isinstance(rgb_u8, np.ndarray) or rgb_u8.dtype != np.uint8:
            raise TypeError("expected a uint8 NumPy array")
        if rgb_u8.ndim != 3 or rgb_u8.shape[2] != 3:
            raise ValueError("expected H x W x 3 RGB pixels")
        h, w = rgb_u8.shape[:2]
        if not (0 < h <= 16384 and 0 < w <= 16384):
            raise ValueError("expected dimensions in [1, 16384]")
        if not (0 <= conf <= 1 and 0 <= iou <= 1):
            raise ValueError("conf and iou must be in [0, 1]")
        rgb = np.ascontiguousarray(rgb_u8)
        boxes = np.empty((300, 6), dtype=np.float32)
        ms = (ct.c_double * 4)()
        params = (0, conf, iou) if self._ane else (conf, iou, 300, 0)
        n = self._run(self._ctx, rgb.ctypes.data, w, h, *params, boxes.ctypes.data, ms)
        if n < 0:
            raise RuntimeError(self._error().decode())
        return boxes[:n].copy()

    def close(self):
        if self._ctx:
            self._destroy(self._ctx)
            self._ctx = None

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def __del__(self):
        self.close()
