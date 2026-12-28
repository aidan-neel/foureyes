"""NumPy interface to the FourSpeed R8 batch-one Core ML engine."""

import ctypes as ct
import os
from operator import index as integer_index
from pathlib import Path
from time import perf_counter_ns

import numpy as np

_ROOT = Path(__file__).resolve().parent
_MODEL = _ROOT / "_models" / "yolo11s_ane.mlmodelc"

COCO_NAMES = (
    "person",
    "bicycle",
    "car",
    "motorcycle",
    "airplane",
    "bus",
    "train",
    "truck",
    "boat",
    "traffic light",
    "fire hydrant",
    "stop sign",
    "parking meter",
    "bench",
    "bird",
    "cat",
    "dog",
    "horse",
    "sheep",
    "cow",
    "elephant",
    "bear",
    "zebra",
    "giraffe",
    "backpack",
    "umbrella",
    "handbag",
    "tie",
    "suitcase",
    "frisbee",
    "skis",
    "snowboard",
    "sports ball",
    "kite",
    "baseball bat",
    "baseball glove",
    "skateboard",
    "surfboard",
    "tennis racket",
    "bottle",
    "wine glass",
    "cup",
    "fork",
    "knife",
    "spoon",
    "bowl",
    "banana",
    "apple",
    "sandwich",
    "orange",
    "broccoli",
    "carrot",
    "hot dog",
    "pizza",
    "donut",
    "cake",
    "chair",
    "couch",
    "potted plant",
    "bed",
    "dining table",
    "toilet",
    "tv",
    "laptop",
    "mouse",
    "remote",
    "keyboard",
    "cell phone",
    "microwave",
    "oven",
    "toaster",
    "sink",
    "refrigerator",
    "book",
    "clock",
    "vase",
    "scissors",
    "teddy bear",
    "hair drier",
    "toothbrush",
)


def _bind(lib, name, result, *args):
    fn = getattr(lib, name)
    fn.argtypes = args
    fn.restype = result
    return fn


class Detector:
    """Use one detector per thread. With copy=False, results expire on the next call."""

    _ctx = None

    def __init__(self, model_path=None, conf=0.25, iou=0.45, max_det=300):
        if not (0 <= conf <= 1 and 0 <= iou <= 1):
            raise ValueError("conf and iou must be in [0, 1]")
        capacity = integer_index(max_det)
        if not 1 <= capacity <= 8400:
            raise ValueError("max_det must be in [1, 8400]")
        model = _MODEL if model_path is None else Path(model_path).expanduser().resolve()
        if not model.is_dir():
            raise FileNotFoundError(model)
        lib = ct.CDLL(str(_ROOT / "_bin" / "fourspeed_metal.dylib"))
        p, s, i, f = ct.c_void_p, ct.c_char_p, ct.c_int, ct.c_float
        self._destroy = _bind(lib, "fs_coreml_destroy", None, p)
        self._error = _bind(lib, "fs_coreml_last_error", s)
        self._run = _bind(lib, "fs_coreml_detect", i, p, p, i, i, i, f, f, i, p, p)
        self._ms = (ct.c_double * 4)()
        self._conf, self._iou = float(conf), float(iou)
        self._capacity = capacity
        self._out = np.empty((capacity, 6), dtype=np.float32)
        self._out_ptr = self._out.ctypes.data
        create = _bind(lib, "fs_coreml_create", p, s, s, i, i, i)
        self._ctx = create(None, os.fsencode(model), 1, 1, 0)
        if not self._ctx:
            raise RuntimeError(self._error().decode())

    def detect_rgb(self, rgb_u8, *, copy=True):
        """Return float32 pixel rows [x1, y1, x2, y2, confidence, class ID]."""
        return self._detect(rgb_u8, False, copy)

    __call__ = detect_rgb

    def detect_bgr(self, bgr_u8, *, copy=True):
        """Detect directly on packed OpenCV frames without converting to RGB."""
        return self._detect(bgr_u8, True, copy)

    def _detect(self, arr, bgr, copy):
        if not self._ctx:
            raise RuntimeError("detector is closed")
        if not isinstance(arr, np.ndarray) or arr.dtype != np.uint8:
            raise TypeError("expected a uint8 NumPy array")
        shape = arr.shape
        if arr.ndim != 3 or shape[2] != 3:
            raise ValueError("expected H x W x 3 pixels")
        h, w, _ = shape
        if not (0 < h <= 16384 and 0 < w <= 16384):
            raise ValueError("expected dimensions in [1, 16384]")
        if not arr.flags.c_contiguous:
            arr = np.ascontiguousarray(arr)
        n = self._run(
            self._ctx,
            arr.ctypes.data,
            w,
            h,
            bgr,
            self._conf,
            self._iou,
            self._capacity,
            self._out_ptr,
            self._ms,
        )
        if n < 0:
            raise RuntimeError(self._error().decode())
        result = self._out[:n]
        return result.copy() if copy else result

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

    def benchmark(self, img_rgb=None, iters=100, warmup=20, *, bgr=False):
        """Print and return end-to-end timings, including the default output copy."""
        if iters < 1 or warmup < 0:
            raise ValueError("Expected positive iters and nonnegative warmup")
        frame = np.zeros((480, 640, 3), dtype=np.uint8) if img_rgb is None else img_rgb
        detect = self.detect_bgr if bgr else self.detect_rgb
        for _ in range(warmup):
            detect(frame)
        times = np.empty(iters)
        for i in range(iters):
            start = perf_counter_ns()
            detect(frame)
            times[i] = (perf_counter_ns() - start) / 1e6
        p50, p95 = np.percentile(times, (50, 95))
        fps = 1000 / times.mean()
        print(f"{fps:.3f} FPS | p50 {p50:.4f} ms | p95 {p95:.4f} ms")
        return {"fps": float(fps), "p50_ms": float(p50), "p95_ms": float(p95)}


YOLO = Detector
