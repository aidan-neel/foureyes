"""NumPy interface to the yolovfast batch-one Core ML engine."""

from operator import index as integer_index
from pathlib import Path
from time import perf_counter_ns

import numpy as np

from ._decode import decode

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


class Detector:
    """Use one detector per thread. With copy=False, results expire on the next call."""

    _ctx = None

    def __init__(
        self,
        model_path=None,
        conf=0.25,
        iou=0.45,
        max_det=None,
        *,
        fast=True,
        backings=True,
        exact_resize=True,
    ):
        if not (0 <= conf <= 1 and 0 <= iou <= 1):
            raise ValueError("conf and iou must be in [0, 1]")
        model = _MODEL if model_path is None else Path(model_path).expanduser().resolve()
        if not model.is_dir():
            raise FileNotFoundError(model)
        from . import _objc
        from ._image import Letterbox

        self._objc = _objc
        self._ctx = _objc.Model(model, COCO_NAMES, fast, backings)
        self.meta = meta = self._ctx.meta
        self.names = tuple(meta["names"])
        self.imgsz, self.nc, self.end2end = meta["imgsz"], meta["nc"], meta["end2end"]
        total = sum(side**2 for side in meta["grid_sizes"])
        capacity = min(300, total) if max_det is None else integer_index(max_det)
        if not 1 <= capacity <= total:
            self.close()
            raise ValueError(f"max_det must be in [1, {total}]")
        self._params = dict(
            imgsz=self.imgsz,
            strides=tuple(meta["strides"]),
            reg_max=meta["reg_max"],
            end2end=self.end2end,
            agnostic_nms=meta["agnostic_nms"],
        )
        self._letterbox = Letterbox(self._ctx, exact_resize)
        self._conf, self._iou = float(conf), float(iou)
        self._out = np.empty((capacity, 6), np.float32)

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
        pool = self._objc.push()
        try:
            start = perf_counter_ns()
            self._letterbox(arr, bgr)
            mid = perf_counter_ns()
            heads = self._ctx.forward()
            end = perf_counter_ns()
            result = decode(heads, self._conf, self._iou, self._out, w, h, **self._params)
            self._ms = ((mid - start) / 1e6, (end - mid) / 1e6, (perf_counter_ns() - end) / 1e6)
            return result.copy() if copy else result
        finally:
            self._objc.pop(pool)

    def close(self):
        if self._ctx:
            self._ctx.close()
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
        stages = np.empty((iters, 3))
        for i in range(iters):
            start = perf_counter_ns()
            detect(frame)
            times[i] = (perf_counter_ns() - start) / 1e6
            stages[i] = self._ms
        p50, p95 = np.percentile(times, (50, 95))
        fps = 1000 / times.mean()
        print(f"{fps:.3f} FPS | p50 {p50:.4f} ms | p95 {p95:.4f} ms")
        return {
            "fps": float(fps),
            "p50_ms": float(p50),
            "p95_ms": float(p95),
            "stage_p50_ms": dict(
                zip(
                    ("letterbox", "forward", "post"),
                    np.median(stages, axis=0).tolist(),
                    strict=True,
                )
            ),
        }


YOLO = Detector
