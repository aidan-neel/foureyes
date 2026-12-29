import hashlib
import json
import os
import platform
import sys
from contextlib import AbstractContextManager, ExitStack
from functools import lru_cache
from inspect import signature
from operator import index
from pathlib import Path
from time import perf_counter

import numpy as np

from . import _coreml

_MODELS = Path(__file__).resolve().parent / "_models"
FILENAME = "yolovfast_meta.json"
_COCO = (
    "person,bicycle,car,motorcycle,airplane,bus,train,truck,boat,traffic light,fire hydrant,"
    "stop sign,parking meter,bench,bird,cat,dog,horse,sheep,cow,elephant,bear,zebra,giraffe,"
    "backpack,umbrella,handbag,tie,suitcase,frisbee,skis,snowboard,sports ball,kite,baseball bat,"
    "baseball glove,skateboard,surfboard,tennis racket,bottle,wine glass,cup,fork,knife,spoon,"
    "bowl,banana,apple,sandwich,orange,broccoli,carrot,hot dog,pizza,donut,cake,chair,couch,"
    "potted plant,bed,dining table,toilet,tv,laptop,mouse,remote,keyboard,cell phone,microwave,"
    "oven,toaster,sink,refrigerator,book,clock,vase,scissors,teddy bear,hair drier,toothbrush"
)
COCO_NAMES = tuple(_COCO.split(","))


def _is_apple_silicon():
    return sys.platform == "darwin" and platform.machine() == "arm64"


def _select_backend(backend, model):
    if backend not in ("auto", "coreml", "cuda", "cpu"):
        raise ValueError(f"Unsupported backend {backend!r}; expected auto, coreml, cuda or cpu")
    if backend != "auto":
        return backend
    if isinstance(model, (str, Path)):
        suffix = Path(model).suffix
        if suffix == ".mlmodelc":
            return "coreml"
        if suffix == ".torch":
            import torch

            return "cuda" if torch.cuda.is_available() else "cpu"
    if _is_apple_silicon():
        return "coreml"
    import torch

    return "cuda" if torch.cuda.is_available() else "cpu"


def metadata(model_name, imgsz, nc, reg_max, strides, names, end2end, agnostic_nms, tanh_modules):
    if any(type(n) is not int or n < 1 for n in (imgsz, nc, reg_max)):
        raise ValueError("Expected positive integer imgsz, nc and reg_max")
    if not all(isinstance(x, list) for x in (strides, names, tanh_modules)):
        raise ValueError("Expected lists of strides, names and tanh_modules")
    if not strides or any(type(s) is not int or s <= 0 or imgsz % s for s in strides):
        raise ValueError("imgsz must be divisible by every detection stride")
    if len(names) != nc or not all(isinstance(n, str) for n in names):
        raise ValueError("Expected one name per class")
    if not isinstance(model_name, str) or not all(type(x) is bool for x in (end2end, agnostic_nms)):
        raise ValueError("Invalid name or head flags")
    if any(type(i) is not int or i < 0 for i in tanh_modules):
        raise ValueError("Invalid tanh_modules")
    return dict(locals(), format_version=2, grid_sizes=[imgsz // s for s in strides])


def load_meta(path, size, shapes):
    file = path / FILENAME
    if file.exists():
        meta = json.loads(file.read_text())
        if not isinstance(meta, dict) or meta.get("format_version") != 2:
            raise ValueError("Expected yolovfast metadata version 2")
        fields = {k: meta.get(k) for k in signature(metadata).parameters}
        if metadata(**fields)["grid_sizes"] != meta.get("grid_sizes"):
            raise ValueError("Invalid grid_sizes")
    else:
        nl = len(shapes) // 3
        if not nl or any(min(shape) <= 0 for shape in shapes):
            raise ValueError("Missing static YOLO output shapes")
        strides = [size // s[-1] for s in shapes[:nl]]
        nc, bins = shapes[nl][1], shapes[0][1] // 4
        names = list(COCO_NAMES) if nc == 80 else list(map(str, range(nc)))
        meta = metadata(path.stem, size, nc, bins, strides, names, bins == 1, False, [])
    channels = (4 * meta["reg_max"], meta["nc"], 1)
    expected = [(1, c, n, n) for c in channels for n in meta["grid_sizes"]]
    if size != meta["imgsz"] or shapes != expected:
        raise ValueError("Model shapes disagree with metadata")
    return meta


def _resolve_model(model, imgsz, backend, cache_dir=None, tanh_modules="auto", end2end=None):
    target = "coreml" if backend == "coreml" else "torch"
    ext = ".mlmodelc" if target == "coreml" else ".torch"
    marker = "coremldata.bin" if target == "coreml" else "model.ts"
    size = 640 if imgsz is None else imgsz
    options = dict(imgsz=size, tanh_modules=tanh_modules, end2end=end2end)
    if isinstance(model, (str, Path)):
        path = Path(model).expanduser()
        if path.is_dir() and (path / ("model" + ext) / marker).is_file():
            return (path / ("model" + ext)).resolve()
        if not path.suffix and path.name and path.parent == Path("."):
            suffixes = ("_ane.mlmodelc", ".mlmodelc") if target == "coreml" else (".torch",)
            for suffix in suffixes:
                bundle = _MODELS / (path.name + suffix)
                if bundle.is_dir():
                    return bundle
            path = path.with_suffix(".pt")
        if path.suffix == ext and path.is_dir():
            return path.resolve()
        if path.suffix != ".pt" or not path.is_file():
            raise FileNotFoundError(f"{model!s} unavailable. Pass a local .pt or {ext} path.")
        model = path.resolve()
        with model.open("rb") as f:
            content = hashlib.file_digest(f, "sha256").hexdigest()[:12]
        name, key = path.stem, hashlib.sha256(content.encode())
    else:
        from .export import fingerprint

        name, key = fingerprint(model, **options)
    # Preserve v1.1 Core ML caches on machines without the conversion dependencies.
    settings = [2, options] if target == "coreml" else [2, target, options]
    key.update(json.dumps(settings, sort_keys=True).encode())
    root = Path(cache_dir or os.getenv("YOLOVFAST_CACHE_DIR", "~/.cache/yolovfast")).expanduser()
    dest = root / f"{name}-{key.hexdigest()[:12]}{ext}"
    if (dest / marker).is_file() and (dest / FILENAME).is_file():
        return dest.resolve()
    from .export import export_weights

    return export_weights(model, dest, target=target, **options).resolve()


@np.errstate(over="ignore")
def _sigmoid(logits):
    return 1 / (1 + np.exp(-logits, dtype=np.float64).astype(np.float32))


def _nms(coords, labels, order, iou, agnostic, limit):
    # Batch the pairwise overlap math but keep greedy suppression in stable score order.
    x, y, right, bottom = coords[order].T
    areas = (right - x) * (bottom - y)
    classes = labels[order]
    selected = []
    blocked = np.zeros(len(order), dtype=bool)
    for start in range(0, len(order), 64):
        indices = np.flatnonzero(~blocked[start : start + 64]) + start
        if not len(indices):
            continue
        rows = indices[:, None]
        dx = np.minimum(right[rows], right) - np.maximum(x[rows], x)
        dy = np.minimum(bottom[rows], bottom) - np.maximum(y[rows], y)
        inter = np.maximum(dx, 0) * np.maximum(dy, 0)
        overlap = inter / np.maximum(areas[rows] + areas - inter, 1e-30) > iou
        if not agnostic:
            overlap &= classes[rows] == classes
        for idx, suppress in zip(indices, overlap, strict=True):
            if not blocked[idx]:
                selected.append(order[idx])
                if len(selected) == limit:
                    return selected
                blocked |= suppress
    return selected


def _select(coords, logits, gate, conf, iou, agnostic, end2end, out):
    if end2end and not agnostic:
        local, labels = np.nonzero(logits > gate)
    else:
        local, labels = np.arange(len(logits)), logits.argmax(axis=1)
    scores = _sigmoid(logits[local, labels])
    order = np.argsort(-scores, kind="stable")
    order = order[scores[order] > conf]
    if not end2end and len(order) > 1 and len(out) > 1:
        order = _nms(coords, labels, order, iou, agnostic, len(out))
    keep = order[: len(out)]
    rows = out[: len(keep)]
    rows[:, :4], rows[:, 4], rows[:, 5] = coords[local[keep]], scores[keep], labels[keep]
    return rows


@lru_cache(maxsize=4)
def _anchors(imgsz, strides):
    levels = []
    for stride in strides:
        side = imgsz // stride
        y, x = np.indices((side, side), dtype=np.float32) + 0.5
        levels.append(np.stack((x, y, x, y, np.full_like(x, stride)), axis=-1).reshape(-1, 5))
    return np.concatenate(levels)


@lru_cache(maxsize=16)
def _geometry(w, h, imgsz):
    limits = np.array([w, h, w, h])
    pad = (imgsz - np.rint(limits * (imgsz / max(w, h)))) * 0.5
    return limits, pad, max(w, h) / imgsz


def _decode_sparse(
    ids, boxes, logits, gate, conf, iou, out, w, h, imgsz, strides, reg_max, end2end, agnostic
):
    anchors = _anchors(imgsz, tuple(strides))[ids]
    if reg_max > 1:
        d = boxes.reshape(-1, 4, reg_max)
        d -= d.max(axis=2, keepdims=True)
        np.exp(d, dtype=np.float64, out=d)
        weighted = d * np.arange(reg_max, dtype=np.float32)
        boxes = weighted.cumsum(2)[:, :, -1] / d.cumsum(2)[:, :, -1]
    boxes[:, :2] *= -1
    coords = (anchors[:, :4] + boxes) * anchors[:, 4:]
    result = _select(coords, logits, gate, conf, iou, agnostic, end2end, out)
    limits, pad, scale = _geometry(w, h, imgsz)
    result[:, :4] = np.clip((result[:, :4] - pad) * scale, 0, limits)
    return result


def _logit(conf):
    if conf == 0:
        return -np.inf
    if conf == 1:
        return np.inf
    return np.log(conf / (1 - conf))


def decode(heads, conf, iou, out, w, h, **meta):
    imgsz, strides = meta.get("imgsz", 640), meta.get("strides", (8, 16, 32))
    reg_max, end2end = meta.get("reg_max", 16), meta.get("end2end", False)
    agnostic = meta.get("agnostic_nms", False)
    gate = _logit(conf)
    nl = len(strides)
    maxima = np.concatenate([m[0] for m in heads[2 * nl :]], axis=None, dtype=np.float32)
    ids = np.flatnonzero(maxima > gate)
    if not len(ids):
        return out[:0]
    sorted_ids = ids
    if end2end:
        ids = ids[np.argsort(-_sigmoid(maxima[ids]), kind="stable")[: len(out)]]
        by_level = ids.argsort()
        sorted_ids = ids[by_level]
        out = out[: len(maxima)]
    boxes = np.empty((len(ids), len(heads[0])), np.float32)
    logits = np.empty((len(ids), len(heads[nl])), np.float32)
    start = lo = 0
    for i, stride in enumerate(strides):
        side = imgsz // stride
        hi = sorted_ids.searchsorted(start + side**2)
        if hi > lo:
            rows = by_level[lo:hi] if end2end else slice(lo, hi)
            y, x = divmod(sorted_ids[lo:hi] - start, side)
            boxes[rows] = heads[i][:, y, x].T
            logits[rows] = heads[i + nl][:, y, x].T
        lo = hi
        start += side**2
    return _decode_sparse(
        ids, boxes, logits, gate, conf, iou, out, w, h, imgsz, strides, reg_max, end2end, agnostic
    )


class Detector(AbstractContextManager):
    def __init__(
        self,
        model=None,
        conf=0.25,
        iou=0.45,
        max_det=None,
        *,
        imgsz=None,
        backend="auto",
        **options,
    ):
        self._ctx = None
        fast, backings = options.pop("fast", True), options.pop("backings", True)
        exact = options.pop("exact_resize", True)
        if not (0 <= conf <= 1 and 0 <= iou <= 1):
            raise ValueError("conf and iou must be in [0, 1]")
        self._conf, self._iou = float(conf), float(iou)
        self._gate = _logit(self._conf)
        self.backend = _select_backend(backend, model)
        if model is None:
            default = "yolo11s_ane.mlmodelc" if self.backend == "coreml" else "yolo11s.torch"
            model = options.pop("model_path", None) or _MODELS / default
        path = _resolve_model(model, imgsz, self.backend, **options)
        if self.backend == "coreml":
            self._ctx = _coreml.Model(path, fast, backings, load_meta)
            self._letterbox = _coreml.Letterbox(self._ctx.meta["imgsz"], exact)
        else:
            from . import _torch

            self._ctx = _torch.Model(path, fast, load_meta, device=self.backend, gate=self._gate)
            self._letterbox = _torch.Letterbox(self._ctx.meta["imgsz"], exact, device=self.backend)
        self.meta = meta = self._ctx.meta
        keys = ("imgsz", "strides", "reg_max", "end2end", "agnostic_nms")
        self._params = {k: meta[k] for k in keys}
        self.names, self.imgsz = tuple(meta["names"]), meta["imgsz"]
        self.nc, self.end2end = meta["nc"], meta["end2end"]
        if imgsz is not None and imgsz != self.imgsz:
            self.close()
            raise ValueError(f"imgsz={imgsz} disagrees with compiled size {self.imgsz}")
        total = sum(side**2 for side in meta["grid_sizes"])
        capacity = min(300, total) if max_det is None else index(max_det)
        if not 1 <= capacity <= total:
            self.close()
            raise ValueError(f"max_det must be in [1, {total}]")
        self._out = np.empty((capacity, 6), np.float32)

    def detect_bgr(self, bgr_u8, *, copy=True):
        return self._detect(bgr_u8, True, copy)

    def detect_rgb(self, rgb_u8, *, copy=True):
        return self._detect(rgb_u8, False, copy)

    @staticmethod
    def _frame(arr):
        if not isinstance(arr, np.ndarray) or arr.dtype != np.uint8:
            raise TypeError("expected a uint8 NumPy array")
        if arr.ndim != 3 or arr.shape[2] != 3:
            raise ValueError("expected H x W x 3 pixels")
        h, w, _ = arr.shape
        if not (0 < h <= 16384 and 0 < w <= 16384):
            raise ValueError("expected dimensions in [1, 16384]")
        return np.ascontiguousarray(arr)

    def _decode_cuda(self, ids, rows, w, h):
        if not len(ids):
            return self._out[:0]
        split = 4 * self.meta["reg_max"]
        if self.end2end:
            scores = _sigmoid(rows[:, split:].max(axis=1))
            order = np.argsort(-scores, kind="stable")[: len(self._out)]
            ids, rows = ids[order], rows[order]
        return _decode_sparse(
            ids,
            rows[:, :split],
            rows[:, split:],
            self._gate,
            self._conf,
            self._iou,
            self._out,
            w,
            h,
            self.imgsz,
            self._params["strides"],
            self._params["reg_max"],
            self.end2end,
            self._params["agnostic_nms"],
        )

    def _decode_dense(self, heads, w, h):
        return decode(heads, self._conf, self._iou, self._out, w, h, **self._params)

    def detect_many(self, frames, *, bgr=False):
        """Return independent detections in input order for a finite sequence of frames."""
        if not self._ctx:
            raise RuntimeError("detector is closed")
        if self.backend == "coreml":
            return self._ctx.pipeline(
                map(self._frame, frames), self._letterbox, bgr, self._decode_dense
            )
        if self.backend == "cpu" and self._ctx.can_pair():
            return self._ctx.cpu_pairs(
                map(self._frame, frames), self._letterbox, bgr, self._decode_dense
            )
        if self._ctx._ids is None:
            return [self._detect(frame, bgr, True) for frame in frames]
        return self._ctx.pipeline(map(self._frame, frames), self._letterbox, bgr, self._decode_cuda)

    def _detect(self, arr, bgr, copy):
        if not self._ctx:
            raise RuntimeError("detector is closed")
        arr = self._frame(arr)
        h, w = arr.shape[:2]
        with ExitStack() as pool:
            if self.backend == "coreml":
                pool.callback(_coreml.pop, _coreml.push())
            start = perf_counter()
            self._letterbox(self._ctx, arr, bgr)
            mid = perf_counter()
            if self.backend == "cuda":
                ids, rows = self._ctx.extract_sparse()
                end = perf_counter()
                result = self._decode_cuda(ids, rows, w, h)
            else:
                heads = self._ctx.forward()
                end = perf_counter()
                result = self._decode_dense(heads, w, h)
            self._ms = (mid - start, end - mid, perf_counter() - end)
            return result.copy() if copy else result

    __call__ = detect_rgb

    def close(self, *_):
        if self._ctx:
            self._ctx.resources.close()
            self._ctx = None

    __exit__ = __del__ = close

    def benchmark(self, img_rgb=None, iters=100, warmup=20, *, bgr=False):
        if iters < 1 or warmup < 0:
            raise ValueError("Expected positive iters and nonnegative warmup")
        frame = np.zeros((480, 640, 3), dtype=np.uint8) if img_rgb is None else img_rgb
        detect = self.detect_bgr if bgr else self.detect_rgb
        for _ in range(warmup):
            detect(frame)
        samples = np.empty((iters, 4))
        for sample in samples:
            start = perf_counter()
            detect(frame)
            sample[:] = perf_counter() - start, *self._ms
        times, *stages = (samples * 1000).T
        p50, p95 = np.percentile(times, (50, 95)).tolist()
        fps = float(1000 / times.mean())
        print(f"{fps:.3f} FPS | p50 {p50:.4f} ms | p95 {p95:.4f} ms")
        keys = ("letterbox", "forward", "post")
        medians = dict(zip(keys, np.median(stages, axis=1).tolist(), strict=True))
        return dict(fps=fps, p50_ms=p50, p95_ms=p95, stage_p50_ms=medians)


YOLO = Detector


def speedup(
    model=None, *, conf=0.25, iou=0.45, max_det=None, imgsz=None, backend="auto", **options
) -> Detector:
    return Detector(model, conf, iou, max_det, imgsz=imgsz, backend=backend, **options)
