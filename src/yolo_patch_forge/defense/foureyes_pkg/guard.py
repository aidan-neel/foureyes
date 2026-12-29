"""A synchronous, single-stream Foureyes detector."""

import json
import platform
import sys
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import numpy as np

from . import _ops as ops


def _select_backend(backend, root):
    if backend not in ("auto", "coreml", "cuda", "cpu"):
        raise ValueError(f"Unsupported backend {backend!r}; expected auto, coreml, cuda or cpu")
    if backend != "auto":
        return backend
    is_mac_arm = sys.platform == "darwin" and platform.machine() == "arm64"
    if is_mac_arm and (root / "primary.mlmodelc").is_dir():
        return "coreml"
    if (root / "primary.ts").is_file():
        import torch

        return "cuda" if torch.cuda.is_available() else "cpu"
    return "coreml"


@dataclass
class ScanResult:
    flagged: bool
    score: float
    threshold: float
    boxes: np.ndarray
    mask: np.ndarray
    prob_map: np.ndarray
    model_ms: float
    stage: str


def _metadata(root):
    meta = json.loads((root / "foureyes_meta.json").read_text())
    names = [stage["name"] for stage in meta["stages"]]
    if names not in (["primary"], ["primary", "secondary"]) or len(names) != len(meta["weights"]):
        raise ValueError("Expected one primary and optionally one secondary")
    if not np.isfinite([meta["thr_at_5"], meta["thr_at_1"]]).all():
        raise ValueError("Invalid thresholds")
    return meta


def _predict(model):
    outputs = model.forward()
    grid = outputs["logits_s4" if "logits_s4" in outputs else "logits"][0, 0]
    if not np.isfinite(grid).all():
        raise FloatingPointError("Nonfinite Core ML logits")
    size = model.inputs["rgb"].shape[-1]
    return ops.resize_bilinear(grid, size, size)


class Guard:
    def __init__(
        self,
        model_dir=None,
        gate="recall",
        *,
        roi=True,
        stabilize=False,
        fast=True,
        backend="auto",
    ):
        if gate not in ("recall", "strict"):
            raise ValueError("gate must be recall or strict")
        root = Path(model_dir) if model_dir else Path(__file__).with_name("_models")
        self.meta = meta = _metadata(root)
        self.model_name = meta.get("model") or meta.get("label")
        self.gate = gate
        self.threshold = meta["thr_at_5" if gate == "recall" else "thr_at_1"]
        self.roi = meta["roi"] if roi else None
        self.backend = _select_backend(backend, root)
        self.lookup = None
        if "normalization" in meta:
            mean, std = np.array(meta["normalization"], np.float16)
            pixels = np.arange(256, dtype=np.float16)[:, None] / 255
            self.lookup = (pixels - mean) / std
        gpu = self.lookup is not None and meta["compression"] == "fp16"
        self.tracker = None
        if stabilize:
            from .stabilizer import Stabilizer

            self.tracker = Stabilizer()
        self.models = {}
        try:
            if self.backend == "coreml":
                from ._coreml import Model

                for index, stage in enumerate(meta["stages"]):
                    path = root / (stage["name"] + ".mlmodelc")
                    shared = self.models.get((0, "full"))
                    self.models[index, "full"] = Model(path, "full", fast, shared, gpu=gpu)
                    if self.roi:
                        self.models[index, "roi"] = Model(path, "roi", fast)
            else:
                from ._torch import Model, load_module

                size = meta["input_size"]
                roi_size = self.roi["roi_input_size"] if self.roi else 320
                multi = len(meta["stages"]) > 1
                out_key = "logits" if self.lookup is not None else "logits_s4"
                for index, stage in enumerate(meta["stages"]):
                    module = load_module(root / (stage["name"] + ".ts"), self.backend, fast=fast)
                    shared = self.models.get((0, "full"))
                    self.models[index, "full"] = Model(
                        module,
                        "full",
                        size,
                        device=self.backend,
                        fast=fast,
                        shared=shared,
                        output_key=out_key,
                        shares_evidence=(index == 0 and multi),
                    )
                    if self.roi:
                        self.models[index, "roi"] = Model(
                            module,
                            "roi",
                            roi_size,
                            device=self.backend,
                            fast=fast,
                            output_key=out_key,
                        )
        except BaseException:
            self.close()
            raise

    def _stage(self, index, canvas):
        full = self.models[index, "full"]
        if not index:
            size = self.meta["input_size"]
            if self.lookup is None:
                feed = ops.resize_bilinear(canvas, size, size) * np.float32(1 / 255)
            else:
                pixels = np.rint(ops._area(canvas, size, size)).astype(np.uint8)
                feed = self.lookup[pixels, np.arange(3)]
            full.inputs["rgb"][0] = feed.transpose(2, 0, 1)
        logits = ops.resize_bilinear(_predict(full), 640, 640)
        config = self.roi
        if (
            not config
            or logits.max() <= ops.logit(config["trigger_prob"])
            or ops.pool12_score(logits) >= config["skip_above_logit"]
        ):
            return logits, False
        windows = ops.roi_proposals(
            logits, config["trigger_prob"], config["max_rois"], config["crop_size"]
        )
        zoom = self.models[index, "roi"]
        side = config["roi_input_size"]
        for top, left, size in windows:
            crop = canvas[top : top + size, left : left + size]
            feed = ops.resize_bilinear(crop, side, side)
            zoom.inputs["rgb"][0] = feed.transpose(2, 0, 1) * np.float32(1 / 255)
            ops.blend_roi(logits, _predict(zoom), (top, left, size), config["blend_alpha"])
        return logits, bool(windows)

    def _infer(self, canvas):
        primary, zoomed = self._stage(0, canvas)
        score = ops.pool12_score(primary)
        if len(self.meta["stages"]) == 1:
            return primary, score, "single"
        low, high = self.meta["cascade_gray_zone"]
        if (low is not None and score < low) or (high is not None and score >= high):
            return primary, score, "primary"
        secondary, refined = self._stage(1, canvas)
        fused = ops.fuse_logits(primary, secondary, self.meta["weights"], self.meta["fusion_mode"])
        logits = ops.apply_cascade_fade(
            primary, fused, score, high, self.meta["cascade_fade_width"]
        )
        return logits, ops.pool12_score(logits), "cascade+roi" if zoomed or refined else "cascade"

    def scan(self, rgb_u8, *, source_seq=None, capture_ms=None):
        if not self.models:
            raise RuntimeError("Guard is closed")
        canvas, (left, top, width, height) = ops.letterbox_rgb(rgb_u8)
        start = perf_counter()
        logits, score, stage = self._infer(canvas)
        prob = ops.sigmoid(logits[top : top + height, left : left + width])
        model_ms = (perf_counter() - start) * 1000
        threshold = self.meta["flagged_pixel_threshold"]
        flagged = score >= self.threshold
        radius = self.meta["dilation_px"]
        mask = prob >= threshold if flagged else np.zeros_like(prob, bool)
        if self.tracker:
            frame = self.tracker.update(
                prob,
                score,
                thr_5=self.meta["thr_at_5"],
                thr_1=self.meta["thr_at_1"],
                gate=self.gate,
                pixel_threshold=threshold,
                source_seq=source_seq,
                capture_ms=capture_ms,
            )
            flagged, mask, prob = frame.flagged, frame.mask, frame.prob_map
            radius += frame.extra_dilation_px
        original_h, original_w = rgb_u8.shape[:2]
        prob = ops.resize_bilinear(prob, original_h, original_w)
        boxes = np.empty((0, 7), np.float32)
        if flagged:
            mask = ops.dilate_ellipse(mask, radius)
            if mask.shape != prob.shape:
                rows = np.arange(original_h) * height // original_h
                cols = np.arange(original_w) * width // original_w
                mask = mask[rows[:, None], cols]
            boxes = ops.extract_boxes(mask, prob)
        else:
            mask = np.zeros_like(prob, bool)
        return ScanResult(flagged, score, self.threshold, boxes, mask, prob, model_ms, stage)

    __call__ = scan

    def scan_bgr(self, bgr_u8, **kwargs):
        return self.scan(bgr_u8[..., ::-1], **kwargs)

    def mitigate(self, rgb_u8, result, mode="gray"):
        return ops.mitigate(rgb_u8, result.mask, mode, self.meta["dilation_px"])

    def benchmark(self, img_rgb=None, iters=100, warmup=20):
        image = np.full((640, 640, 3), 114, np.uint8) if img_rgb is None else img_rgb
        for _ in range(warmup):
            self.scan(image)
        times = []
        for _ in range(iters):
            start = perf_counter()
            result = self.scan(image)
            times.append(((perf_counter() - start) * 1000, result.model_ms))
        median, model = np.median(times, axis=0)
        report = dict(
            p50_ms=float(median),
            p95_ms=float(np.percentile(times, 95, axis=0)[0]),
            model_ms=float(model),
            fps=float(1000 / median),
        )
        print(report)
        return report

    def close(self):
        while self.models:
            self.models.popitem()[1].close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
