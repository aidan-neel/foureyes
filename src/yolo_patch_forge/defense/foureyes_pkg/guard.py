"""A synchronous, single-stream Foureyes detector."""

import json
import os
import platform
import sys
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import numpy as np

from . import _ops as ops


def _parse_units_env():
    spec = os.getenv("FOUREYES_UNITS", "").strip()
    out = {}
    for item in spec.split(","):
        if "=" in item:
            key, val = item.split("=", 1)
            out[key.strip()] = val.strip()
    return out


def _select_backend(backend, root):
    if backend not in ("auto", "coreml", "cuda", "cpu"):
        raise ValueError(f"Unsupported backend {backend!r}; expected auto, coreml, cuda or cpu")
    if backend != "auto":
        return backend
    is_mac_arm = sys.platform == "darwin" and platform.machine() == "arm64"
    if is_mac_arm and (
        (root / "primary.mlmodelc").is_dir() or (root / "primary_full.mlmodelc").is_dir()
    ):
        return "coreml"
    if (root / "primary.ts").is_file():
        from ._torch import torch

        return "cuda" if torch.cuda.is_available() else "cpu"
    raise FileNotFoundError(
        f"Missing {root / 'primary.ts'} for CUDA/CPU. Extract the complete Foureyes ZIP "
        "or export with target='both' on Apple Silicon."
    )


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
        raise FloatingPointError("Nonfinite model logits")
    return grid


def _expand3(source, dest, axis):
    # The middle pixel of each triplet lands on a source sample. The two
    # remaining lanes share the same delta but have distinct float32 weights.
    src, dst = source.swapaxes(axis, 0), dest.swapaxes(axis, 0)
    dst[1::3] = src
    dst[0], dst[-1] = src[0], src[-1]
    frac = ops._axis(len(src), len(dst))[2]
    left, right = dst[2:-1:3], dst[3:-1:3]
    np.subtract(src[1:], src[:-1], out=left)
    np.multiply(left, frac[3:-1:3, None], out=right)
    left *= frac[2:-1:3, None]
    left += src[:-1]
    right += src[:-1]


def _restore_prob(prob, height, width, scratch):
    if ops.LEVEL >= 5 and (fast := ops.accel.restore_amx(prob, height, width, scratch)) is not None:
        return fast
    if ops.LEVEL >= 4 and prob.shape == (360, 640) and (height, width) == (1080, 1920):
        rows = ops.buffer(scratch, "expanded", (360, 1920))
        result = np.empty((height, width), np.float32)
        _expand3(prob, rows, 1)
        _expand3(rows, result, 0)
        return result
    if prob.shape == (height, width):
        return prob.copy()
    return ops.resize_bilinear(prob, height, width)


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
        self._scratch = {}
        self._pool = None
        has_split = any(stage.get("split_files") for stage in meta["stages"])
        self._concurrent = os.getenv("FOUREYES_CONCURRENT", "1" if has_split else "0") == "1"
        unit_overrides = _parse_units_env()
        try:
            if self.backend == "coreml":
                from ._coreml import Model

                def _kw(key, **base):
                    if (cu := unit_overrides.get(key)) is not None:
                        base["compute_units"] = cu
                    return base

                for index, stage in enumerate(meta["stages"]):
                    shared = self.models.get((0, "full"))
                    files = stage.get("files") if stage.get("layout") == "standalone" else None
                    split = stage.get("split_files")
                    if split:
                        bb = Model(
                            root / split["backbone"],
                            None,
                            fast,
                            shared,
                            **_kw(f"{index}_backbone", gpu=True),
                        )
                        hd = Model(
                            root / split["head"],
                            None,
                            fast,
                            (shared, bb),
                            **_kw(f"{index}_head", gpu=gpu),
                        )
                        self.models[index, "backbone"] = bb
                        self.models[index, "head"] = hd
                        if self._concurrent and self._pool is None:
                            from concurrent.futures import ThreadPoolExecutor

                            self._pool = ThreadPoolExecutor(max_workers=1)
                    elif files:
                        self.models[index, "full"] = Model(
                            root / files["full"],
                            None,
                            fast,
                            shared,
                            **_kw(f"{index}_full", gpu=gpu),
                        )
                    else:
                        path = root / (stage["name"] + ".mlmodelc")
                        self.models[index, "full"] = Model(
                            path, "full", fast, shared, **_kw(f"{index}_full", gpu=gpu)
                        )
                    if self.roi:
                        roi_path = (
                            root / files["roi"]
                            if files and "roi" in files
                            else root / (stage["name"] + ".mlmodelc")
                        )
                        roi_fn = None if (files and "roi" in files) else "roi"
                        self.models[index, "roi"] = Model(
                            roi_path, roi_fn, fast, **_kw(f"{index}_roi")
                        )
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

    def _stage_score(self, grid, logits):
        if (
            ops.LEVEL >= 5
            and ops.accel.AVAILABLE
            and grid is not None
            and grid.shape == (144, 144)
            and self.meta["input_size"] == 576
        ):
            score = ops.accel.pool12_composed_amx(grid, self._scratch)
            low, high = self.meta.get("cascade_gray_zone") or (None, None)
            fade = self.meta.get("cascade_fade_width") or 0
            boundaries = [low, high, self.threshold]
            if self.roi:
                boundaries.append(self.roi["skip_above_logit"])
            if high is not None:
                boundaries.append(high - fade)
            if np.isfinite(score) and all(
                not b - 0.02 <= score <= b + 0.02 for b in boundaries if b is not None
            ):
                return score
        return ops._pool12_score(logits, self._scratch)

    def _stage(self, index, canvas, active_rect, *, sec_future=None):
        side = self.meta["input_size"]
        scratch = self._scratch
        split = (index, "head") in self.models
        if not index:
            full = self.models[index, "full"]
            dst = full.inputs["rgb"][0]
            if self.lookup is not None:
                pixels = np.rint(ops._area(canvas, side, side)).astype(np.uint8)
                dst[:] = self.lookup[pixels, np.arange(3)].transpose(2, 0, 1)
            elif hasattr(full, "feed_u8") and canvas.shape == (640, 640, 3):
                full.feed_u8(canvas)
            elif side == 576 and dst.shape == (3, 640, 640) and canvas.shape == (640, 640, 3):
                ops.accel.copy_raw_chw(canvas, dst, scratch)
            else:
                ops.prepare_feed(canvas, side, dst, active_rect, scratch)
            if self._pool is not None and (1, "backbone") in self.models:
                sec_future = self._pool.submit(self.models[1, "backbone"].forward)
            grid = _predict(full)
        elif split:
            if sec_future is not None:
                sec_future.result()
            else:
                self.models[index, "backbone"].forward()
            grid = _predict(self.models[index, "head"])
        else:
            grid = _predict(self.models[index, "full"])
        config = self.roi
        trigger = ops.logit(config["trigger_prob"]) if config else None
        if ops.LEVEL >= 3 and config and float(grid.max()) <= trigger:
            config = None
        logits = ops.resize_composed(grid, side, 640, scratch, f"logits{index}")
        if not config:
            return logits, grid, None, sec_future
        peak = float(logits.max())
        if peak <= trigger:
            return logits, grid, None, sec_future
        score = None
        if ops.LEVEL < 3 or peak >= config["skip_above_logit"]:
            score = self._stage_score(grid, logits)
            if score >= config["skip_above_logit"]:
                return logits, grid, score, sec_future
        windows = ops._roi_proposals(
            logits, config["trigger_prob"], config["max_rois"], config["crop_size"], scratch
        )
        zoom = self.models[index, "roi"]
        side = config["roi_input_size"]
        for top, left, size in windows:
            crop = canvas[top : top + size, left : left + size]
            ops.prepare_feed(crop, side, zoom.inputs["rgb"][0], scratch=scratch)
            refined = ops.resize_composed(_predict(zoom), side, size, scratch, "refined")
            ops.blend_roi(logits, refined, (top, left, size), config["blend_alpha"])
        if windows:
            return logits, None, None, sec_future
        return logits, grid, score, sec_future

    def _infer(self, canvas, active_rect=None):
        primary, grid, score, sec_future = self._stage(0, canvas, active_rect)
        zoomed = grid is None
        scratch = self._scratch
        if ops.LEVEL < 3:
            score = None
        if len(self.meta["stages"]) == 1:
            if score is None:
                score = self._stage_score(grid, primary)
            return primary, score, "single"
        low, high = self.meta["cascade_gray_zone"]
        fade = self.meta["cascade_fade_width"]
        # A window mean cannot exceed the peak. Below the fade band only
        # the fused score is consumed, so leave the primary score unset.
        if score is None:
            needs_score = ops.LEVEL < 3 or zoomed or low is not None
            if not needs_score and high is not None:
                peak = float(primary.max())
                needs_score = peak >= high or (fade and peak > high - fade)
            if needs_score:
                score = self._stage_score(grid, primary)
        if score is not None and (
            (low is not None and score < low) or (high is not None and score >= high)
        ):
            if sec_future is not None:
                sec_future.result()
            return primary, score, "primary"
        secondary, secondary_grid, _, _ = self._stage(1, canvas, active_rect, sec_future=sec_future)
        logits = ops._fuse_logits(
            primary, secondary, self.meta["weights"], self.meta["fusion_mode"], scratch
        )
        if score is not None:
            logits = ops.apply_cascade_fade(primary, logits, score, high, fade)
        stage = "cascade+roi" if zoomed or secondary_grid is None else "cascade"
        return logits, ops._pool12_score(logits, scratch), stage

    def scan(self, rgb_u8, *, source_seq=None, capture_ms=None):
        return self._scan(rgb_u8, False, source_seq=source_seq, capture_ms=capture_ms)

    def _scan(self, rgb_u8, bgr, *, source_seq=None, capture_ms=None):
        if not self.models:
            raise RuntimeError("Guard is closed")
        canvas, rect = ops.letterbox_rgb(rgb_u8, bgr=bgr)
        left, top, width, height = rect
        start = perf_counter()
        logits, score, stage = self._infer(canvas, rect)
        active = logits[top : top + height, left : left + width]
        out = ops.buffer(self._scratch, "prob", active.shape) if ops.LEVEL >= 4 else None
        prob = ops._sigmoid(active, out)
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
        prob = _restore_prob(prob, original_h, original_w, self._scratch)
        boxes = np.empty((0, 7), np.float32)
        if flagged:
            mask = ops.dilate_ellipse(mask, radius)
            if ops.LEVEL >= 4 and mask.shape == (360, 640) and prob.shape == (1080, 1920):
                mask, boxes = ops.accel.expand_and_extract_boxes_3x(mask, prob)
            else:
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
        return self._scan(bgr_u8, True, **kwargs)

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
        if self._pool is not None:
            self._pool.shutdown(wait=True)
            self._pool = None
        self._scratch.clear()
        while self.models:
            self.models.popitem()[1].close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
