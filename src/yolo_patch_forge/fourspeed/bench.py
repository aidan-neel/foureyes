"""Standardized latency, throughput, VRAM, and parity harness for FourSpeed."""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch


@dataclass(frozen=True)
class BenchMetrics:
    p50_ms: float
    p95_ms: float
    mean_ms: float
    fps: float
    img_per_sec: float
    peak_vram_mb: float
    batch_size: int
    iters: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "p50_ms": round(self.p50_ms, 4),
            "p95_ms": round(self.p95_ms, 4),
            "mean_ms": round(self.mean_ms, 4),
            "fps": round(self.fps, 2),
            "img_per_sec": round(self.img_per_sec, 2),
            "peak_vram_mb": round(self.peak_vram_mb, 2),
            "batch_size": self.batch_size,
            "iters": self.iters,
        }


@dataclass(frozen=True)
class ParityMetrics:
    raw_max_abs_diff: float | None
    raw_mean_abs_diff: float | None
    raw_cosine_sim: float | None
    box_max_abs_diff: float | None
    box_mean_abs_diff: float | None
    cls_max_abs_diff: float | None
    cls_mean_abs_diff: float | None
    det_matched_rate: float
    det_mean_iou: float
    det_max_conf_diff: float
    ref_total_boxes: int
    cand_total_boxes: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "raw_max_abs_diff": (
                None if self.raw_max_abs_diff is None else round(self.raw_max_abs_diff, 6)
            ),
            "raw_mean_abs_diff": (
                None if self.raw_mean_abs_diff is None else round(self.raw_mean_abs_diff, 6)
            ),
            "raw_cosine_sim": (
                None if self.raw_cosine_sim is None else round(self.raw_cosine_sim, 7)
            ),
            "box_max_abs_diff": (
                None if self.box_max_abs_diff is None else round(self.box_max_abs_diff, 6)
            ),
            "box_mean_abs_diff": (
                None if self.box_mean_abs_diff is None else round(self.box_mean_abs_diff, 6)
            ),
            "cls_max_abs_diff": (
                None if self.cls_max_abs_diff is None else round(self.cls_max_abs_diff, 6)
            ),
            "cls_mean_abs_diff": (
                None if self.cls_mean_abs_diff is None else round(self.cls_mean_abs_diff, 6)
            ),
            "det_matched_rate": round(self.det_matched_rate, 5),
            "det_mean_iou": round(self.det_mean_iou, 5),
            "det_max_conf_diff": round(self.det_max_conf_diff, 5),
            "ref_total_boxes": self.ref_total_boxes,
            "cand_total_boxes": self.cand_total_boxes,
        }


def benchmark_model(
    fn: Callable[[], Any],
    batch_size: int = 1,
    warmup: int = 50,
    iters: int = 300,
) -> BenchMetrics:
    """Measure GPU execution time using CUDA events after full clock warmup."""
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()

    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()

    starts = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    ends = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    for i in range(iters):
        starts[i].record()
        fn()
        ends[i].record()
    torch.cuda.synchronize()

    times = np.asarray([s.elapsed_time(e) for s, e in zip(starts, ends, strict=True)], dtype=float)
    p50 = float(np.percentile(times, 50))
    p95 = float(np.percentile(times, 95))
    mean = float(np.mean(times))
    fps = 1000.0 / p50 if p50 > 0 else 0.0
    peak_mb = torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)
    return BenchMetrics(
        p50_ms=p50,
        p95_ms=p95,
        mean_ms=mean,
        fps=fps,
        img_per_sec=fps * batch_size,
        peak_vram_mb=peak_mb,
        batch_size=batch_size,
        iters=iters,
    )


def benchmark_e2e_b1(
    fn: Callable[[np.ndarray], np.ndarray],
    frames_rgb: list[np.ndarray],
    warmup: int = 30,
    iters: int = 200,
) -> BenchMetrics:
    """Measure full wall-clock E2E latency (uint8 RGB frame -> CPU [N,6] detections)."""
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()

    n_frames = len(frames_rgb)
    for i in range(warmup):
        fn(frames_rgb[i % n_frames])
    torch.cuda.synchronize()

    times = np.empty(iters, dtype=np.float64)
    for i in range(iters):
        frame = frames_rgb[i % n_frames]
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        _ = fn(frame)
        torch.cuda.synchronize()
        times[i] = (time.perf_counter() - t0) * 1000.0

    p50 = float(np.percentile(times, 50))
    p95 = float(np.percentile(times, 95))
    mean = float(np.mean(times))
    fps = 1000.0 / p50 if p50 > 0 else 0.0
    peak_mb = torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)
    return BenchMetrics(
        p50_ms=p50,
        p95_ms=p95,
        mean_ms=mean,
        fps=fps,
        img_per_sec=fps,
        peak_vram_mb=peak_mb,
        batch_size=1,
        iters=iters,
    )


def _pairwise_iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    ix1 = np.maximum(a[:, None, 0], b[None, :, 0])
    iy1 = np.maximum(a[:, None, 1], b[None, :, 1])
    ix2 = np.minimum(a[:, None, 2], b[None, :, 2])
    iy2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.maximum(0.0, ix2 - ix1) * np.maximum(0.0, iy2 - iy1)
    aa = np.maximum(0.0, a[:, 2] - a[:, 0]) * np.maximum(0.0, a[:, 3] - a[:, 1])
    ba = np.maximum(0.0, b[:, 2] - b[:, 0]) * np.maximum(0.0, b[:, 3] - b[:, 1])
    return inter / np.maximum(aa[:, None] + ba[None, :] - inter, 1e-12)


def compute_parity(
    ref_raw: torch.Tensor | None,
    cand_raw: torch.Tensor | None,
    ref_dets: list[np.ndarray],
    cand_dets: list[np.ndarray],
) -> ParityMetrics:
    """Compare raw [N, 84, 8400] outputs and final NMS detections against R0 FP32."""
    raw_max = raw_mean = raw_cos = None
    box_max = box_mean = cls_max = cls_mean = None
    if ref_raw is not None and cand_raw is not None:
        rf = ref_raw.detach().float().cpu()
        cf = cand_raw.detach().float().cpu()
        a = rf.reshape(-1)
        b = cf.reshape(-1)
        diff = (a - b).abs()
        raw_max = float(diff.max().item())
        raw_mean = float(diff.mean().item())
        denom = float((a.norm() * b.norm()).item())
        raw_cos = float(torch.dot(a, b).item() / max(denom, 1e-12))
        if rf.ndim == 3 and rf.shape[1] == 84:
            bd = (rf[:, :4, :] - cf[:, :4, :]).abs()
            cd = (rf[:, 4:, :] - cf[:, 4:, :]).abs()
            box_max = float(bd.max().item())
            box_mean = float(bd.mean().item())
            cls_max = float(cd.max().item())
            cls_mean = float(cd.mean().item())

    ref_total = 0
    cand_total = 0
    matched = 0
    ious: list[float] = []
    conf_diffs: list[float] = []

    for r_arr, c_arr in zip(ref_dets, cand_dets, strict=True):
        r_arr = np.asarray(r_arr, dtype=np.float64)
        c_arr = np.asarray(c_arr, dtype=np.float64)
        ref_total += len(r_arr)
        cand_total += len(c_arr)
        if len(r_arr) == 0 or len(c_arr) == 0:
            continue
        iou_mat = _pairwise_iou(r_arr[:, :4], c_arr[:, :4])
        used = np.zeros(len(c_arr), dtype=bool)
        for ri in range(len(r_arr)):
            r_cls = int(round(r_arr[ri, 5]))
            best_ci = -1
            best_iou = 0.5
            for ci in range(len(c_arr)):
                if used[ci] or int(round(c_arr[ci, 5])) != r_cls:
                    continue
                if iou_mat[ri, ci] > best_iou:
                    best_iou = float(iou_mat[ri, ci])
                    best_ci = ci
            if best_ci >= 0:
                used[best_ci] = True
                matched += 1
                ious.append(best_iou)
                conf_diffs.append(abs(float(r_arr[ri, 4]) - float(c_arr[best_ci, 4])))

    return ParityMetrics(
        raw_max_abs_diff=raw_max,
        raw_mean_abs_diff=raw_mean,
        raw_cosine_sim=raw_cos,
        box_max_abs_diff=box_max,
        box_mean_abs_diff=box_mean,
        cls_max_abs_diff=cls_max,
        cls_mean_abs_diff=cls_mean,
        det_matched_rate=matched / max(ref_total, 1),
        det_mean_iou=float(np.mean(ious)) if ious else 1.0,
        det_max_conf_diff=float(np.max(conf_diffs)) if conf_diffs else 0.0,
        ref_total_boxes=ref_total,
        cand_total_boxes=cand_total,
    )


def save_round_result(rounds_path: Path, round_id: str, payload: dict[str, Any]) -> None:
    """Persist or update one round's benchmark + accuracy entry in rounds.json."""
    rounds_path.parent.mkdir(parents=True, exist_ok=True)
    data = json.loads(rounds_path.read_text()) if rounds_path.exists() else {}
    data[round_id] = payload
    rounds_path.write_text(json.dumps(data, indent=2) + "\n")
