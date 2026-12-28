"""Run with python -m yolo_patch_forge.fourspeed.mps_bench on Apple Silicon."""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import platform
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import psutil
import torch
import torch.nn.functional as F
from ultralytics import YOLO, __version__
from ultralytics.utils.nms import non_max_suppression

from .bench import compute_parity, save_round_result
from .coco_eval import CocoDataset, evaluate_coco_predictions, letterbox_rgb, rescale_boxes_xyxy
from .py_opt import build_yolo11s_fp16

OUT = Path("runs/fourspeed")


@dataclass(frozen=True)
class MPSMetrics:
    p50_ms: float
    p95_ms: float
    mean_ms: float
    fps: float
    img_per_sec: float
    allocated_mb: float
    driver_mb: float
    rss_mb: float
    batch_size: int
    warmup: int
    iters: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def memory_mb() -> tuple[float, float, float]:
    """Post-window snapshots in decimal MB. Unified memory counters overlap."""
    return (
        torch.mps.current_allocated_memory() / 1e6,
        torch.mps.driver_allocated_memory() / 1e6,
        psutil.Process().memory_info().rss / 1e6,
    )


@torch.inference_mode()
def benchmark_mps_model(
    fn: Callable[[], Any], batch_size: int = 1, warmup: int = 30, iters: int = 100
) -> MPSMetrics:
    """Synchronized wall time. As in bench.py, FPS is the reciprocal of median latency."""
    if batch_size < 1 or warmup < 0 or iters < 1:
        raise ValueError("Invalid benchmark counts")
    torch.mps.synchronize()
    for _ in range(warmup):
        fn()
        torch.mps.synchronize()
    times = np.empty(iters)
    for i in range(iters):
        start = time.perf_counter_ns()
        fn()
        torch.mps.synchronize()
        times[i] = (time.perf_counter_ns() - start) / 1e6
    p50, p95 = np.percentile(times, [50, 95]).tolist()
    fps = 1000 / p50
    return MPSMetrics(
        p50,
        p95,
        float(times.mean()),
        fps,
        batch_size * fps,
        *memory_mb(),
        batch_size,
        warmup,
        iters,
    )


def benchmark_mps_e2e_b1(
    fn: Callable[[np.ndarray], np.ndarray],
    frames_rgb: list[np.ndarray],
    warmup: int = 30,
    iters: int = 100,
) -> MPSMetrics:
    """Cycle the same frames from index zero in each measured window."""
    if not frames_rgb:
        raise ValueError("No RGB frames")
    indices = iter([i % len(frames_rgb) for n in (warmup, iters) for i in range(n)])
    return benchmark_mps_model(lambda: fn(frames_rgb[next(indices)]), 1, warmup, iters)


def _input(rgb: np.ndarray, optimized: bool) -> tuple[torch.Tensor, float, tuple[float, float]]:
    if not optimized:
        lb, ratio, pad = letterbox_rgb(rgb)
        x = torch.from_numpy(lb).permute(2, 0, 1).contiguous().unsqueeze(0)
        return x.to("mps", torch.float32) / 255, ratio, pad

    h, w = rgb.shape[:2]
    ratio = 640 / max(h, w)
    nh, nw = round(h * ratio), round(w * ratio)
    dh, dw = 640 - nh, 640 - nw
    x = torch.from_numpy(rgb).to("mps").permute(2, 0, 1).unsqueeze(0).contiguous()
    if (nh, nw) != (h, w):
        x = F.interpolate(x.float(), (nh, nw), mode="bilinear", align_corners=False).round()
    x = F.pad(x.half(), (dw // 2, dw - dw // 2, dh // 2, dh - dh // 2), value=114)
    return x / 255, ratio, (dw / 2, dh / 2)


def _models(weights: Path, optimized: bool, example: torch.Tensor):
    if not optimized:
        stock = YOLO(str(weights)).model.eval()
        stock.fuse()
        stock.to("mps")

        def forward(x):
            return stock(x)[0]

        return forward, forward
    model = build_yolo11s_fp16(
        str(weights), torch.device("mps"), channels_last=False, guarded=False, algebraic_fusion=True
    ).eval()
    model.model[-1].export = True
    model.model[-1].format = "torchscript"
    model(example)
    traced = torch.jit.freeze(torch.jit.trace(model, example, check_trace=False).eval())
    torch.testing.assert_close(traced(example), model(example))
    return traced, model


@torch.inference_mode()
def run_round(ds: CocoDataset, weights: Path, reference=None):
    optimized = reference is not None
    name = "R1" if optimized else "R0"
    frames = [ds.load_rgb(i) for i in ds.image_ids[:16]]
    x = _input(frames[0], optimized)[0]
    b1, b8 = _models(weights, optimized, x)

    def predict(rgb, evaluation=False):
        inp, ratio, pad = _input(rgb, optimized)
        raw = b1(inp).cpu().float()
        if evaluation and not torch.isfinite(raw).all():
            raise ValueError("Non-finite prediction during COCO evaluation")
        conf, iou = (0.001, 0.70) if evaluation else (0.25, 0.45)
        det = non_max_suppression(raw.clone(), conf, iou, max_det=300)[0].numpy()
        det[:, :4] = rescale_boxes_xyxy(det[:, :4], rgb.shape[:2], ratio, pad)
        return raw, det

    payload = {
        "round": name,
        "title": "FP16 NCHW fused TorchScript B1 / eager B8" if optimized else "FP32 fused eager",
        "weights_sha256": hashlib.sha256(weights.read_bytes()).hexdigest(),
        "image_size": 640,
        "device": "mps",
        "letterbox": "MPS bilinear" if optimized else "OpenCV INTER_LINEAR",
        "cpu_nms": {"e2e_conf_iou": [0.25, 0.45], "eval_conf_iou": [0.001, 0.70], "max_det": 300},
        "memory": "post-window decimal MB, same process, overlapping counters",
        "macos": platform.mac_ver()[0],
        "torch": torch.__version__,
        "ultralytics": __version__,
        "subset": "COCO val2017 sorted(image_ids)[:500]",
        "frame_ids": ds.image_ids[:16],
        "model_b1": benchmark_mps_model(lambda: b1(x)).to_dict(),
        "e2e_b1": benchmark_mps_e2e_b1(lambda rgb: predict(rgb)[1], frames).to_dict(),
    }
    batch = torch.cat([_input(rgb, optimized)[0] for rgb in frames[:8]])
    payload["model_b8"] = benchmark_mps_model(lambda: b8(batch), 8, 30, 60).to_dict()
    raw, dets = zip(*(predict(rgb) for rgb in frames), strict=True)
    candidate = torch.cat(raw), list(dets)
    reference = reference or candidate
    parity = compute_parity(reference[0], candidate[0], reference[1], candidate[1]).to_dict()
    # FP32 norms lose precision across 11M elements, even for self-comparison.
    if optimized:
        a, b = reference[0].flatten().double(), candidate[0].flatten().double()
        parity["raw_cosine_sim"] = float(F.cosine_similarity(a, b, dim=0).clamp(-1, 1))
        del a, b
    else:
        parity["raw_cosine_sim"] = 1.0
    if not math.isfinite(parity["raw_cosine_sim"]):
        raise ValueError("Non-finite parity result")
    payload["parity"] = parity
    print(name, parity, flush=True)
    start = time.perf_counter()
    preds = {i: predict(ds.load_rgb(i), True)[1] for i in ds.image_ids}
    payload["coco_val500"] = asdict(
        evaluate_coco_predictions(ds, preds, eval_time_s=time.perf_counter() - start)
    )
    return candidate, payload


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--coco", type=Path, default=Path("/tmp/fourspeed-coco"))
    parser.add_argument("--weights", type=Path, default=OUT / "yolo11s.pt")
    args = parser.parse_args()
    ds = CocoDataset(
        "sorted500", args.coco / "val2017", args.coco / "annotations/instances_val2017.json"
    )
    if len(ds.image_ids) != 500:
        raise ValueError("Expected 500 COCO images")
    reference, baseline = run_round(ds, args.weights)
    gc.collect()
    torch.mps.empty_cache()
    _, candidate = run_round(ds, args.weights, reference)
    if candidate["weights_sha256"] != baseline["weights_sha256"]:
        raise ValueError("Weights changed between rounds")
    candidate["accuracy_delta"] = {
        key: candidate["coco_val500"][key] - baseline["coco_val500"][key]
        for key in ("map50_95", "map50")
    }
    candidate["passes_zero_degradation"] = min(candidate["accuracy_delta"].values()) >= 0
    for payload in (baseline, candidate):
        print(json.dumps(payload, indent=2), flush=True)
        save_round_result(OUT / "mps_rounds.json", payload["round"], payload)


if __name__ == "__main__":
    main()
