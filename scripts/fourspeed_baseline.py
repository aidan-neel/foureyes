"""Round 0 Baseline Report & Profiler for FourSpeed (YOLO11s on RTX 3060)."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from ultralytics import YOLO
from ultralytics.utils.nms import non_max_suppression

from yolo_patch_forge.fourspeed import (
    CocoDataset,
    benchmark_e2e_b1,
    benchmark_model,
    evaluate_coco_predictions,
    letterbox_rgb,
    rescale_boxes_xyxy,
    save_round_result,
)

OUT_DIR = Path("runs/fourspeed")
WEIGHTS = Path("weights/yolo11s.pt")


def preprocess_rgb_tensor(
    img_rgb: np.ndarray, device: torch.device, dtype: torch.dtype = torch.float32
) -> tuple[torch.Tensor, float, tuple[float, float]]:
    lb, ratio, pad = letterbox_rgb(img_rgb, new_shape=640)
    t = torch.from_numpy(lb).permute(2, 0, 1).contiguous().unsqueeze(0)
    t = t.to(device=device, dtype=dtype, non_blocking=False) / 255.0
    return t, ratio, pad


@torch.inference_mode()
def run_e2e_baseline(
    model: torch.nn.Module,
    img_rgb: np.ndarray,
    device: torch.device,
    conf: float = 0.25,
    iou: float = 0.45,
    max_det: int = 300,
) -> np.ndarray:
    t, ratio, pad = preprocess_rgb_tensor(img_rgb, device=device, dtype=torch.float32)
    raw = model(t)
    pred = raw[0] if isinstance(raw, (tuple, list)) else raw
    det = non_max_suppression(pred, conf_thres=conf, iou_thres=iou, max_det=max_det)[0]
    arr = det.detach().cpu().numpy()
    if len(arr) > 0:
        arr[:, :4] = rescale_boxes_xyxy(arr[:, :4], img_rgb.shape[:2], ratio, pad)
    return arr


@torch.inference_mode()
def eval_coco_baseline(
    model: torch.nn.Module,
    dataset: CocoDataset,
    device: torch.device,
    batch_size: int = 16,
    conf: float = 0.001,
    iou: float = 0.70,
    max_det: int = 300,
) -> Any:
    t0 = time.perf_counter()
    preds: dict[int, np.ndarray] = {}
    ids = dataset.image_ids
    for start in range(0, len(ids), batch_size):
        chunk = ids[start : start + batch_size]
        imgs_lb: list[np.ndarray] = []
        metas: list[tuple[int, tuple[int, int], float, tuple[float, float]]] = []
        for img_id in chunk:
            rgb = dataset.load_rgb(img_id)
            lb, ratio, pad = letterbox_rgb(rgb, new_shape=640)
            imgs_lb.append(lb)
            metas.append((img_id, rgb.shape[:2], ratio, pad))
        batch = np.stack(imgs_lb, axis=0)
        x = (
            torch.from_numpy(batch)
            .permute(0, 3, 1, 2)
            .contiguous()
            .to(device=device, dtype=torch.float32)
            / 255.0
        )
        raw = model(x)
        pred = raw[0] if isinstance(raw, (tuple, list)) else raw
        dets = non_max_suppression(pred, conf_thres=conf, iou_thres=iou, max_det=max_det)
        for (img_id, orig_hw, ratio, pad), det in zip(metas, dets, strict=True):
            arr = det.detach().cpu().numpy()
            if len(arr) > 0:
                arr[:, :4] = rescale_boxes_xyxy(arr[:, :4], orig_hw, ratio, pad)
            preds[img_id] = arr
    elapsed = time.perf_counter() - t0
    return evaluate_coco_predictions(dataset, preds, max_dets=100, eval_time_s=elapsed)


@torch.inference_mode()
def profile_modules(model: torch.nn.Module, x: torch.Tensor, iters: int = 50) -> dict[str, Any]:
    """Time each top-level YOLO11s module (0..23) + op-category torch.profiler breakdown."""
    layers = model.model
    save = set(model.save)

    # Warmup
    for _ in range(20):
        model(x)
    torch.cuda.synchronize()

    per_layer_ms: list[list[float]] = [[] for _ in range(len(layers))]
    for _ in range(iters):
        y: list[torch.Tensor | None] = []
        cur = x
        for i, m in enumerate(layers):
            if m.f != -1:
                cur = y[m.f] if isinstance(m.f, int) else [cur if j == -1 else y[j] for j in m.f]
            s = torch.cuda.Event(enable_timing=True)
            e = torch.cuda.Event(enable_timing=True)
            s.record()
            cur = m(cur)
            e.record()
            torch.cuda.synchronize()
            per_layer_ms[i].append(s.elapsed_time(e))
            y.append(cur if m.i in save else None)

    module_rows = []
    total_layer_ms = 0.0
    for i, m in enumerate(layers):
        med = float(np.median(per_layer_ms[i]))
        total_layer_ms += med
        module_rows.append(
            {
                "idx": i,
                "type": m.__class__.__name__,
                "from": m.f,
                "params": int(sum(p.numel() for p in m.parameters())),
                "median_ms": round(med, 4),
            }
        )
    for row in module_rows:
        row["pct"] = round(100.0 * row["median_ms"] / max(total_layer_ms, 1e-9), 2)

    # PyTorch CUDA op profiler
    with torch.profiler.profile(
        activities=[
            torch.profiler.ProfilerActivity.CPU,
            torch.profiler.ProfilerActivity.CUDA,
        ],
        record_shapes=True,
    ) as prof:
        for _ in range(10):
            model(x)
        torch.cuda.synchronize()

    top_ops = []
    for evt in prof.key_averages().table(sort_by="cuda_time_total", row_limit=25).splitlines():
        top_ops.append(evt)

    op_breakdown = []
    for item in sorted(prof.key_averages(), key=lambda a: a.device_time_total, reverse=True)[:25]:
        op_breakdown.append(
            {
                "key": item.key,
                "count": int(item.count // 10),
                "cuda_ms_per_iter": round(item.device_time_total / 10_000.0, 4),
                "cpu_ms_per_iter": round(item.cpu_time_total / 10_000.0, 4),
            }
        )

    return {
        "sum_module_ms": round(total_layer_ms, 4),
        "modules": module_rows,
        "top_cuda_ops": op_breakdown,
        "profiler_table": top_ops,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-full5000", action="store_true")
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0")
    torch.backends.cudnn.benchmark = False

    yolo = YOLO(str(WEIGHTS))
    model = yolo.model.to(device).eval()
    model.fuse()

    ds500 = CocoDataset("subset500")
    ref_ids = ds500.image_ids[:16]
    ref_frames = [ds500.load_rgb(i) for i in ref_ids]

    # Save exact R0 FP32 reference outputs for parity checks across all rounds
    ref_raws = []
    ref_dets = []
    with torch.inference_mode():
        for rgb in ref_frames:
            t, ratio, pad = preprocess_rgb_tensor(rgb, device=device, dtype=torch.float32)
            out = model(t)
            pred = out[0] if isinstance(out, (tuple, list)) else out
            ref_raws.append(pred.detach().cpu())
            det = non_max_suppression(pred, conf_thres=0.25, iou_thres=0.45, max_det=300)[0]
            arr = det.detach().cpu().numpy()
            if len(arr) > 0:
                arr[:, :4] = rescale_boxes_xyxy(arr[:, :4], rgb.shape[:2], ratio, pad)
            ref_dets.append(arr)
    torch.save(
        {
            "image_ids": ref_ids,
            "raw_preds": torch.cat(ref_raws, dim=0),
            "dets": ref_dets,
        },
        OUT_DIR / "r0_ref_outputs.pt",
    )

    # Benchmarks
    x1 = torch.randn(1, 3, 640, 640, device=device, dtype=torch.float32).clamp(0, 1)
    x8 = torch.randn(8, 3, 640, 640, device=device, dtype=torch.float32).clamp(0, 1)

    with torch.inference_mode():
        m_b1 = benchmark_model(lambda: model(x1), batch_size=1, warmup=50, iters=300)
        m_b8 = benchmark_model(lambda: model(x8), batch_size=8, warmup=30, iters=100)
    m_e2e = benchmark_e2e_b1(
        lambda rgb: run_e2e_baseline(model, rgb, device=device),
        frames_rgb=ref_frames,
        warmup=30,
        iters=200,
    )

    prof_b1 = profile_modules(model, x1, iters=40)
    prof_b8 = profile_modules(model, x8, iters=20)
    (OUT_DIR / "r0_profile.json").write_text(
        json.dumps({"b1": prof_b1, "b8": prof_b8}, indent=2) + "\n"
    )

    coco500 = eval_coco_baseline(model, ds500, device=device, batch_size=16)
    coco5000 = None
    if not args.skip_full5000:
        ds5000 = CocoDataset("full5000")
        coco5000 = eval_coco_baseline(model, ds5000, device=device, batch_size=16)

    payload = {
        "round": "R0",
        "title": "Stock Ultralytics YOLO11s FP32 (fused Conv+BN, PyTorch eager)",
        "model_b1": m_b1.to_dict(),
        "model_b8": m_b8.to_dict(),
        "e2e_b1": m_e2e.to_dict(),
        "coco_val500": coco500.to_dict(),
        "coco_val5000": coco5000.to_dict() if coco5000 else None,
        "parity": {
            "raw_max_abs_diff": 0.0,
            "raw_mean_abs_diff": 0.0,
            "raw_cosine_sim": 1.0,
            "det_matched_rate": 1.0,
            "det_mean_iou": 1.0,
            "det_max_conf_diff": 0.0,
            "ref_total_boxes": int(sum(len(d) for d in ref_dets)),
            "cand_total_boxes": int(sum(len(d) for d in ref_dets)),
        },
    }
    save_round_result(OUT_DIR / "rounds.json", "R0", payload)
    print(json.dumps(payload, indent=2))
    print("\n=== TOP B1 MODULES ===")
    for row in sorted(prof_b1["modules"], key=lambda r: r["median_ms"], reverse=True)[:12]:
        print(
            f"  [{row['idx']:2d}] {row['type']:10s} {row['median_ms']:6.3f} ms "
            f"({row['pct']:5.1f}%) params={row['params']}"
        )
    print("\n=== TOP B1 CUDA OPS ===")
    for op in prof_b1["top_cuda_ops"][:12]:
        print(
            f"  {op['key'][:48]:48s} calls={op['count']:4d} "
            f"cuda={op['cuda_ms_per_iter']:.3f}ms cpu={op['cpu_ms_per_iter']:.3f}ms"
        )


if __name__ == "__main__":
    main()
