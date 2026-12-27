"""Rounds 1 & 2: FP16 NHWC + guarded reductions (R1) and Algebraic Fusion + CUDA Graphs (R2)."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from ultralytics.utils.nms import non_max_suppression

from yolo_patch_forge.fourspeed import (
    CocoDataset,
    benchmark_e2e_b1,
    benchmark_model,
    compute_parity,
    evaluate_coco_predictions,
    letterbox_rgb,
    rescale_boxes_xyxy,
    save_round_result,
)
from yolo_patch_forge.fourspeed.py_opt import (
    CudaGraphYoloRunner,
    audit_fp16_finite,
    build_yolo11s_fp16,
)

OUT_DIR = Path("runs/fourspeed")


@torch.inference_mode()
def eval_coco_runner(
    predict_batch: Any,
    dataset: CocoDataset,
    device: torch.device,
    batch_size: int = 16,
    dtype: torch.dtype = torch.float16,
    channels_last: bool = True,
    conf: float = 0.001,
    iou: float = 0.70,
    max_det: int = 300,
) -> Any:
    t0 = time.perf_counter()
    preds: dict[int, np.ndarray] = {}
    ids = dataset.image_ids
    mem_fmt = torch.channels_last if channels_last else torch.contiguous_format

    for start in range(0, len(ids), batch_size):
        chunk = ids[start : start + batch_size]
        actual_n = len(chunk)
        imgs_lb: list[np.ndarray] = []
        metas: list[tuple[int, tuple[int, int], float, tuple[float, float]]] = []
        for img_id in chunk:
            rgb = dataset.load_rgb(img_id)
            lb, ratio, pad = letterbox_rgb(rgb, new_shape=640)
            imgs_lb.append(lb)
            metas.append((img_id, rgb.shape[:2], ratio, pad))
        while len(imgs_lb) < batch_size:
            imgs_lb.append(imgs_lb[-1])
        batch = np.stack(imgs_lb, axis=0)
        x = (
            torch.from_numpy(batch)
            .permute(0, 3, 1, 2)
            .to(device=device, dtype=dtype)
            .div_(255.0)
            .to(memory_format=mem_fmt)
        )
        pred = predict_batch(x)[:actual_n]
        dets = non_max_suppression(pred.float(), conf_thres=conf, iou_thres=iou, max_det=max_det)
        for (img_id, orig_hw, ratio, pad), det in zip(metas, dets, strict=True):
            arr = det.detach().cpu().numpy()
            if len(arr) > 0:
                arr[:, :4] = rescale_boxes_xyxy(arr[:, :4], orig_hw, ratio, pad)
            preds[img_id] = arr
    elapsed = time.perf_counter() - t0
    return evaluate_coco_predictions(dataset, preds, max_dets=100, eval_time_s=elapsed)


@torch.inference_mode()
def run_parity_check(
    predict_one: Any,
    ref_frames: list[np.ndarray],
    ref_data: dict[str, Any],
    device: torch.device,
    dtype: torch.dtype = torch.float16,
    channels_last: bool = True,
) -> dict[str, Any]:
    mem_fmt = torch.channels_last if channels_last else torch.contiguous_format
    cand_raws = []
    cand_dets = []
    for rgb in ref_frames:
        lb, ratio, pad = letterbox_rgb(rgb, new_shape=640)
        x = (
            torch.from_numpy(lb)
            .permute(2, 0, 1)
            .unsqueeze(0)
            .to(device=device, dtype=dtype)
            .div_(255.0)
            .to(memory_format=mem_fmt)
        )
        pred = predict_one(x).float()
        cand_raws.append(pred.detach().cpu())
        det = non_max_suppression(pred, conf_thres=0.25, iou_thres=0.45, max_det=300)[0]
        arr = det.detach().cpu().numpy()
        if len(arr) > 0:
            arr[:, :4] = rescale_boxes_xyxy(arr[:, :4], rgb.shape[:2], ratio, pad)
        cand_dets.append(arr)
    pm = compute_parity(
        ref_data["raw_preds"],
        torch.cat(cand_raws, dim=0),
        ref_data["dets"],
        cand_dets,
    )
    return pm.to_dict()


def main() -> None:
    device = torch.device("cuda:0")
    torch.backends.cudnn.benchmark = True

    ds500 = CocoDataset("subset500")
    ref_data = torch.load(OUT_DIR / "r0_ref_outputs.pt", weights_only=False)
    ref_frames = [ds500.load_rgb(i) for i in ref_data["image_ids"]]

    # --- R1: Ablate NCHW vs NHWC, pure FP16 vs Guarded FP16 ---
    print("=== R1: FP16 + NHWC + Guarded FP32 Reductions ===")
    m_r1_nchw = build_yolo11s_fp16(device=device, channels_last=False, guarded=True)
    m_r1_nhwc = build_yolo11s_fp16(device=device, channels_last=True, guarded=True)
    m_r1_pure = build_yolo11s_fp16(device=device, channels_last=True, guarded=False)

    x1_nchw = torch.randn(1, 3, 640, 640, device=device, dtype=torch.float16).clamp(0, 1)
    x1_nhwc = x1_nchw.to(memory_format=torch.channels_last)
    x8_nhwc = (
        torch.randn(8, 3, 640, 640, device=device, dtype=torch.float16)
        .clamp(0, 1)
        .to(memory_format=torch.channels_last)
    )

    with torch.inference_mode():
        b1_nchw = benchmark_model(lambda: m_r1_nchw(x1_nchw), batch_size=1, warmup=50, iters=300)
        b1_nhwc = benchmark_model(lambda: m_r1_nhwc(x1_nhwc), batch_size=1, warmup=50, iters=300)
        b8_nhwc = benchmark_model(lambda: m_r1_nhwc(x8_nhwc), batch_size=8, warmup=30, iters=100)
        b1_pure = benchmark_model(lambda: m_r1_pure(x1_nhwc), batch_size=1, warmup=50, iters=300)

    # Audit FP16 finite activations on real COCO image
    lb0, _, _ = letterbox_rgb(ref_frames[0], new_shape=640)
    real_x = (
        torch.from_numpy(lb0)
        .permute(2, 0, 1)
        .unsqueeze(0)
        .to(device=device, dtype=torch.float16)
        .div_(255.0)
        .to(memory_format=torch.channels_last)
    )
    finite_audit = audit_fp16_finite(m_r1_nhwc, real_x)

    parity_guarded = run_parity_check(
        lambda t: m_r1_nhwc(t), ref_frames, ref_data, device, channels_last=True
    )
    parity_pure = run_parity_check(
        lambda t: m_r1_pure(t)[0], ref_frames, ref_data, device, channels_last=True
    )

    def r1_e2e(rgb: np.ndarray) -> np.ndarray:
        lb, ratio, pad = letterbox_rgb(rgb, new_shape=640)
        t = (
            torch.from_numpy(lb)
            .permute(2, 0, 1)
            .unsqueeze(0)
            .to(device=device, dtype=torch.float16)
            .div_(255.0)
            .to(memory_format=torch.channels_last)
        )
        pred = m_r1_nhwc(t)
        det = non_max_suppression(pred, conf_thres=0.25, iou_thres=0.45, max_det=300)[0]
        arr = det.detach().cpu().numpy()
        if len(arr) > 0:
            arr[:, :4] = rescale_boxes_xyxy(arr[:, :4], rgb.shape[:2], ratio, pad)
        return arr

    with torch.inference_mode():
        e2e_r1 = benchmark_e2e_b1(r1_e2e, ref_frames, warmup=30, iters=200)
    coco_r1 = eval_coco_runner(lambda t: m_r1_nhwc(t), ds500, device=device, batch_size=16)

    r1_payload = {
        "round": "R1",
        "title": (
            "FP16 NHWC (channels_last) + Guarded FP32 Reductions (C2PSA/DFL/Detect) + cuDNN bench"
        ),
        "model_b1": b1_nhwc.to_dict(),
        "model_b8": b8_nhwc.to_dict(),
        "e2e_b1": e2e_r1.to_dict(),
        "coco_val500": coco_r1.to_dict(),
        "parity": parity_guarded,
        "ablations": {
            "fp16_nchw_b1_p50_ms": round(b1_nchw.p50_ms, 4),
            "fp16_pure_unprotected_b1_p50_ms": round(b1_pure.p50_ms, 4),
            "fp16_pure_parity": parity_pure,
            "finite_audit": finite_audit,
        },
    }
    save_round_result(OUT_DIR / "rounds.json", "R1", r1_payload)
    print(json.dumps(r1_payload, indent=2))

    # Release R1 references before R2
    torch.cuda.empty_cache()

    # --- R2: Exact Algebraic Fusion (C3k cv1/cv2 + C3k2 residual fold) + Static CUDA Graphs ---
    print("\n=== R2: Exact Algebraic Fusion + Static CUDA Graphs (B1/B8/B16) ===")
    m_r2 = build_yolo11s_fp16(
        device=device,
        channels_last=True,
        guarded=True,
        algebraic_fusion=True,
        use_sdpa=False,
    )
    g_b1 = CudaGraphYoloRunner(m_r2, batch_size=1, channels_last=True, device=device)
    g_b8 = CudaGraphYoloRunner(m_r2, batch_size=8, channels_last=True, device=device)
    g_b16 = CudaGraphYoloRunner(m_r2, batch_size=16, channels_last=True, device=device)

    with torch.inference_mode():
        b1_static = benchmark_model(g_b1.replay_static, batch_size=1, warmup=50, iters=300)
        b1_copy = benchmark_model(lambda: g_b1.run(x1_nhwc), batch_size=1, warmup=50, iters=300)
        b8_static = benchmark_model(g_b8.replay_static, batch_size=8, warmup=30, iters=100)
        b8_copy = benchmark_model(lambda: g_b8.run(x8_nhwc), batch_size=8, warmup=30, iters=100)

    def r2_e2e(rgb: np.ndarray) -> np.ndarray:
        lb, ratio, pad = letterbox_rgb(rgb, new_shape=640)
        t = (
            torch.from_numpy(lb)
            .permute(2, 0, 1)
            .unsqueeze(0)
            .to(device=device, dtype=torch.float16)
            .div_(255.0)
            .to(memory_format=torch.channels_last)
        )
        pred = g_b1.run(t)
        det = non_max_suppression(pred, conf_thres=0.25, iou_thres=0.45, max_det=300)[0]
        arr = det.detach().cpu().numpy()
        if len(arr) > 0:
            arr[:, :4] = rescale_boxes_xyxy(arr[:, :4], rgb.shape[:2], ratio, pad)
        return arr

    with torch.inference_mode():
        e2e_r2 = benchmark_e2e_b1(r2_e2e, ref_frames, warmup=30, iters=200)

    parity_r2 = run_parity_check(g_b1.run, ref_frames, ref_data, device, channels_last=True)
    coco_r2 = eval_coco_runner(g_b16.run, ds500, device=device, batch_size=16)

    r2_payload = {
        "round": "R2",
        "title": "Exact Algebraic Fusion (C3k cv1+cv2, C3k2 residual fold) + Static CUDA Graphs",
        "model_b1": b1_copy.to_dict(),
        "model_b8": b8_copy.to_dict(),
        "e2e_b1": e2e_r2.to_dict(),
        "coco_val500": coco_r2.to_dict(),
        "parity": parity_r2,
        "ablations": {
            "b1_static_replay_p50_ms": round(b1_static.p50_ms, 4),
            "b8_static_replay_p50_ms": round(b8_static.p50_ms, 4),
        },
    }
    save_round_result(OUT_DIR / "rounds.json", "R2", r2_payload)
    print(json.dumps(r2_payload, indent=2))


if __name__ == "__main__":
    main()
