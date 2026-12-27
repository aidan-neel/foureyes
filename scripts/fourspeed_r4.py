"""Round 4+: Benchmark, parity, op-profile, and COCO val500 evaluator for Native FourSpeed."""

from __future__ import annotations

import argparse
import json
import os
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
from yolo_patch_forge.fourspeed.e2e_cuda import BareMetalE2EPipeline
from yolo_patch_forge.fourspeed.native_engine import NativeFourSpeedEngine

OUT_DIR = Path("runs/fourspeed")


class _StaticPtrView:
    """Tiny wrapper exposing a raw CUDA device pointer as `.data_ptr()` for zero-copy NVRTC."""

    def __init__(self, ptr: int, shape: tuple[int, ...] = (1, 84, 8400)) -> None:
        self._ptr = ptr
        self.shape = shape

    def data_ptr(self) -> int:
        return self._ptr


@torch.inference_mode()
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--round", default="R4")
    parser.add_argument(
        "--title",
        default=(
            "Bare-Metal C++ / cuDNN 9.19 Runtime-Compiled Fused Graph Engine + NVRTC + CUDA Graph"
        ),
    )
    parser.add_argument("--ir", default="runs/fourspeed/yolo11s_ir.json")
    parser.add_argument("--sparse-e2e", action="store_true")
    parser.add_argument("--rgb-e2e", action="store_true")
    parser.add_argument("--skip-coco", action="store_true")
    parser.add_argument("--no-save", action="store_true")
    args = parser.parse_args()

    device = torch.device("cuda:0")
    ds500 = CocoDataset("subset500")
    ref_data = torch.load(OUT_DIR / "r0_ref_outputs.pt", weights_only=False)
    ref_frames = [ds500.load_rgb(i) for i in ref_data["image_ids"]]

    t_init0 = time.perf_counter()
    eng = NativeFourSpeedEngine(ir_json_path=args.ir, device=device)
    eng.prepare(1)
    eng.prepare(8)
    eng.prepare(16)
    cold_init_s = time.perf_counter() - t_init0

    fstats = eng.fusion_stats()
    mstats_b1 = eng.memory_stats(1)
    mstats_b8 = eng.memory_stats(8)
    print(f"Engine cold init: {cold_init_s:.2f}s | Fusion: {fstats} | Native VRAM B1: {mstats_b1}")

    # Zero-copy E2E wiring directly into engine's static B=1 input & output GPU buffers!
    pipe = BareMetalE2EPipeline(device=device)
    d_in_b1, d_out_b1 = eng.get_static_io_ptrs(1)
    in_view = _StaticPtrView(d_in_b1, (1, 3, 640, 640))
    out_view = _StaticPtrView(d_out_b1, (1, 84, 8400))

    # 1. Exact parity on 16 reference frames (pure model path + full E2E path)
    cand_raws = []
    cand_dets = []
    for rgb in ref_frames:
        lb, ratio, pad = letterbox_rgb(rgb, new_shape=640)
        x = (
            torch.from_numpy(lb)
            .permute(2, 0, 1)
            .unsqueeze(0)
            .to(device=device, dtype=torch.float16)
            .div_(255.0)
            .to(memory_format=torch.channels_last)
        )
        pred = eng.run(x).clone()
        torch.cuda.synchronize()
        cand_raws.append(pred.cpu())
        det = non_max_suppression(pred, conf_thres=0.25, iou_thres=0.45, max_det=300)[0]
        arr = det.detach().cpu().numpy()
        if len(arr) > 0:
            arr[:, :4] = rescale_boxes_xyxy(arr[:, :4], rgb.shape[:2], ratio, pad)
        cand_dets.append(arr)

    parity = compute_parity(
        ref_data["raw_preds"], torch.cat(cand_raws, dim=0), ref_data["dets"], cand_dets
    )
    print("Model Parity vs R0 FP32:", json.dumps(parity.to_dict(), indent=2))

    # 2. Benchmarks: model_b1, model_b8, and zero-copy E2E_b1!
    x1 = (
        torch.randn(1, 3, 640, 640, device=device, dtype=torch.float16)
        .clamp(0, 1)
        .to(memory_format=torch.channels_last)
    )
    x8 = (
        torch.randn(8, 3, 640, 640, device=device, dtype=torch.float16)
        .clamp(0, 1)
        .to(memory_format=torch.channels_last)
    )
    out1 = torch.empty((1, 84, 8400), device=device, dtype=torch.float32)
    out8 = torch.empty((8, 84, 8400), device=device, dtype=torch.float32)

    m_b1_static = benchmark_model(lambda: eng.run_static(1), batch_size=1, warmup=80, iters=400)
    m_b1 = benchmark_model(lambda: eng.run(x1, out1), batch_size=1, warmup=80, iters=400)
    m_b8_static = benchmark_model(lambda: eng.run_static(8), batch_size=8, warmup=40, iters=150)
    m_b8 = benchmark_model(lambda: eng.run(x8, out8), batch_size=8, warmup=40, iters=150)

    def run_e2e_native(rgb: np.ndarray) -> np.ndarray:
        if args.rgb_e2e:
            return eng.run_e2e_rgb(rgb, conf_thres=0.25, iou_thres=0.45, max_det=300)
        _, ratio, pad = pipe.preprocess_into(rgb, dst_nhwc_fp16=in_view)  # type: ignore[arg-type]
        if args.sparse_e2e:
            return eng.run_e2e_sparse(
                d_in_b1,
                rgb.shape[:2],
                ratio,
                pad,
                conf_thres=0.25,
                iou_thres=0.45,
                max_det=300,
            )
        eng.run_static(1)
        return pipe.postprocess_gpu_nms(
            out_view,  # type: ignore[arg-type]
            rgb.shape[:2],
            ratio,
            pad,
            conf_thres=0.25,
            iou_thres=0.45,
            max_det=300,
        )

    e2e_mode = "rgb_cpp" if args.rgb_e2e else ("sparse" if args.sparse_e2e else "dense")
    e2e_dets = [run_e2e_native(rgb) for rgb in ref_frames]
    e2e_parity = compute_parity(
        ref_data["raw_preds"], torch.cat(cand_raws, dim=0), ref_data["dets"], e2e_dets
    )
    print(f"E2E ({e2e_mode}) Parity vs R0 FP32:", json.dumps(e2e_parity.to_dict(), indent=2))

    m_e2e = benchmark_e2e_b1(run_e2e_native, ref_frames, warmup=50, iters=300)

    # 3. Per-op profile for next optimization rounds!
    prof_b1_path = OUT_DIR / f"{args.round.lower()}_profile_b1.json"
    prof_b8_path = OUT_DIR / f"{args.round.lower()}_profile_b8.json"
    eng.profile_ops(1, prof_b1_path)
    eng.profile_ops(8, prof_b8_path)

    # 4. COCO val500 accuracy (exact B=16 with deterministic tail)
    coco_dict = None
    if not args.skip_coco:
        t0 = time.perf_counter()
        preds: dict[int, np.ndarray] = {}
        ids = ds500.image_ids
        bs = 16
        out16 = torch.empty((bs, 84, 8400), device=device, dtype=torch.float32)
        for start in range(0, len(ids), bs):
            chunk = ids[start : start + bs]
            actual_n = len(chunk)
            imgs_lb = []
            metas = []
            for img_id in chunk:
                rgb = ds500.load_rgb(img_id)
                lb, ratio, pad = letterbox_rgb(rgb, new_shape=640)
                imgs_lb.append(lb)
                metas.append((img_id, rgb.shape[:2], ratio, pad))
            while len(imgs_lb) < bs:
                imgs_lb.append(imgs_lb[-1])
            batch = np.stack(imgs_lb, axis=0)
            x = (
                torch.from_numpy(batch)
                .permute(0, 3, 1, 2)
                .to(device=device, dtype=torch.float16)
                .div_(255.0)
                .to(memory_format=torch.channels_last)
            )
            pred = eng.run(x, out16)[:actual_n]
            dets = non_max_suppression(pred, conf_thres=0.001, iou_thres=0.70, max_det=300)
            for (img_id, orig_hw, ratio, pad), det in zip(metas, dets, strict=True):
                arr = det.detach().cpu().numpy()
                if len(arr) > 0:
                    arr[:, :4] = rescale_boxes_xyxy(arr[:, :4], orig_hw, ratio, pad)
                preds[img_id] = arr
        coco500 = evaluate_coco_predictions(
            ds500, preds, max_dets=100, eval_time_s=time.perf_counter() - t0
        )
        coco_dict = coco500.to_dict()

    payload: dict[str, Any] = {
        "round": args.round,
        "title": args.title,
        "model_b1": m_b1.to_dict(),
        "model_b8": m_b8.to_dict(),
        "e2e_b1": m_e2e.to_dict(),
        "coco_val500": coco_dict,
        "parity": parity.to_dict(),
        "e2e_parity": e2e_parity.to_dict(),
        "native_meta": {
            "cold_init_s": round(cold_init_s, 3),
            "b1_static_p50_ms": round(m_b1_static.p50_ms, 4),
            "b8_static_p50_ms": round(m_b8_static.p50_ms, 4),
            "sparse_e2e": bool(args.sparse_e2e),
            "rgb_e2e": bool(args.rgb_e2e),
            "env": {
                k: os.environ.get(k, "")
                for k in (
                    "FS_AUTOTUNE",
                    "FS_PLAN_CACHE",
                    "FS_FP16_ACC",
                    "FS_MULTI_STREAM",
                    "FS_ZERO_COPY",
                    "FS_C2PSA_FP16_ACC",
                )
            },
            "fusion_stats": fstats,
            "native_vram_b1": mstats_b1,
            "native_vram_b8": mstats_b8,
        },
    }
    if not args.no_save:
        save_round_result(OUT_DIR / "rounds.json", args.round, payload)
    print(json.dumps(payload, indent=2))
    eng.close()


if __name__ == "__main__":
    main()
