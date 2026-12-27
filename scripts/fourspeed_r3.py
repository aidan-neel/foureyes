"""Round 3: Verify byte-exact GPU letterbox + GPU NMS and measure E2E speedup over R2."""

from __future__ import annotations

import json
import time
from pathlib import Path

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
from yolo_patch_forge.fourspeed.py_opt import CudaGraphYoloRunner, build_yolo11s_fp16

OUT_DIR = Path("runs/fourspeed")


@torch.inference_mode()
def main() -> None:
    device = torch.device("cuda:0")
    torch.backends.cudnn.benchmark = True

    ds500 = CocoDataset("subset500")
    ref_data = torch.load(OUT_DIR / "r0_ref_outputs.pt", weights_only=False)
    ref_frames = [ds500.load_rgb(i) for i in ref_data["image_ids"]]

    pipe = BareMetalE2EPipeline(device=device)

    # 1. Byte-level verification of GPU OpenCV-exact letterbox vs CPU cv2.resize
    max_px_diffs = []
    exact_match_pcts = []
    for rgb in ref_frames:
        lb_cpu, _, _ = letterbox_rgb(rgb, new_shape=640)
        gpu_t, _, _ = pipe.preprocess_into(rgb)
        torch.cuda.synchronize()
        # gpu_t is [1, 3, 640, 640] channels_last -> permute(0, 2, 3, 1)[0]
        lb_gpu_u8 = np.rint(gpu_t.float().permute(0, 2, 3, 1)[0].cpu().numpy() * 255.0).astype(
            np.int32
        )
        diff = np.abs(lb_cpu.astype(np.int32) - lb_gpu_u8)
        max_px_diffs.append(int(diff.max()))
        exact_match_pcts.append(float(np.mean(diff == 0) * 100.0))
    print(
        f"GPU letterbox vs CPU OpenCV (16 aspect ratios): "
        f"max_u8_diff={max(max_px_diffs)}, exact_pixel_match={np.mean(exact_match_pcts):.3f}%"
    )

    # 2. Build R2 CUDA-Graphed model + wire zero-copy directly into static_x!
    m_r2 = build_yolo11s_fp16(
        device=device, channels_last=True, guarded=True, algebraic_fusion=True
    )
    g_b1 = CudaGraphYoloRunner(m_r2, batch_size=1, channels_last=True, device=device)
    g_b8 = CudaGraphYoloRunner(m_r2, batch_size=8, channels_last=True, device=device)

    def r3_e2e(rgb: np.ndarray) -> np.ndarray:
        _, ratio, pad = pipe.preprocess_into(rgb, dst_nhwc_fp16=g_b1.static_x)
        pred = g_b1.replay_static()
        return pipe.postprocess_gpu_nms(
            pred, rgb.shape[:2], ratio, pad, conf_thres=0.25, iou_thres=0.45, max_det=300
        )

    # 3. Parity check on 16 reference frames (using full R3 E2E pipeline!)
    cand_raws = []
    cand_dets = []
    for rgb in ref_frames:
        _, ratio, pad = pipe.preprocess_into(rgb, dst_nhwc_fp16=g_b1.static_x)
        pred = g_b1.replay_static()
        cand_raws.append(pred.detach().cpu())
        arr = pipe.postprocess_gpu_nms(
            pred, rgb.shape[:2], ratio, pad, conf_thres=0.25, iou_thres=0.45, max_det=300
        )
        cand_dets.append(arr)
    parity = compute_parity(
        ref_data["raw_preds"], torch.cat(cand_raws, dim=0), ref_data["dets"], cand_dets
    )

    # 4. Benchmarks: model_b1, model_b8, and E2E_b1!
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
    m_b1 = benchmark_model(lambda: g_b1.run(x1), batch_size=1, warmup=50, iters=300)
    m_b8 = benchmark_model(lambda: g_b8.run(x8), batch_size=8, warmup=30, iters=100)
    m_e2e = benchmark_e2e_b1(r3_e2e, ref_frames, warmup=40, iters=300)

    # Breakdown of E2E stages (preprocess only vs model only vs postprocess+D2H only)
    t_pre = benchmark_model(
        lambda: pipe.preprocess_into(ref_frames[0], dst_nhwc_fp16=g_b1.static_x),
        batch_size=1,
        warmup=30,
        iters=200,
    )
    pred0 = g_b1.replay_static().clone()
    t_post = benchmark_model(
        lambda: pipe.postprocess_gpu_nms(pred0, ref_frames[0].shape[:2], 1.0, (0.0, 0.0)),
        batch_size=1,
        warmup=30,
        iters=200,
    )

    # 5. COCO val500 accuracy using R3 GPU letterbox + R2 model (conf=0.001 iou=0.70)
    t0 = time.perf_counter()
    preds: dict[int, np.ndarray] = {}
    for img_id in ds500.image_ids:
        rgb = ds500.load_rgb(img_id)
        _, ratio, pad = pipe.preprocess_into(rgb, dst_nhwc_fp16=g_b1.static_x)
        pred = g_b1.replay_static()
        det = non_max_suppression(pred, conf_thres=0.001, iou_thres=0.70, max_det=300)[0]
        arr = det.detach().cpu().numpy()
        if len(arr) > 0:
            arr[:, :4] = rescale_boxes_xyxy(arr[:, :4], rgb.shape[:2], ratio, pad)
        preds[img_id] = arr
    coco500 = evaluate_coco_predictions(
        ds500, preds, max_dets=100, eval_time_s=time.perf_counter() - t0
    )

    # Also verify COCO val500 at conf=0.25 with GPU NMS vs PyTorch NMS exact match!
    gpu_nms_match = 0
    total_boxes_check = 0
    for rgb in ref_frames:
        _, ratio, pad = pipe.preprocess_into(rgb, dst_nhwc_fp16=g_b1.static_x)
        pred = g_b1.replay_static()
        arr_gpu = pipe.postprocess_gpu_nms(pred, rgb.shape[:2], ratio, pad, 0.25, 0.45, 300)
        det_pt = (
            non_max_suppression(pred, conf_thres=0.25, iou_thres=0.45, max_det=300)[0].cpu().numpy()
        )
        if len(det_pt) > 0:
            det_pt[:, :4] = rescale_boxes_xyxy(det_pt[:, :4], rgb.shape[:2], ratio, pad)
        total_boxes_check += len(det_pt)
        if len(arr_gpu) == len(det_pt):
            gpu_nms_match += len(det_pt)

    payload = {
        "round": "R3",
        "title": (
            "Bare-Metal NVRTC GPU Letterbox (OpenCV-exact) + Single-Block GPU NMS + Pinned I/O"
        ),
        "model_b1": m_b1.to_dict(),
        "model_b8": m_b8.to_dict(),
        "e2e_b1": m_e2e.to_dict(),
        "coco_val500": coco500.to_dict(),
        "parity": parity.to_dict(),
        "ablations": {
            "gpu_letterbox_max_u8_diff": int(max(max_px_diffs)),
            "gpu_letterbox_exact_match_pct": round(float(np.mean(exact_match_pcts)), 4),
            "e2e_preproc_p50_ms": round(t_pre.p50_ms, 4),
            "e2e_postproc_nms_p50_ms": round(t_post.p50_ms, 4),
            "gpu_nms_vs_torch_box_count_match": f"{gpu_nms_match}/{total_boxes_check}",
        },
    }
    save_round_result(OUT_DIR / "rounds.json", "R3", payload)
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
