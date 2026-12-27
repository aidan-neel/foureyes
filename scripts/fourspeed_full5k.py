"""Final full 5,000-image COCO val2017 accuracy & E2E verification for FourSpeed."""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
from ultralytics.utils.nms import non_max_suppression

from yolo_patch_forge.fourspeed import (
    CocoDataset,
    evaluate_coco_predictions,
    letterbox_rgb,
    rescale_boxes_xyxy,
)
from yolo_patch_forge.fourspeed.native_engine import NativeFourSpeedEngine

OUT_DIR = Path("runs/fourspeed")


@torch.inference_mode()
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ir", default="runs/fourspeed/yolo11s_ir_v2.json")
    parser.add_argument("--tag", default="R8_final")
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--out", default="runs/fourspeed/final_coco5000.json")
    args = parser.parse_args()

    device = torch.device("cuda:0")
    ds5k = CocoDataset("full5000")
    eng = NativeFourSpeedEngine(ir_json_path=args.ir, device=device)
    eng.prepare(args.batch)

    t0 = time.perf_counter()
    preds: dict[int, np.ndarray] = {}
    ids = ds5k.image_ids
    bs = args.batch
    out_buf = torch.empty((bs, 84, 8400), device=device, dtype=torch.float32)

    for start in range(0, len(ids), bs):
        chunk = ids[start : start + bs]
        actual_n = len(chunk)
        imgs_lb = []
        metas = []
        for img_id in chunk:
            rgb = ds5k.load_rgb(img_id)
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
        pred = eng.run(x, out_buf)[:actual_n]
        dets = non_max_suppression(pred, conf_thres=0.001, iou_thres=0.70, max_det=300)
        for (img_id, orig_hw, ratio, pad), det in zip(metas, dets, strict=True):
            arr = det.detach().cpu().numpy()
            if len(arr) > 0:
                arr[:, :4] = rescale_boxes_xyxy(arr[:, :4], orig_hw, ratio, pad)
            preds[img_id] = arr

    res = evaluate_coco_predictions(ds5k, preds, max_dets=100, eval_time_s=time.perf_counter() - t0)
    payload = {
        "tag": args.tag,
        "ir": args.ir,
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
        "coco_val5000": res.to_dict(),
    }
    Path(args.out).write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps(payload, indent=2))
    eng.close()


if __name__ == "__main__":
    main()
