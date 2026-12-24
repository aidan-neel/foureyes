"""Score Defense v14 train negatives once with frozen v13_fable.pt (pool12) for epoch-0 mining."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageFile

from yolo_patch_forge.defense.detectors.segnet_v3 import (
    ScoreRule,
    V3DetectorEngine,
    V3InferenceConfig,
)
from yolo_patch_forge.defense.v3_letterbox import letterbox_rgb
from yolo_patch_forge.defense.v3_schema import V3_CACHE_DIR, V3SampleRecord, v3_suite_dir
from yolo_patch_forge.defense.v3_train_data import load_train_records

ImageFile.LOAD_TRUNCATED_IMAGES = True

V13_BUNDLE = Path("runs/defense_v13/exports/v13_fable.pt")
EXTRA_INDEX = ",".join(
    [
        "runs/defense_v3/cache/photoreal_real_index.jsonl",
        "runs/defense_v4/cache/v4_train/index.jsonl",
        "runs/defense_v14/cache/v4_train_hard_phys_filtered.jsonl",
        "runs/defense_v5/cache/v5_train_webcam/index.jsonl",
        "runs/defense_v11/cache/v11_train_motion/index.jsonl",
        "runs/defense_v14/cache/v14_train_phys_twins/index.jsonl",
        "runs/defense_v14/cache/v14_train_tail_neg/index.jsonl",
    ]
)
OUT_PATH = Path("runs/defense_v14/mined_train_neg_scores.json")


def _record_img_path(rec: V3SampleRecord) -> Path:
    p = Path(rec.image_path)
    return p if p.is_absolute() else (v3_suite_dir(rec.suite, V3_CACHE_DIR) / p)


def main() -> None:
    t0 = time.perf_counter()
    records = load_train_records(V3_CACHE_DIR, EXTRA_INDEX)
    negs = [r for r in records if not r.label]
    print(f"Mining {len(negs)} training negatives with frozen {V13_BUNDLE}...", flush=True)

    cfg = V3InferenceConfig(
        checkpoints=(V13_BUNDLE,),
        weights=(0.55, 0.45),
        scales=(1.0,),
        hflip=False,
        roi_refine=None,
        score_rule=ScoreRule(kind="pool12"),
        fusion_mode="prob",
        cascade_gray_zone=(None, 4.0),
        cascade_fade_width=1.5,
        input_size=576,
        mps_fp16=True,
        native_fp16=True,
        cuda_graph=False,
        collapse_fpn=True,
    )
    eng = V3DetectorEngine(cfg, device="cuda")

    scores_by_id: dict[str, float] = {}
    batch_size = 16
    with torch.inference_mode():
        for start in range(0, len(negs), batch_size):
            chunk = negs[start : start + batch_size]
            tensors = []
            for rec in chunk:
                with Image.open(_record_img_path(rec)) as im:
                    arr = np.asarray(im.convert("RGB"), dtype=np.uint8)
                if arr.shape[:2] != (640, 640):
                    arr, _ = letterbox_rgb(arr)
                tensors.append(torch.from_numpy(arr.copy()).permute(2, 0, 1).float() / 255.0)
            batch = torch.stack(tensors, dim=0).to("cuda", non_blocking=True)
            _, _, sc = eng(batch)
            for rec, val in zip(chunk, sc.detach().cpu().tolist(), strict=True):
                scores_by_id[rec.sample_id] = round(float(val), 4)
            if (start // batch_size + 1) % 50 == 0 or start + batch_size >= len(negs):
                done = min(len(negs), start + batch_size)
                print(f"  mined {done}/{len(negs)} ({time.perf_counter() - t0:.1f}s)", flush=True)

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(scores_by_id))
    vals = np.array(list(scores_by_id.values()), dtype=np.float32)
    print(
        f"Saved {len(scores_by_id)} mined scores -> {OUT_PATH} in {time.perf_counter() - t0:.1f}s "
        f"(p50={np.median(vals):.2f}, p90={np.quantile(vals, 0.9):.2f}, "
        f"p99={np.quantile(vals, 0.99):.2f}, max={vals.max():.2f})",
        flush=True,
    )
    del eng
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
