"""Evaluate a frozen detector on disjoint COCO slices and their union."""

import hashlib
import json
import sys
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from ultralytics.utils.nms import non_max_suppression

from .coco_eval import CocoDataset, evaluate_coco_predictions, rescale_boxes_xyxy
from .coreml_engine import CoreML
from .metal_bench import ROUNDS, WEIGHTS
from .metal_engine import IR, MetalEngine
from .metal_rounds import PROMOTE
from .mps_bench import _input, _models

METAL = dict(optimization=1, promote=PROMOTE, raw_heads=True, neon=True)


def stock():
    model, _ = _models(WEIGHTS, False, None)

    def predict(rgb):
        x, r, pad = _input(rgb, False)
        raw = model(x).cpu()
        if not torch.isfinite(raw).all():
            raise ValueError("Nonfinite reference")
        d = non_max_suppression(raw, 0.001, 0.70, max_det=300)[0].numpy()
        d[:, :4] = rescale_boxes_xyxy(d[:, :4], rgb.shape[:2], r, pad)
        return d

    return predict


def score(predict, sorted_only=False):
    root = Path("/tmp/fourspeed-coco")
    preds = {}
    result = {}
    seconds = 0
    for subset in ("sorted500", "holdout500", "val1000"):
        ds = CocoDataset(subset, root / "val2017", root / "annotations/instances_val2017.json")
        start = time.perf_counter()
        if subset != "val1000":
            for i in ds.image_ids:
                d = predict(ds.load_rgb(i))
                if not np.isfinite(d).all():
                    raise ValueError(f"Nonfinite detection on {i}")
                preds[i] = d.copy()
            elapsed = time.perf_counter() - start
            seconds += elapsed
        else:
            elapsed = seconds
        result["coco_" + ("val500" if subset == "sorted500" else subset)] = asdict(
            evaluate_coco_predictions(ds, {i: preds[i] for i in ds.image_ids}, eval_time_s=elapsed)
        )
        if sorted_only:
            break
    return result


@torch.inference_mode()
def evaluate(name):
    rounds = json.loads(ROUNDS.read_text())
    if hashlib.sha256(WEIGHTS.read_bytes()).hexdigest() != rounds["R0"]["weights_sha256"]:
        raise ValueError("R0 checkpoint mismatch")
    if name == "metal":
        binary = Path(json.loads(IR.read_text())["weights_file"])
        if not binary.is_absolute() or not binary.exists():
            binary = IR.parent / binary.name
        if (
            hashlib.sha256(binary.read_bytes()).hexdigest()
            != rounds["R3"]["native_meta"]["ir_sha256"]
        ):
            raise ValueError("R3 IR weights mismatch")
    if name == "R0":
        return score(stock())
    with MetalEngine(**METAL) if name == "metal" else CoreML(int(name), "ALL") as e:
        return score(lambda rgb: e.run_e2e_rgb(rgb, 0.001, 0.7))


if __name__ == "__main__":
    for name in sys.argv[1:]:
        print(name, json.dumps(evaluate(name), allow_nan=False), flush=True)
