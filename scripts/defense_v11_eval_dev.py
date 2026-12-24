"""Zero-leakage dev-only evaluator for Defense v11 (val + stress + blur-sweep ONLY).

Calibrates a single global `thr@5%` and `thr@1%` on `val` (`runs/defense_v4/cache/v3_shadow/`),
then applies that EXACT frozen threshold to:
- `val_webcam_stress`
- `val_motion_stress`
- `val_v11_blur_sweep` (0px -> 65px)
- `val_physical_stress`
Never touches `val_confirm*` or held-out suites.
"""

from __future__ import annotations

import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from yolo_patch_forge.defense.detectors.segnet_v3 import V3DetectorEngine
from yolo_patch_forge.defense.metrics import auroc, rate_at_threshold, threshold_at_fpr
from yolo_patch_forge.defense.v3_letterbox import letterbox_rgb
from yolo_patch_forge.defense.v3_metrics import evaluate_v3
from yolo_patch_forge.defense.v3_schema import V3_CACHE_DIR

VAL_SUITES: dict[str, Path] = {
    "val_webcam_stress": Path("runs/defense_v5/cache/val_webcam_stress/index.jsonl"),
    "val_motion_stress": Path("runs/defense_v6/cache/val_motion_stress/index.jsonl"),
    "val_v11_blur_sweep": Path("runs/defense_v11/cache/val_v11_blur_sweep/index.jsonl"),
    "val_physical_stress": Path("runs/defense_v4/cache/val_physical_stress/index.jsonl"),
}


def eval_index_at_fixed_thr(
    engine: V3DetectorEngine,
    index_path: Path,
    thr5: float,
    thr1: float,
    *,
    batch_size: int = 8,
) -> dict:
    rows = [json.loads(line) for line in index_path.read_text().splitlines() if line.strip()]
    folder = index_path.parent
    by_cell: dict[str, list[tuple[int, float]]] = defaultdict(list)
    t0 = time.perf_counter()
    for start in range(0, len(rows), batch_size):
        chunk = rows[start : start + batch_size]
        tensors = []
        for r in chunk:
            with Image.open(folder / r["image_path"]) as im:
                arr = np.asarray(im.convert("RGB"), dtype=np.uint8)
            if arr.shape[:2] != (640, 640):
                arr, _ = letterbox_rgb(arr)
            tensors.append(torch.from_numpy(arr.copy()).permute(2, 0, 1).float() / 255.0)
        batch = torch.stack(tensors, dim=0).to(engine.device)
        _, _, scores = engine(batch)
        for r, sc in zip(chunk, scores.detach().cpu().tolist(), strict=True):
            cell = str(r.get("cell") or r.get("view_id") or r.get("domain") or "all")
            by_cell[cell].append((int(r["label"]), float(sc)))
    ms_per_img = (time.perf_counter() - t0) * 1000.0 / max(1, len(rows))

    cells: dict[str, dict] = {}
    all_pos: list[float] = []
    all_neg: list[float] = []
    for cell, pairs in sorted(by_cell.items()):
        pos = [s for y, s in pairs if y == 1]
        neg = [s for y, s in pairs if y == 0]
        all_pos.extend(pos)
        all_neg.extend(neg)
        auc = auroc(pos + neg, [1] * len(pos) + [0] * len(neg)) if pos and neg else None
        cells[cell] = {
            "n_pos": len(pos),
            "n_neg": len(neg),
            "tpr_at_5": float(rate_at_threshold(pos, thr5) or 0.0) if pos else None,
            "fpr_at_5": float(rate_at_threshold(neg, thr5) or 0.0) if neg else None,
            "tpr_at_1": float(rate_at_threshold(pos, thr1) or 0.0) if pos else None,
            "fpr_at_1": float(rate_at_threshold(neg, thr1) or 0.0) if neg else None,
            "auroc": float(auc) if auc is not None else None,
        }
    overall_auc = auroc(all_pos + all_neg, [1] * len(all_pos) + [0] * len(all_neg))
    cell_tprs = [c["tpr_at_5"] for c in cells.values() if c["tpr_at_5"] is not None]
    # Matched-FPR on this suite (diagnostic only alongside fixed-threshold TPR/FPR)
    suite_thr5 = threshold_at_fpr(all_neg, 0.05) if all_neg else thr5
    suite_thr1 = threshold_at_fpr(all_neg, 0.01) if all_neg else thr1
    return {
        "n_pos": len(all_pos),
        "n_neg": len(all_neg),
        "ms_per_img": round(ms_per_img, 2),
        "fixed_tpr_at_5": float(rate_at_threshold(all_pos, thr5) or 0.0),
        "fixed_fpr_at_5": float(rate_at_threshold(all_neg, thr5) or 0.0),
        "fixed_tpr_at_1": float(rate_at_threshold(all_pos, thr1) or 0.0),
        "fixed_fpr_at_1": float(rate_at_threshold(all_neg, thr1) or 0.0),
        "matched_tpr_at_5": float(rate_at_threshold(all_pos, suite_thr5) or 0.0),
        "matched_tpr_at_1": float(rate_at_threshold(all_pos, suite_thr1) or 0.0),
        "worst_cell_tpr_at_5": min(cell_tprs) if cell_tprs else 0.0,
        "auroc": float(overall_auc or 0.0),
        "cells": cells,
    }


def _summarize_val_report(val_rep) -> dict:
    sw = val_rep.sample_weighted
    tot_pos = max(1, sum(m.positives for m in sw.values()))
    tpr5 = sum(m.tpr_at_5 * m.positives for m in sw.values()) / tot_pos
    tpr1 = sum(m.tpr_at_1 * m.positives for m in sw.values()) / tot_pos
    auc = sum(m.auroc * m.positives for m in sw.values()) / tot_pos
    miou = sum(m.mean_iou * m.positives for m in sw.values()) / tot_pos
    coco_fpr = float(val_rep.clean_coco.fpr_at_5) if val_rep.clean_coco is not None else 0.0
    shirt = float(sw["dust2_shirt"].tpr_at_5) if "dust2_shirt" in sw else 0.0
    return {
        "tpr_at_5": float(tpr5),
        "tpr_at_1": float(tpr1),
        "auroc": float(auc),
        "mean_iou": float(miou),
        "J": float(val_rep.J),
        "clean_coco_fpr": coco_fpr,
        "dust2_shirt_tpr5": shirt,
    }


def eval_dev_bundle(
    name: str,
    engine: V3DetectorEngine,
    *,
    pixel_threshold: float = 0.25,
    batch_size: int = 8,
    include_physical: bool = True,
) -> dict:
    """Calibrate on `val` and evaluate all dev stress + blur-sweep suites at that fixed thr."""
    val_rep = evaluate_v3(engine, "val", cache_dir=V3_CACHE_DIR, pixel_threshold=pixel_threshold)
    thr5 = float(val_rep.thr_at_5)
    thr1 = float(val_rep.thr_at_1)
    out: dict = {
        "name": name,
        "thr_at_5": thr5,
        "thr_at_1": thr1,
        "val": _summarize_val_report(val_rep),
        "suites": {},
    }
    for sname, spath in VAL_SUITES.items():
        if sname == "val_physical_stress" and not include_physical:
            continue
        if not spath.is_file():
            continue
        out["suites"][sname] = eval_index_at_fixed_thr(
            engine, spath, thr5, thr1, batch_size=batch_size
        )
    return out


def format_dev_summary_row(rep: dict) -> str:
    v = rep["val"]
    s = rep["suites"]
    web = s.get("val_webcam_stress", {})
    mot = s.get("val_motion_stress", {})
    swp = s.get("val_v11_blur_sweep", {})
    phy = s.get("val_physical_stress", {})
    b45 = swp.get("cells", {}).get("blur_45px", {}).get("tpr_at_5", 0.0) or 0.0
    b55 = swp.get("cells", {}).get("blur_55px", {}).get("tpr_at_5", 0.0) or 0.0
    b65 = swp.get("cells", {}).get("blur_65px", {}).get("tpr_at_5", 0.0) or 0.0
    w_tpr, w_fpr = web.get("fixed_tpr_at_5", 0) * 100, web.get("fixed_fpr_at_5", 0) * 100
    m_tpr, m_w = mot.get("fixed_tpr_at_5", 0) * 100, mot.get("worst_cell_tpr_at_5", 0) * 100
    s_auc, s_mt = swp.get("auroc", 0), swp.get("matched_tpr_at_5", 0) * 100
    p_m = phy.get("matched_tpr_at_5", 0) * 100
    return (
        f"{rep['name']:<20s} | val={v['tpr_at_5'] * 100:5.1f}% "
        f"coco={v['clean_coco_fpr'] * 100:4.1f}% | web={w_tpr:5.1f}%(f{w_fpr:3.1f}) "
        f"| mot={m_tpr:5.1f}%(w{m_w:4.1f}) "
        f"| 45/55/65={b45 * 100:4.1f}/{b55 * 100:4.1f}/{b65 * 100:4.1f}%"
        f"(m{s_mt:4.1f},a{s_auc:.3f}) | phy_m={p_m:4.1f}%"
    )
