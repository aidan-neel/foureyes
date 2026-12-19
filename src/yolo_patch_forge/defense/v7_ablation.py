"""Validation-only suite loading, fixed-threshold metrics and paired bootstrap for v7 ablations.

Only `val` and the three `val_*_stress` suites are readable here; any record whose split is not
`val` aborts the run, so held-out suites can never leak into calibration or selection.
"""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from yolo_patch_forge.defense.metrics import auroc
from yolo_patch_forge.defense.v3_metrics import V3SampleResult, _headline_f1, v3_val_report
from yolo_patch_forge.defense.v3_schema import V3SampleRecord, load_v3_sample, read_v3_fit_index
from yolo_patch_forge.defense.v4_build import V4_CACHE_DIR, load_v4_sample, read_v4_suite
from yolo_patch_forge.defense.v5_data import V5_CACHE_DIR
from yolo_patch_forge.defense.v6_data import V6_CACHE_DIR

VAL_CACHE = Path("runs/defense_v4/cache/v3_shadow")
STRESS = {
    "val_physical_stress": V4_CACHE_DIR,
    "val_webcam_stress": V5_CACHE_DIR,
    "val_motion_stress": V6_CACHE_DIR,
}
PIXEL_THRESHOLD = 0.30
FOCUS = ("backlight_dark", "unseen_detector")


class ValFrames(Dataset):
    def __init__(self, records: list[V3SampleRecord], folder: Path | None) -> None:
        self.records, self.folder = records, folder

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int):
        record = self.records[index]
        if self.folder is None:
            sample = load_v3_sample(record, VAL_CACHE)
            image, mask = sample.image, sample.mask
        else:
            image, mask = load_v4_sample(self.folder, record)
        return torch.from_numpy(image).permute(2, 0, 1), torch.from_numpy(mask & bool(record.label))


def load_val_suite(suite: str, max_per_cell: int):
    if suite == "val":
        folder, rows = None, [(r, None) for r in read_v3_fit_index("val", VAL_CACHE)]
    else:
        folder, rows = read_v4_suite(suite, STRESS[suite])
    if any(record.suite != "val" for record, _ in rows):
        raise ValueError(f"{suite} holds non-val records; refusing to touch held-out data")
    records, cells, seen = [], [], defaultdict(int)
    for record, raw in rows:
        cell = record.domain
        if raw is not None:
            tag = raw.get("cell") or record.view_id or str(raw.get("source_tag", ""))
            cell = str(tag).removeprefix("stress:").removeprefix("v6_motion:")
            cell = cell.split("_benign_", 1)[0]
        if max_per_cell and seen[(cell, record.label)] >= max_per_cell:
            continue
        seen[(cell, record.label)] += 1
        records.append(record)
        cells.append(cell)
    return records, cells, folder


def val_metrics(records: list[V3SampleRecord], arrays: dict) -> dict:
    results = [
        V3SampleResult(
            sample_id=r.sample_id,
            score=float(s),
            iou=None if np.isnan(i) else float(i),
            pred_pixels=int(p),
            fp_pixels_outside_gt=int(f),
        )
        for r, s, i, p, f in zip(
            records, *(arrays[k] for k in ("score", "iou", "pred_pixels", "fp_pixels")), strict=True
        )
    ]
    report = v3_val_report(records, results, PIXEL_THRESHOLD)
    _, f1_5, _, recall_5, mauroc, miou = _headline_f1(report)
    coco = report.clean_coco.fpr_at_5 if report.clean_coco else None
    return {
        "thr_at_5": report.thr_at_5,
        "thr_at_1": report.thr_at_1,
        "J": report.J,
        "preP_J": report.J + report.P,
        "clean_coco_fpr_at_5": coco,
        "f1_at_5": f1_5,
        "recall_at_5": recall_5,
        "mean_auroc": mauroc,
        "mean_iou": miou,
    }


def stress_metrics(records, cells, arrays: dict, thr: float) -> tuple[dict, dict]:
    split: dict[str, tuple[list[float], list[float]]] = defaultdict(lambda: ([], []))
    for record, cell, score in zip(records, cells, arrays["score"], strict=True):
        split[cell][0 if record.label else 1].append(float(score))
    rows, strata = {}, {}
    for cell, (pos, neg) in split.items():
        p, n = np.asarray(pos), np.asarray(neg)
        strata[cell] = (p, n)
        rows[cell] = {
            "positives": len(p),
            "negatives": len(n),
            "recall": float((p >= thr).mean()) if len(p) else 0.0,
            "fpr": float((n >= thr).mean()) if len(n) else 0.0,
            "auroc": auroc(pos + neg, [1] * len(pos) + [0] * len(neg)) or 0.0,
        }
    worst = min(rows, key=lambda name: rows[name]["recall"])
    summary = {
        "mean_recall": float(np.mean([r["recall"] for r in rows.values()])),
        "worst_cell": worst,
        "worst_recall": rows[worst]["recall"],
        "mean_auroc": float(np.mean([r["auroc"] for r in rows.values()])),
        "mean_fpr": float(np.mean([r["fpr"] for r in rows.values()])),
        "cells": rows,
    }
    return summary, strata


def _auc(pos: np.ndarray, neg: np.ndarray) -> np.ndarray:
    diff = pos[:, :, None] - neg[:, None, :]
    return (diff > 0).mean((1, 2)) + 0.5 * (diff == 0).mean((1, 2))


def paired_bootstrap(cand: dict, base: dict, thr_c: float, thr_b: float, n: int, seed: int) -> dict:
    """Paired, cell-stratified bootstrap of mean stress Recall@5% and AUROC deltas."""
    rng = np.random.default_rng(seed)
    d_rec, d_auc = np.zeros(n), np.zeros(n)
    keys = [k for k, (p, neg) in cand.items() if len(p) and len(neg)]
    for key in keys:
        (cp, cn), (bp, bn) = cand[key], base[key]
        ip, ineg = (
            rng.integers(len(cp), size=(n, len(cp))),
            rng.integers(len(cn), size=(n, len(cn))),
        )
        d_rec += (cp[ip] >= thr_c).mean(1) - (bp[ip] >= thr_b).mean(1)
        d_auc += _auc(cp[ip], cn[ineg]) - _auc(bp[ip], bn[ineg])

    def ci(d: np.ndarray) -> list[float]:
        d = d / max(1, len(keys))
        return [float(d.mean()), *np.percentile(d, [2.5, 97.5]).tolist()]

    return {"delta_mean_recall_at_5": ci(d_rec), "delta_mean_auroc": ci(d_auc), "resamples": n}


def _pct(value: float | None) -> str:
    return "n/a" if value is None else f"{value * 100:.1f}"


def markdown_table(report: dict) -> str:
    lines = [
        "| Candidate | thr@5 | preP J | COCO FPR@5 | Phys mean/worst | backlit/unseen "
        "| Web mean/worst | Motion mean/worst | dRecall [95% CI] | dAUROC [95% CI] | p50/p95 ms |",
        "|---" * 11 + "|",
    ]
    for name, e in report.items():
        val, st, bs = e["val"], e["stress"], e["bootstrap_vs_baseline"]
        phys = st["val_physical_stress"]
        focus = "/".join(_pct(phys["cells"].get(c, {}).get("recall")) for c in FOCUS)
        mw = [f"{_pct(st[s]['mean_recall'])}/{_pct(st[s]['worst_recall'])}" for s in STRESS]
        r, a = bs["delta_mean_recall_at_5"], bs["delta_mean_auroc"]
        bench = e.get("bench")
        ms = f"{bench['p50_ms']:.1f}/{bench['p95_ms']:.1f}" if bench else "skipped"
        lines.append(
            f"| {name} | {val['thr_at_5']:.3f} | {val['preP_J']:.4f} "
            f"| {_pct(val['clean_coco_fpr_at_5'])} | {mw[0]} | {focus} | {mw[1]} | {mw[2]} "
            f"| {r[0] * 100:+.1f} [{r[1] * 100:+.1f}, {r[2] * 100:+.1f}] "
            f"| {a[0]:+.4f} [{a[1]:+.4f}, {a[2]:+.4f}] | {ms} |"
        )
    return "\n".join(lines)
