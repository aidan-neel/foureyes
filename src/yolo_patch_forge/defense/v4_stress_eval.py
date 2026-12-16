"""Per-cell physical stress evaluator for defense v4 V3DetectorEngine checkpoints."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from yolo_patch_forge.defense.metrics import auroc, mask_iou, rate_at_threshold, threshold_at_fpr
from yolo_patch_forge.defense.v3_schema import V3SampleRecord
from yolo_patch_forge.defense.v4_build import (
    STRESS_CELLS,
    V4_CACHE_DIR,
    load_v4_sample,
    read_v4_suite,
)


def eval_physical_stress(
    engine,
    suite: str = "val_physical_stress",
    cache_dir: Path = V4_CACHE_DIR,
    pixel_threshold: float = 0.5,
) -> dict:
    """Score every stress cell and print a per-cell metric table plus worst TPR@5%."""
    folder, rows = read_v4_suite(suite, cache_dir)
    groups: dict[str, list[V3SampleRecord]] = defaultdict(list)
    for record, raw in rows:
        cell = record.view_id or str(raw.get("source_tag", "")).removeprefix("stress:")
        groups[cell].append(record)
    ordered = [cell for cell in STRESS_CELLS if cell in groups]
    ordered += sorted(cell for cell in groups if cell not in STRESS_CELLS)
    cells = {}
    for cell in ordered:
        pos_scores, neg_scores, ious = [], [], []
        for record in groups[cell]:
            image, mask = load_v4_sample(folder, record)
            tensor = torch.from_numpy(image).permute(2, 0, 1)[None].float() / 255.0
            probabilities, _, scores = engine(tensor)
            score = float(scores.item())
            prob = probabilities[0, 0].cpu().numpy()
            truth = mask & bool(record.label)
            if record.label:
                pos_scores.append(score)
                ious.append(mask_iou(prob >= pixel_threshold, truth))
            else:
                neg_scores.append(score)
        n_pos, n_neg = len(pos_scores), len(neg_scores)
        auc = auroc(pos_scores + neg_scores, [1] * n_pos + [0] * n_neg) or 0.0
        if n_neg:
            thr1, thr5 = threshold_at_fpr(neg_scores, 0.01), threshold_at_fpr(neg_scores, 0.05)
            tpr1 = rate_at_threshold(pos_scores, thr1) or 0.0
            tpr5 = rate_at_threshold(pos_scores, thr5) or 0.0
            fpr1 = rate_at_threshold(neg_scores, thr1) or 0.0
            fpr5 = rate_at_threshold(neg_scores, thr5) or 0.0
        else:
            tpr1 = tpr5 = fpr1 = fpr5 = 0.0
        tp5, fp5, fn5 = tpr5 * n_pos, fpr5 * n_neg, (1.0 - tpr5) * n_pos
        f1_5 = 2.0 * tp5 / max(1e-9, 2.0 * tp5 + fp5 + fn5)
        cells[cell] = {
            "positives": n_pos,
            "negatives": n_neg,
            "auroc": float(auc),
            "tpr_at_1": float(tpr1),
            "tpr_at_5": float(tpr5),
            "fpr_at_1": float(fpr1),
            "fpr_at_5": float(fpr5),
            "f1_at_5": float(f1_5),
            "mean_iou": float(np.mean(ious)) if ious else 0.0,
        }
    worst_cell = min(cells, key=lambda name: cells[name]["tpr_at_5"]) if cells else None
    worst_tpr = cells[worst_cell]["tpr_at_5"] if worst_cell else 0.0
    header = (
        f"{'cell':<18} {'n+':>4} {'n-':>4} {'AUROC':>6} {'TPR@1%':>7} {'TPR@5%':>7} "
        f"{'FPR@1%':>7} {'FPR@5%':>7} {'F1@5%':>7} {'mIoU':>6}"
    )
    print(f"Physical stress suite: {suite}")
    print(header)
    print("-" * len(header))
    for cell, row in cells.items():
        print(
            f"{cell:<18} {row['positives']:>4} {row['negatives']:>4} {row['auroc']:>6.3f} "
            f"{row['tpr_at_1'] * 100:>7.1f} {row['tpr_at_5'] * 100:>7.1f} "
            f"{row['fpr_at_1'] * 100:>7.1f} {row['fpr_at_5'] * 100:>7.1f} "
            f"{row['f1_at_5'] * 100:>7.1f} {row['mean_iou']:>6.3f}"
        )
    print(f"worst-cell TPR@5%: {worst_tpr * 100:.1f}% ({worst_cell})")
    return {
        "suite": suite,
        "cells": cells,
        "worst_cell": worst_cell,
        "worst_cell_tpr_at_5": float(worst_tpr),
    }
