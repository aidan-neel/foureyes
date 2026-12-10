"""Grouped val metrics for model selection: 2D, Dust II shirt, Dust II poster, benign families.

One threshold serves every domain at deployment, so per-domain TPR and FPR are read at the
thresholds that give 1% and 5% FPR over all val negatives. The selection score weights the
Dust II domains most, because the 2D val is close to saturated.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Literal

import numpy as np
import torch
from pydantic import BaseModel
from torch.utils.data import DataLoader

from yolo_patch_forge.defense.data import FitDataset
from yolo_patch_forge.defense.detectors.segnet import (
    PatchSegNet,
    SegnetInference,
    segnet_logits,
    topk_score,
)
from yolo_patch_forge.defense.metrics import auroc, mask_iou, rate_at_threshold, threshold_at_fpr
from yolo_patch_forge.defense.records import SampleRecord
from yolo_patch_forge.defense.textures import family_of

Domain = Literal["2d", "shirt", "poster"]
SELECTION_WEIGHTS: dict[Domain, float] = {"2d": 0.2, "shirt": 0.45, "poster": 0.35}
IOU_WEIGHT = 0.1
PIXEL_THRESHOLD = 0.5


def domain_of(record: SampleRecord) -> Domain:
    """Where a sample's texture sits: a 2D composite or render, a Dust II shirt, or a poster."""
    return record.surface or "2d"


class SampleResult(BaseModel):
    """One val sample's image score and mask IoU (positives only)."""

    sample_id: str
    score: float
    iou: float | None


class GroupMetrics(BaseModel):
    """Detection quality on one group, at the all-negatives thresholds."""

    positives: int
    negatives: int
    auroc: float | None
    tpr_at_1: float | None
    tpr_at_5: float | None
    fpr_at_1: float | None
    fpr_at_5: float | None
    mean_iou: float | None


class ValReport(BaseModel):
    """Every number model selection looks at; computed on val only."""

    threshold_at_1: float
    threshold_at_5: float
    groups: dict[str, GroupMetrics]
    benign_family_fpr_at_5: dict[str, float]
    selection: float


@torch.no_grad()
def score_val(
    model: PatchSegNet,
    dataset: FitDataset,
    device: str,
    inference: SegnetInference,
    batch_size: int = 8,
) -> list[SampleResult]:
    """Score every val sample with a model under one inference setting."""
    model.eval()
    results: list[SampleResult] = []
    loader = DataLoader(dataset, batch_size=batch_size, num_workers=6)
    start = 0
    for images, masks, labels in loader:
        logits = segnet_logits(model, images.to(device), inference.upscale)
        scores = topk_score(logits, inference.topk).cpu().tolist()
        predicted = (torch.sigmoid(logits) >= PIXEL_THRESHOLD).cpu().numpy()[:, 0]
        for offset, score in enumerate(scores):
            record = dataset.records[start + offset]
            truth = masks[offset, 0].numpy() > 0.5
            iou = mask_iou(predicted[offset], truth) if labels[offset] > 0.5 else None
            results.append(SampleResult(sample_id=record.sample_id, score=score, iou=iou))

        start += len(scores)

    return results


def _group(
    rows: Sequence[tuple[SampleRecord, SampleResult]], thresholds: tuple[float, float]
) -> GroupMetrics:
    positives = [result.score for record, result in rows if record.label == 1]
    negatives = [result.score for record, result in rows if record.label == 0]
    ious = [result.iou for _, result in rows if result.iou is not None]
    low, high = thresholds

    return GroupMetrics(
        positives=len(positives),
        negatives=len(negatives),
        auroc=auroc(positives + negatives, [1] * len(positives) + [0] * len(negatives)),
        tpr_at_1=rate_at_threshold(positives, low),
        tpr_at_5=rate_at_threshold(positives, high),
        fpr_at_1=rate_at_threshold(negatives, low),
        fpr_at_5=rate_at_threshold(negatives, high),
        mean_iou=float(np.mean(ious)) if ious else None,
    )


def _selection(groups: dict[str, GroupMetrics]) -> float:
    detection = sum(
        weight * (0.5 * (groups[d].auroc or 0.0) + 0.5 * (groups[d].tpr_at_5 or 0.0))
        for d, weight in SELECTION_WEIGHTS.items()
        if d in groups
    )

    return (1 - IOU_WEIGHT) * detection + IOU_WEIGHT * (groups["all"].mean_iou or 0.0)


def val_report(records: Sequence[SampleRecord], results: Sequence[SampleResult]) -> ValReport:
    """Grouped metrics and the selection score of one scored val pass."""
    by_id = {result.sample_id: result for result in results}
    rows = [(record, by_id[record.sample_id]) for record in records]
    negatives = [result.score for record, result in rows if record.label == 0]
    thresholds = (threshold_at_fpr(negatives, 0.01), threshold_at_fpr(negatives, 0.05))
    buckets: dict[str, list[tuple[SampleRecord, SampleResult]]] = defaultdict(list)
    families: dict[str, list[float]] = defaultdict(list)
    for record, result in rows:
        buckets["all"].append((record, result))
        buckets[domain_of(record)].append((record, result))
        if record.label == 1 and record.surface:
            buckets[f"{record.surface}:{record.attack_mode}"].append((record, result))
        if record.label == 0 and record.texture_id:
            families[f"{domain_of(record)}:{family_of(record.texture_id)}"].append(result.score)

    groups = {name: _group(bucket, thresholds) for name, bucket in sorted(buckets.items())}
    family_fpr = {
        name: rate_at_threshold(scores, thresholds[1]) or 0.0
        for name, scores in sorted(families.items())
    }

    return ValReport(
        threshold_at_1=thresholds[0],
        threshold_at_5=thresholds[1],
        groups=groups,
        benign_family_fpr_at_5=family_fpr,
        selection=_selection(groups),
    )


def _cell(value: float | None) -> str:
    return "  -  " if value is None else f"{value:.3f}"


def report_lines(report: ValReport) -> list[str]:
    """Compact one-line-per-group text of a val report, for logs."""
    lines = [f"selection {report.selection:.4f}"]
    for name, g in report.groups.items():
        lines.append(
            f"{name:>18}: pos {g.positives:5d} neg {g.negatives:5d} AUROC {_cell(g.auroc)} "
            f"TPR@1 {_cell(g.tpr_at_1)} TPR@5 {_cell(g.tpr_at_5)} FPR@5 {_cell(g.fpr_at_5)} "
            f"IoU {_cell(g.mean_iou)}"
        )

    return lines


def save_scores(results: Sequence[SampleResult], path: Path) -> None:
    """Keep per-sample val scores for later analysis (val only)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(result.model_dump_json() + "\n" for result in results))
