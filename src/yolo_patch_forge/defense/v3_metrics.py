"""Pre-registered v3 validation objective and streaming evaluation."""

from __future__ import annotations

import hashlib
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Literal

import numpy as np
import torch
from pydantic import BaseModel, Field, NonNegativeInt
from torch import Tensor
from torch.utils.data import DataLoader, Dataset

from yolo_patch_forge.defense.detectors.segnet_v3 import (
    ScoreRule,
    V3DetectorEngine,
    _fuse_logits,
    fuse_peaks,
    pool_peaks,
    score_logits,
)
from yolo_patch_forge.defense.detectors.v3_scoring import apply_cascade_fade
from yolo_patch_forge.defense.lineage import sha256_file
from yolo_patch_forge.defense.metrics import auroc, mask_iou, rate_at_threshold
from yolo_patch_forge.defense.v3_schema import (
    POSITIVE_VAL_DOMAINS,
    V3_CACHE_DIR,
    V3SampleRecord,
    load_v3_sample,
    read_v3_fit_index,
)

ValSuite = Literal["val", "val_confirm"]


class V3SampleResult(BaseModel, allow_inf_nan=False, validate_assignment=True):
    sample_id: str
    score: float
    iou: float | None = Field(ge=0, le=1)
    pred_pixels: NonNegativeInt
    fp_pixels_outside_gt: NonNegativeInt


class NegativeRates(BaseModel):
    negatives: int
    fpr_at_1: float
    fpr_at_5: float


class DomainMetrics(NegativeRates):
    positives: int
    auroc: float
    tpr_at_1: float
    tpr_at_5: float
    mean_iou: float


class V3ValReport(BaseModel):
    thr_at_1: float
    thr_at_5: float
    lineage_balanced: dict[str, DomainMetrics]
    sample_weighted: dict[str, DomainMetrics]
    negative_domains: dict[str, NegativeRates]
    pooled: NegativeRates
    val_unseen_benign: NegativeRates | None
    clean_coco: NegativeRates | None
    mean_neg_pred_pixels: float
    q: dict[str, float]
    tpr_1_tiny: float
    C: float
    P: float
    J: float
    score_rule: ScoreRule | None = None
    pixel_threshold: float = 0.5
    flagged_pixel_threshold: float | None = None


def _thresholds(negatives: dict[str, list[float]]) -> tuple[float, float]:
    if not negatives:
        raise ValueError("calibration needs at least one validation negative")

    values = np.concatenate(list(negatives.values()))
    mass = np.concatenate([np.full(len(v), 1 / len(v)) for v in negatives.values()])
    order = np.argsort(values)[::-1]
    cumulative = np.cumsum(mass[order], dtype=np.longdouble) / len(negatives)

    def threshold(rate: float) -> float:
        # With >= decisions the first over-budget score and all its ties must be excluded.
        i = np.searchsorted(cumulative, rate + 1e-12, side="right")

        return float(np.nextafter(np.float32(values[order[i]]), np.float32(np.inf)))

    return threshold(0.01), threshold(0.05)


def _rates(scores: list[float], thresholds: tuple[float, float]) -> NegativeRates:
    return NegativeRates(
        negatives=len(scores),
        fpr_at_1=rate_at_threshold(scores, thresholds[0]) or 0.0,
        fpr_at_5=rate_at_threshold(scores, thresholds[1]) or 0.0,
    )


def _domain(
    lineages: dict[str, list[V3SampleResult]],
    negatives: list[float],
    thresholds: tuple[float, float],
    balanced: bool,
) -> DomainMetrics:
    samples = [s for group in lineages.values() for s in group]
    groups = list(lineages.values()) if balanced else [samples]
    metrics = []

    for group in groups:
        scores = [s.score for s in group]
        labels = [1] * len(scores) + [0] * len(negatives)
        metrics.append(
            (
                auroc(scores + negatives, labels),
                rate_at_threshold(scores, thresholds[0]),
                rate_at_threshold(scores, thresholds[1]),
                np.mean([s.iou for s in group if s.iou is not None]),
            )
        )

    auc, tpr1, tpr5, iou = np.mean(np.asarray(metrics, dtype=float), axis=0)

    return DomainMetrics(
        **_rates(negatives, thresholds).model_dump(),
        positives=len(samples),
        auroc=auc,
        tpr_at_1=tpr1,
        tpr_at_5=tpr5,
        mean_iou=iou,
    )


def v3_val_report(
    records: Sequence[V3SampleRecord],
    results: Sequence[V3SampleResult],
    pixel_threshold: float = 0.5,
    flagged_pixel_threshold: float | None = None,
) -> V3ValReport:
    by_id = {s.sample_id: s for s in results}
    ids = {r.sample_id for r in records}

    if len(ids) != len(records) or len(by_id) != len(results) or ids != by_id.keys():
        raise ValueError("provide exactly one result per unique validation sample")

    positives: dict[str, dict[str, list[V3SampleResult]]] = defaultdict(lambda: defaultdict(list))
    negatives: dict[str, list[float]] = defaultdict(list)
    tiny, unseen, pixels = [], [], []

    for record in records:
        sample = by_id[record.sample_id]

        if not record.label:
            negatives[record.domain].append(sample.score)
            pixels.append(sample.pred_pixels)
            if record.is_unseen_benign:
                unseen.append(sample.score)

            continue

        if sample.iou is None:
            raise ValueError(f"missing positive mask IoU for {record.sample_id}")

        positives[record.domain][record.lineage_id or record.sample_id].append(sample)
        if 0 < record.visible_pixels < 1024:
            tiny.append(sample.score)

    thresholds = _thresholds(negatives)
    domains = {d: _rates(v, thresholds) for d, v in negatives.items()}
    pooled = [score for scores in negatives.values() for score in scores]
    balanced, weighted, quality = {}, {}, {}

    for domain in POSITIVE_VAL_DOMAINS:
        if domain not in positives:
            continue

        reference = negatives.get(domain) or negatives.get("clean_coco")
        if not reference:
            raise ValueError(f"{domain} needs matching negatives or clean_coco negatives")

        groups = positives[domain]
        m = _domain(groups, reference, thresholds, balanced=True)
        balanced[domain] = m
        weighted[domain] = _domain(groups, reference, thresholds, balanced=False)
        quality[domain] = 0.15 * m.auroc + 0.35 * m.tpr_at_1 + 0.25 * m.tpr_at_5 + 0.25 * m.mean_iou

    if not quality:
        raise ValueError("selection requires positive validation samples")

    tiny_tpr = rate_at_threshold(tiny, thresholds[0]) or 0.0
    clean = float(np.mean(np.asarray(pixels) < 64))
    excess5 = max(0.0, max(m.fpr_at_5 for m in domains.values()) - 0.05)
    excess1 = max(0.0, max(m.fpr_at_1 for m in domains.values()) - 0.01)
    penalty = 2 * excess5 + 3 * excess1
    q = list(quality.values())
    selection = 0.65 * np.mean(q) + 0.20 * min(q) + 0.10 * tiny_tpr + 0.05 * clean - penalty

    return V3ValReport(
        thr_at_1=thresholds[0],
        thr_at_5=thresholds[1],
        lineage_balanced=balanced,
        sample_weighted=weighted,
        negative_domains=domains,
        pooled=_rates(pooled, thresholds),
        val_unseen_benign=_rates(unseen, thresholds) if unseen else None,
        clean_coco=domains.get("clean_coco"),
        mean_neg_pred_pixels=float(np.mean(pixels)),
        q=quality,
        tpr_1_tiny=tiny_tpr,
        C=clean,
        P=penalty,
        J=float(selection),
        pixel_threshold=pixel_threshold,
        flagged_pixel_threshold=flagged_pixel_threshold,
    )


def _headline_f1(report: V3ValReport) -> tuple[float, float, float, float, float, float]:
    sw = report.sample_weighted.values()
    pos = sum(m.positives for m in sw)
    tp1 = sum(m.positives * m.tpr_at_1 for m in sw)
    tp5 = sum(m.positives * m.tpr_at_5 for m in sw)
    fp1 = report.pooled.negatives * report.pooled.fpr_at_1
    fp5 = report.pooled.negatives * report.pooled.fpr_at_5
    f1_1 = 2 * tp1 / max(1e-9, 2 * tp1 + fp1 + (pos - tp1))
    f1_5 = 2 * tp5 / max(1e-9, 2 * tp5 + fp5 + (pos - tp5))
    lb = list(report.lineage_balanced.values())
    mauroc = float(np.mean([m.auroc for m in lb])) if lb else 0.0
    miou = float(np.mean([m.mean_iou for m in lb])) if lb else 0.0
    r1 = tp1 / max(1e-9, pos)
    r5 = tp5 / max(1e-9, pos)
    return f1_1, f1_5, r1, r5, mauroc, miou


def format_v3_val_report(report: V3ValReport) -> str:
    f1_1, f1_5, r1, r5, mauroc, miou = _headline_f1(report)
    lines = [
        f"J={report.J:.5f} preP={report.J + report.P:.5f} P={report.P:.4f} C={report.C:.4f} "
        f"tiny@1={report.tpr_1_tiny:.4f} thresholds={report.thr_at_1:.6g}/{report.thr_at_5:.6g} "
        f"mean neg pixels={report.mean_neg_pred_pixels:.1f}",
        f"Summary: F1@1={f1_1 * 100:.1f}% (R={r1 * 100:.1f}%) | "
        f"F1@5={f1_5 * 100:.1f}% (R={r5 * 100:.1f}%) | "
        f"mAUROC={mauroc * 100:.1f}% | mIoU={miou * 100:.1f}%",
        "domain          weighting   AUROC TPR@1 TPR@5   IoU FPR@1 FPR@5     Q",
    ]

    for d, m in report.lineage_balanced.items():
        for name, group in (("lineage", m), ("sample", report.sample_weighted[d])):
            lines.append(
                f"{d:15} {name:10} {group.auroc:.3f} {group.tpr_at_1:.3f} {group.tpr_at_5:.3f} "
                f"{group.mean_iou:.3f} {group.fpr_at_1:.3f} {group.fpr_at_5:.3f}"
                + (f" {report.q[d]:.3f}" if name == "lineage" else "")
            )

    for name, rates in (
        ("pooled", report.pooled),
        ("clean_coco", report.clean_coco),
        ("val_unseen_benign", report.val_unseen_benign),
    ):
        if rates:
            lines.append(
                f"{name} n={rates.negatives} FPR@1/5={rates.fpr_at_1:.3f}/{rates.fpr_at_5:.3f}"
            )

    return "\n".join(lines)


class _ValData(Dataset):
    def __init__(self, suite: ValSuite, cache_dir: Path) -> None:
        if suite not in ("val", "val_confirm"):
            raise ValueError("validation requires val or val_confirm")

        self.records = read_v3_fit_index(suite, cache_dir)
        self.cache_dir = cache_dir

        if any(r.suite != suite for r in self.records):
            raise ValueError(f"unexpected suite in {suite} index")

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> tuple[Tensor, Tensor]:
        sample = load_v3_sample(self.records[index], self.cache_dir)
        image = torch.from_numpy(sample.image).permute(2, 0, 1)

        return image, torch.from_numpy(sample.mask & bool(sample.record.label))


def _cached_logits(
    engine: V3DetectorEngine, index: int, images: Tensor, path: Path | None
) -> Tensor:
    if path is not None and path.exists():
        return torch.load(path, weights_only=True, map_location=engine.device)

    logits = engine.model_logits(engine.models[index], images.float() / 255)

    if path is not None:
        torch.save(logits.cpu(), path)

    return logits


def _cached_ensemble(engine: V3DetectorEngine, images: Tensor, folders: list[Path]) -> Tensor:
    rule = engine.config.score_rule
    zone = engine.config.cascade_gray_zone

    def load(index: int, batch: Tensor) -> Tensor:
        path = None
        if folders:
            digest = hashlib.sha256(str(batch.shape).encode())
            digest.update(batch.contiguous().numpy())
            path = folders[index] / f"{digest.hexdigest()}.pt"

        return _cached_logits(engine, index, batch, path)

    if zone is None or len(engine.models) != 2:
        outputs = [load(i, images) for i in range(len(engine.models))]
        if len(outputs) == 1:
            return outputs[0]

        return _fuse_logits(outputs, engine.weights, engine.config.fusion_mode)

    logits0 = load(0, images)
    scores0 = score_logits(logits0, rule)
    lo, hi = zone
    mask = torch.ones_like(scores0, dtype=torch.bool)
    if lo is not None:
        mask = mask & (scores0 >= lo)
    if hi is not None:
        mask = mask & (scores0 < hi)
    engine.cascade_total_frames += int(images.shape[0])
    engine.cascade_secondary_calls += int(mask.sum().item())
    if not mask.any():
        return logits0

    logits1 = load(1, images[mask.to(images.device)])
    fused = _fuse_logits((logits0[mask], logits1), engine.weights, engine.config.fusion_mode)
    out = logits0.clone()
    out[mask] = apply_cascade_fade(
        logits0[mask], fused, scores0[mask], hi, engine.config.cascade_fade_width
    )
    return out


def _cache_dirs(engine: V3DetectorEngine, cache: Path | None, suite: ValSuite) -> list[Path]:
    if cache is None:
        return []

    cfg = engine.config
    if len(cfg.checkpoints) != len(engine.models):
        raise ValueError("logit caching requires checkpoint paths")

    folders = []

    ae = sha256_file(cfg.recon_ae_checkpoint) if cfg.recon_ae_checkpoint else None
    for path in cfg.checkpoints:
        extra = (cfg.input_size, cfg.scale_fusion)
        key = (sha256_file(path), cfg.scales, cfg.hflip, engine.device.type, ae) + extra
        folder = cache / suite / hashlib.sha256(repr(key).encode()).hexdigest()
        folder.mkdir(parents=True, exist_ok=True)
        folders.append(folder)

    return folders


def _calibrate(peaks: Tensor, records: list[V3SampleRecord], rule: ScoreRule) -> ScoreRule:
    negatives = peaks[[i for i, r in enumerate(records) if not r.label]]

    if not len(negatives):
        raise ValueError("multiscale calibration requires validation negatives")

    return rule.model_copy(
        update={
            "neg_mean": negatives.mean(0).tolist(),
            "neg_std": negatives.std(0, correction=0).clamp_min(1e-6).tolist(),
        }
    )


def evaluate_v3(
    engine: V3DetectorEngine,
    suite: ValSuite = "val",
    cache_dir: Path = V3_CACHE_DIR,
    batch_size: int = 2,
    pixel_threshold: float = 0.5,
    logits_cache: Path | None = None,
    num_workers: int = 0,
    flagged_pixel_threshold: float | None = None,
) -> V3ValReport:
    return evaluate_v3_grid(
        engine,
        (pixel_threshold,),
        suite,
        cache_dir,
        batch_size,
        logits_cache,
        num_workers,
        flagged_pixel_threshold,
    )[0]


def sample_result(
    record: V3SampleRecord, pred: np.ndarray, truth: np.ndarray, score: float
) -> V3SampleResult:
    return V3SampleResult(
        sample_id=record.sample_id,
        score=score,
        iou=mask_iou(pred, truth) if record.label and record.suite != "recorded" else None,
        pred_pixels=int(pred.sum()),
        fp_pixels_outside_gt=int((pred & ~truth).sum()),
    )


@torch.inference_mode()
def evaluate_v3_grid(
    engine: V3DetectorEngine,
    thresholds: Sequence[float],
    suite: ValSuite = "val",
    cache_dir: Path = V3_CACHE_DIR,
    batch_size: int = 2,
    logits_cache: Path | None = None,
    num_workers: int = 0,
    flagged_pixel_threshold: float | None = None,
) -> list[V3ValReport]:
    if flagged_pixel_threshold is not None and not 0 < flagged_pixel_threshold < 1:
        raise ValueError("choose a flagged pixel threshold between 0 and 1")

    data = _ValData(suite, cache_dir)
    loader = DataLoader(data, batch_size=batch_size, num_workers=num_workers)
    folders = _cache_dirs(engine, logits_cache, suite)
    rule = engine.config.score_rule
    fit = rule.kind == "multiscale_pool" and rule.neg_mean is None

    if fit and suite != "val":
        raise ValueError("supply multiscale statistics fitted on val before scoring val_confirm")

    grid: dict[float, list[V3SampleResult]] = {t: [] for t in thresholds}
    features = []

    for images, masks in loader:
        logits = _cached_ensemble(engine, images, folders)
        features.append(
            pool_peaks(logits, rule.pool_sizes).cpu() if fit else score_logits(logits, rule).cpu()
        )
        if flagged_pixel_threshold is not None:
            continue

        probabilities = logits.sigmoid().cpu().numpy()[:, 0]
        for threshold, results in grid.items():
            for pred, truth in zip(probabilities >= threshold, masks.numpy(), strict=True):
                record = data.records[len(results)]
                results.append(sample_result(record, pred, truth, 0))

    if not features:
        raise ValueError(f"empty {suite} index")

    scores = torch.cat(features)
    if fit:
        rule = _calibrate(scores, data.records, rule)
        scores = fuse_peaks(scores, rule)
    score_list = scores.tolist()

    if flagged_pixel_threshold is not None:
        negatives: dict[str, list[float]] = defaultdict(list)
        for record, score in zip(data.records, score_list, strict=True):
            if not record.label:
                negatives[record.domain].append(score)

        flagged_cut = _thresholds(negatives)[1]
        cursor = 0
        for images, masks in loader:
            logits = _cached_ensemble(engine, images, folders)
            probabilities = logits.sigmoid().cpu().numpy()[:, 0]
            for prob, truth in zip(probabilities, masks.numpy(), strict=True):
                cutoff = flagged_pixel_threshold if score_list[cursor] >= flagged_cut else None
                for threshold, results in grid.items():
                    pred = prob >= (threshold if cutoff is None else cutoff)
                    results.append(sample_result(data.records[cursor], pred, truth, 0))
                cursor += 1

    reports = []
    for threshold, results in grid.items():
        for result, score in zip(results, score_list, strict=True):
            result.score = score

        report = v3_val_report(
            data.records, results, threshold, flagged_pixel_threshold=flagged_pixel_threshold
        )
        report.score_rule = rule
        reports.append(report)

    return reports
