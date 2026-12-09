"""Score each test suite exactly once with the frozen operating points.

A suite's report is `runs/defense/test_report_<suite>.json`; if it exists the suite was already
scored and is refused. APRICOT has no negatives of its own, so its AUROC and FPR use the
reserved clean COCO pool's scores, which is why `coco_reserved` is scored first.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
from pydantic import BaseModel

from yolo_patch_forge.defense.calibrate import (
    TARGET_FPRS,
    FrozenCalibration,
    FrozenDetector,
    git_state,
    load_frozen,
)
from yolo_patch_forge.defense.lineage import sha256_file
from yolo_patch_forge.defense.metrics import auroc, rate_at_threshold
from yolo_patch_forge.defense.records import (
    DEFENSE_DIR,
    TEST_SUITES,
    SampleRecord,
    Suite,
    read_index,
)
from yolo_patch_forge.defense.scoring import DETECTOR_NAMES, Detector, SampleScore, score_records

EVAL_ORDER: tuple[Suite, ...] = (
    "coco_reserved",
    "test_id",
    "dust2_fni",
    "dust2_fpi",
    "apricot",
    "apricot_tainted",
)
EXTERNAL_NEGATIVES: dict[Suite, Suite] = {
    "apricot": "coco_reserved",
    "apricot_tainted": "coco_reserved",
}


class GroupRate(BaseModel):
    """Detection rate at the frozen 5% FPR threshold for one group of samples."""

    count: int
    flagged_rate: float


class DetectorSuiteMetrics(BaseModel):
    """One detector's test metrics on one suite, at thresholds frozen on val."""

    detector: str
    positives: int
    negatives: int
    negatives_from: str
    auroc: float | None
    tpr: dict[str, float | None]
    fpr: dict[str, float | None]
    mean_iou_positives: float | None
    mean_iou_flagged_positives: float | None
    mean_mask_area_negatives: float | None
    shortcut_auroc_benign_vs_clean: float | None
    groups: dict[str, GroupRate]


class SuiteReport(BaseModel):
    """Everything measured on one test suite, plus what was frozen when."""

    suite: Suite
    scored_utc: str
    frozen_utc: str
    frozen_git_head: str
    scoring_git_head: str
    checkpoint_sha256: dict[str, str]
    metrics: list[DetectorSuiteMetrics]
    scores: dict[str, list[SampleScore]]


def report_path(suite: Suite, defense_dir: Path = DEFENSE_DIR) -> Path:
    """Where a suite's one-shot test report lives."""
    return defense_dir / f"test_report_{suite}.json"


def load_report(suite: Suite, defense_dir: Path = DEFENSE_DIR) -> SuiteReport:
    """A test report written by `evaluate_suite`."""
    return SuiteReport.model_validate_json(report_path(suite, defense_dir).read_text())


def _rate(values: Sequence[float], threshold: float) -> float | None:
    return rate_at_threshold(values, threshold)


def _groups(
    records: dict[str, SampleRecord], scores: Sequence[SampleScore], threshold: float
) -> dict[str, GroupRate]:
    buckets: dict[str, list[float]] = defaultdict(list)
    for score in scores:
        record = records[score.sample_id]
        if score.label == 1:
            buckets[f"mode:{record.attack_mode}"].append(score.score)
            buckets[f"patch:{record.patch_key}"].append(score.score)
        elif record.texture_id:
            buckets[f"benign_family:{record.texture_id.split(':')[1]}"].append(score.score)
        else:
            buckets[f"negative:{score.kind}"].append(score.score)

    return {
        key: GroupRate(count=len(values), flagged_rate=_rate(values, threshold) or 0.0)
        for key, values in sorted(buckets.items())
    }


def suite_metrics(
    frozen: FrozenDetector,
    scores: Sequence[SampleScore],
    negatives: Sequence[SampleScore],
    negatives_from: str,
    records: dict[str, SampleRecord],
) -> DetectorSuiteMetrics:
    """AUROC, TPR/FPR at the frozen thresholds, IoU, shortcut AUROC, and group rates."""
    positives = [s for s in scores if s.label == 1]
    pos_scores = [s.score for s in positives]
    neg_scores = [s.score for s in negatives]
    gate = frozen.threshold(0.05)
    benign = [s.score for s in negatives if s.kind == "benign"]
    clean = [s.score for s in negatives if s.kind == "clean"]
    shortcut = auroc(benign + clean, [1] * len(benign) + [0] * len(clean))
    flagged_ious = [s.ious[0] for s in positives if s.score >= gate]
    keys = [f"{fpr:.0%}" for fpr in TARGET_FPRS]

    return DetectorSuiteMetrics(
        detector=frozen.name,
        positives=len(positives),
        negatives=len(negatives),
        negatives_from=negatives_from,
        auroc=auroc(pos_scores + neg_scores, [1] * len(pos_scores) + [0] * len(neg_scores)),
        tpr={
            k: _rate(pos_scores, frozen.threshold(f))
            for k, f in zip(keys, TARGET_FPRS, strict=True)
        },
        fpr={
            k: _rate(neg_scores, frozen.threshold(f))
            for k, f in zip(keys, TARGET_FPRS, strict=True)
        },
        mean_iou_positives=float(np.mean([s.ious[0] for s in positives])) if positives else None,
        mean_iou_flagged_positives=float(np.mean(flagged_ious)) if flagged_ious else None,
        mean_mask_area_negatives=float(np.mean([s.mask_area[0] for s in negatives]))
        if negatives
        else None,
        shortcut_auroc_benign_vs_clean=shortcut,
        groups=_groups(records, scores, gate),
    )


def check_frozen(frozen: FrozenCalibration, root: Path) -> None:
    for checkpoint, pinned in frozen.checkpoints.items():
        if sha256_file(root / checkpoint) != pinned:
            raise ValueError(
                f"{checkpoint} differs from the SHA-256 frozen at {frozen.frozen_utc}; "
                "evaluate the frozen checkpoint or re-freeze on val before any test run"
            )


def evaluate_suite(
    suite: Suite, root: Path, cache_dir: Path, device: str, defense_dir: Path = DEFENSE_DIR
) -> SuiteReport:
    """Score one test suite once with every detector and write its report."""
    if suite not in TEST_SUITES:
        raise ValueError(f"{suite!r} is not a test suite; choose one of {TEST_SUITES}")

    path = report_path(suite, defense_dir)
    if path.exists():
        raise PermissionError(
            f"{path} exists: {suite} was already scored once. Test suites are scored one time; "
            "report that result instead of rescoring."
        )

    frozen = load_frozen(defense_dir)
    check_frozen(frozen, root)
    records = read_index(suite, cache_dir)
    by_id = {record.sample_id: record for record in records}
    external = EXTERNAL_NEGATIVES.get(suite)
    external_scores = load_report(external, defense_dir).scores if external else {}
    checkpoint = root / next(iter(frozen.checkpoints))
    metrics: list[DetectorSuiteMetrics] = []
    all_scores: dict[str, list[SampleScore]] = {}
    for name in DETECTOR_NAMES:
        detector = Detector(name, device, checkpoint if name == "segnet" else None)
        frozen_detector = frozen.detectors[name]
        scores = score_records(detector, records, [frozen_detector.pixel_rule], cache_dir)
        negatives = external_scores.get(name, []) or [s for s in scores if s.label == 0]
        metrics.append(suite_metrics(frozen_detector, scores, negatives, external or suite, by_id))
        all_scores[name] = scores
        print(metrics[-1].model_dump_json(exclude={"groups"}), flush=True)

    head, _ = git_state(root)
    report = SuiteReport(
        suite=suite,
        scored_utc=datetime.now(UTC).isoformat(timespec="seconds"),
        frozen_utc=frozen.frozen_utc,
        frozen_git_head=frozen.git_head,
        scoring_git_head=head,
        checkpoint_sha256=frozen.checkpoints,
        metrics=metrics,
        scores=all_scores,
    )
    path.write_text(report.model_dump_json() + "\n")

    return report
