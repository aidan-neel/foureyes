"""Freeze detector operating points and the mitigation recipe on val, before any test run.

The frozen file pins git HEAD (refusing uncommitted defense code), the segmenter's SHA-256 and
inference setting, the UTC time, each detector's image thresholds at 1% and 5% val FPR
(negatives: every val benign composite and clean frame, 2D and Dust II), its pixel rule, the
grouped val report, and the mitigation recipe chosen on val. `defense audit` fails if it
changes after a test report.
"""

from __future__ import annotations

import subprocess
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
from pydantic import BaseModel

from yolo_patch_forge.defense.data import read_fit_index
from yolo_patch_forge.defense.detectors.segnet import SegnetInference
from yolo_patch_forge.defense.leak_audit import FROZEN_OPERATING_POINTS, TEST_REPORT_GLOB
from yolo_patch_forge.defense.lineage import sha256_file
from yolo_patch_forge.defense.metrics import auroc, rate_at_threshold, threshold_at_fpr
from yolo_patch_forge.defense.mitigate import MitigationRecipe
from yolo_patch_forge.defense.mitigation_val import run_mitigation_val
from yolo_patch_forge.defense.records import DEFENSE_DIR
from yolo_patch_forge.defense.scoring import (
    DETECTOR_NAMES,
    Detector,
    DetectorName,
    PixelRule,
    pixel_grid,
    score_records,
)
from yolo_patch_forge.defense.train_detector import load_train_summary
from yolo_patch_forge.defense.val_metrics import ValReport

TARGET_FPRS = (0.01, 0.05)
PRIMARY_DETECTOR: DetectorName = "segnet"
DEFENSE_CODE_PATHS = (
    "src/yolo_patch_forge/defense",
    "src/yolo_patch_forge/sim3d",
    "tests/test_defense*",
    "scripts/defense_*",
    "scripts/bake_defense_banks.py",
)


class OperatingPoint(BaseModel):
    """An image-score threshold frozen at a target val FPR, with its val TPR."""

    target_fpr: float
    threshold: float
    val_tpr: float
    val_fpr: float


class FrozenDetector(BaseModel):
    """One detector's frozen thresholds, pixel rule, and val metrics."""

    name: DetectorName
    operating_points: list[OperatingPoint]
    pixel_rule: PixelRule
    val_auroc: float | None
    val_mean_iou: float
    val_positives: int
    val_negatives: int

    def threshold(self, target_fpr: float) -> float:
        """The frozen threshold for `target_fpr`."""
        return next(p.threshold for p in self.operating_points if p.target_fpr == target_fpr)


class FrozenCalibration(BaseModel):
    """Everything test scoring may use; written once, before any test suite is read."""

    frozen_utc: str
    git_head: str
    git_dirty: bool
    calibration_suite: str
    checkpoints: dict[str, str]
    segnet_inference: SegnetInference = SegnetInference()
    primary_detector: DetectorName
    detectors: dict[str, FrozenDetector]
    mitigation: MitigationRecipe
    mitigation_val_objective: dict[str, float]
    val_report: ValReport | None = None


def git_state(root: Path, paths: tuple[str, ...] = DEFENSE_CODE_PATHS) -> tuple[str, bool]:
    """Current HEAD and whether tracked files under `paths` have uncommitted changes."""
    head = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=root, check=True, capture_output=True, text=True
    ).stdout.strip()
    status = subprocess.run(
        ["git", "status", "--porcelain", "--untracked-files=no", *paths],
        cwd=root,
        check=True,
        capture_output=True,
        text=True,
    ).stdout

    return head, bool(status.strip())


def freeze_detector(name: DetectorName, scores: list, rules: list[PixelRule]) -> FrozenDetector:
    """Thresholds at each target FPR and the val-best pixel rule from val scores."""
    values = [s.score for s in scores]
    labels = [s.label for s in scores]
    negatives = [s.score for s in scores if s.label == 0]
    positives = [s.score for s in scores if s.label == 1]
    points = []
    for target in TARGET_FPRS:
        threshold = threshold_at_fpr(negatives, target)
        points.append(
            OperatingPoint(
                target_fpr=target,
                threshold=threshold,
                val_tpr=rate_at_threshold(positives, threshold) or 0.0,
                val_fpr=rate_at_threshold(negatives, threshold) or 0.0,
            )
        )

    ious = np.array([s.ious for s in scores if s.label == 1])
    best = int(ious.mean(axis=0).argmax())

    return FrozenDetector(
        name=name,
        operating_points=points,
        pixel_rule=rules[best],
        val_auroc=auroc(values, labels),
        val_mean_iou=float(ious.mean(axis=0)[best]),
        val_positives=len(positives),
        val_negatives=len(negatives),
    )


def _checked_checkpoint(root: Path, defense_dir: Path) -> Path:
    summary = load_train_summary(defense_dir)
    checkpoint = root / summary.checkpoint
    if sha256_file(checkpoint) != summary.checkpoint_sha256:
        raise ValueError(f"{checkpoint} no longer matches train_summary.json; reselect")

    return checkpoint


def freeze_val_detector(
    name: DetectorName, root: Path, cache_dir: Path, device: str, defense_dir: Path = DEFENSE_DIR
) -> FrozenDetector:
    """Score val with one detector (the selected segmenter for `segnet`) and freeze it."""
    summary = load_train_summary(defense_dir)
    segnet = name == "segnet"
    checkpoint = _checked_checkpoint(root, defense_dir) if segnet else None
    detector = Detector(name, device, checkpoint, summary.inference if segnet else None)
    rules = pixel_grid(name)
    val = read_fit_index("val", cache_dir)
    frozen = freeze_detector(name, score_records(detector, val, rules, cache_dir), rules)
    print(frozen.model_dump_json(), flush=True)

    return frozen


def _refuse_after_tests(defense_dir: Path) -> None:
    reports = sorted(defense_dir.rglob(TEST_REPORT_GLOB))
    if reports:
        raise PermissionError(
            f"test reports already exist ({reports[0].name}, ...); re-freezing after a test run "
            "would tune on test. Delete every test report and rerun all tests after a new freeze."
        )


def calibrate(
    root: Path,
    cache_dir: Path,
    weights_dir: Path,
    coco_dir: Path,
    device: str,
    defense_dir: Path = DEFENSE_DIR,
) -> FrozenCalibration:
    """Score val with every detector, pick the mitigation recipe on val, and freeze it all.

    Refuses when defense code has uncommitted changes, so the frozen HEAD is the code that ran.
    """
    _refuse_after_tests(defense_dir)
    head, dirty = git_state(root)
    if dirty:
        raise RuntimeError(
            f"uncommitted changes under {DEFENSE_CODE_PATHS}; commit them so the frozen git "
            "HEAD is the code that produced the operating points"
        )

    summary = load_train_summary(defense_dir)
    checkpoint = _checked_checkpoint(root, defense_dir)
    detectors = {
        name: freeze_val_detector(name, root, cache_dir, device, defense_dir)
        for name in DETECTOR_NAMES
    }
    primary = detectors[PRIMARY_DETECTOR]
    thresholds = {fpr: primary.threshold(fpr) for fpr in TARGET_FPRS}
    mitigation = run_mitigation_val(
        Detector(PRIMARY_DETECTOR, device, checkpoint, summary.inference),
        thresholds,
        primary.pixel_rule,
        cache_dir,
        weights_dir,
        coco_dir,
        device,
        defense_dir,
    )
    frozen = FrozenCalibration(
        frozen_utc=datetime.now(UTC).isoformat(timespec="seconds"),
        git_head=head,
        git_dirty=dirty,
        calibration_suite="val",
        checkpoints={summary.checkpoint: summary.checkpoint_sha256},
        segnet_inference=summary.inference,
        primary_detector=PRIMARY_DETECTOR,
        detectors=detectors,
        mitigation=mitigation.best.recipe,
        mitigation_val_objective={r.recipe.label(): r.objective for r in mitigation.recipes},
        val_report=summary.val,
    )
    (defense_dir / FROZEN_OPERATING_POINTS).write_text(frozen.model_dump_json(indent=2) + "\n")

    return frozen


def load_frozen(defense_dir: Path = DEFENSE_DIR) -> FrozenCalibration:
    """The frozen operating points; raises with the calibrate command when missing."""
    path = defense_dir / FROZEN_OPERATING_POINTS
    if not path.is_file():
        raise FileNotFoundError(f"{path} is missing; run `yolo-patch-forge defense calibrate`")

    return FrozenCalibration.model_validate_json(path.read_text())


def frozen_detector(frozen: FrozenCalibration, root: Path, device: str) -> Detector:
    """The frozen segmenter with its frozen inference setting."""
    checkpoint = root / next(iter(frozen.checkpoints))

    return Detector(frozen.primary_detector, device, checkpoint, frozen.segnet_inference)
