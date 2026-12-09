"""Freeze detector operating points and the mitigation recipe on val, before any test run.

The frozen file pins git HEAD, the segmenter's SHA-256, the UTC time, each detector's image
thresholds at 1% and 5% val FPR (negatives: val benign overlays and clean frames), its pixel
rule, and the mitigation recipe. `defense audit` fails if it changes after a test report.
"""

from __future__ import annotations

import subprocess
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
from pydantic import BaseModel

from yolo_patch_forge.defense.data import read_fit_index
from yolo_patch_forge.defense.leak_audit import FROZEN_OPERATING_POINTS, TEST_REPORT_GLOB
from yolo_patch_forge.defense.lineage import sha256_file
from yolo_patch_forge.defense.metrics import auroc, rate_at_threshold, threshold_at_fpr
from yolo_patch_forge.defense.mitigate import MitigationRecipe
from yolo_patch_forge.defense.mitigation_select import GATE_FPR, select_recipe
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

TARGET_FPRS = (0.01, 0.05)
PRIMARY_DETECTOR: DetectorName = "segnet"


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
    primary_detector: DetectorName
    detectors: dict[str, FrozenDetector]
    mitigation: MitigationRecipe
    mitigation_val_objective: dict[str, float]


def git_state(root: Path) -> tuple[str, bool]:
    """Current HEAD commit and whether tracked source files have uncommitted changes."""
    head = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=root, check=True, capture_output=True, text=True
    ).stdout.strip()
    status = subprocess.run(
        ["git", "status", "--porcelain", "--untracked-files=no", "src", "tests"],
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


def calibrate(
    root: Path, cache_dir: Path, weights_dir: Path, device: str, defense_dir: Path = DEFENSE_DIR
) -> FrozenCalibration:
    """Score val with every detector, pick the mitigation recipe on val, and freeze it all."""
    frozen_path = defense_dir / FROZEN_OPERATING_POINTS
    reports = sorted(defense_dir.rglob(TEST_REPORT_GLOB))
    if reports:
        raise PermissionError(
            f"test reports already exist ({reports[0].name}, ...); re-freezing after a test run "
            "would tune on test. Delete every test report and rerun all tests after a new freeze."
        )

    summary = load_train_summary(defense_dir)
    checkpoint = root / summary.checkpoint
    if sha256_file(checkpoint) != summary.checkpoint_sha256:
        raise ValueError(f"{checkpoint} no longer matches train_summary.json; retrain")

    val = read_fit_index("val", cache_dir)
    detectors: dict[str, FrozenDetector] = {}
    for name in DETECTOR_NAMES:
        detector = Detector(name, device, checkpoint if name == "segnet" else None)
        rules = pixel_grid(name)
        detectors[name] = freeze_detector(
            name, score_records(detector, val, rules, cache_dir), rules
        )
        print(detectors[name].model_dump_json(), flush=True)

    primary = detectors[PRIMARY_DETECTOR]
    segnet = Detector(PRIMARY_DETECTOR, device, checkpoint)
    threshold = primary.threshold(GATE_FPR)
    recipe, objective = select_recipe(
        segnet, threshold, primary.pixel_rule, val, cache_dir, weights_dir, device
    )
    head, dirty = git_state(root)
    frozen = FrozenCalibration(
        frozen_utc=datetime.now(UTC).isoformat(timespec="seconds"),
        git_head=head,
        git_dirty=dirty,
        calibration_suite="val",
        checkpoints={summary.checkpoint: summary.checkpoint_sha256},
        primary_detector=PRIMARY_DETECTOR,
        detectors=detectors,
        mitigation=recipe,
        mitigation_val_objective=objective,
    )
    frozen_path.write_text(frozen.model_dump_json(indent=2) + "\n")

    return frozen


def load_frozen(defense_dir: Path = DEFENSE_DIR) -> FrozenCalibration:
    """The frozen operating points; raises with the calibrate command when missing."""
    path = defense_dir / FROZEN_OPERATING_POINTS
    if not path.is_file():
        raise FileNotFoundError(f"{path} is missing; run `yolo-patch-forge defense calibrate`")

    return FrozenCalibration.model_validate_json(path.read_text())
