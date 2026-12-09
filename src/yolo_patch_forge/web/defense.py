"""Read-only view of the patch detection and mitigation reports under `runs/defense*/`.

The models mirror `report.json` field by field instead of importing `yolo_patch_forge.defense`,
so a report written by an older or newer pipeline still loads as long as these fields exist.
"""

from __future__ import annotations

import logging
import re
from pathlib import Path
from urllib.parse import quote

from pydantic import BaseModel, ValidationError

logger = logging.getLogger(__name__)

DEFENSE_RUNS = {"defense": "v1", "defense_v2": "v2"}
_KEPT_GROUPS = ("mode:", "negative:", "benign_family:")
_SECTION = re.compile(r"^## (.+)$", re.MULTILINE)
_NOTE_SECTIONS = ("Protocol", "Limitations")


class OperatingPoint(BaseModel):
    target_fpr: float
    threshold: float
    val_tpr: float
    val_fpr: float


class FrozenDetector(BaseModel):
    name: str
    operating_points: list[OperatingPoint]
    val_auroc: float | None
    val_mean_iou: float | None
    val_positives: int
    val_negatives: int


class MitigationRecipe(BaseModel):
    gate_fpr: float
    dilation_px: int
    fill: str
    suppress_inside: bool


class FrozenCalibration(BaseModel):
    frozen_utc: str
    git_head: str
    git_dirty: bool
    calibration_suite: str
    checkpoints: dict[str, str]
    primary_detector: str
    detectors: dict[str, FrozenDetector]
    mitigation: MitigationRecipe


class TrainInfo(BaseModel):
    selected_variant: str
    selected_epoch: int
    gpu_seconds: float | None = None
    peak_vram_gb: float | None = None


class GroupRate(BaseModel):
    count: int
    flagged_rate: float


class DetectorSuiteMetrics(BaseModel):
    detector: str
    positives: int
    negatives: int
    negatives_from: str
    auroc: float | None
    tpr: dict[str, float | None]
    fpr: dict[str, float | None]
    mean_iou_positives: float | None
    mean_iou_flagged_positives: float | None
    shortcut_auroc_benign_vs_clean: float | None
    groups: dict[str, GroupRate]


class AttackMetrics(BaseModel):
    model: str
    positives: int
    clean_rate: float
    attacked_rate: float
    defended_rate: float
    defended_clean_rate: float
    recovery: float | None
    effective: int
    effective_fixed: float | None


class CleanCost(BaseModel):
    model: str
    images: int
    flagged_rate: float
    detections_before: int
    detections_after: int
    person_before: int
    person_after: int
    map50_before: float | None
    map50_after: float | None
    person_ap50_before: float | None
    person_ap50_after: float | None


class RecipeResult(BaseModel):
    recipe: MitigationRecipe
    frozen: bool
    fni: list[AttackMetrics]
    fpi: list[AttackMetrics]
    negatives_cost: list[CleanCost]
    negative_flagged_rate: float | None


class MitigationReport(BaseModel):
    scored_utc: str
    results: list[RecipeResult]


class DefenseReportFile(BaseModel):
    """The `report.json` the defense pipeline writes after every test suite is scored once."""

    frozen: FrozenCalibration
    train: TrainInfo
    manifest_splits: dict[str, int]
    coco_partition: dict[str, int]
    suite_sizes: dict[str, dict[str, int]]
    detection: dict[str, list[DetectorSuiteMetrics]]
    mitigation: dict[str, MitigationReport]


class DefenseSuite(BaseModel):
    """Detection and mitigation results for one test suite."""

    suite: str
    sizes: dict[str, int]
    detection: list[DetectorSuiteMetrics]
    mitigation: MitigationReport | None
    figure_url: str | None


class DefenseNote(BaseModel):
    section: str
    items: list[str]


class DefenseRun(BaseModel):
    run: str
    label: str
    frozen: FrozenCalibration
    train: TrainInfo
    manifest_splits: dict[str, int]
    coco_partition: dict[str, int]
    suites: list[DefenseSuite]
    notes: list[DefenseNote]
    report_url: str | None


class DefenseResponse(BaseModel):
    runs: list[DefenseRun]


def _bullets(body: str) -> list[str]:
    """Top-level `- ` items of a Markdown section, with wrapped lines joined."""
    items: list[str] = []
    for line in body.splitlines():
        if line.startswith("- "):
            items.append(line[2:].strip())
        elif items and line.startswith("  ") and line.strip():
            items[-1] += " " + line.strip()

    return items


def report_notes(markdown: str) -> list[DefenseNote]:
    """The protocol and limitation bullets of `REPORT.md`, in that order."""
    parts = _SECTION.split(markdown)
    sections = dict(zip(parts[1::2], parts[2::2], strict=True))

    return [
        DefenseNote(section=name, items=_bullets(sections[name]))
        for name in _NOTE_SECTIONS
        if name in sections
    ]


def _artifact_url(run: str, relpath: str) -> str:
    return f"/api/artifacts/{run}/{quote(relpath)}"


def _suite(run_dir: Path, report: DefenseReportFile, suite: str) -> DefenseSuite:
    detection = [
        metrics.model_copy(
            update={
                "groups": {
                    name: rate
                    for name, rate in metrics.groups.items()
                    if name.startswith(_KEPT_GROUPS)
                }
            }
        )
        for metrics in report.detection.get(suite, [])
    ]
    figure = run_dir / "figures" / f"{suite}.png"

    return DefenseSuite(
        suite=suite,
        sizes=report.suite_sizes.get(suite, {}),
        detection=detection,
        mitigation=report.mitigation.get(suite),
        figure_url=_artifact_url(run_dir.name, f"figures/{figure.name}")
        if figure.is_file()
        else None,
    )


def _run(runs_dir: Path, run: str, label: str) -> DefenseRun | None:
    run_dir = runs_dir / run
    report_path = run_dir / "report.json"
    if not report_path.is_file():
        return None

    try:
        report = DefenseReportFile.model_validate_json(report_path.read_bytes())
    except ValidationError as error:
        logger.warning("Skipping %s: invalid report.json (%d errors)", run, error.error_count())
        return None

    markdown = run_dir / "REPORT.md"
    suites = list(dict.fromkeys([*report.detection, *report.mitigation]))

    return DefenseRun(
        run=run,
        label=label,
        frozen=report.frozen,
        train=report.train,
        manifest_splits=report.manifest_splits,
        coco_partition=report.coco_partition,
        suites=[_suite(run_dir, report, suite) for suite in suites],
        notes=report_notes(markdown.read_text(encoding="utf-8")) if markdown.is_file() else [],
        report_url=_artifact_url(run, "REPORT.md") if markdown.is_file() else None,
    )


def list_defense_runs(runs_dir: Path) -> DefenseResponse:
    """Every defense run with a readable `report.json`; a run still in progress is left out."""
    runs = (_run(runs_dir, run, label) for run, label in DEFENSE_RUNS.items())

    return DefenseResponse(runs=[run for run in runs if run is not None])
