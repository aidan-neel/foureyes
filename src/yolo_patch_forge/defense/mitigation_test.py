"""Apply the frozen mitigation once per test suite and write its report.

Beside the frozen recipe run a few fixed variants so its choices can be checked but never
re-picked: the other gate, no rescue (when the frozen recipe rescues), the gray fill (when it
is not gray), and the oracle twin (ground-truth masks), the fill's ceiling on this suite.
FNI is scored on shirt (or 2D) FNI patches and FPI on poster (or 2D) FPI patches; a patch
printed on the other surface has no attack outcome and only counts for detection.
"""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

from pydantic import BaseModel

from yolo_patch_forge.defense.build_external import read_ground_truth
from yolo_patch_forge.defense.calibrate import TARGET_FPRS, frozen_detector, load_frozen
from yolo_patch_forge.defense.evaluate import check_frozen, unseen_benign
from yolo_patch_forge.defense.metrics import ScoredBox
from yolo_patch_forge.defense.mitigate import MitigationRecipe
from yolo_patch_forge.defense.mitigation_eval import (
    EVAL_MODELS,
    AttackMetrics,
    CleanCost,
    YoloBank,
    attack_metrics,
    clean_cost,
    collect_outcomes,
)
from yolo_patch_forge.defense.records import DEFENSE_DIR, SampleRecord, Suite, read_index

PERSON = 0

MITIGATION_SUITES: tuple[Suite, ...] = (
    "dust2_fni",
    "dust2_fpi",
    "dust2_fresh",
    "test_id",
    "coco_reserved",
)


class RecipeResult(BaseModel):
    """One recipe's effect on one suite, per YOLO model."""

    recipe: MitigationRecipe
    frozen: bool
    fni: list[AttackMetrics]
    fpi: list[AttackMetrics]
    negatives_cost: list[CleanCost]
    negative_flagged_rate: float | None


class MitigationReport(BaseModel):
    """Mitigation results on one test suite."""

    suite: Suite
    scored_utc: str
    frozen_utc: str
    results: list[RecipeResult]


def mitigation_report_path(suite: Suite, defense_dir: Path = DEFENSE_DIR) -> Path:
    """One-shot mitigation report path (matched by the audit's `test_report*.json` glob)."""
    return defense_dir / f"test_report_mitigation_{suite}.json"


def _recipes(frozen: MitigationRecipe) -> list[MitigationRecipe]:
    other_gate = next(fpr for fpr in TARGET_FPRS if fpr != frozen.gate_fpr)
    recipes = [frozen, frozen.model_copy(update={"gate_fpr": other_gate})]
    if frozen.rescue_conf is not None:
        recipes.append(frozen.model_copy(update={"rescue_conf": None}))
    if frozen.fill != "gray":
        recipes.append(frozen.model_copy(update={"fill": "gray"}))

    recipes.append(frozen.model_copy(update={"oracle": True, "gate_fpr": 0.0}))

    return recipes


def attack_groups(records: list[SampleRecord]) -> tuple[list[SampleRecord], list[SampleRecord]]:
    """FNI and FPI positives with a meaningful attack outcome on their surface."""
    fni = [
        r
        for r in records
        if r.attack_mode in ("fni", "misclassify")
        and (r.surface is None or (r.surface == "shirt" and r.target_class_id == PERSON))
    ]
    fpi = [r for r in records if r.attack_mode == "fpi" and r.surface in (None, "poster")]

    return fni, fpi


def mitigate_suite(
    suite: Suite,
    root: Path,
    cache_dir: Path,
    weights_dir: Path,
    device: str,
    defense_dir: Path = DEFENSE_DIR,
) -> MitigationReport:
    """Run every recipe on a suite with yolo11n, yolov8n, and the unseen yolo11m."""
    path = mitigation_report_path(suite, defense_dir)
    if path.exists():
        raise PermissionError(f"{path} exists: mitigation on {suite} was already run once")

    frozen = load_frozen(defense_dir)
    check_frozen(frozen, root)
    primary = frozen.detectors[frozen.primary_detector]
    detector = frozen_detector(frozen, root, device)
    thresholds = {fpr: primary.threshold(fpr) for fpr in TARGET_FPRS}
    records = read_index(suite, cache_dir)
    recipes = _recipes(frozen.mitigation)
    yolo = YoloBank(EVAL_MODELS, weights_dir, device)
    outcomes = collect_outcomes(
        records, cache_dir, detector, thresholds, primary.pixel_rule, recipes, yolo
    )
    truths: dict[str, list[ScoredBox]] = {}
    if suite == "coco_reserved":
        gt = read_ground_truth(cache_dir)
        truths = {
            key: [ScoredBox(xyxy=b.xyxy, class_id=b.class_id) for b in boxes]
            for key, boxes in gt.items()
        }

    fni_records, fpi_records = attack_groups(records)
    negatives = [r.sample_id for r in records if r.label == 0 and not unseen_benign(r)]
    results: list[RecipeResult] = []
    for index, (recipe, outcome) in enumerate(zip(recipes, outcomes, strict=True)):
        negative_outcomes = {key: outcome[key] for key in negatives}
        flagged = [o.flagged for o in negative_outcomes.values()]
        results.append(
            RecipeResult(
                recipe=recipe,
                frozen=index == 0,
                fni=[attack_metrics(fni_records, outcome, m, fni=True) for m in EVAL_MODELS]
                if fni_records
                else [],
                fpi=[attack_metrics(fpi_records, outcome, m, fni=False) for m in EVAL_MODELS]
                if fpi_records
                else [],
                negatives_cost=[clean_cost(negative_outcomes, truths, m) for m in EVAL_MODELS],
                negative_flagged_rate=sum(flagged) / len(flagged) if flagged else None,
            )
        )
        print(results[-1].model_dump_json(), flush=True)

    report = MitigationReport(
        suite=suite,
        scored_utc=datetime.now(UTC).isoformat(timespec="seconds"),
        frozen_utc=frozen.frozen_utc,
        results=results,
    )
    path.write_text(report.model_dump_json(indent=2) + "\n")

    return report
