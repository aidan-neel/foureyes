"""Apply the frozen mitigation once per test suite and write its report.

Three recipes run: the frozen one (gate at 5% val FPR), the same with the stricter 1% gate, and
the frozen recipe with the other fill, so the fill choice can be checked but not re-picked.
"""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

from pydantic import BaseModel

from yolo_patch_forge.defense.build_external import read_ground_truth
from yolo_patch_forge.defense.calibrate import TARGET_FPRS, load_frozen
from yolo_patch_forge.defense.evaluate import check_frozen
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
from yolo_patch_forge.defense.records import DEFENSE_DIR, Suite, read_index
from yolo_patch_forge.defense.scoring import Detector

MITIGATION_SUITES: tuple[Suite, ...] = ("dust2_fni", "dust2_fpi", "test_id", "coco_reserved")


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
    other = "telea" if frozen.fill == "gray" else "gray"

    return [
        frozen,
        frozen.model_copy(update={"gate_fpr": min(TARGET_FPRS)}),
        frozen.model_copy(update={"fill": other}),
    ]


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
    detector = Detector(frozen.primary_detector, device, root / next(iter(frozen.checkpoints)))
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

    fni_records = [r for r in records if r.attack_mode in ("fni", "misclassify")]
    fpi_records = [r for r in records if r.attack_mode == "fpi"]
    negatives = [r.sample_id for r in records if r.label == 0]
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
