"""Choose the mitigation recipe on val with a rule fixed before any test suite is read.

Val positives are v1 val renders, each with its paired clean frame as the reference. The rule:
maximise the mean over the two surrogate models (yolo11n, yolov8n) of
`0.5 * FNI recovery + 0.5 * FPI removal - 2 * clean detection loss`, where the clean loss is the
share of confident detections the defense removes from val negatives.
"""

from __future__ import annotations

from collections.abc import Sequence
from itertools import product
from pathlib import Path

import numpy as np

from yolo_patch_forge.defense.mitigate import MitigationRecipe
from yolo_patch_forge.defense.mitigation_eval import (
    SELECTION_MODELS,
    SampleOutcome,
    YoloBank,
    attack_metrics,
    clean_cost,
    collect_outcomes,
)
from yolo_patch_forge.defense.records import SampleRecord
from yolo_patch_forge.defense.scoring import Detector, PixelRule

GATE_FPR = 0.05
DILATIONS = (4, 12, 24)
FILLS = ("gray", "telea")
CLEAN_LOSS_WEIGHT = 2.0

RECIPES: tuple[MitigationRecipe, ...] = tuple(
    MitigationRecipe(gate_fpr=GATE_FPR, dilation_px=d, fill=f) for d, f in product(DILATIONS, FILLS)
)


def selection_records(val: Sequence[SampleRecord]) -> list[SampleRecord]:
    """v1 val renders (positives, clean pairs, benign, clean) plus the synthetic clean frames."""
    return [r for r in val if not r.sample_id.startswith("synth_") or r.kind == "clean"]


def recipe_objective(records: Sequence[SampleRecord], outcomes: dict[str, SampleOutcome]) -> float:
    """The pre-registered val objective for one recipe's outcomes."""
    fni = [r for r in records if r.attack_mode in ("fni", "misclassify")]
    fpi = [r for r in records if r.attack_mode == "fpi"]
    negatives = {r.sample_id: outcomes[r.sample_id] for r in records if r.label == 0}
    values: list[float] = []
    for model in SELECTION_MODELS:
        recovered = attack_metrics(fni, outcomes, model, fni=True).recovery or 0.0
        removed = attack_metrics(fpi, outcomes, model, fni=False).recovery or 0.0
        cost = clean_cost(negatives, {}, model)
        lost = max(0.0, 1.0 - cost.detections_after / max(cost.detections_before, 1))
        values.append(0.5 * recovered + 0.5 * removed - CLEAN_LOSS_WEIGHT * lost)

    return float(np.mean(values))


def select_recipe(
    detector: Detector,
    threshold: float,
    rule: PixelRule,
    val: Sequence[SampleRecord],
    cache_dir: Path,
    weights_dir: Path,
    device: str,
) -> tuple[MitigationRecipe, dict[str, float]]:
    """The val-best recipe and every recipe's objective value."""
    records = selection_records(val)
    yolo = YoloBank(SELECTION_MODELS, weights_dir, device)
    gate = {GATE_FPR: threshold}
    outcomes = collect_outcomes(records, cache_dir, detector, gate, rule, RECIPES, yolo)
    scores = {
        f"{recipe.fill}_d{recipe.dilation_px}": recipe_objective(records, result)
        for recipe, result in zip(RECIPES, outcomes, strict=True)
    }
    best = max(range(len(RECIPES)), key=lambda i: list(scores.values())[i])

    return RECIPES[best], scores
