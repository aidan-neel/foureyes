"""Choose the mitigation recipe on val with an objective fixed before any test suite is read.

Val positives: Dust II shirt FNI-person patches and Dust II poster FPI patches (each with its
view's first benign composite as the clean reference), and the v1 val renders with their clean
pairs. The objective, per surrogate model (yolo11n, yolov8n), averaged:

    0.35 * shirt FNI recovery + 0.30 * poster FPI removal + 0.20 * v1 FNI recovery
    + 0.15 * v1 FPI removal - 2 * |confident detections after / before - 1| on val negatives

Oracle recipes (ground-truth masks) run beside the real ones to show how much of the gap is
detector misses and how much is the fill; they are never selectable.
"""

from __future__ import annotations

from collections.abc import Sequence
from itertools import product

import numpy as np
from pydantic import BaseModel

from yolo_patch_forge.defense.mitigate import MitigationRecipe
from yolo_patch_forge.defense.mitigation_eval import (
    SELECTION_MODELS,
    AttackMetrics,
    CleanCost,
    SampleOutcome,
    attack_metrics,
    clean_cost,
)
from yolo_patch_forge.defense.records import SampleRecord

GATE_FPRS = (0.01, 0.05)
DILATIONS = (4, 12, 24)
FILLS = ("gray", "svd80", "telea", "blur")
RESCUE_CONFS = (None, 0.15, 0.1, 0.05)
CLEAN_CHANGE_WEIGHT = 2.0
PERSON = 0
GROUP_WEIGHTS = {"shirt_fni": 0.35, "poster_fpi": 0.30, "v1_fni": 0.20, "v1_fpi": 0.15}

RECIPES: tuple[MitigationRecipe, ...] = tuple(
    MitigationRecipe(gate_fpr=g, dilation_px=d, fill=f, rescue_conf=r)
    for g, d, f, r in product(GATE_FPRS, DILATIONS, FILLS, RESCUE_CONFS)
)
ORACLE_RECIPES: tuple[MitigationRecipe, ...] = tuple(
    MitigationRecipe(gate_fpr=0.0, dilation_px=d, fill=f, rescue_conf=r, oracle=True)
    for d, f, r in product((0, 4, 12), FILLS, (None, 0.1))
)


def selection_groups(val: Sequence[SampleRecord]) -> dict[str, list[SampleRecord]]:
    """Positives of each objective term; references are found through `reference_id`."""
    v1 = [r for r in val if r.view_id is None and not r.sample_id.startswith("synth_")]

    return {
        "shirt_fni": [
            r
            for r in val
            if r.label == 1
            and r.surface == "shirt"
            and r.attack_mode == "fni"
            and r.target_class_id == PERSON
        ],
        "poster_fpi": [
            r for r in val if r.label == 1 and r.surface == "poster" and r.attack_mode == "fpi"
        ],
        "v1_fni": [r for r in v1 if r.attack_mode in ("fni", "misclassify")],
        "v1_fpi": [r for r in v1 if r.attack_mode == "fpi"],
    }


def selection_records(val: Sequence[SampleRecord]) -> list[SampleRecord]:
    """Every record the objective reads: group positives, their references, and negatives."""
    by_id = {record.sample_id: record for record in val}
    chosen = {r.sample_id for group in selection_groups(val).values() for r in group}
    chosen |= {r.reference_id for r in val if r.sample_id in chosen and r.reference_id}
    v1_render = [r for r in val if r.view_id is None and not r.sample_id.startswith("synth_")]
    chosen |= {r.sample_id for r in v1_render}
    chosen |= {r.sample_id for r in val if r.kind == "clean" or (r.label == 0 and r.surface)}
    missing = sorted(chosen - by_id.keys())
    if missing:
        raise ValueError(f"val is missing reference samples {missing[:5]}; rebuild the val suite")

    return [by_id[sample_id] for sample_id in sorted(chosen)]


class RecipeVal(BaseModel):
    """One recipe's val outcome: every objective term per model, and the objective."""

    recipe: MitigationRecipe
    objective: float
    attacks: dict[str, list[AttackMetrics]]
    negatives_cost: list[CleanCost]
    negative_flagged_rate: float


def _clean_change(negatives: dict[str, SampleOutcome], model: str) -> CleanCost:
    return clean_cost(negatives, {}, model)


def score_recipe(
    recipe: MitigationRecipe,
    groups: dict[str, list[SampleRecord]],
    negatives: list[str],
    outcomes: dict[str, SampleOutcome],
) -> RecipeVal:
    """The pre-registered objective and its parts for one recipe's outcomes."""
    attacks = {
        name: [
            attack_metrics(records, outcomes, model, fni=name.endswith("fni"))
            for model in SELECTION_MODELS
        ]
        for name, records in groups.items()
    }
    negative_outcomes = {key: outcomes[key] for key in negatives}
    costs = [_clean_change(negative_outcomes, model) for model in SELECTION_MODELS]
    values = []
    for index, cost in enumerate(costs):
        gain = sum(
            weight * (attacks[name][index].recovery or 0.0)
            for name, weight in GROUP_WEIGHTS.items()
        )
        change = abs(cost.detections_after / max(cost.detections_before, 1) - 1.0)
        values.append(gain - CLEAN_CHANGE_WEIGHT * change)

    flagged = [outcome.flagged for outcome in negative_outcomes.values()]

    return RecipeVal(
        recipe=recipe,
        objective=float(np.mean(values)),
        attacks=attacks,
        negatives_cost=costs,
        negative_flagged_rate=float(np.mean(flagged)) if flagged else 0.0,
    )


def best_recipe(results: Sequence[RecipeVal]) -> RecipeVal:
    """The highest-objective non-oracle recipe."""
    return max((r for r in results if not r.recipe.oracle), key=lambda r: r.objective)
