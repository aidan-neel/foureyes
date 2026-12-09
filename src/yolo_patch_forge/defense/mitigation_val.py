"""Run every mitigation recipe and its oracle twins on val, and keep the full result.

`val_mitigation.json` holds each recipe's objective and parts; calibration freezes the best
non-oracle recipe. Clean mAP50 cost uses the synthetic clean val frames, whose COCO objects are
known. Only val is read.
"""

from __future__ import annotations

import json
from pathlib import Path

from pydantic import BaseModel

from yolo_patch_forge.data.datasets import SceneDataset
from yolo_patch_forge.defense.build_external import coco_truth
from yolo_patch_forge.defense.data import read_fit_index
from yolo_patch_forge.defense.metrics import ScoredBox
from yolo_patch_forge.defense.mitigation_eval import (
    SELECTION_MODELS,
    CleanCost,
    YoloBank,
    clean_cost,
    collect_outcomes,
)
from yolo_patch_forge.defense.mitigation_select import (
    ORACLE_RECIPES,
    RECIPES,
    RecipeVal,
    best_recipe,
    score_recipe,
    selection_groups,
    selection_records,
)
from yolo_patch_forge.defense.records import DEFENSE_DIR, SampleRecord
from yolo_patch_forge.defense.scoring import Detector, PixelRule

VAL_MITIGATION_NAME = "val_mitigation.json"
COCO_PREFIX = "coco:"


class CleanMap(BaseModel):
    """mAP50 before and after one recipe on the clean COCO val frames."""

    recipe: str
    costs: list[CleanCost]


class MitigationVal(BaseModel):
    """Every recipe's val result, the oracle twins, and the recipe calibration freezes."""

    thresholds: dict[str, float]
    recipes: list[RecipeVal]
    best: RecipeVal
    clean_map: list[CleanMap]


def _truths(records: list[SampleRecord], dataset: SceneDataset) -> dict[str, list[ScoredBox]]:
    clean = [r for r in records if r.kind == "clean" and r.sample_id.startswith("synth_val_")]

    return {
        r.sample_id: [
            ScoredBox(xyxy=box.xyxy, class_id=box.class_id)
            for box in coco_truth(dataset, int(r.background_id.removeprefix(COCO_PREFIX)))
        ]
        for r in clean
    }


def run_mitigation_val(
    detector: Detector,
    thresholds: dict[float, float],
    rule: PixelRule,
    cache_dir: Path,
    weights_dir: Path,
    coco_dir: Path,
    device: str,
    defense_dir: Path = DEFENSE_DIR,
) -> MitigationVal:
    """Score every recipe (and oracle twin) on val; write and return the result."""
    val = read_fit_index("val", cache_dir)
    records = selection_records(val)
    groups = selection_groups(records)
    negatives = [r.sample_id for r in records if r.label == 0]
    recipes = [*RECIPES, *ORACLE_RECIPES]
    yolo = YoloBank(SELECTION_MODELS, weights_dir, device)
    outcomes = collect_outcomes(records, cache_dir, detector, thresholds, rule, recipes, yolo)
    results = [
        score_recipe(recipe, groups, negatives, outcome)
        for recipe, outcome in zip(recipes, outcomes, strict=True)
    ]
    truths = _truths(records, SceneDataset(coco_dir))
    clean_map = [
        CleanMap(
            recipe=recipe.label(),
            costs=[
                clean_cost({k: outcome[k] for k in truths}, truths, model)
                for model in SELECTION_MODELS
            ],
        )
        for recipe, outcome in zip(recipes, outcomes, strict=True)
    ]
    result = MitigationVal(
        thresholds={f"{fpr:g}": value for fpr, value in thresholds.items()},
        recipes=results,
        best=best_recipe(results),
        clean_map=clean_map,
    )
    path = defense_dir / VAL_MITIGATION_NAME
    path.write_text(json.dumps(result.model_dump(), indent=1) + "\n")

    return result
