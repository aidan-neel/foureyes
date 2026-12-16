"""Val-only recipe selection and paired tests on saved v3 predictions."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from itertools import batched
from pathlib import Path

import numpy as np
import torch
from torch import Tensor

from yolo_patch_forge.defense.build_external import read_ground_truth
from yolo_patch_forge.defense.detectors.segnet_v3 import V3DetectorEngine
from yolo_patch_forge.defense.metrics import ScoredBox
from yolo_patch_forge.defense.mitigate import MitigationRecipe, defend_batch, mask_box
from yolo_patch_forge.defense.mitigation_eval import (
    EVAL_MODELS,
    SELECTION_MODELS,
    SampleOutcome,
    YoloBank,
    _boxes,
    _rerun,
    attack_metrics,
    clean_cost,
    collect_outcomes,
    final_detections,
)
from yolo_patch_forge.defense.mitigation_select import (
    RECIPES,
    RecipeVal,
    best_recipe,
    score_recipe,
    selection_groups,
    selection_records,
)
from yolo_patch_forge.defense.mitigation_test import RecipeResult
from yolo_patch_forge.defense.records import SampleRecord
from yolo_patch_forge.defense.scoring import Detector, PixelRule
from yolo_patch_forge.defense.v3_metrics import V3ValReport
from yolo_patch_forge.defense.v3_schema import (
    V3LoadedSample,
    V3SampleRecord,
    load_v3_sample,
    read_v3_fit_index,
)
from yolo_patch_forge.models.yolo_adapter import Detection

MITIGATION_SUITES = (
    "coco_reserved",
    "test_id",
    "dust2_fni",
    "dust2_fpi",
    "dust2_fresh",
    "photoreal_test",
)


class _ValDetector(Detector):
    def __init__(
        self,
        engine: V3DetectorEngine,
        pixel_threshold: float,
        flagged_pixel_threshold: float | None = None,
        thr_at_5: float | None = None,
    ) -> None:
        self.engine = engine
        self.pixel_threshold = pixel_threshold
        self.flagged_pixel_threshold = flagged_pixel_threshold
        self.thr_at_5 = thr_at_5

    def outputs(self, images: Tensor) -> tuple[Tensor, Tensor]:
        maps, _, scores = self.engine(images)
        masks = maps >= self.pixel_threshold
        if self.flagged_pixel_threshold is not None and self.thr_at_5 is not None:
            flagged = (scores >= self.thr_at_5).view(-1, 1, 1, 1)
            masks = torch.where(flagged, maps >= self.flagged_pixel_threshold, masks)

        return masks.to(maps.dtype), scores


class _ValBank(YoloBank):
    def detect(self, name: str, images: Sequence[np.ndarray]) -> list[list[Detection]]:
        # Selection uses confident counts and rescue down to 0.05, never AP.
        return [[d for d in row if d.confidence >= 0.05] for row in super().detect(name, images)]


def oracle_twin(recipe: MitigationRecipe) -> MitigationRecipe:
    return recipe.model_copy(update={"gate_fpr": 0.0, "oracle": True})


_BASE_VAL_DOMAINS = ("v1_render", "dust2_shirt", "dust2_poster", "clean_coco")


def _val_selection_samples(cache: Path) -> list[SampleRecord]:
    raw = read_v3_fit_index("val", cache)
    by_id = {record.sample_id: record for record in raw}
    chosen: dict[str, V3SampleRecord] = {}
    targets: dict[Path, tuple[str, int]] | None = None

    for record in raw:
        if record.domain in _BASE_VAL_DOMAINS:
            chosen[record.sample_id] = record
            continue
        if record.domain not in ("photoreal", "cross_arch") or not record.label:
            continue

        ref_id = record.reference_id
        if ref_id is None:
            prefix, _, slot = record.sample_id.rpartition("_")
            ref_id = f"{prefix}_benign_{slot}"
        reference = by_id.get(ref_id)
        if reference is None or reference.label or reference.background_id != record.background_id:
            continue

        attack, target = record.attack_mode, record.target_class_id
        if attack is None or target is None:
            if record.domain != "photoreal":
                continue
            if targets is None:
                from yolo_patch_forge.web.patch_gallery import _photoreal

                targets = {
                    patch.path.resolve(): (patch.objective, patch.target_class_id)
                    for patch in _photoreal(Path("runs").resolve())
                }
            found = targets.get(Path(record.patch_key or "").resolve())
            if found is None:
                continue
            attack, target = found

        box = record.target_box_xyxy
        if box is None and attack == "fpi":
            box = mask_box(load_v3_sample(record, cache).mask)
            if box is None:
                continue

        positive = record.model_copy(
            update={
                "reference_id": reference.sample_id,
                "attack_mode": attack,
                "target_class_id": target,
                "target_box_xyxy": box,
            }
        )
        chosen[positive.sample_id] = positive
        chosen[reference.sample_id] = reference

    selected = []

    for record in chosen.values():
        payload = record.model_dump()
        if payload["surface"] not in (None, "shirt", "poster"):
            payload["surface"] = None
        selected.append(SampleRecord.model_validate(payload))

    return selected


def select_mitigation(
    engine: V3DetectorEngine,
    val: V3ValReport,
    cache: Path,
    weights: Path,
    *,
    flagged_pixel_threshold: float | None = None,
    thr_at_5: float | None = None,
) -> tuple[RecipeVal, list[RecipeVal]]:
    paired = _val_selection_samples(cache)
    records = selection_records(paired)
    groups = selection_groups(records)
    if not any(groups.values()):
        raise ValueError("build paired val renders before selecting a mitigation recipe")

    negatives = [r.sample_id for r in records if not r.label]
    flagged = val.flagged_pixel_threshold
    if flagged_pixel_threshold is not None:
        flagged = flagged_pixel_threshold
    cutoff = val.thr_at_5 if thr_at_5 is None else thr_at_5
    thresholds = {0.01: val.thr_at_1, 0.05: cutoff}
    detector = _ValDetector(engine, val.pixel_threshold, flagged, cutoff)
    rule = PixelRule(relative=False, value=0.5)
    bank = _ValBank(SELECTION_MODELS, weights, str(engine.device))

    def evaluate(recipes: Sequence[MitigationRecipe]) -> list[RecipeVal]:
        outcomes = collect_outcomes(records, cache, detector, thresholds, rule, recipes, bank)

        return [
            score_recipe(recipe, groups, negatives, outcome)
            for recipe, outcome in zip(recipes, outcomes, strict=True)
        ]

    trials = evaluate(RECIPES)
    best = best_recipe(trials)
    trials.extend(evaluate([oracle_twin(best.recipe)]))

    return best, trials


type Prediction = tuple[V3LoadedSample, float, np.ndarray]


def _paired_photos(records: list[V3SampleRecord]) -> list[V3SampleRecord]:
    from yolo_patch_forge.web.patch_gallery import _photoreal

    targets = {
        patch.path.resolve(): (patch.objective, patch.target_class_id)
        for patch in _photoreal(Path("runs").resolve())
    }
    by_id = {r.sample_id: r for r in records}
    paired = []

    for r in records:
        if not r.label:
            continue

        prefix, _, slot = r.sample_id.rpartition("_")
        ref = by_id.get(r.reference_id or f"{prefix}_benign_{slot}")
        if ref is None or ref.label or ref.background_id != r.background_id:
            raise ValueError(f"missing matched photoreal reference for {r.sample_id}")

        if r.attack_mode is None or r.target_class_id is None:
            key = Path(r.patch_key or "").resolve()
            if key not in targets:
                raise ValueError(f"missing photoreal target metadata for {r.sample_id}")

            r.attack_mode, r.target_class_id = targets[key]

        r.reference_id = ref.sample_id
        paired.append(r)

    return paired


def _outcomes(
    chunk: tuple[Prediction, ...],
    recipe: MitigationRecipe,
    threshold: float,
    bank: YoloBank,
    before: dict[str, list[list[Detection]]],
) -> dict[str, SampleOutcome]:
    images = [sample.image for sample, _, _ in chunk]
    hits = [score >= threshold for _, score, _ in chunk]
    masks = [mask for _, _, mask in chunk]

    if recipe.oracle:
        masks = [s.mask & bool(s.record.label) for s, _, _ in chunk]
        hits = [bool(mask.any()) for mask in masks]

    batch = defend_batch(images, hits, masks, recipe)
    reruns = _rerun(bank, batch)
    results = {}

    for i, (sample, _, _) in enumerate(chunk):
        after = {}
        for name in bank.models:
            detections = reruns[name].get(i, before[name][i])
            after[name] = _boxes(final_detections(detections, recipe, hits[i], batch.masks[i]))

        results[sample.record.sample_id] = SampleOutcome(
            flagged=hits[i],
            mask_area=float(batch.masks[i].mean()),
            undefended={name: _boxes(rows[i]) for name, rows in before.items()},
            defended=after,
        )

    return results


def score_mitigation(
    predictions: Iterable[Prediction],
    recipe: MitigationRecipe,
    threshold: float,
    bank: YoloBank,
    cache: Path,
) -> list[RecipeResult]:
    recipes = [recipe, oracle_twin(recipe)]
    outcomes: list[dict[str, SampleOutcome]] = [{}, {}]
    records = []

    for chunk in batched(predictions, 8):
        images = [s.image for s, _, _ in chunk]
        before = {name: bank.detect(name, images) for name in bank.models}
        for sample, _, _ in chunk:
            r = sample.record.model_copy()
            if r.suite == "photoreal_test" and r.label and r.target_box_xyxy is None:
                r.target_box_xyxy = mask_box(sample.mask)

            records.append(r)

        for current, result in zip(recipes, outcomes, strict=True):
            result.update(_outcomes(chunk, current, threshold, bank, before))

    negatives = [r.sample_id for r in records if not r.label]
    positives = [r for r in records if r.label]
    truths = {}
    if records[0].suite == "photoreal_test":
        positives = _paired_photos(records)

    if records[0].suite == "coco_reserved":
        boxes = read_ground_truth(cache)
        truths = {
            key: [ScoredBox(xyxy=b.xyxy, class_id=b.class_id) for b in boxes[key]]
            for key in negatives
        }

    fni = [
        r
        for r in positives
        if r.attack_mode in ("fni", "misclassify")
        and (r.surface is None or (r.surface in ("shirt", "cloth") and r.target_class_id == 0))
    ]
    fpi = [r for r in positives if r.attack_mode == "fpi" and r.surface in (None, "wall", "poster")]
    results = []

    for current, outcome in zip(recipes, outcomes, strict=True):
        clean = {key: outcome[key] for key in negatives}
        costs = [clean_cost(clean, truths, name) for name in EVAL_MODELS]
        results.append(
            RecipeResult(
                recipe=current,
                frozen=not current.oracle,
                fni=[attack_metrics(fni, outcome, m, True) for m in EVAL_MODELS] if fni else [],
                fpi=[attack_metrics(fpi, outcome, m, False) for m in EVAL_MODELS] if fpi else [],
                negatives_cost=costs,
                negative_flagged_rate=costs[0].flagged_rate if clean else None,
            )
        )

    return results
