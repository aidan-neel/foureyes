"""Run YOLO before and after the defense over a suite, then score FNI, FPI, and clean cost."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np
import torch
from pydantic import BaseModel

from yolo_patch_forge.defense.metrics import ScoredBox, map50, recovery, removal
from yolo_patch_forge.defense.mitigate import (
    CONF_THRESHOLD,
    DefendedBatch,
    MitigationRecipe,
    defend_batch,
    detector_outputs,
    hallucinated,
    mask_box,
    object_found,
    rescue,
    suppress_inside,
)
from yolo_patch_forge.defense.records import DefenseSample, SampleRecord
from yolo_patch_forge.defense.scoring import Detector, PixelRule, batches
from yolo_patch_forge.defense.v3_schema import V3SampleRecord
from yolo_patch_forge.models.yolo_adapter import Detection, DifferentiableYOLO

EVAL_MODELS: tuple[str, ...] = ("yolo11n.pt", "yolov8n.pt", "yolo11m.pt")
SELECTION_MODELS: tuple[str, ...] = ("yolo11n.pt", "yolov8n.pt")
MAP_CONF = 0.01
PERSON = 0


class SampleOutcome(BaseModel):
    """One image's gate decision and detections per model, before and after the defense."""

    flagged: bool
    mask_area: float
    undefended: dict[str, list[ScoredBox]]
    defended: dict[str, list[ScoredBox]]


def _boxes(detections: Sequence[Detection]) -> list[ScoredBox]:
    return [
        ScoredBox(xyxy=(d.x1, d.y1, d.x2, d.y2), class_id=d.class_id, confidence=d.confidence)
        for d in detections
    ]


def _confident(boxes: Sequence[ScoredBox]) -> list[Detection]:
    return [
        Detection(
            x1=b.xyxy[0],
            y1=b.xyxy[1],
            x2=b.xyxy[2],
            y2=b.xyxy[3],
            confidence=b.confidence,
            class_id=b.class_id,
            class_name=str(b.class_id),
        )
        for b in boxes
        if b.confidence >= CONF_THRESHOLD
    ]


class YoloBank:
    """Frozen YOLO detectors loaded once and run at a low confidence floor (for mAP)."""

    def __init__(self, names: Sequence[str], weights_dir: Path, device: str) -> None:
        self.models = {name: DifferentiableYOLO(name, weights_dir, device) for name in names}
        self.device = device

    def detect(self, name: str, images: Sequence[np.ndarray]) -> list[list[Detection]]:
        """Detections per image at the mAP confidence floor."""
        batch = torch.from_numpy(np.stack(images)).permute(0, 3, 1, 2).float() / 255.0
        return self.models[name].predict_nms(batch.to(self.device), conf_threshold=MAP_CONF)


def _rerun(yolo: YoloBank, defended: DefendedBatch) -> dict[str, dict[int, list[Detection]]]:
    flagged = [index for index, hit in enumerate(defended.flagged) if hit]
    if not flagged:
        return {name: {} for name in yolo.models}

    filled = [defended.filled[index] for index in flagged]

    return {
        name: dict(zip(flagged, yolo.detect(name, filled), strict=True)) for name in yolo.models
    }


def final_detections(
    dets: list[Detection], recipe: MitigationRecipe, flagged: bool, mask: np.ndarray
) -> list[Detection]:
    """A flagged image's detections after suppression inside the mask and the rescue rule."""
    if not flagged:
        return dets

    if recipe.suppress_inside:
        dets = suppress_inside(dets, mask)

    region = mask_box(mask)
    if recipe.rescue_conf is not None and region is not None:
        dets = rescue(dets, region, recipe.rescue_conf)

    return dets


def _gates(
    chunk: Sequence[DefenseSample],
    recipes: Sequence[MitigationRecipe],
    detector: Detector,
    thresholds: dict[float, float],
    rule: PixelRule,
) -> dict[tuple[bool, float], tuple[list[bool], list[np.ndarray]]]:
    images = [sample.image for sample in chunk]
    gates: dict[tuple[bool, float], tuple[list[bool], list[np.ndarray]]] = {}
    if any(recipe.oracle for recipe in recipes):
        truth = [sample.mask & bool(sample.label) for sample in chunk]
        gates[(True, 0.0)] = ([bool(mask.any()) for mask in truth], truth)

    if all(recipe.oracle for recipe in recipes):
        return gates

    scores, raw = detector_outputs(detector, images, rule)
    for fpr in {recipe.gate_fpr for recipe in recipes if not recipe.oracle}:
        gates[(False, fpr)] = ([score >= thresholds[fpr] for score in scores], list(raw))

    return gates


def collect_outcomes(
    records: Sequence[SampleRecord],
    cache_dir: Path,
    detector: Detector,
    thresholds: dict[float, float],
    rule: PixelRule,
    recipes: Sequence[MitigationRecipe],
    yolo: YoloBank,
) -> list[dict[str, SampleOutcome]]:
    """Per recipe, every record's outcome. Undefended detections are shared across recipes,
    and recipes that differ only in their rescue rule share one fill and YOLO rerun.

    `thresholds` maps each recipe's `gate_fpr` to the frozen image-score threshold; oracle
    recipes use the ground-truth patch mask instead of the detector.
    """
    outcomes: list[dict[str, SampleOutcome]] = [{} for _ in recipes]
    for chunk in batches(records, cache_dir):
        images = [sample.image for sample in chunk]
        undefended = {name: yolo.detect(name, images) for name in yolo.models}
        gates = _gates(chunk, recipes, detector, thresholds, rule)
        reruns: dict[tuple, tuple[DefendedBatch, dict[str, dict[int, list[Detection]]]]] = {}
        for slot, recipe in enumerate(recipes):
            gate = (recipe.oracle, 0.0 if recipe.oracle else recipe.gate_fpr)
            key = (*gate, recipe.dilation_px, recipe.fill)
            if key not in reruns:
                hits, raw = gates[gate]
                defended = defend_batch(images, hits, raw, recipe)
                reruns[key] = (defended, _rerun(yolo, defended))

            defended, rerun = reruns[key]
            for index, sample in enumerate(chunk):
                flagged, mask = defended.flagged[index], defended.masks[index]
                after = {
                    name: _boxes(
                        final_detections(
                            rerun[name].get(index, undefended[name][index]), recipe, flagged, mask
                        )
                    )
                    for name in yolo.models
                }
                outcomes[slot][sample.record.sample_id] = SampleOutcome(
                    flagged=flagged,
                    mask_area=float(mask.mean()),
                    undefended={name: _boxes(undefended[name][index]) for name in yolo.models},
                    defended=after,
                )

    return outcomes


class AttackMetrics(BaseModel):
    """Attack and defense rates for one model over a suite's positives."""

    model: str
    positives: int
    clean_rate: float
    attacked_rate: float
    defended_rate: float
    defended_clean_rate: float
    recovery: float | None
    effective: int
    effective_fixed: float | None


type AttackRecord = SampleRecord | V3SampleRecord
Outcome = Callable[[list[Detection], AttackRecord], bool]


def _fni_hit(detections: list[Detection], record: AttackRecord) -> bool:
    class_id = record.target_class_id if record.target_class_id is not None else PERSON
    box = record.target_box_xyxy if record.attack_mode == "fni" and record.view_id else None

    return object_found(detections, class_id, box)


def _fpi_hit(detections: list[Detection], record: AttackRecord) -> bool:
    if record.target_box_xyxy is None or record.target_class_id is None:
        raise ValueError(f"FPI sample {record.sample_id} needs a target class and patch box")

    return hallucinated(detections, record.target_class_id, record.target_box_xyxy)


def attack_metrics(
    records: Sequence[AttackRecord], outcomes: dict[str, SampleOutcome], model: str, fni: bool
) -> AttackMetrics:
    """FNI recall recovery or FPI hallucination removal for one model.

    The reference is the positive's clean pair, scored with the positive's target and box.
    For FNI the rates are object recall; for FPI they are hallucination rates, and
    `recovery` is the share of the clean-vs-attacked gap the defense closes in either case.
    """
    hit: Outcome = _fni_hit if fni else _fpi_hit
    positives = [r for r in records if r.label == 1 and r.reference_id in outcomes]
    rows = []
    for record in positives:
        mine, ref = outcomes[record.sample_id], outcomes[str(record.reference_id)]
        rows.append(
            (
                hit(_confident(ref.undefended[model]), record),
                hit(_confident(mine.undefended[model]), record),
                hit(_confident(mine.defended[model]), record),
                hit(_confident(ref.defended[model]), record),
            )
        )

    table = np.array(rows, dtype=float).reshape(-1, 4)
    clean, attacked, defended, defended_clean = table.mean(axis=0) if len(table) else np.zeros(4)
    effective = (
        table[(table[:, 0] == 1) & (table[:, 1] == 0)]
        if fni
        else table[(table[:, 0] == 0) & (table[:, 1] == 1)]
    )
    fixed = None
    if len(effective):
        fixed = float(effective[:, 2].mean() if fni else 1.0 - effective[:, 2].mean())

    return AttackMetrics(
        model=model,
        positives=len(rows),
        clean_rate=float(clean),
        attacked_rate=float(attacked),
        defended_rate=float(defended),
        defended_clean_rate=float(defended_clean),
        recovery=recovery(clean, attacked, defended) if fni else removal(clean, attacked, defended),
        effective=len(effective),
        effective_fixed=fixed,
    )


class CleanCost(BaseModel):
    """What the defense costs one model on clean photos."""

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


def clean_cost(
    outcomes: dict[str, SampleOutcome], truths: dict[str, list[ScoredBox]], model: str
) -> CleanCost:
    """Detection counts (conf >= 0.25) and mAP50 before and after the defense."""
    ids = sorted(outcomes)
    before = [outcomes[i].undefended[model] for i in ids]
    after = [outcomes[i].defended[model] for i in ids]
    gt = [truths.get(i, []) for i in ids]

    def count(images: list[list[ScoredBox]], person: bool) -> int:
        return sum(
            1
            for boxes in images
            for b in boxes
            if b.confidence >= CONF_THRESHOLD and (not person or b.class_id == PERSON)
        )

    return CleanCost(
        model=model,
        images=len(ids),
        flagged_rate=float(np.mean([outcomes[i].flagged for i in ids])) if ids else 0.0,
        detections_before=count(before, False),
        detections_after=count(after, False),
        person_before=count(before, True),
        person_after=count(after, True),
        map50_before=map50(before, gt) if truths else None,
        map50_after=map50(after, gt) if truths else None,
        person_ap50_before=map50(before, gt, [PERSON]) if truths else None,
        person_ap50_after=map50(after, gt, [PERSON]) if truths else None,
    )
