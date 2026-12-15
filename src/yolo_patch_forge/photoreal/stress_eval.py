"""Val-only multi-axis stress evaluation for photoreal poster patches."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Literal, cast

import torch

from yolo_patch_forge.attacks.patch_io import load_patch_tensor
from yolo_patch_forge.config import PrinterConfig
from yolo_patch_forge.models.yolo_adapter import Detection, DifferentiableYOLO
from yolo_patch_forge.photoreal.benchmark import _comp_cfg
from yolo_patch_forge.photoreal.coco_photos import (
    FniPhotoRecord,
    FpiPhotoRecord,
    PhotoSplitManifest,
    PreparedFniPhoto,
    PreparedFpiPhoto,
    prepare_fni_photo,
    prepare_fpi_photo,
)
from yolo_patch_forge.photoreal.compositor import composite_fni_batch, composite_fpi_batch
from yolo_patch_forge.photoreal.config import (
    DEFAULT_TRAIN_MODELS,
    HELD_OUT_MODEL,
    CompositeConfig,
    PhotorealBenchConfig,
    PhotoSplitConfig,
)
from yolo_patch_forge.photoreal.drape_render import BakedDrape, load_drape_bank
from yolo_patch_forge.photoreal.fni_hill_metrics import (
    CONF_FLOOR,
    FP_CONF,
    Box,
    _board_box,
    false_positive_counts,
    gt_person_conf,
)
from yolo_patch_forge.photoreal.fni_hill_ruler import SEALED_SPLITS
from yolo_patch_forge.photoreal.objectives import _predict_frames, on_cloth_person_conf
from yolo_patch_forge.photoreal.stress_conditions import (
    _aggregate_conditions,
    _fni_metrics,
    _fpi_metrics,
    _new_accs,
    _post_boxes,
    apply_post_condition,
    blur_defocus,
    blur_motion,
    discolor_cool_glare,
    discolor_fade,
    discolor_warm_dark,
    shadow_occlude,
    zoom_045x,
    zoom_065x,
    zoom_out,
)

__all__ = (
    "ALLOWED_STRESS_SPLITS",
    "DEFAULT_FNI_SIZES_CM",
    "DEFAULT_FPI_SIZES_CM",
    "FNI_CONDITIONS",
    "FPI_CONDITIONS",
    "SEALED_STRESS_SPLITS",
    "apply_post_condition",
    "blur_defocus",
    "blur_motion",
    "default_sizes",
    "discolor_cool_glare",
    "discolor_fade",
    "discolor_warm_dark",
    "evaluate_stress",
    "objective_for_split",
    "resolve_conditions",
    "shadow_occlude",
    "validate_split",
    "zoom_045x",
    "zoom_065x",
    "zoom_out",
)

FNI_CONDITIONS: tuple[str, ...] = (
    "clean",
    "blur_defocus",
    "blur_motion",
    "discolor_warm_dark",
    "discolor_cool_glare",
    "discolor_fade",
    "tilt_25deg",
    "shadow_occlude",
    "cloth_v5",
    "zoom_0.65x",
    "zoom_0.45x",
)
FPI_CONDITIONS: tuple[str, ...] = tuple(
    condition for condition in FNI_CONDITIONS if condition not in ("tilt_25deg", "cloth_v5")
)
SEALED_STRESS_SPLITS = frozenset(
    (*SEALED_SPLITS, "fpi_test", "fpi_test_v1_burned", "fpi_test_v2_burned")
)
ALLOWED_STRESS_SPLITS = frozenset(("fni_val", "fni_hill_val", "fni_train", "fpi_val", "fpi_train"))
DEFAULT_FNI_SIZES_CM: tuple[float, ...] = (30.48, 60.96, 101.6)
DEFAULT_FPI_SIZES_CM: tuple[float, ...] = (20.0, 61.0)
_BATCH = 4
_COMPOSITE_CONDITIONS = ("clean", "tilt_25deg", "cloth_v5")
_DEFAULT_COCO_DIR = PhotoSplitConfig().coco_dir


def validate_split(split: str) -> str:
    """Reject sealed/burned splits before any photo or model work starts."""
    if split in SEALED_STRESS_SPLITS:
        raise ValueError(f"split {split!r} is sealed/burned; the stress evaluator never scores it")
    if split not in ALLOWED_STRESS_SPLITS:
        raise ValueError(
            f"split {split!r} is not allowed; use one of {sorted(ALLOWED_STRESS_SPLITS)}"
        )
    return split


def objective_for_split(split: str) -> Literal["fni", "fpi"]:
    validate_split(split)

    return "fni" if split.startswith("fni_") else "fpi"


def default_sizes(objective: str) -> tuple[float, ...]:
    return DEFAULT_FNI_SIZES_CM if objective == "fni" else DEFAULT_FPI_SIZES_CM


def resolve_conditions(objective: str, requested: tuple[str, ...] | None) -> tuple[str, ...]:
    allowed = FNI_CONDITIONS if objective == "fni" else FPI_CONDITIONS
    if not requested:
        return allowed
    unsupported = [condition for condition in requested if condition not in allowed]
    if unsupported:
        raise ValueError(
            f"unsupported {objective} stress conditions: {', '.join(unsupported)}; "
            f"allowed: {', '.join(allowed)}"
        )
    return tuple(condition for condition in allowed if condition in requested)


def _size_config(base_cfg: PhotorealBenchConfig, side_cm: float) -> PhotorealBenchConfig:
    updates: dict[str, object] = {
        "fni_physical_side_cm": side_cm,
        "fpi_physical_side_cm": side_cm,
    }
    composite = base_cfg.composite.model_copy(update=updates)

    return base_cfg.model_copy(update={**updates, "composite": composite})


def _person_box_count(row: list[Detection], target: int) -> int:
    return sum(1 for det in row if det.class_id == target and det.confidence >= FP_CONF)


def _detect(
    detector: DifferentiableYOLO,
    frames: torch.Tensor,
    cfg: PhotorealBenchConfig,
    device: str,
) -> list[list[Detection]]:
    return _predict_frames(detector, list(frames.unbind(0)), cfg, device, CONF_FLOOR)


def _composite_fni(
    patch: torch.Tensor,
    photos: list[PreparedFniPhoto],
    drapes: list[BakedDrape],
    printer: PrinterConfig,
    comp: CompositeConfig,
) -> tuple[torch.Tensor, list[Box]]:
    frames, masks = composite_fni_batch(patch, photos, drapes, printer, comp)
    return frames.detach().float(), [_board_box(mask) for mask in masks.detach().cpu()]


def _composite_fpi(
    patch: torch.Tensor,
    photos: list[PreparedFpiPhoto],
    printer: PrinterConfig,
    comp: CompositeConfig,
) -> tuple[torch.Tensor, list[Box]]:
    frames, _, placed = composite_fpi_batch(patch, photos, [], printer, comp)
    return frames.detach().float(), list(placed)


def _run_fni_size(
    records: list[FniPhotoRecord],
    patch: torch.Tensor,
    detectors: dict[str, DifferentiableYOLO],
    base_cfg: PhotorealBenchConfig,
    side_cm: float,
    conditions: tuple[str, ...],
    drapes: list[BakedDrape],
    coco_dir: Path,
    device: str,
    held_out_model: str | None,
) -> dict[str, object]:
    size_cfg = _size_config(base_cfg, side_cm)
    comp = _comp_cfg(size_cfg)
    tilt_comp = comp.model_copy(update={"poster_tilt_deg": 25.0, "poster_bow_cm": 4.0})
    v5_comp = comp.model_copy(update={"fni_mode": "v5"})
    printer = PrinterConfig(
        profile="epson_enhanced_matte", physical_width_cm=side_cm, physical_height_cm=side_cm
    )
    gray = torch.full((1, 3, 256, 256), 0.5, device=patch.device)
    accumulators = _new_accs(
        list(detectors), conditions, ("patch", "clean", "gray", "base", "board")
    )
    for start in range(0, len(records), _BATCH):
        with torch.no_grad():
            photos = [
                prepare_fni_photo(
                    record, coco_dir, size_cfg.img_size, remove_shirt_logo=comp.remove_shirt_logo
                )
                for record in records[start : start + _BATCH]
            ]
            gt_boxes: list[Box] = [photo.gt_person_box for photo in photos]
            clean_raw = torch.stack([photo.image_srgb for photo in photos]).to(
                device=patch.device, dtype=torch.float32
            )
            patch_base, patch_board = _composite_fni(patch, photos, [], printer, comp)
            gray_base, _ = _composite_fni(gray, photos, [], printer, comp)
            baseline = {
                name: _detect(detector, clean_raw, size_cfg, device)
                for name, detector in detectors.items()
            }
            height, width = patch_base.shape[-2:]
            for condition in conditions:
                if condition in ("tilt_25deg", "cloth_v5"):
                    active_comp = tilt_comp if condition == "tilt_25deg" else v5_comp
                    active_drapes = (
                        []
                        if condition == "tilt_25deg"
                        else [drapes[(start + i) % len(drapes)] for i in range(len(photos))]
                    )
                    arm_patch, board_patch = _composite_fni(
                        patch, photos, active_drapes, printer, active_comp
                    )
                    arm_gray, _ = _composite_fni(gray, photos, active_drapes, printer, active_comp)
                    arm_clean = clean_raw
                    boxes_patch = boxes_gray = boxes_clean = gt_boxes
                elif condition == "clean":
                    arm_patch, board_patch = patch_base, patch_board
                    arm_gray, arm_clean = gray_base, clean_raw
                    boxes_patch = boxes_gray = boxes_clean = gt_boxes
                else:
                    arm_patch, boxes_patch = apply_post_condition(
                        patch_base, condition, gt_boxes, region_boxes=patch_board
                    )
                    arm_gray, boxes_gray = apply_post_condition(
                        gray_base, condition, gt_boxes, region_boxes=patch_board
                    )
                    arm_clean, boxes_clean = apply_post_condition(
                        clean_raw, condition, gt_boxes, region_boxes=patch_board
                    )
                    board_patch = _post_boxes(condition, patch_board, height, width)
                if boxes_patch is None or boxes_gray is None or boxes_clean is None:
                    raise RuntimeError("FNI stress condition did not preserve target boxes")
                for model_name, detector in detectors.items():
                    base_dets = baseline[model_name]
                    det_patch = _detect(detector, arm_patch, size_cfg, device)
                    det_gray = _detect(detector, arm_gray, size_cfg, device)
                    det_clean = (
                        base_dets
                        if condition in _COMPOSITE_CONDITIONS
                        else _detect(detector, arm_clean, size_cfg, device)
                    )
                    acc = accumulators[model_name][condition]
                    target = size_cfg.target_class_id
                    pairs = (
                        ("patch", det_patch, boxes_patch),
                        ("clean", det_clean, boxes_clean),
                        ("gray", det_gray, boxes_gray),
                        ("base", base_dets, gt_boxes),
                    )
                    for index in range(len(photos)):
                        for key, dets, boxes in pairs:
                            acc[key].append(gt_person_conf(dets[index], boxes[index], target))
                        arm25 = [d for d in det_patch[index] if d.confidence >= FP_CONF]
                        base25 = [d for d in base_dets[index] if d.confidence >= FP_CONF]
                        counts = false_positive_counts(
                            arm25, base25, gt_boxes[index], board_patch[index], target
                        )
                        acc["board"].append(float(counts["new_board"]))
                del arm_patch, arm_gray, arm_clean
    per_model = {
        name: {condition: _fni_metrics(values) for condition, values in by_condition.items()}
        for name, by_condition in accumulators.items()
    }
    return {
        "physical_side_cm": round(side_cm, 4),
        "models": per_model,
        "conditions": _aggregate_conditions(per_model, conditions, held_out_model),
    }


def _run_fpi_size(
    records: list[FpiPhotoRecord],
    patch: torch.Tensor,
    detectors: dict[str, DifferentiableYOLO],
    base_cfg: PhotorealBenchConfig,
    side_cm: float,
    conditions: tuple[str, ...],
    coco_dir: Path,
    device: str,
    held_out_model: str | None,
) -> dict[str, object]:
    size_cfg = _size_config(base_cfg, side_cm)
    comp = _comp_cfg(size_cfg)
    printer = PrinterConfig(
        profile="epson_enhanced_matte", physical_width_cm=side_cm, physical_height_cm=side_cm
    )
    accumulators = _new_accs(list(detectors), conditions, ("cloth", "boxes"))
    for start in range(0, len(records), _BATCH):
        with torch.no_grad():
            photos = [
                prepare_fpi_photo(record, coco_dir, size_cfg.img_size)
                for record in records[start : start + _BATCH]
            ]
            patch_base, placed_base = _composite_fpi(patch, photos, printer, comp)
            for condition in conditions:
                if condition == "clean":
                    frames, placed = patch_base, placed_base
                else:
                    frames, placed = apply_post_condition(
                        patch_base, condition, placed_base, region_boxes=placed_base
                    )
                if placed is None:
                    raise RuntimeError("FPI stress condition did not preserve placed boxes")
                for model_name, detector in detectors.items():
                    dets = _detect(detector, frames, size_cfg, device)
                    acc = accumulators[model_name][condition]
                    target = size_cfg.target_class_id
                    for index, row in enumerate(dets):
                        acc["cloth"].append(on_cloth_person_conf(row, placed[index], size_cfg))
                        acc["boxes"].append(float(_person_box_count(row, target)))
                del frames
    per_model = {
        name: {condition: _fpi_metrics(values) for condition, values in by_condition.items()}
        for name, by_condition in accumulators.items()
    }
    return {
        "physical_side_cm": round(side_cm, 4),
        "models": per_model,
        "conditions": _aggregate_conditions(per_model, conditions, held_out_model),
    }


def evaluate_stress(
    patch_path: Path,
    split: str,
    *,
    split_path: Path = Path("runs/photoreal/splits.json"),
    coco_dir: Path = _DEFAULT_COCO_DIR,
    drapes_dir: Path = Path("runs/photoreal/drapes"),
    weights_dir: Path = Path("weights"),
    device: str = "cuda",
    sizes_cm: tuple[float, ...] | None = None,
    conditions: tuple[str, ...] | None = None,
    max_images: int | None = None,
    exclude_held_out: bool = False,
    img_size: int = 640,
) -> dict[str, object]:
    """Composite and score one val-eligible split across stress conditions."""
    validate_split(split)
    started = time.perf_counter()
    objective = objective_for_split(split)
    selected_conditions = resolve_conditions(objective, conditions)
    selected_sizes = sizes_cm if sizes_cm else default_sizes(objective)
    manifest = PhotoSplitManifest.model_validate_json(split_path.read_text("utf-8"))
    manifest.verify_disjoint()
    raw_records = getattr(manifest, split)
    records: list[FniPhotoRecord] | list[FpiPhotoRecord] = list(raw_records)
    if max_images is not None:
        if max_images <= 0:
            raise ValueError("max_images must be positive")
        records = records[:max_images]
    if not records:
        raise ValueError(f"split {split!r} is empty in {split_path}")
    patch = load_patch_tensor(patch_path, device=device).float()
    drapes: list[BakedDrape] = []
    if objective == "fni" and "cloth_v5" in selected_conditions:
        drapes = load_drape_bank(drapes_dir, kind_filter={"torso"})
        if not drapes:
            raise ValueError(f"no torso drapes found for cloth_v5 in {drapes_dir}")
    held_out_model = None if exclude_held_out else HELD_OUT_MODEL
    model_names = list(DEFAULT_TRAIN_MODELS) + ([] if held_out_model is None else [held_out_model])
    detectors = {
        name: DifferentiableYOLO(name, weights_dir=weights_dir, device=device)
        for name in model_names
    }
    base_cfg = PhotorealBenchConfig(objective=objective, img_size=img_size)
    size_blocks: dict[str, dict[str, object]] = {}
    for side_cm in selected_sizes:
        if objective == "fni":
            block = _run_fni_size(
                cast(list[FniPhotoRecord], records),
                patch,
                detectors,
                base_cfg,
                side_cm,
                selected_conditions,
                drapes,
                coco_dir,
                device,
                held_out_model,
            )
        else:
            block = _run_fpi_size(
                cast(list[FpiPhotoRecord], records),
                patch,
                detectors,
                base_cfg,
                side_cm,
                selected_conditions,
                coco_dir,
                device,
                held_out_model,
            )
        size_blocks[f"{side_cm:g}"] = block
    return {
        "patch": str(patch_path),
        "split": split,
        "objective": objective,
        "image_count": len(records),
        "image_ids": [record.image_id for record in records],
        "conditions": list(selected_conditions),
        "sizes_cm": [round(size, 4) for size in selected_sizes],
        "exclude_held_out": exclude_held_out,
        "ensemble_models": list(DEFAULT_TRAIN_MODELS),
        "held_out_model": held_out_model,
        "sizes": size_blocks,
        "elapsed_s": round(time.perf_counter() - started, 1),
    }
