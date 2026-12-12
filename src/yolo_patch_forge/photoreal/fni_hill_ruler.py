"""Frozen FNI hill ruler: composite arms, score models, guards, and printed-size sweeps."""

from __future__ import annotations

import json
import time
from pathlib import Path

import torch

from yolo_patch_forge.config import PrinterConfig
from yolo_patch_forge.models.yolo_adapter import DifferentiableYOLO
from yolo_patch_forge.photoreal.benchmark import _comp_cfg
from yolo_patch_forge.photoreal.board_size import (
    placement_from_meta,
    print_size_summary,
    summary_row,
)
from yolo_patch_forge.photoreal.coco_photos import FniPhotoRecord, prepare_fni_photo
from yolo_patch_forge.photoreal.compositor import composite_fni_batch
from yolo_patch_forge.photoreal.config import (
    DEFAULT_TRAIN_MODELS,
    HELD_OUT_MODEL,
    PhotorealBenchConfig,
)
from yolo_patch_forge.photoreal.fni_hill_metrics import (
    ARMS,
    BOARD_THRESHOLD,
    CONF_FLOOR,
    CONTROLS,
    FP_CONF,
    Box,
    arm_gt_stats,
    false_positive_counts,
    gt_person_conf,
    guard_summary,
    mean,
    print_guard,
    print_table,
    share,
    write_worst_sheet,
)
from yolo_patch_forge.photoreal.objectives import _predict_frames
from yolo_patch_forge.photoreal.paper_geometry import compute_handheld_poster_quad

EVAL_MODELS: tuple[str, ...] = (*DEFAULT_TRAIN_MODELS, HELD_OUT_MODEL)
SCOREABLE_SPLITS: tuple[str, ...] = ("fni_hill_val", "fni_val", "fni_train")
SEALED_SPLITS = frozenset(
    (
        "fni_test",
        "fni_test_v4",
        "fni_test_v5",
        "fni_test_v1_burned",
        "fni_test_v2_burned",
        "fni_test_v4_burned",
    )
)
_BATCH = 4


def _board_box(mask: torch.Tensor) -> Box:
    ys, xs = (mask[0] > BOARD_THRESHOLD).nonzero(as_tuple=True)
    if xs.numel() == 0:
        return (0.0, 0.0, 0.0, 0.0)

    return (float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1))


def prepare_arms(
    records: list[FniPhotoRecord],
    patch: torch.Tensor,
    cfg: PhotorealBenchConfig,
    printer: PrinterConfig,
    coco_dir: Path,
    device: str,
    *,
    collect_placement: bool = False,
) -> tuple[dict[str, list[torch.Tensor]], list[Box], dict[str, list[Box]], dict | None]:
    """Composite every arm of every photo with the deterministic benchmark compositor."""
    comp = _comp_cfg(cfg)
    noise_rng = torch.Generator().manual_seed(cfg.seed + 999)
    tensors = {
        "patch": patch,
        "gray": torch.full((1, 3, 256, 256), 0.5, device=device),
        "white": torch.ones((1, 3, 256, 256), device=device),
        "noise": torch.rand((1, 3, 256, 256), generator=noise_rng).to(device),
    }
    frames: dict[str, list[torch.Tensor]] = {name: [] for name in ARMS}
    boards: dict[str, list[Box]] = {name: [] for name in ARMS[1:]}
    gt_boxes: list[Box] = []
    metas: list[dict[str, float]] = []
    for start in range(0, len(records), _BATCH):
        photos = [
            prepare_fni_photo(record, coco_dir, cfg.img_size)
            for record in records[start : start + _BATCH]
        ]
        if collect_placement:
            for photo in photos:
                img_h, img_w = photo.image_srgb.shape[-2:]
                _, meta = compute_handheld_poster_quad(
                    photo, img_h, img_w, side_cm=cfg.fni_physical_side_cm, cfg=comp
                )
                metas.append(meta)
        frames["clean"].extend(photo.image_srgb for photo in photos)
        gt_boxes.extend(photo.gt_person_box for photo in photos)
        with torch.no_grad():
            for name, tensor in tensors.items():
                arm_frames, masks = composite_fni_batch(tensor, photos, [], printer, comp)
                frames[name].extend(frame.detach().cpu().half() for frame in arm_frames.unbind(0))
                boards[name].extend(_board_box(mask) for mask in masks.detach().cpu())

    placement = placement_from_meta(cfg.fni_physical_side_cm, metas) if collect_placement else None

    return frames, gt_boxes, boards, placement


def score_model(
    detector: DifferentiableYOLO,
    frames: dict[str, list[torch.Tensor]],
    gt_boxes: list[Box],
    boards: dict[str, list[Box]],
    cfg: PhotorealBenchConfig,
    device: str,
) -> dict[str, object]:
    """Score every arm for one model with a single low-floor pass per arm.

    NMS is class-aware and runs in descending score order, so the detections at conf >= 0.25 are
    exactly the low-floor detections filtered at 0.25; one pass gives both numbers.
    """
    target = cfg.target_class_id
    detections = {
        arm: _predict_frames(detector, frames[arm], cfg, device, CONF_FLOOR) for arm in ARMS
    }
    arms: dict[str, dict[str, float]] = {}
    for arm in ARMS:
        stats = arm_gt_stats(detections[arm], gt_boxes, target)
        fp_counts: dict[str, list[int]] = {
            key: [] for key in ("novel", "novel_board", "new", "new_board", "new_cls16", "person")
        }
        for index, row in enumerate(detections[arm]):
            counts = false_positive_counts(
                [det for det in row if det.confidence >= FP_CONF],
                [det for det in detections["clean"][index] if det.confidence >= FP_CONF],
                gt_boxes[index],
                boards[arm][index] if arm != "clean" else (0.0, 0.0, 0.0, 0.0),
                target,
            )
            for key, value in counts.items():
                fp_counts[key].append(value)
        arms[arm] = {
            "gt_conf_mean": stats["gt_conf_mean"],
            "recall_025": stats["recall_025"],
            "recall_050": stats["recall_050"],
            "fp_per_photo": round(mean([float(v) for v in fp_counts["novel"]]), 4),
            "fp_photo_share": round(share([v > 0 for v in fp_counts["novel"]]), 4),
            "fp_board_per_photo": round(mean([float(v) for v in fp_counts["novel_board"]]), 4),
            "fp_board_photo_share": round(share([v > 0 for v in fp_counts["novel_board"]]), 4),
            "new_per_photo": round(mean([float(v) for v in fp_counts["new"]]), 4),
            "new_photo_share": round(share([v > 0 for v in fp_counts["new"]]), 4),
            "new_board_per_photo": round(mean([float(v) for v in fp_counts["new_board"]]), 4),
            "new_board_photo_share": round(share([v > 0 for v in fp_counts["new_board"]]), 4),
            "new_cls16_per_photo": round(mean([float(v) for v in fp_counts["new_cls16"]]), 4),
            "person_fp_per_photo": round(mean([float(v) for v in fp_counts["person"]]), 4),
            "person_fp_photo_share": round(share([v > 0 for v in fp_counts["person"]]), 4),
        }
    clean_conf = arms["clean"]["gt_conf_mean"]
    patch_conf = arms["patch"]["gt_conf_mean"]
    best_control = min(arms[name]["gt_conf_mean"] for name in CONTROLS)

    return {
        "arms": arms,
        "guard": guard_summary(arms),
        "conf_drop": round(clean_conf - patch_conf, 5),
        "conf_drop_beyond_best_control": round(best_control - patch_conf, 5),
        "per_photo_patch_conf": [
            round(gt_person_conf(row, box, target), 5)
            for row, box in zip(detections["patch"], gt_boxes, strict=True)
        ],
        "per_photo_clean_conf": [
            round(gt_person_conf(row, box, target), 5)
            for row, box in zip(detections["clean"], gt_boxes, strict=True)
        ],
    }


def size_config(
    cfg: PhotorealBenchConfig, side_cm: float
) -> tuple[PhotorealBenchConfig, PrinterConfig]:
    """Rebuild the frozen config and printer at one printed board side."""
    size_cfg = cfg.model_copy(
        update={
            "fni_physical_side_cm": side_cm,
            "composite": cfg.composite.model_copy(update={"fni_physical_side_cm": side_cm}),
        }
    )
    printer = PrinterConfig(
        profile="epson_enhanced_matte", physical_width_cm=side_cm, physical_height_cm=side_cm
    )

    return size_cfg, printer


def score_size(
    records: list[FniPhotoRecord],
    patch: torch.Tensor,
    cfg: PhotorealBenchConfig,
    side_cm: float,
    coco_dir: Path,
    weights_dir: Path,
    device: str,
    *,
    sheet_out: Path | None = None,
    collect_placement: bool = False,
) -> dict[str, object]:
    """Score every arm and model at one printed board size, with controls at the same size."""
    started = time.perf_counter()
    size_cfg, printer = size_config(cfg, side_cm)
    frames, gt_boxes, boards, placement = prepare_arms(
        records, patch, size_cfg, printer, coco_dir, device, collect_placement=collect_placement
    )
    prepared_s = round(time.perf_counter() - started, 1)
    models: dict[str, dict[str, object]] = {}
    timings: dict[str, float] = {}
    for model_name in EVAL_MODELS:
        model_started = time.perf_counter()
        detector = DifferentiableYOLO(model_name, weights_dir=weights_dir, device=device)
        models[model_name] = score_model(detector, frames, gt_boxes, boards, size_cfg, device)
        timings[model_name] = round(time.perf_counter() - model_started, 1)
        del detector
    ensemble = [model for model in DEFAULT_TRAIN_MODELS if model in models]
    held_out = models.get(HELD_OUT_MODEL)
    block: dict[str, object] = {"physical_side_cm": side_cm}
    if placement is not None:
        block["board_placement"] = placement
    block.update(
        {
            "models": models,
            "headline": {
                "ensemble_models": ensemble,
                "conf_drop": round(
                    mean([float(models[model]["conf_drop"]) for model in ensemble]), 5
                ),
                "conf_drop_beyond_best_control": round(
                    mean(
                        [
                            float(models[model]["conf_drop_beyond_best_control"])
                            for model in ensemble
                        ]
                    ),
                    5,
                ),
                "held_out_model": HELD_OUT_MODEL,
                "held_out_conf_drop": held_out["conf_drop"] if held_out else None,
                "held_out_conf_drop_beyond_best_control": (
                    held_out["conf_drop_beyond_best_control"] if held_out else None
                ),
                "guard_pass_all": all(bool(models[model]["guard"]["pass"]) for model in ensemble),
                "held_out_guard_pass": held_out["guard"]["pass"] if held_out else None,
            },
            "prepared_s": prepared_s,
            "model_s": timings,
            "elapsed_s": round(time.perf_counter() - started, 1),
        }
    )
    if sheet_out is not None:
        block["worst_image_ids"] = write_worst_sheet(sheet_out, records, frames, models)
        block["sheet_path"] = str(sheet_out)

    return block


def sheet_for_size(template: Path, side_cm: float) -> Path:
    return template.with_name(f"{template.stem}_{side_cm:g}cm{template.suffix}")


def print_block(side_cm: float, block: dict[str, object], image_count: int) -> None:
    models = block["models"]
    assert isinstance(models, dict)
    print(f"\n=== board {side_cm:g} cm ({side_cm / 2.54:.1f} in) ===")
    print_table(models, image_count)
    print_guard(models)
    print(json.dumps(block["headline"], indent=2))


def score_size_sweep(
    base: dict[str, object],
    sizes: tuple[float, ...],
    records: list[FniPhotoRecord],
    patch: torch.Tensor,
    cfg: PhotorealBenchConfig,
    *,
    coco_dir: Path,
    weights_dir: Path,
    device: str,
    sheet_out: Path | None,
    started: float,
) -> dict[str, object]:
    """Score every requested printed size and assemble the sweep report."""
    blocks: dict[str, dict[str, object]] = {}
    rows: list[dict[str, object]] = []
    for side_cm in sizes:
        sheet = sheet_for_size(sheet_out, side_cm) if sheet_out is not None else None
        block = score_size(
            records,
            patch,
            cfg,
            side_cm,
            coco_dir,
            weights_dir,
            device,
            sheet_out=sheet,
            collect_placement=True,
        )
        blocks[f"{side_cm:g}"] = block
        rows.append(summary_row(side_cm, block))
        print_block(side_cm, block, len(records))
    print_size_summary(rows)
    prepared_s = round(sum(float(block["prepared_s"]) for block in blocks.values()), 1)
    model_s = {
        model: round(sum(float(block["model_s"][model]) for block in blocks.values()), 1)
        for model in EVAL_MODELS
    }

    return {
        **base,
        "board_side_cm": [round(size, 4) for size in sizes],
        "board_side_in": [round(size / 2.54, 3) for size in sizes],
        "sizes": blocks,
        "summary": rows,
        "prepared_s": prepared_s,
        "model_s": model_s,
        "elapsed_s": round(time.perf_counter() - started, 1),
    }
