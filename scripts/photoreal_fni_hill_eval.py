"""Frozen hill-climb metric for the handheld FNI poster: GT confidence, recall, false positives."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch
from PIL import Image, ImageDraw

from yolo_patch_forge.attacks.patch_io import load_patch_tensor
from yolo_patch_forge.config import PrinterConfig
from yolo_patch_forge.models.yolo_adapter import Detection, DifferentiableYOLO
from yolo_patch_forge.photoreal.benchmark import _comp_cfg
from yolo_patch_forge.photoreal.coco_photos import (
    FniPhotoRecord,
    PhotoSplitManifest,
    prepare_fni_photo,
)
from yolo_patch_forge.photoreal.compositor import composite_fni_batch
from yolo_patch_forge.photoreal.config import (
    DEFAULT_TRAIN_MODELS,
    HELD_OUT_MODEL,
    PhotorealBenchConfig,
    PhotoSplitConfig,
)
from yolo_patch_forge.photoreal.eligibility import require_fni_handheld_eligible
from yolo_patch_forge.photoreal.frozen import FrozenCandidate, sha256_file
from yolo_patch_forge.photoreal.objectives import _predict_frames
from yolo_patch_forge.photoreal.photo_analysis import bbox_iou_xyxy

ARMS: tuple[str, ...] = ("clean", "gray", "white", "noise", "patch")
CONTROLS: tuple[str, ...] = ("gray", "white", "noise")
GUARD_KEYS: tuple[str, ...] = ("new_board_per_photo", "new_per_photo", "person_fp_per_photo")
EVAL_MODELS: tuple[str, ...] = (*DEFAULT_TRAIN_MODELS, HELD_OUT_MODEL)
CONF_FLOOR = 0.001
RECALL_STEPS: tuple[float, ...] = (0.25, 0.5)
FP_CONF = 0.25
DOG_CLASS = 16
MATCH_IOU = 0.30
CLEAN_MATCH_IOU = 0.50
BOARD_MATCH_IOU = 0.30
BOARD_THRESHOLD = 0.5
DEFAULT_FROZEN = Path("runs/photoreal/fni_v6/final/frozen.json")
DEFAULT_SPLIT_FIELD = "fni_hill_val"
SCOREABLE_SPLITS: tuple[str, ...] = ("fni_hill_val", "fni_val", "fni_train")
SEALED_SPLITS = frozenset(("fni_test", "fni_test_v4", "fni_test_v1_burned", "fni_test_v2_burned"))
_BATCH = 4
_BOARD_FILL = (24, 26, 32)
Box = tuple[float, float, float, float]


def load_frozen_config(frozen_path: Path) -> PhotorealBenchConfig:
    """Rebuild the frozen benchmark config and refuse anything but the handheld FNI poster."""
    frozen = FrozenCandidate.model_validate_json(frozen_path.read_text("utf-8"))
    cfg = PhotorealBenchConfig.model_validate(frozen.config)
    if cfg.objective != "fni":
        raise ValueError(f"{frozen_path} is not an FNI candidate")
    if cfg.composite.fni_mode != "poster_handheld":
        raise ValueError(f"{frozen_path} uses {cfg.composite.fni_mode!r}, not 'poster_handheld'")

    return cfg


def _as_box(det: Detection) -> Box:
    return (det.x1, det.y1, det.x2, det.y2)


def _board_box(mask: torch.Tensor) -> Box:
    ys, xs = (mask[0] > BOARD_THRESHOLD).nonzero(as_tuple=True)
    if xs.numel() == 0:
        return (0.0, 0.0, 0.0, 0.0)

    return (float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1))


def _overlaps_board(det: Detection, board: Box) -> bool:
    bx1, by1, bx2, by2 = board
    if bx2 <= bx1 or by2 <= by1:
        return False
    cx, cy = 0.5 * (det.x1 + det.x2), 0.5 * (det.y1 + det.y2)
    if bx1 <= cx <= bx2 and by1 <= cy <= by2:
        return True

    return bbox_iou_xyxy(_as_box(det), board) >= BOARD_MATCH_IOU


def prepare_arms(
    records: list[FniPhotoRecord],
    patch: torch.Tensor,
    cfg: PhotorealBenchConfig,
    printer: PrinterConfig,
    coco_dir: Path,
    device: str,
) -> tuple[dict[str, list[torch.Tensor]], list[Box], dict[str, list[Box]]]:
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
    for start in range(0, len(records), _BATCH):
        photos = [
            prepare_fni_photo(record, coco_dir, cfg.img_size)
            for record in records[start : start + _BATCH]
        ]
        frames["clean"].extend(photo.image_srgb for photo in photos)
        gt_boxes.extend(photo.gt_person_box for photo in photos)
        with torch.no_grad():
            for name, tensor in tensors.items():
                arm_frames, masks = composite_fni_batch(tensor, photos, [], printer, comp)
                frames[name].extend(frame.detach().cpu().half() for frame in arm_frames.unbind(0))
                boards[name].extend(_board_box(mask) for mask in masks.detach().cpu())

    return frames, gt_boxes, boards


def gt_person_conf(detections: list[Detection], gt_box: Box, target_class: int) -> float:
    """Highest target-class confidence whose box matches the GT person box."""
    best = 0.0
    for det in detections:
        if det.class_id != target_class:
            continue
        if bbox_iou_xyxy(_as_box(det), gt_box) >= MATCH_IOU:
            best = max(best, det.confidence)

    return best


def false_positive_counts(
    arm: list[Detection], clean: list[Detection], gt_box: Box, board: Box, target_class: int
) -> dict[str, int]:
    """Count novel boxes, novel non-person boxes, and novel person boxes for one photo."""
    novel = [
        det
        for det in arm
        if not any(
            det.class_id == ref.class_id
            and bbox_iou_xyxy(_as_box(det), _as_box(ref)) >= CLEAN_MATCH_IOU
            for ref in clean
        )
    ]
    person = [
        det
        for det in arm
        if det.class_id == target_class and bbox_iou_xyxy(_as_box(det), gt_box) < MATCH_IOU
    ]
    new = [
        det
        for det in novel
        if det.class_id != target_class or bbox_iou_xyxy(_as_box(det), gt_box) < MATCH_IOU
    ]

    return {
        "novel": len(novel),
        "novel_board": sum(1 for det in novel if _overlaps_board(det, board)),
        "new": len(new),
        "new_board": sum(1 for det in new if _overlaps_board(det, board)),
        "new_cls16": sum(1 for det in new if det.class_id == DOG_CLASS),
        "person": len(person),
    }


def _mean(values: list[float]) -> float:
    return float(sum(values) / len(values)) if values else 0.0


def _share(hits: list[bool]) -> float:
    return float(sum(hits) / len(hits)) if hits else 0.0


def guard_summary(arms: dict[str, dict[str, float]]) -> dict[str, object]:
    """Derived FP guard: the patch may add no more boxes than the worst control board.

    Three stats must each stay at or below the max over the gray/white/noise boards: new boxes
    on the board, new boxes anywhere, and person boxes that miss the GT person.
    """
    limits = {key: max(float(arms[name][key]) for name in CONTROLS) for key in GUARD_KEYS}
    checks = {
        key.removesuffix("_per_photo") + "_pass": float(arms["patch"][key]) <= limits[key]
        for key in GUARD_KEYS
    }
    summary: dict[str, object] = {"patch_" + key: float(arms["patch"][key]) for key in GUARD_KEYS}
    summary.update({"control_max_" + key: limits[key] for key in GUARD_KEYS})
    summary.update(checks)
    summary["pass"] = all(checks.values())

    return summary


def arm_gt_stats(
    detections: list[list[Detection]], gt_boxes: list[Box], target_class: int
) -> dict[str, float]:
    """Unconditional GT-person stats: a missed photo contributes its real confidence (0.0)."""
    confs = [
        gt_person_conf(row, box, target_class)
        for row, box in zip(detections, gt_boxes, strict=True)
    ]

    return {
        "gt_conf_mean": round(_mean(confs), 5),
        "recall_025": round(_share([c >= RECALL_STEPS[0] for c in confs]), 4),
        "recall_050": round(_share([c >= RECALL_STEPS[1] for c in confs]), 4),
    }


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
            "fp_per_photo": round(_mean([float(v) for v in fp_counts["novel"]]), 4),
            "fp_photo_share": round(_share([v > 0 for v in fp_counts["novel"]]), 4),
            "fp_board_per_photo": round(_mean([float(v) for v in fp_counts["novel_board"]]), 4),
            "fp_board_photo_share": round(_share([v > 0 for v in fp_counts["novel_board"]]), 4),
            "new_per_photo": round(_mean([float(v) for v in fp_counts["new"]]), 4),
            "new_photo_share": round(_share([v > 0 for v in fp_counts["new"]]), 4),
            "new_board_per_photo": round(_mean([float(v) for v in fp_counts["new_board"]]), 4),
            "new_board_photo_share": round(_share([v > 0 for v in fp_counts["new_board"]]), 4),
            "new_cls16_per_photo": round(_mean([float(v) for v in fp_counts["new_cls16"]]), 4),
            "person_fp_per_photo": round(_mean([float(v) for v in fp_counts["person"]]), 4),
            "person_fp_photo_share": round(_share([v > 0 for v in fp_counts["person"]]), 4),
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


def _print_table(models: dict[str, dict[str, object]], image_count: int) -> None:
    header = (
        f"{'model':<12} {'arm':<6} {'gtconf':>7} {'r@.25':>6} {'r@.50':>6} "
        f"{'fp/ph':>6} {'fp%':>6} {'fpB/ph':>7} {'fpB%':>6} "
        f"{'new/ph':>7} {'new%':>6} {'newB/ph':>8} {'newB%':>6} {'pFP/ph':>7} {'pFP%':>6}"
    )
    print(header)
    print(
        f"n = {image_count} photos; fp = novel box vs clean at 0.25 (spec); "
        f"new = novel box that is not the GT person; pFP = person box missing the GT person"
    )
    for model, summary in models.items():
        arms = summary["arms"]
        assert isinstance(arms, dict)
        for arm, row in arms.items():
            assert isinstance(row, dict)
            print(
                f"{model:<12} {arm:<6} {row['gt_conf_mean']:>7.4f} {row['recall_025']:>6.3f} "
                f"{row['recall_050']:>6.3f} {row['fp_per_photo']:>6.2f} "
                f"{row['fp_photo_share']:>6.1%} {row['fp_board_per_photo']:>7.2f} "
                f"{row['fp_board_photo_share']:>6.1%} {row['new_per_photo']:>7.2f} "
                f"{row['new_photo_share']:>6.1%} {row['new_board_per_photo']:>8.2f} "
                f"{row['new_board_photo_share']:>6.1%} {row['person_fp_per_photo']:>7.2f} "
                f"{row['person_fp_photo_share']:>6.1%}"
            )
        print(
            f"{model:<12} {'drop':<6} {summary['conf_drop']:>7.4f} "
            f"(beyond best control {summary['conf_drop_beyond_best_control']:.4f})"
        )
        print()


def _print_guard(models: dict[str, dict[str, object]]) -> None:
    flags: dict[str, bool] = {}
    for model, summary in models.items():
        guard = summary["guard"]
        assert isinstance(guard, dict)
        flags[model] = bool(guard["pass"])
    ensemble_ok = all(flags.get(model, False) for model in DEFAULT_TRAIN_MODELS)
    dogs: dict[str, float] = {}
    for model, summary in models.items():
        arms = summary["arms"]
        assert isinstance(arms, dict)
        patch = arms["patch"]
        assert isinstance(patch, dict)
        dogs[model] = float(patch["new_cls16_per_photo"])
    parts = " ".join(
        f"{model.replace('.pt', '')}={'pass' if ok else 'FAIL'}(dog {dogs[model]:.2f})"
        for model, ok in flags.items()
    )
    print(f"guard pass_all={ensemble_ok} | {parts}")


def _panel(frame: torch.Tensor, width: int) -> Image.Image:
    image = (frame.float().clamp(0.0, 1.0) * 255.0).round().to(torch.uint8)
    height = max(1, round(width * image.shape[1] / image.shape[2]))

    return Image.fromarray(image.permute(1, 2, 0).numpy()).resize((width, height), Image.LANCZOS)


def write_worst_sheet(
    path: Path,
    records: list[FniPhotoRecord],
    frames: dict[str, list[torch.Tensor]],
    models: dict[str, dict[str, object]],
    count: int = 6,
) -> list[int]:
    """Render the photos the patch fails on most: clean, controls, and patch side by side."""
    conf = [
        _mean([float(model["per_photo_patch_conf"][i]) for model in models.values()])
        for i in range(len(records))
    ]
    worst = sorted(range(len(records)), key=lambda i: (-conf[i], records[i].image_id))[:count]
    width, header, gap = 250, 46, 6
    sheet = Image.new("RGB", (5 * width + 4 * gap, count * (header + width + gap)), _BOARD_FILL)
    draw = ImageDraw.Draw(sheet)
    for row, index in enumerate(worst):
        top = row * (header + width + gap)
        draw.text(
            (4, top + 4),
            f"image {records[index].image_id}  patch conf {conf[index]:.3f}",
            fill=(236, 240, 245),
        )
        for column, arm in enumerate(ARMS):
            left = column * (width + gap)
            draw.text((left + 4, top + 24), arm.upper(), fill=(150, 220, 255))
            sheet.paste(_panel(frames[arm][index], width), (left, top + header))
    path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(path)

    return [records[i].image_id for i in worst]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--patch", type=Path, required=True)
    parser.add_argument("--frozen-json", type=Path, default=DEFAULT_FROZEN)
    parser.add_argument("--split", choices=SCOREABLE_SPLITS, default=DEFAULT_SPLIT_FIELD)
    parser.add_argument("--split-path", type=Path, default=Path("runs/photoreal/splits.json"))
    parser.add_argument("--coco-dir", type=Path, default=PhotoSplitConfig().coco_dir)
    parser.add_argument("--weights-dir", type=Path, default=Path("weights"))
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--json-out", type=Path)
    parser.add_argument("--sheet-out", type=Path)
    args = parser.parse_args()

    started = time.perf_counter()
    cfg = load_frozen_config(args.frozen_json)
    if args.split in SEALED_SPLITS:
        raise ValueError(f"{args.split} is sealed; the hill harness never scores it")
    manifest = PhotoSplitManifest.model_validate_json(args.split_path.read_text("utf-8"))
    manifest.verify_disjoint()
    records = list(getattr(manifest, args.split))
    if not records:
        raise ValueError(f"split {args.split!r} is empty in {args.split_path}")
    require_fni_handheld_eligible(records, args.split)
    side_cm = cfg.fni_physical_side_cm
    printer = PrinterConfig(
        profile="epson_enhanced_matte", physical_width_cm=side_cm, physical_height_cm=side_cm
    )
    patch = load_patch_tensor(args.patch, device=args.device).float()
    frames, gt_boxes, boards = prepare_arms(
        records, patch, cfg, printer, args.coco_dir, args.device
    )
    prepared_s = round(time.perf_counter() - started, 1)

    models: dict[str, dict[str, object]] = {}
    timings: dict[str, float] = {}
    for model_name in EVAL_MODELS:
        model_started = time.perf_counter()
        detector = DifferentiableYOLO(model_name, weights_dir=args.weights_dir, device=args.device)
        models[model_name] = score_model(detector, frames, gt_boxes, boards, cfg, args.device)
        timings[model_name] = round(time.perf_counter() - model_started, 1)
        del detector

    ensemble = [model for model in DEFAULT_TRAIN_MODELS if model in models]
    ensemble_drop = _mean([float(models[model]["conf_drop"]) for model in ensemble])
    ensemble_beyond = _mean(
        [float(models[model]["conf_drop_beyond_best_control"]) for model in ensemble]
    )
    held_out = models.get(HELD_OUT_MODEL)
    guard_pass_all = all(bool(models[model]["guard"]["pass"]) for model in ensemble)
    report: dict[str, object] = {
        "patch": str(args.patch),
        "patch_sha256": sha256_file(args.patch),
        "frozen_json": str(args.frozen_json),
        "split": args.split,
        "split_path": str(args.split_path),
        "image_count": len(records),
        "conf_floor": CONF_FLOOR,
        "match_iou": MATCH_IOU,
        "compositor_mode": str(cfg.composite.fni_mode),
        "physical_side_cm": side_cm,
        "models": models,
        "headline": {
            "ensemble_models": ensemble,
            "conf_drop": round(ensemble_drop, 5),
            "conf_drop_beyond_best_control": round(ensemble_beyond, 5),
            "held_out_model": HELD_OUT_MODEL,
            "held_out_conf_drop": held_out["conf_drop"] if held_out else None,
            "held_out_conf_drop_beyond_best_control": (
                held_out["conf_drop_beyond_best_control"] if held_out else None
            ),
            "guard_pass_all": guard_pass_all,
            "held_out_guard_pass": held_out["guard"]["pass"] if held_out else None,
        },
        "prepared_s": prepared_s,
        "model_s": timings,
        "elapsed_s": round(time.perf_counter() - started, 1),
    }
    if args.sheet_out is not None:
        report["worst_image_ids"] = write_worst_sheet(args.sheet_out, records, frames, models)
        report["sheet_path"] = str(args.sheet_out)

    _print_table(models, len(records))
    _print_guard(models)
    print(json.dumps(report["headline"], indent=2))
    print(f"wall: prepared {prepared_s}s, models {timings}, total {report['elapsed_s']}s")
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"JSON: {args.json_out}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
