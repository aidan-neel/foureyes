"""Frozen FNI hill statistics: GT confidence, recall, false positives, guards, worst-case sheets."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import torch
from PIL import Image, ImageDraw

from yolo_patch_forge.models.yolo_adapter import Detection
from yolo_patch_forge.photoreal.config import DEFAULT_TRAIN_MODELS
from yolo_patch_forge.photoreal.photo_analysis import bbox_iou_xyxy

if TYPE_CHECKING:
    from yolo_patch_forge.photoreal.coco_photos import FniPhotoRecord

ARMS: tuple[str, ...] = ("clean", "gray", "white", "noise", "patch")
CONTROLS: tuple[str, ...] = ("gray", "white", "noise")
GUARD_KEYS: tuple[str, ...] = ("new_board_per_photo", "new_per_photo", "person_fp_per_photo")
CONF_FLOOR = 0.001
RECALL_STEPS: tuple[float, ...] = (0.25, 0.5)
FP_CONF = 0.25
DOG_CLASS = 16
MATCH_IOU = 0.30
CLEAN_MATCH_IOU = 0.50
BOARD_MATCH_IOU = 0.30
BOARD_THRESHOLD = 0.5
_BOARD_FILL = (24, 26, 32)
Box = tuple[float, float, float, float]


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


def mean(values: list[float]) -> float:
    return float(sum(values) / len(values)) if values else 0.0


def share(hits: list[bool]) -> float:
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
        "gt_conf_mean": round(mean(confs), 5),
        "recall_025": round(share([c >= RECALL_STEPS[0] for c in confs]), 4),
        "recall_050": round(share([c >= RECALL_STEPS[1] for c in confs]), 4),
    }


def print_table(models: dict[str, dict[str, object]], image_count: int) -> None:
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


def print_guard(models: dict[str, dict[str, object]]) -> None:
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
        mean([float(model["per_photo_patch_conf"][i]) for model in models.values()])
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
