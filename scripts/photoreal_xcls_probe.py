"""Measure the cross-class board term against the person term on a patch, to size lambda_xcls."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

from yolo_patch_forge.attacks.patch_io import load_patch_tensor
from yolo_patch_forge.config import PrinterConfig
from yolo_patch_forge.models.yolo_adapter import DifferentiableYOLO
from yolo_patch_forge.photoreal.benchmark import _comp_cfg
from yolo_patch_forge.photoreal.board_loss import (
    _board_anchor_mask,
    _board_class_score,
    compute_board_coverage_loss,
    compute_board_cross_class_loss,
)
from yolo_patch_forge.photoreal.coco_photos import (
    FniPhotoRecord,
    PhotoSplitManifest,
    prepare_fni_photo,
)
from yolo_patch_forge.photoreal.compositor import composite_fni_batch
from yolo_patch_forge.photoreal.config import (
    DEFAULT_TRAIN_MODELS,
    PhotorealBenchConfig,
    PhotorealTrainConfig,
    PhotoSplitConfig,
)
from yolo_patch_forge.photoreal.eligibility import require_fni_handheld_eligible
from yolo_patch_forge.photoreal.fni_hill_metrics import MATCH_IOU
from yolo_patch_forge.photoreal.frozen import FrozenCandidate
from yolo_patch_forge.photoreal.objectives import (
    _gt_matched_anchor_mask,
    compute_pre_nms_vanishing_fni_loss,
)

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
DEFAULT_FROZEN = Path("runs/photoreal/fni_v6/final/frozen.json")
_BATCH = 4
TOP_K = PhotorealTrainConfig(name="probe").fni_vanish_topk
PERSON_MATCH_IOU = 0.10
COVERAGE_MARGIN = 0.10
Box = tuple[float, float, float, float]


def spread_records(records: list[FniPhotoRecord], count: int) -> list[FniPhotoRecord]:
    """Pick `count` photos spread evenly over the split, so the sample is not one scene cluster."""
    if count >= len(records):
        return list(records)

    return [records[int(index * len(records) / count)] for index in range(count)]


def board_peak(
    class_probs: torch.Tensor,
    boxes: torch.Tensor,
    masks: torch.Tensor,
    target_class_id: int,
    person_matched: torch.Tensor | None = None,
) -> tuple[float, int, float]:
    """Mean per-image peak prob on the board, its class, and the board anchor share."""
    score, classes = _board_class_score(
        class_probs, boxes, masks, target_class_id, person_matched=person_matched
    )
    flat_index = int(score.argmax().item())
    class_id = int(classes.reshape(-1)[flat_index].item())
    peak = float(score.max(dim=1).values.mean().item())
    on_board = _board_anchor_mask(boxes.detach(), masks.detach())

    return peak, class_id, float(on_board.float().mean().item())


def novel_person_anchors(
    class_probs: torch.Tensor,
    boxes: torch.Tensor,
    masks: torch.Tensor,
    gt_boxes: list[Box],
    target_class_id: int,
    threshold: float,
) -> tuple[int, int]:
    """Per-image counts of ruler-novel person anchors, and of those the new term now prices."""
    on_board = _board_anchor_mask(boxes.detach(), masks.detach())
    matched = _gt_matched_anchor_mask(boxes, gt_boxes, PERSON_MATCH_IOU)
    person = class_probs[:, :, target_class_id] >= threshold
    novel = on_board & ~_gt_matched_anchor_mask(boxes, gt_boxes, MATCH_IOU) & person
    added = on_board & ~matched & person

    return int(novel.sum().item()), int(added.sum().item())


def _photo_batches(
    records: list[FniPhotoRecord],
    patch: torch.Tensor,
    cfg: PhotorealBenchConfig,
    printer: PrinterConfig,
    coco_dir: Path,
) -> list[tuple[torch.Tensor, torch.Tensor, list[Box]]]:
    comp = _comp_cfg(cfg)
    batches = []
    for start in range(0, len(records), _BATCH):
        photos = [
            prepare_fni_photo(record, coco_dir, cfg.img_size)
            for record in records[start : start + _BATCH]
        ]
        with torch.no_grad():
            frames, masks = composite_fni_batch(patch, photos, [], printer, comp)
        batches.append((frames.detach(), masks.detach(), [photo.gt_person_box for photo in photos]))

    return batches


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--patch", type=Path, required=True)
    parser.add_argument("--frozen-json", type=Path, default=DEFAULT_FROZEN)
    parser.add_argument("--split", choices=("fni_hill_val", "fni_val"), default="fni_hill_val")
    parser.add_argument("--split-path", type=Path, default=Path("runs/photoreal/splits.json"))
    parser.add_argument("--coco-dir", type=Path, default=PhotoSplitConfig().coco_dir)
    parser.add_argument("--weights-dir", type=Path, default=Path("weights"))
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--photo-count", type=int, default=8)
    parser.add_argument(
        "--board-side-cm",
        type=float,
        default=None,
        help="printed board side; defaults to the frozen candidate's own size",
    )
    parser.add_argument("--margins", nargs="+", type=float, default=[0.05, 0.10])
    parser.add_argument("--json-out", type=Path)
    args = parser.parse_args()

    if args.split in SEALED_SPLITS:
        raise ValueError(f"{args.split} is sealed; the probe never scores it")
    frozen = FrozenCandidate.model_validate_json(args.frozen_json.read_text("utf-8"))
    cfg = PhotorealBenchConfig.model_validate(frozen.config)
    if args.board_side_cm is not None:
        cfg = cfg.model_copy(
            update={
                "fni_physical_side_cm": args.board_side_cm,
                "composite": cfg.composite.model_copy(
                    update={"fni_physical_side_cm": args.board_side_cm}
                ),
            }
        )
    manifest = PhotoSplitManifest.model_validate_json(args.split_path.read_text("utf-8"))
    manifest.verify_disjoint()
    records = spread_records(list(getattr(manifest, args.split)), args.photo_count)
    require_fni_handheld_eligible(records, args.split)
    side_cm = cfg.fni_physical_side_cm
    printer = PrinterConfig(
        profile="epson_enhanced_matte", physical_width_cm=side_cm, physical_height_cm=side_cm
    )
    patch = load_patch_tensor(args.patch, device=args.device).float()
    batches = _photo_batches(records, patch, cfg, printer, args.coco_dir)

    rows: list[dict[str, object]] = []
    for model_name in DEFAULT_TRAIN_MODELS:
        detector = DifferentiableYOLO(model_name, weights_dir=args.weights_dir, device=args.device)
        sums = {
            "person": 0.0,
            "peak": 0.0,
            "peak_np": 0.0,
            "covered": 0.0,
            "novel": 0.0,
            "added": 0.0,
            "cov": 0.0,
        }
        sums.update({f"m{margin}": 0.0 for margin in args.margins})
        sums.update({f"npm{margin}": 0.0 for margin in args.margins})
        class_id = 0
        for frames, masks, gt_boxes in batches:
            images = frames.to(args.device, torch.float32)
            with torch.no_grad():
                boxes, probs = detector.forward_raw(images)
            batch_probs, batch_boxes = probs.float(), boxes.float()
            batch_masks = masks.to(batch_probs.device).float()
            matched = _gt_matched_anchor_mask(batch_boxes, gt_boxes, PERSON_MATCH_IOU)
            person, _ = compute_pre_nms_vanishing_fni_loss(
                batch_probs, batch_boxes, gt_boxes, cfg.target_class_id
            )
            peak, class_id, covered = board_peak(
                batch_probs, batch_boxes, batch_masks, cfg.target_class_id
            )
            peak_np, _, _ = board_peak(
                batch_probs,
                batch_boxes,
                batch_masks,
                cfg.target_class_id,
                person_matched=matched,
            )
            novel, added = novel_person_anchors(
                batch_probs, batch_boxes, batch_masks, gt_boxes, cfg.target_class_id, 0.25
            )
            sums["person"] += float(person.item())
            sums["peak"] += peak
            sums["peak_np"] += peak_np
            sums["covered"] += covered
            sums["novel"] += novel
            sums["added"] += added
            sums["cov"] += float(
                compute_board_coverage_loss(
                    batch_probs,
                    batch_boxes,
                    batch_masks,
                    cfg.target_class_id,
                    margin_low=COVERAGE_MARGIN,
                    person_matched=matched,
                ).item()
            )
            for margin in args.margins:
                for key, person_matched in (("", None), ("np", matched)):
                    sums[f"{key}m{margin}"] += float(
                        compute_board_cross_class_loss(
                            batch_probs,
                            batch_boxes,
                            batch_masks,
                            cfg.target_class_id,
                            margin=margin,
                            topk=TOP_K,
                            person_matched=person_matched,
                        ).item()
                    )
        step_count = len(batches)
        photo_count = len(records)
        person_term = sums["person"] / step_count
        row: dict[str, object] = {
            "model": model_name,
            "person_term": round(person_term, 5),
            "board_peak_prob": round(sums["peak"] / step_count, 4),
            "board_peak_prob_novel_person": round(sums["peak_np"] / step_count, 4),
            "board_peak_class": class_id,
            "board_anchor_share": round(sums["covered"] / step_count, 4),
            "novel_person_anchors_p025": round(sums["novel"] / photo_count, 3),
            "new_person_anchors_p025": round(sums["added"] / photo_count, 3),
            "board_coverage_m0.1": round(sums["cov"] / step_count, 5),
        }
        for margin in args.margins:
            value = sums[f"m{margin}"] / step_count
            with_novel = sums[f"npm{margin}"] / step_count
            row[f"xcls_m{margin}"] = round(value, 5)
            row[f"ratio_m{margin}"] = round(value / max(person_term, 1e-9), 4)
            row[f"xcls_np_m{margin}"] = round(with_novel, 5)
            row[f"ratio_np_m{margin}"] = round(with_novel / max(person_term, 1e-9), 4)
        rows.append(row)
        del detector

    ids = [record.image_id for record in records]
    print(f"patch {args.patch} | split {args.split} | board {side_cm:g} cm | photos {ids}")
    header = f"{'model':<12} {'person':>8} {'peak':>6} {'peakNP':>7} {'board%':>7}"
    header += f" {'novP':>5} {'newP':>5} {'cov.1':>7}"
    for margin in args.margins:
        header += f" {'xcls.' + f'{margin:g}':>8} {'np':>8} {'ratio':>7}"
    print(header)
    for row in rows:
        line = (
            f"{row['model']:<12} {row['person_term']:>8.4f} {row['board_peak_prob']:>6.3f} "
            f"{row['board_peak_prob_novel_person']:>7.3f} {row['board_anchor_share']:>6.1%}"
        )
        line += f" {row['novel_person_anchors_p025']:>5.2f} {row['new_person_anchors_p025']:>5.2f}"
        line += f" {row['board_coverage_m0.1']:>7.4f}"
        for margin in args.margins:
            line += (
                f" {row[f'xcls_m{margin}']:>8.4f} {row[f'xcls_np_m{margin}']:>8.4f}"
                f" {row[f'ratio_np_m{margin}']:>6.1%}"
            )
        print(line)
    report = {
        "patch": str(args.patch),
        "split": args.split,
        "board_side_cm": side_cm,
        "image_ids": ids,
        "margins": args.margins,
        "models": rows,
    }
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"JSON: {args.json_out}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
