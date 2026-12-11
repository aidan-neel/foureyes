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
from yolo_patch_forge.photoreal.frozen import FrozenCandidate
from yolo_patch_forge.photoreal.objectives import (
    _board_anchor_mask,
    _board_class_score,
    compute_board_cross_class_loss,
    compute_pre_nms_vanishing_fni_loss,
)

SEALED_SPLITS = frozenset(("fni_test", "fni_test_v4", "fni_test_v1_burned", "fni_test_v2_burned"))
DEFAULT_FROZEN = Path("runs/photoreal/fni_v6/final/frozen.json")
_BATCH = 4
TOP_K = PhotorealTrainConfig(name="probe").fni_vanish_topk
Box = tuple[float, float, float, float]


def spread_records(records: list[FniPhotoRecord], count: int) -> list[FniPhotoRecord]:
    """Pick `count` photos spread evenly over the split, so the sample is not one scene cluster."""
    if count >= len(records):
        return list(records)

    return [records[int(index * len(records) / count)] for index in range(count)]


def board_peak(
    class_probs: torch.Tensor, boxes: torch.Tensor, masks: torch.Tensor, target_class_id: int
) -> tuple[float, int, float]:
    """Mean per-image peak non-person prob on the board, its class, and the board anchor share."""
    score, classes = _board_class_score(class_probs, boxes, masks, target_class_id)
    flat_index = int(score.argmax().item())
    class_id = int(classes.reshape(-1)[flat_index].item())
    peak = float(score.max(dim=1).values.mean().item())
    on_board = _board_anchor_mask(boxes.detach(), masks.detach())

    return peak, class_id, float(on_board.float().mean().item())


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
    parser.add_argument("--margins", nargs="+", type=float, default=[0.05, 0.10])
    parser.add_argument("--json-out", type=Path)
    args = parser.parse_args()

    if args.split in SEALED_SPLITS:
        raise ValueError(f"{args.split} is sealed; the probe never scores it")
    frozen = FrozenCandidate.model_validate_json(args.frozen_json.read_text("utf-8"))
    cfg = PhotorealBenchConfig.model_validate(frozen.config)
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
        sums = {"person": 0.0, "peak": 0.0, "covered": 0.0}
        sums.update({f"m{margin}": 0.0 for margin in args.margins})
        class_id = 0
        for frames, masks, gt_boxes in batches:
            images = frames.to(args.device, torch.float32)
            with torch.no_grad():
                boxes, probs = detector.forward_raw(images)
            batch_probs, batch_boxes = probs.float(), boxes.float()
            batch_masks = masks.to(batch_probs.device).float()
            person, _ = compute_pre_nms_vanishing_fni_loss(
                batch_probs, batch_boxes, gt_boxes, cfg.target_class_id
            )
            peak, class_id, covered = board_peak(
                batch_probs, batch_boxes, batch_masks, cfg.target_class_id
            )
            sums["person"] += float(person.item())
            sums["peak"] += peak
            sums["covered"] += covered
            for margin in args.margins:
                sums[f"m{margin}"] += float(
                    compute_board_cross_class_loss(
                        batch_probs,
                        batch_boxes,
                        batch_masks,
                        cfg.target_class_id,
                        margin=margin,
                        topk=TOP_K,
                    ).item()
                )
        step_count = len(batches)
        person_term = sums["person"] / step_count
        row: dict[str, object] = {
            "model": model_name,
            "person_term": round(person_term, 5),
            "board_peak_prob": round(sums["peak"] / step_count, 4),
            "board_peak_class": class_id,
            "board_anchor_share": round(sums["covered"] / step_count, 4),
        }
        for margin in args.margins:
            value = sums[f"m{margin}"] / step_count
            row[f"xcls_m{margin}"] = round(value, 5)
            row[f"ratio_m{margin}"] = round(value / max(person_term, 1e-9), 4)
        rows.append(row)
        del detector

    ids = [record.image_id for record in records]
    print(f"patch {args.patch} | split {args.split} | photos {ids}")
    header = f"{'model':<12} {'person':>8} {'peak':>6} {'board%':>7}"
    for margin in args.margins:
        header += f" {'xcls.' + f'{margin:g}':>9} {'ratio':>7}"
    print(header)
    for row in rows:
        line = (
            f"{row['model']:<12} {row['person_term']:>8.4f} {row['board_peak_prob']:>6.3f} "
            f"{row['board_anchor_share']:>6.1%}"
        )
        for margin in args.margins:
            line += f" {row[f'xcls_m{margin}']:>9.4f} {row[f'ratio_m{margin}']:>6.1%}"
        print(line)
    report = {
        "patch": str(args.patch),
        "split": args.split,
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
