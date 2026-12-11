"""Frozen hill-climb metric for the handheld FNI poster: GT confidence, recall, false positives."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from yolo_patch_forge.attacks.patch_io import load_patch_tensor
from yolo_patch_forge.photoreal.board_size import parse_board_sizes_cm
from yolo_patch_forge.photoreal.coco_photos import PhotoSplitManifest
from yolo_patch_forge.photoreal.config import PhotorealBenchConfig, PhotoSplitConfig
from yolo_patch_forge.photoreal.eligibility import require_fni_handheld_eligible
from yolo_patch_forge.photoreal.fni_hill_metrics import CONF_FLOOR, MATCH_IOU
from yolo_patch_forge.photoreal.fni_hill_ruler import (
    SCOREABLE_SPLITS,
    SEALED_SPLITS,
    print_block,
    score_size,
    score_size_sweep,
)
from yolo_patch_forge.photoreal.frozen import FrozenCandidate, sha256_file

DEFAULT_FROZEN = Path("runs/photoreal/fni_v6/final/frozen.json")
DEFAULT_SPLIT_FIELD = "fni_hill_val"


def load_frozen_config(frozen_path: Path) -> PhotorealBenchConfig:
    """Rebuild the frozen benchmark config and refuse anything but the handheld FNI poster."""
    frozen = FrozenCandidate.model_validate_json(frozen_path.read_text("utf-8"))
    cfg = PhotorealBenchConfig.model_validate(frozen.config)
    if cfg.objective != "fni":
        raise ValueError(f"{frozen_path} is not an FNI candidate")
    if cfg.composite.fni_mode != "poster_handheld":
        raise ValueError(f"{frozen_path} uses {cfg.composite.fni_mode!r}, not 'poster_handheld'")

    return cfg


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
    parser.add_argument(
        "--board-side-cm",
        action="append",
        metavar="CM",
        help="printed board side in cm; repeat or comma-separate to score several sizes",
    )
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
    sizes = parse_board_sizes_cm(args.board_side_cm)
    patch = load_patch_tensor(args.patch, device=args.device).float()
    base: dict[str, object] = {
        "patch": str(args.patch),
        "patch_sha256": sha256_file(args.patch),
        "frozen_json": str(args.frozen_json),
        "split": args.split,
        "split_path": str(args.split_path),
        "image_count": len(records),
        "conf_floor": CONF_FLOOR,
        "match_iou": MATCH_IOU,
        "compositor_mode": str(cfg.composite.fni_mode),
    }
    if sizes:
        report = score_size_sweep(
            base,
            sizes,
            records,
            patch,
            cfg,
            coco_dir=args.coco_dir,
            weights_dir=args.weights_dir,
            device=args.device,
            sheet_out=args.sheet_out,
            started=started,
        )
    else:
        side_cm = cfg.fni_physical_side_cm
        block = score_size(
            records,
            patch,
            cfg,
            side_cm,
            args.coco_dir,
            args.weights_dir,
            args.device,
            sheet_out=args.sheet_out,
        )
        report = {**base, **block}
        print_block(side_cm, block, len(records))

    print(
        f"wall: prepared {report['prepared_s']}s, models {report['model_s']}, "
        f"total {report['elapsed_s']}s"
    )
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"JSON: {args.json_out}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
