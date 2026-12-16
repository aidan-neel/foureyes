"""Generate defense v4 converged multi-detector adversarial patches (210-patch grid)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from yolo_patch_forge.data.datasets import SceneDataset
from yolo_patch_forge.defense.v4_patch_models import (
    ALL_DETECTORS,
    SEEN_DETECTORS,
    UNSEEN_DETECTORS,
    _load_bgs,
    _load_model,
)
from yolo_patch_forge.defense.v4_patchgen import (
    COCO,
    PATCH_SPECS,
    SPLIT_QUOTAS,
    STYLES,
    TARGET_CLASSES,
    TARGETS,
    PatchParam,
    _detresp,
    _eot_images,
    _optimize_one,
    build_patch_specs,
    lineage_id_for,
)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--coco-dir", type=Path, default=COCO)
    parser.add_argument("--weights-dir", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--img-size", type=int, default=512)
    parser.add_argument("--splits", nargs="+", default=["train,val,val_confirm"])
    parser.add_argument("--detectors", nargs="+", default=[])
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--seed", type=int, default=4000)
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    args.steps = args.steps if args.steps is not None else (2 if args.dry_run else 350)
    if args.limit is None and args.dry_run:
        args.limit = 1
    root = args.root.resolve()
    args.weights_dir = args.weights_dir or (root / "weights")
    if not args.weights_dir.is_absolute():
        args.weights_dir = root / args.weights_dir
    out_dir = args.out_dir or (
        Path("/tmp/opencode/defense_v4_dry") if args.dry_run else root / "runs/defense_v4/patches"
    )
    args.out_dir = Path(out_dir) if Path(out_dir).is_absolute() else root / out_dir
    args.coco_dir = args.coco_dir if args.coco_dir.is_absolute() else root / args.coco_dir
    splits = [part.strip() for group in args.splits for part in group.split(",") if part.strip()]
    invalid_splits = [split for split in splits if split not in SPLIT_QUOTAS]
    if invalid_splits:
        raise ValueError(f"unknown splits {invalid_splits}; choose train, val, val_confirm")
    detector_filter = [
        part.strip() for group in args.detectors for part in group.split(",") if part.strip()
    ]
    invalid_detectors = [det for det in detector_filter if det not in ALL_DETECTORS]
    if invalid_detectors:
        raise ValueError(f"unknown detectors {invalid_detectors}; choose from {ALL_DETECTORS}")
    specs = [
        spec
        for spec in build_patch_specs(args.seed)
        if spec["split"] in splits and (not detector_filter or spec["detector"] in detector_filter)
    ]
    pending = [
        spec for spec in specs if not (args.out_dir / str(spec["name"]) / "patch_raw.png").is_file()
    ]
    if args.limit is not None:
        pending = pending[: args.limit]
    manifest_path = root / "runs/defense_v3/split_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    paths = SceneDataset(args.coco_dir).image_paths()
    device = torch.device(args.device)
    print(f"v4 patches: {len(pending)} pending on {device} (dry_run={args.dry_run})")
    backgrounds = {}
    grouped: dict[str, list[dict]] = {}
    for spec in pending:
        grouped.setdefault(str(spec["detector"]), []).append(spec)
    for detector, det_specs in grouped.items():
        print(f"loading {detector} ...")
        model = _load_model(detector, device, args)
        for spec in det_specs:
            split = str(spec["split"])
            if split not in backgrounds:
                if split == "train":
                    ids = manifest["partition"]["train_backgrounds"]
                elif split == "val":
                    ids = manifest.get("val_dev_backgrounds")
                else:
                    ids = manifest.get("val_confirm_backgrounds")
                if not ids:
                    raise ValueError(f"split manifest missing background pool for {split}")
                backgrounds[split] = _load_bgs(paths, ids, split, args, device)
            tensor, loaded_ids = backgrounds[split]
            meta = _optimize_one(spec, model, tensor, loaded_ids, args, device)
            print(
                f"  {spec['name']}: {meta['objective']} {meta['target']} "
                f"{meta['score_init']:.3f}->{meta['score_final']:.3f} {meta['elapsed_s']}s"
            )
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()
    return 0


__all__ = [
    "ALL_DETECTORS",
    "COCO",
    "PATCH_SPECS",
    "SEEN_DETECTORS",
    "SPLIT_QUOTAS",
    "STYLES",
    "TARGETS",
    "TARGET_CLASSES",
    "UNSEEN_DETECTORS",
    "PatchParam",
    "_detresp",
    "_eot_images",
    "_optimize_one",
    "build_patch_specs",
    "lineage_id_for",
    "main",
    "parse_args",
]

if __name__ == "__main__":
    raise SystemExit(main())
