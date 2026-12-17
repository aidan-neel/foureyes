"""Build, audit, and evaluate Defense v6 motion-robustness suites."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from yolo_patch_forge.defense.detectors.segnet_v3 import (
    ScoreRule,
    V3DetectorEngine,
    V3InferenceConfig,
)
from yolo_patch_forge.defense.detectors.v3_roi_refine import RoiRefineConfig
from yolo_patch_forge.defense.v4_build import COCO, V3_MANIFEST
from yolo_patch_forge.defense.v6_data import (
    V6_CACHE_DIR,
    audit_v6_suites,
    build_v6_all_suites,
    eval_motion_stress,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    b = sub.add_parser("build", help="build v6_train_motion, val_motion_stress, val_confirm_motion")
    b.add_argument("--root", type=Path, default=Path("."))
    b.add_argument("--cache-dir", type=Path, default=V6_CACHE_DIR)
    b.add_argument("--manifest", type=Path, default=V3_MANIFEST)
    b.add_argument("--coco-dir", type=Path, default=COCO)
    b.add_argument("--train-per-cell", type=int, default=300)
    b.add_argument("--val-per-cell", type=int, default=100)
    b.add_argument("--confirm-per-cell", type=int, default=60)

    a = sub.add_parser("audit", help="audit split isolation, padding, and masks across v6 suites")
    a.add_argument("--root", type=Path, default=Path("."))
    a.add_argument("--cache-dir", type=Path, default=V6_CACHE_DIR)
    a.add_argument("--manifest", type=Path, default=V3_MANIFEST)

    e = sub.add_parser("eval", help="score checkpoints on val_motion_stress or val_confirm_motion")
    e.add_argument("--checkpoints", type=Path, nargs="+", required=True)
    e.add_argument("--suite", default="val_motion_stress")
    e.add_argument("--cache-dir", type=Path, default=V6_CACHE_DIR)
    e.add_argument("--device", default="cuda")
    e.add_argument("--score-rule", default="pool12")
    e.add_argument("--fusion-mode", choices=["logit", "prob", "soft_or"], default="prob")
    e.add_argument("--scales", type=float, nargs="+", default=[1.0])
    e.add_argument("--scale-fusion", choices=["mean", "max"], default="mean")
    e.add_argument("--input-size", type=int, default=None)
    e.add_argument("--roi-refine", action="store_true")
    e.add_argument("--pixel-threshold", type=float, default=0.15)
    e.add_argument("--threshold", type=float, default=None)
    e.add_argument("--output", type=Path)

    args = parser.parse_args()
    if args.cmd == "build":
        counts = build_v6_all_suites(
            args.root,
            args.cache_dir,
            args.manifest,
            args.coco_dir,
            train_per_cell=args.train_per_cell,
            val_per_cell=args.val_per_cell,
            confirm_per_cell=args.confirm_per_cell,
        )
        print(json.dumps(counts, indent=2))
        violations = audit_v6_suites(args.root, args.cache_dir, args.manifest)
        print(f"audit: {len(violations)} violation(s)")
        for item in violations[:20]:
            print("  -", item)
        return 1 if violations else 0

    if args.cmd == "audit":
        violations = audit_v6_suites(args.root, args.cache_dir, args.manifest)
        print(f"audit: {len(violations)} violation(s)")
        for item in violations[:20]:
            print("  -", item)
        return 1 if violations else 0

    cfg = V3InferenceConfig(
        checkpoints=tuple(args.checkpoints),
        score_rule=ScoreRule.model_validate({"kind": args.score_rule}),
        fusion_mode=args.fusion_mode,
        scales=tuple(args.scales),
        scale_fusion=args.scale_fusion,
        input_size=args.input_size,
        roi_refine=RoiRefineConfig(skip_above_logit=4.0) if args.roi_refine else None,
    )
    engine = V3DetectorEngine(cfg, args.device)
    report = eval_motion_stress(
        engine,
        args.suite,
        args.cache_dir,
        args.pixel_threshold,
        fixed_threshold=args.threshold,
    )
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
