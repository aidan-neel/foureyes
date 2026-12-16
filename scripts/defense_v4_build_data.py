"""Build defense v4 leak-free physical suites, audit them, or evaluate stress cells."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

from yolo_patch_forge.defense.detectors.segnet_v3 import (
    ScoreRule,
    V3DetectorEngine,
    V3InferenceConfig,
)
from yolo_patch_forge.defense.v4_audit import audit_v4_cache
from yolo_patch_forge.defense.v4_build import COCO, V3_MANIFEST, V4_CACHE_DIR
from yolo_patch_forge.defense.v4_stress_eval import eval_physical_stress
from yolo_patch_forge.defense.v4_suites import (
    build_v4_train,
    build_v4_train_hard_phys,
    build_val_confirm_physical,
    build_val_physical_stress,
)

SUITES = ("v4_train", "v4_train_hard_phys", "val_physical_stress", "val_confirm_physical")
COMMANDS = ("build", "audit", "eval-stress")


def _rule(value: str) -> ScoreRule:
    try:
        if value.startswith("{"):
            return ScoreRule.model_validate_json(value)
        return ScoreRule.model_validate({"kind": value})
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    args = list(sys.argv[1:] if argv is None else argv)
    if not args or args[0] not in COMMANDS:
        args = ["build", *args]
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    build = commands.add_parser("build", help="build v4 suites then audit leak isolation")
    build.add_argument("--root", type=Path, default=Path.cwd())
    build.add_argument("--cache-dir", type=Path, default=V4_CACHE_DIR)
    build.add_argument("--patches-dir", type=Path, default=None)
    build.add_argument("--coco-dir", type=Path, default=COCO)
    build.add_argument("--manifest", type=Path, default=None)
    build.add_argument("--suites", nargs="+", choices=("all", *SUITES), default=["all"])
    build.add_argument("--train-pos", type=int, default=2000)
    build.add_argument("--train-neg", type=int, default=2000)
    build.add_argument("--stress-pos", type=int, default=160)
    build.add_argument("--stress-neg", type=int, default=160)
    build.add_argument("--confirm-pos", type=int, default=300)
    build.add_argument("--confirm-neg", type=int, default=300)
    build.add_argument("--no-audit", action="store_true")

    audit = commands.add_parser("audit", help="audit an existing v4 cache for leakage")
    audit.add_argument("--cache-dir", type=Path, default=V4_CACHE_DIR)
    audit.add_argument("--manifest", type=Path, default=V3_MANIFEST)

    stress = commands.add_parser("eval-stress", help="score a checkpoint on physical stress cells")
    stress.add_argument("--checkpoints", type=Path, nargs="+", required=True)
    stress.add_argument(
        "--suite",
        choices=("val_physical_stress", "val_confirm_physical"),
        default="val_physical_stress",
    )
    stress.add_argument("--cache-dir", type=Path, default=V4_CACHE_DIR)
    stress.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    stress.add_argument("--pixel-threshold", type=float, default=0.5)
    stress.add_argument("--score-rule", type=_rule, default=ScoreRule())
    return parser.parse_args(args)


def _build(args: argparse.Namespace) -> int:
    root = args.root.resolve()
    cache_dir = args.cache_dir if args.cache_dir.is_absolute() else root / args.cache_dir
    patches_dir = args.patches_dir
    if patches_dir is not None and not patches_dir.is_absolute():
        patches_dir = root / patches_dir
    manifest = args.manifest or root / V3_MANIFEST
    selected = list(SUITES) if "all" in args.suites else list(dict.fromkeys(args.suites))
    counts = {}
    if "v4_train" in selected:
        counts["v4_train"] = build_v4_train(
            root,
            cache_dir,
            manifest,
            args.coco_dir,
            n_pos=args.train_pos,
            n_neg=args.train_neg,
            patches_dir=patches_dir,
        )
    if "v4_train_hard_phys" in selected:
        counts["v4_train_hard_phys"] = build_v4_train_hard_phys(
            root,
            cache_dir,
            manifest,
            args.coco_dir,
            patches_dir=patches_dir,
        )
    if "val_physical_stress" in selected:
        counts["val_physical_stress"] = build_val_physical_stress(
            root,
            cache_dir,
            manifest,
            args.coco_dir,
            n_pos=args.stress_pos,
            n_neg=args.stress_neg,
            patches_dir=patches_dir,
        )
    if "val_confirm_physical" in selected:
        counts["val_confirm_physical"] = build_val_confirm_physical(
            root,
            cache_dir,
            manifest,
            args.coco_dir,
            n_pos=args.confirm_pos,
            n_neg=args.confirm_neg,
            patches_dir=patches_dir,
        )
    for suite, count in counts.items():
        print(f"{suite}: {count} samples")
    if args.no_audit:
        return 0
    violations = audit_v4_cache(cache_dir, manifest)
    for violation in violations:
        print(violation.line())
    print(f"audit: {len(violations)} violation(s)")
    return 1 if violations else 0


def _audit(args: argparse.Namespace) -> int:
    violations = audit_v4_cache(args.cache_dir, args.manifest)
    for violation in violations:
        print(violation.line())
    print(f"audit: {len(violations)} violation(s)")
    return 1 if violations else 0


def _eval_stress(args: argparse.Namespace) -> int:
    if not 0 < args.pixel_threshold < 1:
        raise ValueError("choose a pixel threshold between 0 and 1")
    config = V3InferenceConfig(checkpoints=tuple(args.checkpoints), score_rule=args.score_rule)
    engine = V3DetectorEngine(config, args.device)
    eval_physical_stress(engine, args.suite, args.cache_dir, args.pixel_threshold)
    return 0


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.command == "build":
        return _build(args)
    if args.command == "audit":
        return _audit(args)
    return _eval_stress(args)


if __name__ == "__main__":
    raise SystemExit(main())
