"""`defense build-data | train | calibrate | eval | mitigate` subcommands."""

from __future__ import annotations

import argparse
from pathlib import Path

from yolo_patch_forge.config import ForgeSettings
from yolo_patch_forge.data.datasets import SceneDataset
from yolo_patch_forge.defense.calibrate import calibrate
from yolo_patch_forge.defense.data import BUILD_ORDER, build_data
from yolo_patch_forge.defense.evaluate import EVAL_ORDER, evaluate_suite
from yolo_patch_forge.defense.mitigation_test import MITIGATION_SUITES, mitigate_suite
from yolo_patch_forge.defense.records import CACHE_DIR
from yolo_patch_forge.defense.report import write_report
from yolo_patch_forge.defense.splits import load_manifest
from yolo_patch_forge.defense.train_detector import train_segnet

_MANIFEST = Path("runs/defense/split_manifest.json")


def register_pipeline_commands(
    actions: argparse._SubParsersAction[argparse.ArgumentParser],
) -> None:
    """Add the detector pipeline subcommands under `defense`."""
    build = actions.add_parser("build-data", help="render and cache every defense suite")
    build.add_argument("--suites", nargs="+", choices=BUILD_ORDER, default=list(BUILD_ORDER))
    build.add_argument("--manifest", type=Path, default=_MANIFEST)
    build.add_argument("--cache-dir", type=Path, default=CACHE_DIR)
    build.add_argument("--root", type=Path, default=Path.cwd())
    build.set_defaults(handler=run_build_data)

    train = actions.add_parser("train", help="train the segmenter; pick the checkpoint on val")
    train.add_argument("--cache-dir", type=Path, default=CACHE_DIR)
    train.set_defaults(handler=run_train)

    calibrate = actions.add_parser("calibrate", help="freeze thresholds and mitigation on val")
    calibrate.add_argument("--cache-dir", type=Path, default=CACHE_DIR)
    calibrate.add_argument("--root", type=Path, default=Path.cwd())
    calibrate.set_defaults(handler=run_calibrate)

    evaluate = actions.add_parser("eval", help="score each test suite once (frozen thresholds)")
    evaluate.add_argument("--suites", nargs="+", choices=EVAL_ORDER, default=list(EVAL_ORDER))
    evaluate.add_argument("--cache-dir", type=Path, default=CACHE_DIR)
    evaluate.add_argument("--root", type=Path, default=Path.cwd())
    evaluate.set_defaults(handler=run_eval)

    mitigate = actions.add_parser("mitigate", help="apply the frozen mitigation to test suites")
    mitigate.add_argument(
        "--suites", nargs="+", choices=MITIGATION_SUITES, default=list(MITIGATION_SUITES)
    )
    mitigate.add_argument("--cache-dir", type=Path, default=CACHE_DIR)
    mitigate.add_argument("--root", type=Path, default=Path.cwd())
    mitigate.set_defaults(handler=run_mitigate)

    report = actions.add_parser("report", help="write report.json, REPORT.md, and figures")
    report.add_argument("--cache-dir", type=Path, default=CACHE_DIR)
    report.add_argument("--root", type=Path, default=Path.cwd())
    report.set_defaults(handler=run_report)


def run_build_data(args: argparse.Namespace, settings: ForgeSettings) -> None:
    """Build the requested suites into the cache and print their sizes."""
    counts = build_data(
        args.suites,
        load_manifest(args.manifest),
        SceneDataset(settings.coco_dir),
        args.root.resolve(),
        settings.apricot_dir,
        args.cache_dir,
        settings.device,
    )
    for suite, count in counts.items():
        print(f"{suite}: {count} samples")


def run_train(args: argparse.Namespace, settings: ForgeSettings) -> None:
    """Train every variant on train and keep the val-best checkpoint."""
    summary = train_segnet(args.cache_dir, settings.device)
    print(
        f"selected {summary.selected_variant} epoch {summary.selected_epoch}: "
        f"{summary.checkpoint} ({summary.gpu_seconds:.0f}s, peak {summary.peak_vram_gb:.2f} GB)"
    )


def run_calibrate(args: argparse.Namespace, settings: ForgeSettings) -> None:
    """Freeze operating points and the mitigation recipe from val."""
    frozen = calibrate(args.root.resolve(), args.cache_dir, settings.weights_dir, settings.device)
    print(f"frozen at {frozen.frozen_utc} (HEAD {frozen.git_head[:10]}): {frozen.mitigation}")


def run_eval(args: argparse.Namespace, settings: ForgeSettings) -> None:
    """Score the requested test suites once each, in dependency order."""
    for suite in [s for s in EVAL_ORDER if s in args.suites]:
        evaluate_suite(suite, args.root.resolve(), args.cache_dir, settings.device)


def run_mitigate(args: argparse.Namespace, settings: ForgeSettings) -> None:
    """Run the frozen mitigation on the requested test suites."""
    for suite in args.suites:
        mitigate_suite(
            suite, args.root.resolve(), args.cache_dir, settings.weights_dir, settings.device
        )


def run_report(args: argparse.Namespace, settings: ForgeSettings) -> None:
    """Collect every report into report.json and REPORT.md, and draw figures."""
    path = write_report(args.root.resolve(), args.cache_dir, settings.weights_dir, settings.device)
    print(f"Report: {path}")
