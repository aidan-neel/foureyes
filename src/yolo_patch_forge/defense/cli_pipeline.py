"""`defense build-data | train | select | val-report | calibrate | eval | mitigate | report`."""

from __future__ import annotations

import argparse
from pathlib import Path

from yolo_patch_forge.config import ForgeSettings
from yolo_patch_forge.data.datasets import SceneDataset
from yolo_patch_forge.defense.calibrate import TARGET_FPRS, calibrate, freeze_val_detector
from yolo_patch_forge.defense.data import BUILD_ORDER, FitDataset, build_data
from yolo_patch_forge.defense.detectors.segnet import SegnetInference, load_segnet
from yolo_patch_forge.defense.evaluate import EVAL_ORDER, evaluate_suite
from yolo_patch_forge.defense.mitigation_test import MITIGATION_SUITES, mitigate_suite
from yolo_patch_forge.defense.mitigation_val import run_mitigation_val
from yolo_patch_forge.defense.records import DEFENSE_DIR
from yolo_patch_forge.defense.report import write_report
from yolo_patch_forge.defense.scoring import Detector
from yolo_patch_forge.defense.splits import load_manifest
from yolo_patch_forge.defense.train_detector import (
    load_train_summary,
    select_checkpoint,
    train_variants,
)
from yolo_patch_forge.defense.train_variants import VARIANTS
from yolo_patch_forge.defense.val_metrics import report_lines, save_scores, score_val, val_report


def _dirs(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--defense-dir", type=Path, default=DEFENSE_DIR)
    parser.add_argument("--cache-dir", type=Path, help="defaults to <defense-dir>/cache")
    parser.add_argument("--root", type=Path, default=Path.cwd())


def _cache(args: argparse.Namespace) -> Path:
    return args.cache_dir or args.defense_dir / "cache"


def register_pipeline_commands(
    actions: argparse._SubParsersAction[argparse.ArgumentParser],
) -> None:
    """Add the detector pipeline subcommands under `defense`."""
    build = actions.add_parser("build-data", help="render and cache every defense suite")
    build.add_argument("--suites", nargs="+", choices=BUILD_ORDER, default=list(BUILD_ORDER))
    build.add_argument("--manifest", type=Path, help="defaults to <defense-dir>/split_manifest")
    _dirs(build)
    build.set_defaults(handler=run_build_data)

    train = actions.add_parser("train", help="train segmenter variants (val picks checkpoints)")
    train.add_argument("--variants", nargs="+", choices=sorted(VARIANTS), required=True)
    _dirs(train)
    train.set_defaults(handler=run_train)

    select = actions.add_parser("select", help="pick checkpoint and inference setting on val")
    select.add_argument("--variants", nargs="+", choices=sorted(VARIANTS), required=True)
    _dirs(select)
    select.set_defaults(handler=run_select)

    report_val = actions.add_parser("val-report", help="grouped val metrics of any checkpoint")
    report_val.add_argument("--checkpoint", type=Path, required=True)
    report_val.add_argument("--upscale", type=float, default=1.0)
    report_val.add_argument("--topk", type=int, default=256)
    report_val.add_argument("--scores-out", type=Path, help="write per-sample val scores here")
    _dirs(report_val)
    report_val.set_defaults(handler=run_val_report)

    explore = actions.add_parser("mitigation-val", help="score every mitigation recipe on val")
    _dirs(explore)
    explore.set_defaults(handler=run_mitigation_val_command)

    freeze = actions.add_parser("calibrate", help="freeze thresholds and mitigation on val")
    _dirs(freeze)
    freeze.set_defaults(handler=run_calibrate)

    evaluate = actions.add_parser("eval", help="score each test suite once (frozen thresholds)")
    evaluate.add_argument("--suites", nargs="+", choices=EVAL_ORDER, default=list(EVAL_ORDER))
    _dirs(evaluate)
    evaluate.set_defaults(handler=run_eval)

    mitigate = actions.add_parser("mitigate", help="apply the frozen mitigation to test suites")
    mitigate.add_argument(
        "--suites", nargs="+", choices=MITIGATION_SUITES, default=list(MITIGATION_SUITES)
    )
    _dirs(mitigate)
    mitigate.set_defaults(handler=run_mitigate)

    report = actions.add_parser("report", help="write report.json, REPORT.md, and figures")
    _dirs(report)
    report.set_defaults(handler=run_report)


def run_build_data(args: argparse.Namespace, settings: ForgeSettings) -> None:
    """Build the requested suites into the cache and print their sizes."""
    manifest = args.manifest or args.defense_dir / "split_manifest.json"
    counts = build_data(
        args.suites,
        load_manifest(manifest),
        SceneDataset(settings.coco_dir),
        args.root.resolve(),
        settings.apricot_dir,
        _cache(args),
        settings.device,
    )
    for suite, count in counts.items():
        print(f"{suite}: {count} samples")


def run_train(args: argparse.Namespace, settings: ForgeSettings) -> None:
    """Train each named variant on train, keeping its val-best checkpoint."""
    train_variants(args.variants, _cache(args), settings.device, args.defense_dir)


def run_select(args: argparse.Namespace, settings: ForgeSettings) -> None:
    """Choose the checkpoint and inference setting on val and write train_summary.json."""
    summary = select_checkpoint(args.variants, _cache(args), settings.device, args.defense_dir)
    print(f"selected {summary.selected_variant} e{summary.selected_epoch} {summary.inference}")
    if summary.val is not None:
        print("\n".join(report_lines(summary.val)))


def run_val_report(args: argparse.Namespace, settings: ForgeSettings) -> None:
    """Print grouped val metrics of one checkpoint (val only, never a test suite)."""
    model = load_segnet(args.checkpoint, settings.device)
    inference = SegnetInference(arch=model.arch, upscale=args.upscale, topk=args.topk)
    val = FitDataset("val", _cache(args))
    results = score_val(model, val, settings.device, inference)
    if args.scores_out:
        save_scores(results, args.scores_out)

    report = val_report(val.records, results)
    print(report.model_dump_json())
    print("\n".join(report_lines(report)))


def run_mitigation_val_command(args: argparse.Namespace, settings: ForgeSettings) -> None:
    """Score every recipe and oracle twin on val at the selected detector's val thresholds."""
    root = args.root.resolve()
    frozen = freeze_val_detector("segnet", root, _cache(args), settings.device, args.defense_dir)
    summary = load_train_summary(args.defense_dir)
    detector = Detector("segnet", settings.device, root / summary.checkpoint, summary.inference)
    result = run_mitigation_val(
        detector,
        {fpr: frozen.threshold(fpr) for fpr in TARGET_FPRS},
        frozen.pixel_rule,
        _cache(args),
        settings.weights_dir,
        settings.coco_dir,
        settings.device,
        args.defense_dir,
    )
    ranked = sorted(result.recipes, key=lambda r: -r.objective)
    for oracle in (False, True):
        print("oracle (ground-truth masks):" if oracle else "selectable:")
        rows = [r for r in ranked if r.recipe.oracle == oracle][:10]
        print("\n".join(f"  {r.objective:+.3f} {r.recipe.label()}" for r in rows))

    print(f"best: {result.best.recipe.label()}")


def run_calibrate(args: argparse.Namespace, settings: ForgeSettings) -> None:
    """Freeze operating points and the mitigation recipe from val."""
    frozen = calibrate(
        args.root.resolve(),
        _cache(args),
        settings.weights_dir,
        settings.coco_dir,
        settings.device,
        args.defense_dir,
    )
    print(f"frozen at {frozen.frozen_utc} (HEAD {frozen.git_head[:10]}): {frozen.mitigation}")


def run_eval(args: argparse.Namespace, settings: ForgeSettings) -> None:
    """Score the requested test suites once each, in dependency order."""
    for suite in [s for s in EVAL_ORDER if s in args.suites]:
        evaluate_suite(suite, args.root.resolve(), _cache(args), settings.device, args.defense_dir)


def run_mitigate(args: argparse.Namespace, settings: ForgeSettings) -> None:
    """Run the frozen mitigation on the requested test suites."""
    for suite in args.suites:
        mitigate_suite(
            suite,
            args.root.resolve(),
            _cache(args),
            settings.weights_dir,
            settings.device,
            args.defense_dir,
        )


def run_report(args: argparse.Namespace, settings: ForgeSettings) -> None:
    """Collect every report into report.json and REPORT.md, and draw figures."""
    path = write_report(
        args.root.resolve(), _cache(args), settings.weights_dir, settings.device, args.defense_dir
    )
    print(f"Report: {path}")
