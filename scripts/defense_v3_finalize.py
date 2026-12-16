"""Freeze validation choices, score held-out suites once, and publish local reports."""

import argparse
from pathlib import Path

from yolo_patch_forge.defense.detectors.segnet_v3 import V3InferenceConfig
from yolo_patch_forge.defense.v3_eval import (
    EVAL_SUITES,
    evaluate_v3_suite,
    freeze_v3,
    mitigate_v3_suite,
    report_path,
)
from yolo_patch_forge.defense.v3_heatmaps import generate_heatmaps
from yolo_patch_forge.defense.v3_mitigation import MITIGATION_SUITES
from yolo_patch_forge.defense.v3_report import write_report
from yolo_patch_forge.defense.v3_schema import DEFENSE_V3_DIR


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    freeze = commands.add_parser("freeze", help="choose operating points on val")
    source = freeze.add_mutually_exclusive_group(required=True)
    source.add_argument("--config", type=Path, help="V3InferenceConfig JSON from eval-val")
    source.add_argument(
        "--checkpoints", type=Path, nargs="+", help="use default inference settings"
    )
    freeze.add_argument("--recon-ae-checkpoint", type=Path)
    freeze.add_argument("--fusion-mode", choices=["logit", "prob"])
    freeze.add_argument("--cascade-gray-zone", type=float, nargs=2, metavar=("LO", "HI"))
    freeze.add_argument("--flagged-pixel-threshold", type=float)
    freeze.add_argument("--weights-dir", type=Path, default=Path("weights"))
    evaluate = commands.add_parser("eval", help="score once and retain maps for later diagnostics")
    evaluate.add_argument("--suite", choices=(*EVAL_SUITES, "all"), default="all")
    mitigate = commands.add_parser("mitigate", help="apply the frozen recipe and its oracle twin")
    mitigate.add_argument("--suite", choices=(*MITIGATION_SUITES, "all"), default="all")
    heatmaps = commands.add_parser("heatmaps", help="render scored suites")
    report = commands.add_parser("report", help="summarize available one-shot reports")

    for command in (freeze, evaluate, mitigate, heatmaps, report):
        command.add_argument("--defense-dir", type=Path, default=DEFENSE_V3_DIR)
        if command is not report:
            command.add_argument("--device", default="cuda")
            command.add_argument("--cache-dir", type=Path)

    return parser


def _run(args: argparse.Namespace) -> None:
    folder = args.defense_dir
    if args.command == "report":
        print(write_report(folder))
        return

    cache = args.cache_dir or folder / "cache"
    if args.command == "freeze":
        if args.config:
            loaded = V3InferenceConfig.model_validate_json(args.config.read_bytes())
            updates = {}
            if args.fusion_mode is not None:
                updates["fusion_mode"] = args.fusion_mode
            if args.cascade_gray_zone is not None:
                updates["cascade_gray_zone"] = tuple(args.cascade_gray_zone)
            config = V3InferenceConfig.model_validate({**loaded.model_dump(), **updates})
        else:
            config = V3InferenceConfig(
                checkpoints=tuple(args.checkpoints),
                fusion_mode=args.fusion_mode or "logit",
                cascade_gray_zone=(
                    tuple(args.cascade_gray_zone) if args.cascade_gray_zone is not None else None
                ),
            )
        if args.recon_ae_checkpoint:
            config.recon_ae_checkpoint = args.recon_ae_checkpoint
            config.use_recon_ae = True

        frozen = freeze_v3(
            config,
            cache,
            folder,
            args.device,
            weights_dir=args.weights_dir,
            flagged_pixel_threshold=args.flagged_pixel_threshold,
        )
        print(frozen.model_dump_json(indent=2))
        return

    if args.command == "heatmaps":
        for path in generate_heatmaps(cache, folder, args.device):
            print(path)

        return

    choices = EVAL_SUITES if args.command == "eval" else MITIGATION_SUITES
    for suite in choices if args.suite == "all" else [args.suite]:
        if args.command == "eval":
            evaluate_v3_suite(suite, cache, folder, args.device)
            print(report_path(folder, suite), flush=True)
        else:
            mitigate_v3_suite(suite, cache, folder, args.device)
            print(folder / f"test_report_mitigation_{suite}.json", flush=True)


def main() -> None:
    parser = _parser()
    args = parser.parse_args()

    try:
        _run(args)
    except (ValueError, OSError, RuntimeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
