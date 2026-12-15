"""Train one v3 run or compare checkpoints on validation suites."""

from __future__ import annotations

import argparse
import json
import logging
from itertools import product
from pathlib import Path

from pydantic import TypeAdapter

from yolo_patch_forge.defense.detectors.segnet_v3 import (
    ScoreRule,
    V3DetectorEngine,
    V3InferenceConfig,
)
from yolo_patch_forge.defense.v3_metrics import evaluate_v3, format_v3_val_report
from yolo_patch_forge.defense.v3_schema import V3_CACHE_DIR
from yolo_patch_forge.defense.v3_train import V3TrainConfig, train_v3


def _rule(value: str) -> ScoreRule:
    try:
        if value.startswith("{"):
            return ScoreRule.model_validate_json(value)

        return ScoreRule.model_validate({"kind": value})
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    train = commands.add_parser("train", help="train a new named run")
    evaluate = commands.add_parser("eval-val", help="score one or more models on validation")

    for command in (train, evaluate):
        command.add_argument("--device", default="cuda")
        command.add_argument("--cache-dir", type=Path, default=V3_CACHE_DIR)

    train.add_argument("--config", type=Path, help="JSON config, overridden by explicit flags")
    train.add_argument("--score-rule", type=_rule)
    train.add_argument("--loss", type=json.loads, help="JSON V3LossConfig object")
    train.add_argument("--domain-shares", type=json.loads, help="JSON group to weight mapping")
    train.add_argument("--zoom", type=float, nargs=2)
    train.add_argument("--use-highpass", action=argparse.BooleanOptionalAction)
    train.add_argument("--use-forensics", action=argparse.BooleanOptionalAction)
    train.add_argument("--use-yolo-anomaly", action=argparse.BooleanOptionalAction)
    train.add_argument("--pretrained-backbone", action=argparse.BooleanOptionalAction)

    for field in V3TrainConfig.model_fields:
        if field not in {
            "score_rule",
            "loss",
            "domain_shares",
            "zoom",
            "use_highpass",
            "use_forensics",
            "use_yolo_anomaly",
            "pretrained_backbone",
        }:
            train.add_argument("--" + field.replace("_", "-"))

    evaluate.add_argument("--checkpoints", type=Path, nargs="+", required=True)
    evaluate.add_argument("--suite", choices=["val", "val_confirm"], default="val")
    evaluate.add_argument("--batch-size", type=int, default=2)
    evaluate.add_argument("--num-workers", type=int, default=4)
    evaluate.add_argument("--pixel-threshold", type=float, default=0.5)
    evaluate.add_argument(
        "--logits-cache", type=Path, help="read/write per-model validation logits"
    )
    evaluate.add_argument("--output", type=Path, help="save all reports as a JSON array")
    evaluate.add_argument("--score-rule", type=_rule, action="append", help="repeat kind or JSON")
    evaluate.add_argument(
        "--weights", type=float, nargs="+", action="append", help="repeat to sweep"
    )
    evaluate.add_argument(
        "--scales", type=float, nargs="+", action="append", help="repeat to sweep"
    )
    flips = evaluate.add_mutually_exclusive_group()
    flips.add_argument("--hflip", action="store_true")
    flips.add_argument("--sweep-hflip", action="store_true")

    return parser


def _train(args: argparse.Namespace) -> None:
    values = {}
    if args.config:
        values = TypeAdapter(dict[str, object]).validate_json(args.config.read_bytes())

    for field in V3TrainConfig.model_fields:
        value = getattr(args, field)
        if value is not None:
            values[field] = value

    cfg = V3TrainConfig.model_validate(values)
    folder = train_v3(cfg, args.cache_dir, args.device)
    print(folder)


def _evaluate(args: argparse.Namespace) -> None:
    if not 0 < args.pixel_threshold < 1:
        raise ValueError("choose a pixel threshold between 0 and 1")

    flips = [False, True] if args.sweep_hflip else [args.hflip]
    settings = product(
        args.scales or [(1.0,)], flips, args.weights or [None], args.score_rule or [ScoreRule()]
    )
    reports = []
    options = {
        "cache_dir": args.cache_dir,
        "batch_size": args.batch_size,
        "pixel_threshold": args.pixel_threshold,
        "logits_cache": args.logits_cache,
        "num_workers": args.num_workers,
    }
    models = None

    for scales, flip, weights, rule in settings:
        config = V3InferenceConfig(
            checkpoints=tuple(args.checkpoints),
            scales=scales,
            hflip=flip,
            weights=weights,
            score_rule=rule,
        )
        engine = V3DetectorEngine(config, args.device, models=models)
        models = engine.models

        if args.suite == "val_confirm" and rule.kind == "multiscale_pool" and rule.neg_mean is None:
            calibration = evaluate_v3(engine, "val", **options)
            assert calibration.score_rule is not None
            config.score_rule = calibration.score_rule

        report = evaluate_v3(engine, args.suite, **options)
        assert report.score_rule is not None
        config.score_rule = report.score_rule
        print(config.model_dump_json())
        print(format_v3_val_report(report), flush=True)
        reports.append(
            {
                "suite": args.suite,
                "inference": config.model_dump(mode="json"),
                "report": report.model_dump(),
            }
        )

    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(reports, indent=2, allow_nan=False) + "\n")


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = _parser()
    args = parser.parse_args()

    try:
        if args.command == "train":
            _train(args)
        else:
            _evaluate(args)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
