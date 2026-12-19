"""Train one v3 run or compare checkpoints on validation suites."""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import time
from itertools import product
from pathlib import Path

import torch
from pydantic import TypeAdapter

from yolo_patch_forge.defense import v3_metrics
from yolo_patch_forge.defense.detectors.segnet_v3 import (
    ScoreRule,
    V3DetectorEngine,
    V3InferenceConfig,
)
from yolo_patch_forge.defense.detectors.v3_roi_refine import RoiRefineConfig
from yolo_patch_forge.defense.detectors.v3_signals import YOLO_WEIGHTS
from yolo_patch_forge.defense.lineage import sha256_file
from yolo_patch_forge.defense.v3_metrics import evaluate_v3, format_v3_val_report
from yolo_patch_forge.defense.v3_photoreal_bridge import read_photoreal_index
from yolo_patch_forge.defense.v3_schema import (
    DEFENSE_V3_DIR,
    V3_CACHE_DIR,
    load_v3_sample,
    read_v3_fit_index,
)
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
        command.add_argument("--use-recon-ae", action=argparse.BooleanOptionalAction)
        command.add_argument("--recon-ae-checkpoint", type=Path)
        command.add_argument("--device", default="cuda")
        command.add_argument("--cache-dir", type=Path, default=V3_CACHE_DIR)

    train.add_argument("--config", type=Path, help="JSON config, overridden by explicit flags")
    train.add_argument("--defense-dir", type=Path, default=DEFENSE_V3_DIR)
    train.add_argument("--score-rule", type=_rule)
    train.add_argument("--loss", type=json.loads, help="JSON V3LossConfig object")
    train.add_argument("--domain-shares", type=json.loads, help="JSON group to weight mapping")
    train.add_argument("--zoom", type=float, nargs=2)
    train.add_argument("--full-frame-sizes", type=int, nargs="+")
    train.add_argument("--use-highpass", action=argparse.BooleanOptionalAction)
    train.add_argument("--use-forensics", action=argparse.BooleanOptionalAction)
    train.add_argument("--use-yolo-anomaly", action=argparse.BooleanOptionalAction)
    train.add_argument(
        "--no-yolo-anomaly", dest="use_yolo_anomaly", action="store_false", default=None
    )
    train.add_argument("--pretrained-backbone", action=argparse.BooleanOptionalAction)
    train.add_argument("--distill-teachers", help="comma-separated frozen teacher checkpoints")
    train.add_argument("--distill-weight", type=float, help="soft logit distillation weight")
    train.add_argument("--distill-temp", type=float, help="distillation temperature")
    train.add_argument(
        "--extra-train-index", type=str, help="JSONL index path or comma-separated paths"
    )
    train.add_argument("--v9-train-pos-share", type=float, help="dedicated v9_train:1 share")
    train.add_argument("--v9-train-neg-share", type=float, help="dedicated v9_train:0 share")
    train.add_argument(
        "--save-epoch-emas",
        action=argparse.BooleanOptionalAction,
        help="also save epoch_NN_ema.pt after every epoch",
    )
    train.add_argument(
        "--strict-init-keys",
        action=argparse.BooleanOptionalAction,
        help="fail unless --init-from covers every key with matching shapes",
    )

    for field in V3TrainConfig.model_fields:
        if field not in {
            "score_rule",
            "loss",
            "domain_shares",
            "zoom",
            "full_frame_sizes",
            "use_highpass",
            "use_recon_ae",
            "recon_ae_checkpoint",
            "use_forensics",
            "use_yolo_anomaly",
            "distill_teachers",
            "distill_weight",
            "distill_temp",
            "pretrained_backbone",
            "extra_train_index",
            "v9_train_pos_share",
            "v9_train_neg_share",
            "save_epoch_emas",
            "strict_init_keys",
        }:
            train.add_argument("--" + field.replace("_", "-"))

    evaluate.add_argument("--checkpoints", type=Path, nargs="+", required=True)
    evaluate.add_argument("--suite", choices=["val", "val_confirm"], default="val")
    evaluate.add_argument("--index-path", type=Path, help="override per-suite validation index")
    evaluate.add_argument("--batch-size", type=int, default=2)
    evaluate.add_argument("--num-workers", type=int, default=4)
    evaluate.add_argument("--pixel-threshold", type=float, default=0.5)
    evaluate.add_argument("--fusion-mode", choices=["logit", "prob", "soft_or"], default="logit")
    evaluate.add_argument("--cascade-gray-zone", type=float, nargs=2, metavar=("LO", "HI"))
    evaluate.add_argument("--flagged-pixel-threshold", type=float)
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
    roi = evaluate.add_mutually_exclusive_group()
    roi.add_argument("--roi-refine", action="store_true", help="zoom into coarse proposals")
    roi.add_argument("--sweep-roi", action="store_true", help="compare coarse and refined maps")
    for field in RoiRefineConfig.model_fields:
        if field == "skip_yolo_on_roi":
            evaluate.add_argument(
                "--no-skip-yolo-on-roi", dest=field, action="store_false", default=None
            )
        else:
            evaluate.add_argument(
                "--roi-" + field.removeprefix("roi_").replace("_", "-"), dest=field
            )

    evaluate.add_argument(
        "--benchmark", action="store_true", help="time 30 uncached single frames after 10 warmups"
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
    folder = train_v3(cfg, args.cache_dir, args.device, defense_dir=args.defense_dir)
    print(folder)


def _roi_options(args: argparse.Namespace) -> list[RoiRefineConfig | None]:
    values = {
        k: getattr(args, k) for k in RoiRefineConfig.model_fields if getattr(args, k) is not None
    }
    if not (args.roi_refine or args.sweep_roi or values):
        return [None]

    config = RoiRefineConfig.model_validate(values)

    return [None, config] if args.sweep_roi else [config]


def _logits_cache(engine: V3DetectorEngine, root: Path | None) -> Path | None:
    if root is None:
        return None

    roi = engine.config.roi_refine
    yolo = any(getattr(model, "use_yolo_anomaly", False) for model in engine.models)
    if roi is None and not yolo:
        return root

    key = (roi.model_dump_json() if roi else "", sha256_file(YOLO_WEIGHTS) if yolo else "")

    return root / hashlib.sha256(repr(key).encode()).hexdigest()


@torch.inference_mode()
def _benchmark(engine: V3DetectorEngine, args: argparse.Namespace) -> dict[str, float]:
    records = (
        read_photoreal_index(args.index_path, suite=args.suite)
        if args.index_path is not None
        else read_v3_fit_index(args.suite, args.cache_dir)
    )
    frames = []
    for i in range(30):
        record = records[i * len(records) // 30]
        sample = load_v3_sample(record, args.cache_dir)
        frame = torch.from_numpy(sample.image).permute(2, 0, 1).unsqueeze(0)
        frames.append(frame.to(engine.device).float() / 255)

    for frame in frames[:10]:
        engine(frame)

    cuda = engine.device.type == "cuda"
    if cuda:
        torch.cuda.synchronize(engine.device)
        torch.cuda.reset_peak_memory_stats(engine.device)

    engine.reset_cascade_stats()
    start = time.perf_counter()
    for frame in frames:
        engine(frame)

    if cuda:
        torch.cuda.synchronize(engine.device)

    seconds = time.perf_counter() - start
    result = {"ms_per_image": seconds * 1000 / len(frames), "fps": len(frames) / seconds}
    if engine.config.cascade_gray_zone is not None:
        result["cascade_secondary_calls"] = engine.cascade_secondary_calls
        result["cascade_total_frames"] = engine.cascade_total_frames
    if cuda:
        result["peak_vram_mib"] = torch.cuda.max_memory_allocated(engine.device) / 2**20

    return result


def _evaluate(args: argparse.Namespace) -> None:
    if not 0 < args.pixel_threshold < 1:
        raise ValueError("choose a pixel threshold between 0 and 1")
    if args.flagged_pixel_threshold is not None and not 0 < args.flagged_pixel_threshold < 1:
        raise ValueError("choose a flagged pixel threshold between 0 and 1")

    flips = [False, True] if args.sweep_hflip else [args.hflip]
    settings = product(
        args.scales or [(1.0,)],
        flips,
        args.weights or [None],
        args.score_rule or [ScoreRule()],
        _roi_options(args),
    )
    if args.index_path is not None:

        def _read_override(suite: str, cache_dir: Path):
            return read_photoreal_index(args.index_path, suite=suite)

        v3_metrics.read_v3_fit_index = _read_override
    reports = []
    options = {
        "cache_dir": args.cache_dir,
        "batch_size": args.batch_size,
        "pixel_threshold": args.pixel_threshold,
        "num_workers": args.num_workers,
        "flagged_pixel_threshold": args.flagged_pixel_threshold,
    }
    models = None

    for scales, flip, weights, rule, roi in settings:
        config = V3InferenceConfig(
            checkpoints=tuple(args.checkpoints),
            use_recon_ae=bool(args.use_recon_ae),
            recon_ae_checkpoint=args.recon_ae_checkpoint,
            scales=scales,
            hflip=flip,
            weights=weights,
            score_rule=rule,
            roi_refine=roi,
            fusion_mode=args.fusion_mode,
            cascade_gray_zone=(
                tuple(args.cascade_gray_zone) if args.cascade_gray_zone is not None else None
            ),
        )
        engine = V3DetectorEngine(config, args.device, models=models)
        models = engine.models
        options["logits_cache"] = _logits_cache(engine, args.logits_cache)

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

        if args.benchmark:
            timing = _benchmark(engine, args)
            reports[-1]["benchmark"] = timing
            print(json.dumps(timing), flush=True)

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
