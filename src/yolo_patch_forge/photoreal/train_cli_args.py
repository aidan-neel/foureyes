"""CLI argument registration for the photoreal training script."""

from __future__ import annotations

import argparse
from pathlib import Path

from yolo_patch_forge.photoreal.config import (
    DEFAULT_POSTER_SIDE_CM,
    DEFAULT_TRAIN_MODELS,
    PhotoSplitConfig,
)


def _parse_csv_ints(raw: str) -> tuple[int, ...]:
    try:
        values = tuple(int(part.strip()) for part in raw.split(",") if part.strip())
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"expected comma-separated ints, got {raw!r}") from exc
    if not values:
        raise argparse.ArgumentTypeError("expected at least one integer")
    return values


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train an FNI/FPI photoreal cloth-drape patch")
    parser.add_argument("--objective", choices=("fni", "fpi"), default="fni")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--drapes-dir", type=Path, default=Path("runs/photoreal/drapes"))
    parser.add_argument("--split-path", type=Path, default=Path("runs/photoreal/splits.json"))
    parser.add_argument("--coco-dir", type=Path, default=PhotoSplitConfig().coco_dir)
    parser.add_argument("--rebuild-splits", action="store_true")
    parser.add_argument("--name", type=str, default=None)
    parser.add_argument("--models", nargs="+", default=list(DEFAULT_TRAIN_MODELS))
    parser.add_argument(
        "--aux-models",
        nargs="+",
        default=None,
        help="extra transfer detectors appended after --models; set --core-models to the core "
        "count so the rest rotate in as auxiliaries",
    )
    parser.add_argument("--weights-dir", type=Path, default=None)
    parser.add_argument("--device", type=str, default=None)

    parser.add_argument("--physical-side-cm", type=float, default=DEFAULT_POSTER_SIDE_CM)
    parser.add_argument("--physical-width-cm", type=float, default=None)
    parser.add_argument("--physical-height-cm", type=float, default=None)
    parser.add_argument("--board-side-cm-min", type=float, default=None)
    parser.add_argument("--board-side-cm-max", type=float, default=None)
    parser.add_argument("--media", choices=("paper", "cloth"), default="paper")
    parser.add_argument("--target-class-id", type=int, default=0)
    parser.add_argument("--img-size", type=int, default=640)
    parser.add_argument(
        "--multi-res-sizes",
        type=_parse_csv_ints,
        default=None,
        help="comma-separated training resolutions (multiples of 32 in [320, 1024])",
    )
    parser.add_argument("--patch-resolution", type=int, default=256)

    parser.add_argument("--steps", type=int, default=500)
    parser.add_argument("--raw-refine-steps", type=int, default=400)
    parser.add_argument("--batch-size", type=int, default=6)
    parser.add_argument("--lr", type=float, default=0.08)
    parser.add_argument("--raw-refine-lr", type=float, default=0.025)
    parser.add_argument(
        "--keep-raw-refine",
        action="store_true",
        help="keep the raw-refine patch even when its validation score is worse",
    )
    parser.add_argument("--weight-decay", type=float, default=0.015)
    parser.add_argument("--min-lr-ratio", type=float, default=0.04)
    parser.add_argument("--warmup-steps", type=int, default=25)
    parser.add_argument("--ema-decay", type=float, default=0.985)

    parser.add_argument("--attack-weight", type=float, default=1.0)
    parser.add_argument("--tv-weight", type=float, default=0.22)
    parser.add_argument("--tv-ceiling", type=float, default=0.055)
    parser.add_argument("--nps-weight", type=float, default=0.06)
    parser.add_argument("--nps-ceiling", type=float, default=0.03)
    parser.add_argument("--gamut-weight", type=float, default=0.08)
    parser.add_argument("--ink-budget", type=float, default=None)
    parser.add_argument("--ink-budget-weight", type=float, default=None)
    parser.add_argument("--ink-metric", choices=("cmyk", "luma"), default="cmyk")

    parser.add_argument("--lse-beta", type=float, default=8.0)
    parser.add_argument("--topk-anchors", type=int, default=32)
    parser.add_argument("--fni-margin", type=float, default=0.05)
    parser.add_argument("--fni-vanish-hinge-thresh", type=float, default=0.10)
    parser.add_argument("--lambda-xcls", type=float, default=0.0)
    parser.add_argument("--xcls-margin", type=float, default=0.05)
    parser.add_argument(
        "--xcls-include-novel-person",
        action="store_true",
        help="also price person-class boxes on the board that miss the GT person",
    )
    parser.add_argument(
        "--xcls-cov-weight",
        type=float,
        default=0.0,
        help="weight of the mean low-band board excess added to the cross-class term",
    )
    parser.add_argument(
        "--xcls-person-exempt-iou",
        type=float,
        default=None,
        help="GT IoU from which a person anchor is exempt from the cross-class hinge; "
        "unset follows the person term's own matching rule",
    )
    parser.add_argument("--xcls-cov-margin", type=float, default=0.10)
    parser.add_argument(
        "--lambda-new",
        type=float,
        default=0.0,
        help="weight of the clean-relative whole-frame novelty term; 0 leaves the loss unchanged",
    )
    parser.add_argument(
        "--new-margin",
        type=float,
        default=0.15,
        help="clean-frame class score the novelty term requires the patch to beat",
    )
    parser.add_argument(
        "--guard-size-power",
        type=float,
        default=0.0,
        help="power p of the per-sample guard weight (board max / sampled side)^p, mean 1 over "
        "the batch, applied to the cross-class and novelty terms; 0 leaves the loss unchanged",
    )
    parser.add_argument(
        "--guard-size-knee-cm",
        type=float,
        default=None,
        help="printed side in cm at or above which the guard weight is exactly 1; below it the "
        "weight is (knee / side)^p with no batch-mean normalisation",
    )
    parser.add_argument("--pre-nms-iou-thresh", type=float, default=0.10)
    parser.add_argument("--no-vanish-loss", action="store_true")
    parser.add_argument("--no-pre-nms-vanish", action="store_true")
    parser.add_argument("--fni-arm-occlude-prob", type=float, default=0.35)
    parser.add_argument(
        "--fni-mode", choices=("poster_handheld", "v5", "v4", "v1"), default="poster_handheld"
    )
    parser.add_argument(
        "--fpi-mode", choices=("poster_wall", "cloth_v2", "cloth_v1"), default="poster_wall"
    )
    parser.add_argument("--poster-bow-cm", type=float, default=1.8)
    parser.add_argument("--poster-tilt-deg", type=float, default=8.0)
    parser.add_argument("--fpi-size-min-cm", type=float, default=None)
    parser.add_argument("--fpi-size-max-cm", type=float, default=None)
    parser.add_argument("--decoy-class-id", type=int, default=None)
    parser.add_argument("--decoy-weight", type=float, default=0.0)
    parser.add_argument("--fpi-topk", type=int, default=8)
    parser.add_argument("--fpi-class-margin", type=float, default=0.12)

    parser.add_argument("--hard-photo-mining-frac", type=float, default=0.45)
    parser.add_argument("--aux-loss-boost", type=float, default=1.25)
    parser.add_argument("--worst-model-weight", type=float, default=0.35)
    parser.add_argument("--core-models", type=int, default=2)
    parser.add_argument("--aux-models-per-step", type=int, default=2)
    parser.add_argument(
        "--normalize-model-grads",
        action="store_true",
        help="normalise each active detector's frame gradient to unit norm before combining, so "
        "no single model's gradient magnitude drowns the others",
    )
    parser.add_argument(
        "--pcgrad",
        action="store_true",
        help="project each model gradient away from conflicting model gradients before combining",
    )
    parser.add_argument(
        "--surrogate-shake-std",
        type=float,
        default=0.0,
        help="T-SEA model-level feature shake std entering each detection head; 0 is off",
    )
    parser.add_argument(
        "--patch-noise-std",
        type=float,
        default=0.0,
        help="Gaussian noise std added to the rendered patch before compositing; 0 is off",
    )
    parser.add_argument(
        "--fni-logit-loss-weight",
        type=float,
        default=0.0,
        help="weight of the logit-space softplus margin term; keeps a strong gradient on hard "
        "small-patch person anchors; 0 leaves the loss unchanged",
    )
    parser.add_argument(
        "--fni-pure-logit",
        action="store_true",
        help="replace the probability-hinge FNI loss with the pure logit softplus margin",
    )
    parser.add_argument(
        "--fni-hybrid-loss",
        action="store_true",
        help="combine pre-NMS quadratic vanishing loss with the logit softplus margin",
    )
    parser.add_argument(
        "--fni-feat-disrupt-weight",
        type=float,
        default=0.0,
        help="weight of the P3/P4/P5 neck feature disruption term inside the GT box; 0 is off",
    )
    parser.add_argument(
        "--feat-disrupt-anneal",
        action="store_true",
        help="cosine-anneal feature disruption weight from 1x to 0.25x over the stage",
    )
    parser.add_argument(
        "--fni-box-iou-weight",
        type=float,
        default=0.0,
        help="weight of the differentiable GT box/IoU disruption term; 0 is off",
    )
    parser.add_argument(
        "--size-curriculum-frac",
        type=float,
        default=0.0,
        help="fraction of steps over which the size range widens from the large end",
    )
    parser.add_argument(
        "--attack-size-power",
        type=float,
        default=0.0,
        help="power p of the per-sample inverse-size attack weight (ref / size)^p, mean 1 over "
        "the batch; 0 leaves the attack loss unchanged",
    )
    parser.add_argument(
        "--distance-zoom-min",
        type=float,
        default=1.0,
        help="smallest far-distance zoom-out scale; 1.0 disables the zoom EoT",
    )
    parser.add_argument(
        "--distance-zoom-prob",
        type=float,
        default=0.5,
        help="probability that a training batch is zoomed out into the far-distance regime",
    )
    parser.add_argument("--distance-zoom-antialias", action="store_true")
    parser.add_argument("--blur-eot-prob", type=float, default=0.0)
    parser.add_argument("--blur-eot-max-sigma", type=float, default=2.2)
    parser.add_argument("--blur-eot-max-motion-len", type=float, default=11.0)
    parser.add_argument("--discolor-eot-prob", type=float, default=0.0)
    parser.add_argument("--shadow-eot-prob", type=float, default=0.0)
    parser.add_argument("--patch-cutout-prob", type=float, default=0.0)
    parser.add_argument(
        "--eot-curriculum-frac",
        type=float,
        default=0.0,
        help="fraction of stage-1 steps over which EoT probabilities and blur sizes ramp in",
    )
    parser.add_argument(
        "--eot-clean-anchor-frac",
        type=float,
        default=0.0,
        help="fraction of each training batch kept untouched by frame-level EoT and distance zoom",
    )
    parser.add_argument("--fni-v5-mix-prob", type=float, default=0.0)
    parser.add_argument("--val-multi-size", action="store_true")
    parser.add_argument(
        "--pyramid-include-8px",
        action="store_true",
        help="add an 8x8 ultra-low-frequency octave to the pyramid for small/far runs",
    )
    parser.add_argument(
        "--pyramid-include-4px",
        action="store_true",
        help="add 4x4 and 8x8 ultra-low-frequency octaves to the pyramid",
    )
    parser.add_argument(
        "--param-style",
        choices=("pyramid", "ms_pixel", "raw"),
        default="pyramid",
        help="patch parameterization: logit octaves, clamped pixel octaves, or raw pixels",
    )
    parser.add_argument(
        "--adam-beta1",
        type=float,
        default=0.9,
        help="Adam beta1; 0.5 keeps adversarial updates responsive to the last few batches",
    )
    parser.add_argument(
        "--grad-clip-norm",
        type=float,
        default=2.5,
        help="global gradient-norm clip applied to the patch parameters each step",
    )
    parser.add_argument(
        "--focal-hard-power",
        type=float,
        default=0.0,
        help="power of the per-sample focal attack weight (failure + 0.08)^p, mean 1 over the "
        "batch, so still-failing examples keep most of the gradient; 0 leaves the loss unchanged",
    )
    parser.add_argument(
        "--fpi-spatial-seed-bias",
        type=float,
        default=0.0,
        help="adds a bias to the detached target probability when ranking on-patch FPI anchors "
        "plus a bounded logit cold-start term, so small or far posters lift from the first step",
    )
    parser.add_argument(
        "--clean-cache",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="reuse the per-(model, image, flip) clean detector pass across steps",
    )

    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--split-seed", type=int, default=202612)
    parser.add_argument(
        "--init-mode", choices=("white_noise", "pyramid_random"), default="white_noise"
    )
    parser.add_argument("--init-patch", type=Path, default=None)
    parser.add_argument("--jpeg-prob", type=float, default=0.5)
    parser.add_argument("--exposure-jitter-min", type=float, default=0.86)
    parser.add_argument("--exposure-jitter-max", type=float, default=1.16)
    parser.add_argument("--color-jitter", type=float, default=0.06)
    parser.add_argument("--scale-jitter-min", type=float, default=0.90)
    parser.add_argument("--scale-jitter-max", type=float, default=1.10)
    parser.add_argument("--hflip-prob", type=float, default=0.5)
    parser.add_argument("--keep-shirt-logo", action="store_true")
    parser.add_argument("--deterministic-composites", action="store_true")
    parser.add_argument("--no-bf16", action="store_true")
    parser.add_argument("--log-every", type=int, default=100)
    return parser
