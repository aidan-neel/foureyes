"""Train photorealistic COCO cloth-drape adversarial patches for FNI or FPI."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from yolo_patch_forge.config import ForgeSettings
from yolo_patch_forge.photoreal.coco_photos import (
    build_or_load_splits,
    prepare_fni_photo,
    prepare_fpi_photo,
)
from yolo_patch_forge.photoreal.config import (
    DEFAULT_POSTER_SIDE_CM,
    DEFAULT_TRAIN_MODELS,
    CompositeConfig,
    DrapeKind,
    PhotorealTrainConfig,
    PhotoSplitConfig,
)
from yolo_patch_forge.photoreal.drape_render import load_drape_bank
from yolo_patch_forge.photoreal.eligibility import require_fni_handheld_eligible
from yolo_patch_forge.photoreal.trainer import PreparedPhoto, train_photoreal_patch


def _build_parser() -> argparse.ArgumentParser:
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
        "--fni-feat-disrupt-weight",
        type=float,
        default=0.0,
        help="weight of the P3/P4/P5 neck feature disruption term inside the GT box; 0 is off",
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
    parser.add_argument("--fni-v5-mix-prob", type=float, default=0.0)
    parser.add_argument("--val-multi-size", action="store_true")
    parser.add_argument(
        "--pyramid-include-8px",
        action="store_true",
        help="add an 8x8 ultra-low-frequency octave to the pyramid for small/far runs",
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


def _training_models(args: argparse.Namespace) -> tuple[str, ...]:
    """Core `--models` plus optional `--aux-models`, validated against the held-out detector."""
    return tuple([*args.models, *(args.aux_models or ())])


def _prepare_photos(args: argparse.Namespace) -> tuple[list[PreparedPhoto], list[PreparedPhoto]]:
    split_cfg = PhotoSplitConfig(
        coco_dir=args.coco_dir,
        split_path=args.split_path,
        seed=args.split_seed,
    )
    manifest = build_or_load_splits(split_cfg, rebuild=args.rebuild_splits)
    train: list[PreparedPhoto]
    val: list[PreparedPhoto]
    if args.objective == "fni":
        uses_poster = args.fni_mode == "poster_handheld" and args.fni_v5_mix_prob < 1.0
        mixed_poster = args.fni_mode != "poster_handheld" and 0.0 < args.fni_v5_mix_prob < 1.0
        if uses_poster or mixed_poster:
            require_fni_handheld_eligible(manifest.fni_train, "train")
            require_fni_handheld_eligible(manifest.fni_val, "val")
        train = [
            prepare_fni_photo(
                rec,
                args.coco_dir,
                args.img_size,
                remove_shirt_logo=not args.keep_shirt_logo,
            )
            for rec in manifest.fni_train
        ]
        val = [
            prepare_fni_photo(
                rec,
                args.coco_dir,
                args.img_size,
                remove_shirt_logo=not args.keep_shirt_logo,
            )
            for rec in manifest.fni_val
        ]
        return train, val

    train = [prepare_fpi_photo(rec, args.coco_dir, args.img_size) for rec in manifest.fpi_train]
    val = [prepare_fpi_photo(rec, args.coco_dir, args.img_size) for rec in manifest.fpi_val]
    return train, val


def _physical_size_cm(args: argparse.Namespace) -> tuple[float, float, float]:
    width = args.physical_width_cm or args.physical_side_cm
    height = args.physical_height_cm or args.physical_side_cm
    return max(width, height), width, height


def main() -> int:
    args = _build_parser().parse_args()
    train_photos, val_photos = _prepare_photos(args)
    kinds: set[DrapeKind] = (
        {"torso"}
        if args.objective == "fni"
        else {"hanging_pins_2", "hanging_pins_3", "rail_drape", "table_edge"}
    )
    drapes = load_drape_bank(args.drapes_dir, kinds)
    if not drapes:
        raise FileNotFoundError(f"No matching baked drapes found in {args.drapes_dir}")

    settings = ForgeSettings()
    updates: dict[str, object] = {}
    if args.device is not None:
        updates["device"] = args.device
    if args.weights_dir is not None:
        updates["weights_dir"] = args.weights_dir
    if updates:
        settings = settings.model_copy(update=updates)

    if (args.fpi_size_min_cm is None) != (args.fpi_size_max_cm is None):
        raise ValueError("--fpi-size-min-cm and --fpi-size-max-cm must be passed together")
    fpi_size_range = (
        None if args.fpi_size_min_cm is None else (args.fpi_size_min_cm, args.fpi_size_max_cm)
    )
    if (args.board_side_cm_min is None) != (args.board_side_cm_max is None):
        raise ValueError("--board-side-cm-min and --board-side-cm-max must be passed together")
    board_side_range = (
        None if args.board_side_cm_min is None else (args.board_side_cm_min, args.board_side_cm_max)
    )
    side_cm, width_cm, height_cm = _physical_size_cm(args)
    composite = CompositeConfig(
        deterministic=args.deterministic_composites,
        jpeg_prob=args.jpeg_prob,
        exposure_jitter_range=(args.exposure_jitter_min, args.exposure_jitter_max),
        color_jitter=args.color_jitter,
        scale_jitter_range=(args.scale_jitter_min, args.scale_jitter_max),
        hflip_prob=args.hflip_prob,
        remove_shirt_logo=not args.keep_shirt_logo,
        media=args.media,
        fni_physical_side_cm=side_cm,
        fpi_physical_side_cm=side_cm,
        fpi_size_range_cm=fpi_size_range,
        fni_synthetic_arm_occlude_prob=args.fni_arm_occlude_prob,
        fni_mode=args.fni_mode,
        fpi_mode=args.fpi_mode,
        poster_bow_cm=args.poster_bow_cm,
        poster_tilt_deg=args.poster_tilt_deg,
    )
    ink_budget_weight = args.ink_budget_weight
    if ink_budget_weight is None:
        ink_budget_weight = 12.0 if args.ink_budget is not None else 0.0
    cfg = PhotorealTrainConfig(
        name=args.name or f"photoreal_{args.objective}",
        objective=args.objective,
        media=args.media,
        physical_side_cm=side_cm,
        physical_width_cm=width_cm,
        physical_height_cm=height_cm,
        board_side_cm_range=board_side_range,
        models=_training_models(args),
        core_models_count=args.core_models,
        aux_models_per_step=args.aux_models_per_step,
        target_class_id=args.target_class_id,
        img_size=args.img_size,
        patch_resolution=args.patch_resolution,
        steps=args.steps,
        raw_refine_steps=args.raw_refine_steps,
        batch_size=args.batch_size,
        lr=args.lr,
        raw_refine_lr=args.raw_refine_lr,
        keep_raw_refine=args.keep_raw_refine,
        weight_decay=args.weight_decay,
        adam_beta1=args.adam_beta1,
        min_lr_ratio=args.min_lr_ratio,
        warmup_steps=args.warmup_steps,
        ema_decay=args.ema_decay,
        attack_weight=args.attack_weight,
        tv_weight=args.tv_weight,
        tv_ceiling=args.tv_ceiling,
        nps_weight=args.nps_weight,
        nps_ceiling=args.nps_ceiling,
        gamut_weight=args.gamut_weight,
        init_mode=args.init_mode,
        ink_budget=args.ink_budget,
        ink_budget_weight=ink_budget_weight,
        ink_metric=args.ink_metric,
        lse_beta=args.lse_beta,
        topk_anchors=args.topk_anchors,
        fni_margin=args.fni_margin,
        fni_use_vanish_loss=not args.no_vanish_loss,
        fni_use_pre_nms_vanish=not args.no_pre_nms_vanish,
        fni_vanish_hinge_thresh=args.fni_vanish_hinge_thresh,
        fni_pre_nms_iou_thresh=args.pre_nms_iou_thresh,
        lambda_xcls=args.lambda_xcls,
        xcls_margin=args.xcls_margin,
        xcls_include_novel_person=args.xcls_include_novel_person,
        xcls_person_exempt_iou=args.xcls_person_exempt_iou,
        xcls_cov_weight=args.xcls_cov_weight,
        xcls_cov_margin=args.xcls_cov_margin,
        lambda_new=args.lambda_new,
        new_margin=args.new_margin,
        guard_size_power=args.guard_size_power,
        guard_size_knee_cm=args.guard_size_knee_cm,
        fni_synthetic_arm_occlude_prob=args.fni_arm_occlude_prob,
        fpi_size_range_cm=fpi_size_range,
        decoy_class_id=args.decoy_class_id,
        decoy_weight=args.decoy_weight,
        fpi_topk=args.fpi_topk,
        fpi_class_margin=args.fpi_class_margin,
        hard_photo_mining_frac=args.hard_photo_mining_frac,
        focal_hard_power=args.focal_hard_power,
        aux_loss_boost=args.aux_loss_boost,
        worst_model_weight=args.worst_model_weight,
        normalize_model_grads=args.normalize_model_grads,
        grad_clip_norm=args.grad_clip_norm,
        fni_logit_loss_weight=args.fni_logit_loss_weight,
        fni_pure_logit=args.fni_pure_logit,
        fni_feat_disrupt_weight=args.fni_feat_disrupt_weight,
        fni_box_iou_weight=args.fni_box_iou_weight,
        size_curriculum_frac=args.size_curriculum_frac,
        attack_size_power=args.attack_size_power,
        distance_zoom_min=args.distance_zoom_min,
        distance_zoom_prob=args.distance_zoom_prob,
        distance_zoom_antialias=args.distance_zoom_antialias,
        blur_eot_prob=args.blur_eot_prob,
        blur_eot_max_sigma=args.blur_eot_max_sigma,
        blur_eot_max_motion_len=args.blur_eot_max_motion_len,
        discolor_eot_prob=args.discolor_eot_prob,
        shadow_eot_prob=args.shadow_eot_prob,
        patch_cutout_prob=args.patch_cutout_prob,
        fni_v5_mix_prob=args.fni_v5_mix_prob,
        val_multi_size=args.val_multi_size,
        pyramid_include_8px=args.pyramid_include_8px,
        param_style=args.param_style,
        fpi_spatial_seed_bias=args.fpi_spatial_seed_bias,
        clean_cache_enabled=args.clean_cache,
        use_bf16=not args.no_bf16,
        seed=args.seed,
        composite=composite,
    )
    train_photoreal_patch(
        cfg,
        train_photos,
        val_photos,
        drapes,
        args.out_dir,
        settings,
        init_patch_path=args.init_patch,
        log_every=args.log_every,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
