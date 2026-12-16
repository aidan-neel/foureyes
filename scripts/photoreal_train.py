"""Train photorealistic COCO cloth-drape adversarial patches for FNI or FPI."""

from __future__ import annotations

import argparse
import sys

from yolo_patch_forge.config import ForgeSettings
from yolo_patch_forge.photoreal.coco_photos import (
    build_or_load_splits,
    prepare_fni_photo,
    prepare_fpi_photo,
)
from yolo_patch_forge.photoreal.config import (
    CompositeConfig,
    DrapeKind,
    PhotorealTrainConfig,
    PhotoSplitConfig,
)
from yolo_patch_forge.photoreal.drape_render import load_drape_bank
from yolo_patch_forge.photoreal.eligibility import require_fni_handheld_eligible
from yolo_patch_forge.photoreal.train_cli_args import build_parser as _build_parser
from yolo_patch_forge.photoreal.trainer import PreparedPhoto, train_photoreal_patch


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
        multi_res_sizes=args.multi_res_sizes,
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
        pcgrad=args.pcgrad,
        surrogate_shake_std=args.surrogate_shake_std,
        patch_noise_std=args.patch_noise_std,
        grad_clip_norm=args.grad_clip_norm,
        fni_logit_loss_weight=args.fni_logit_loss_weight,
        fni_pure_logit=args.fni_pure_logit,
        fni_hybrid_loss=args.fni_hybrid_loss,
        fni_feat_disrupt_weight=args.fni_feat_disrupt_weight,
        feat_disrupt_anneal=args.feat_disrupt_anneal,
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
        eot_curriculum_frac=args.eot_curriculum_frac,
        eot_clean_anchor_frac=args.eot_clean_anchor_frac,
        fni_v5_mix_prob=args.fni_v5_mix_prob,
        val_multi_size=args.val_multi_size,
        pyramid_include_8px=args.pyramid_include_8px,
        pyramid_include_4px=args.pyramid_include_4px,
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
