"""CLI runner for Dust II 3D G-buffer baking and hillclimb patch training."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from yolo_patch_forge.attacks.dust2_gbuffer_trainer import (
    Dust2GBufferTrainConfig,
    train_dust2_gbuffer_patch,
)
from yolo_patch_forge.config import ForgeSettings
from yolo_patch_forge.sim3d.dust2_gbuffer import (
    DEFAULT_TRAIN_VIEWPOINTS,
    EXTENDED_TRAIN_VIEWPOINTS,
    FAR_RANGE_TRAIN_VIEWPOINTS,
    Dust2GBufferEoT,
    bake_dust2_gbuffer_bank,
)
from yolo_patch_forge.sim3d.dust2_poster_gbuffer import bake_poster_gbuffer_bank


def main() -> int:
    parser = argparse.ArgumentParser(description="Bake 3D Dust II G-buffers & train FNI patch")
    parser.add_argument("--name", type=str, default="dust2_round1")
    parser.add_argument("--cache-dir", type=Path, default=Path("runs/dust2_gbuffer_cache"))
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument(
        "--models",
        nargs="+",
        default=[
            "yolo11n.pt",
            "yolov8n.pt",
            "yolo11s.pt",
            "yolov8s.pt",
            "yolov8m.pt",
            "yolo11l.pt",
        ],
    )
    parser.add_argument("--steps", type=int, default=600)
    parser.add_argument("--raw-refine-steps", type=int, default=600)
    parser.add_argument("--raw-refine-lr", type=float, default=0.025)
    parser.add_argument("--batch-size", type=int, default=12)
    parser.add_argument("--lr", type=float, default=0.08)
    parser.add_argument("--weight-decay", type=float, default=0.015)
    parser.add_argument("--tv-weight", type=float, default=0.16)
    parser.add_argument("--tv-ceiling", type=float, default=None)
    parser.add_argument("--nps-weight", type=float, default=0.04)
    parser.add_argument("--nps-ceiling", type=float, default=None)
    parser.add_argument("--gamut-weight", type=float, default=0.08)
    parser.add_argument("--lse-beta", type=float, default=8.0)
    parser.add_argument("--topk", type=int, default=32)
    parser.add_argument("--fni-margin", type=float, default=0.0)
    parser.add_argument("--decoy-class-id", type=int, default=None)
    parser.add_argument("--decoy-weight", type=float, default=0.0)
    parser.add_argument("--worst-model-weight", type=float, default=0.0)
    parser.add_argument("--patch-resolution", type=int, default=256)
    parser.add_argument("--spp", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--init-patch", type=str, default=None)
    parser.add_argument("--scale-crop-min", type=float, default=0.88)
    parser.add_argument("--scale-out-min", type=float, default=0.82)
    parser.add_argument("--far-blur-max", type=float, default=0.0)
    parser.add_argument("--uv-shift", type=float, default=0.012)
    parser.add_argument("--sensor-noise", type=float, default=0.008)
    parser.add_argument("--hflip-prob", type=float, default=0.0)
    parser.add_argument("--hard-view-frac", type=float, default=0.5)
    parser.add_argument("--aux-loss-boost", type=float, default=1.25)
    parser.add_argument("--extended-views", action="store_true")
    parser.add_argument("--far-range-views", action="store_true")
    parser.add_argument("--no-adaptive-agents", action="store_true")
    parser.add_argument("--log-every", type=int, default=100)
    parser.add_argument("--objective", choices=("fni", "fpi"), default="fni")
    parser.add_argument("--target-class-id", type=int, default=0)
    parser.add_argument("--physical-side-cm", type=float, default=34.0)
    parser.add_argument("--fpi-topk", type=int, default=8)
    parser.add_argument("--fpi-class-margin", type=float, default=0.1)
    parser.add_argument("--core-models", type=int, default=2)
    parser.add_argument("--aux-models-per-step", type=int, default=2)
    args = parser.parse_args()

    if "yolo11m.pt" in args.models:
        raise ValueError("yolo11m.pt is strictly held out for unseen transfer evaluation!")

    settings = ForgeSettings()
    if args.far_range_views:
        vps = FAR_RANGE_TRAIN_VIEWPOINTS
    elif args.extended_views:
        vps = EXTENDED_TRAIN_VIEWPOINTS
    else:
        vps = DEFAULT_TRAIN_VIEWPOINTS
    bake = bake_poster_gbuffer_bank if args.objective == "fpi" else bake_dust2_gbuffer_bank
    views = bake(args.cache_dir, viewpoints=vps, spp=args.spp, device=settings.device)
    eot = Dust2GBufferEoT(
        uv_shift_max=args.uv_shift,
        hflip_prob=args.hflip_prob,
        scale_crop_range=(args.scale_crop_min, 1.0),
        scale_out_range=(args.scale_out_min, 1.0),
        far_blur_sigma_max=args.far_blur_max,
        sensor_noise_std=args.sensor_noise,
    )
    cfg = Dust2GBufferTrainConfig(
        name=args.name,
        objective=args.objective,
        target_class_id=args.target_class_id,
        physical_side_cm=args.physical_side_cm,
        fpi_topk=args.fpi_topk,
        fpi_class_margin=args.fpi_class_margin,
        core_models_count=args.core_models,
        aux_models_per_step=args.aux_models_per_step,
        models=tuple(args.models),
        steps=args.steps,
        raw_refine_steps=args.raw_refine_steps,
        raw_refine_lr=args.raw_refine_lr,
        batch_size=args.batch_size,
        patch_resolution=args.patch_resolution,
        init_patch_path=args.init_patch,
        lr=args.lr,
        weight_decay=args.weight_decay,
        tv_weight=args.tv_weight,
        tv_ceiling=args.tv_ceiling,
        nps_weight=args.nps_weight,
        nps_ceiling=args.nps_ceiling,
        gamut_weight=args.gamut_weight,
        lse_beta=args.lse_beta,
        topk_anchors=args.topk,
        fni_margin=args.fni_margin,
        decoy_class_id=args.decoy_class_id,
        decoy_weight=args.decoy_weight,
        adaptive_agent_sampling=not args.no_adaptive_agents,
        hard_view_mining_frac=args.hard_view_frac,
        aux_loss_boost=args.aux_loss_boost,
        worst_model_weight=args.worst_model_weight,
        seed=args.seed,
        eot=eot,
    )
    train_dust2_gbuffer_patch(cfg, views, args.out_dir, settings, log_every=args.log_every)

    return 0


if __name__ == "__main__":
    sys.exit(main())
