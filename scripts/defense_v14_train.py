"""Defense v14 continuation training from frozen v12 soups (ConvNeXt-S + SwinV2-T)."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import torch
from PIL import ImageFile

from yolo_patch_forge.defense.v3_losses import V3LossConfig
from yolo_patch_forge.defense.v14_losses import V14LossConfig
from yolo_patch_forge.defense.v14_train import V14TrainConfig, train_v14_run

ImageFile.LOAD_TRUNCATED_IMAGES = True
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

V12_CONVNEXT_INIT = Path("runs/defense_v12/soups/v12_c_a85_n25.pt")
V12_SWIN_INIT = Path("runs/defense_v12/soups/v12_s_a85_n25.pt")
MINED_PATH = Path("runs/defense_v14/mined_train_neg_scores.json")
EXTRA_INDEX = ",".join(
    [
        "runs/defense_v3/cache/photoreal_real_index.jsonl",
        "runs/defense_v4/cache/v4_train/index.jsonl",
        "runs/defense_v14/cache/v4_train_hard_phys_filtered.jsonl",
        "runs/defense_v5/cache/v5_train_webcam/index.jsonl",
        "runs/defense_v11/cache/v11_train_motion/index.jsonl",
        "runs/defense_v14/cache/v14_train_phys_twins/index.jsonl",
        "runs/defense_v14/cache/v14_train_tail_neg/index.jsonl",
    ]
)
OUT_ROOT = Path("runs/defense_v14/train_runs")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--arch", choices=("both", "convnext", "swin"), default="both")
    parser.add_argument("--epochs", type=int, default=3)
    args = parser.parse_args()

    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    loss_cfg = V14LossConfig(
        base=V3LossConfig(
            pos_weight=3.0,
            dice_weight=0.8,
            hard_neg_weight=0.25,
            hard_neg_topk=144,
            image_weight=0.20,
            image_pool_sizes=(12,),
            tiny_image_weight=1.25,
        ),
        rgb_aux_weight=0.50,
        yolo_aux_weight=0.25,
        forensic_aux_weight=0.10,
        rank_weight=0.15,
        rank_margin=2.0,
        queue_margin=1.5,
        queue_topk=16,
        neg_tail_weight=0.04,
        neg_tail_offset=2.0,
        neg_tail_delta=6.0,
        teacher_anchor_weight=0.10,
        teacher_anchor_slack=0.50,
    )
    all_runs = [
        ("convnext", "r16a_convnext_s_v14", "convnext_small_fpn", V12_CONVNEXT_INIT, 3e-6, 1401),
        ("swin", "r16b_swinv2_t_v14", "swinv2_t_fpn", V12_SWIN_INIT, 4e-6, 1402),
    ]
    for key, name, arch, init_p, bb_lr, seed in all_runs:
        if args.arch != "both" and args.arch != key:
            continue
        print(f"\n=== Defense v14 Continuation: {name} (init={init_p.name}) ===", flush=True)
        cfg = V14TrainConfig(
            name=name,
            arch=arch,  # type: ignore[arg-type]
            init_full_from=init_p,
            teacher_ckpt=init_p,
            epochs=args.epochs,
            samples_per_epoch=4096,
            micro_batch_size=2,
            grad_accum_steps=4,
            backbone_lr=bb_lr,
            decoder_lr=2e-5,
            evidence_lr=5e-5,
            ema_decay=0.996,
            loss=loss_cfg,
            mined_hardness_path=MINED_PATH if MINED_PATH.is_file() else None,
            extra_train_index=EXTRA_INDEX,
            seed=seed,
        )
        train_v14_run(cfg, OUT_ROOT / name, device="cuda", save_epoch_emas=True)
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
