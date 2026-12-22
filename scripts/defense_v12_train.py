"""Defense v12 short physically-rebalanced continuation from v11 (ConvNeXt-S + SwinV2-T)."""

from __future__ import annotations

import logging
from pathlib import Path

import torch

from yolo_patch_forge.defense.v3_losses import V3LossConfig
from yolo_patch_forge.defense.v11_losses import V11LossConfig
from yolo_patch_forge.defense.v11_train import V11TrainConfig, train_v11_run

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

V11_CONVNEXT_INIT = Path("runs/defense_v11/soups/convnext_e6_a100.pt")
V11_SWIN_INIT = Path("runs/defense_v11/soups/swin_e4_a100.pt")
EXTRA_INDEX = ",".join(
    [
        "runs/defense_v3/cache/photoreal_real_index.jsonl",
        "runs/defense_v4/cache/v4_train/index.jsonl",
        "runs/defense_v4/cache/v4_train_hard_phys/index.jsonl",
        "runs/defense_v5/cache/v5_train_webcam/index.jsonl",
        "runs/defense_v11/cache/v11_train_motion/index.jsonl",
    ]
)
OUT_ROOT = Path("runs/defense_v12/train_runs")


def main() -> None:
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    loss_cfg = V11LossConfig(
        base=V3LossConfig(
            pos_weight=3.0,
            dice_weight=0.8,
            hard_neg_weight=0.25,
            hard_neg_topk=512,
            image_weight=0.20,
            image_pool_sizes=(8, 16),
            tiny_image_weight=1.25,
        ),
        rgb_aux_weight=0.50,
        yolo_aux_weight=0.25,
        forensic_aux_weight=0.10,
        rank_weight=0.10,
        rank_margin=2.0,
    )
    runs = [
        ("r15a_convnext_s_v12", "convnext_small_fpn", V11_CONVNEXT_INIT, 3e-6, 1201),
        ("r15b_swinv2_t_v12", "swinv2_t_fpn", V11_SWIN_INIT, 4e-6, 1202),
    ]
    for name, arch, init_p, bb_lr, seed in runs:
        print(f"\n=== Defense v12 Continuation: {name} (init={init_p.name}) ===", flush=True)
        cfg = V11TrainConfig(
            name=name,
            arch=arch,  # type: ignore[arg-type]
            use_v11_yolo=True,
            use_v11_forensics=True,
            neg_residual_scale=0.25,
            init_full_from=init_p,
            epochs=2,
            samples_per_epoch=4096,
            micro_batch_size=2,
            grad_accum_steps=4,
            warmup_evidence_steps=0,
            crop_size=448,
            full_frame_prob=0.65,
            full_frame_sizes=(512, 576, 640, 640),
            zoom=(0.75, 1.45),
            photometric=0.18,
            backbone_lr=bb_lr,
            decoder_lr=2e-5,
            evidence_lr=5e-5,
            ema_decay=0.995,
            loss=loss_cfg,
            photoreal_real_pos_share=0.08,
            photoreal_real_neg_share=0.08,
            photoreal_real_v5_frac=0.35,
            v4_train_pos_share=0.09,
            v4_train_neg_share=0.09,
            v5_webcam_pos_share=0.12,
            v5_webcam_neg_share=0.12,
            v11_motion_start_share=0.22,
            v11_motion_end_share=0.22,
            hard_neg_replay_frac=0.15,
            hard_neg_max_repeats=3,
            motion_blur_prob=0.06,
            grayscale_prob=0.06,
            down_up_prob=0.05,
            rgb_lowpass_prob=0.05,
            yolo_drop_prob=0.15,
            forensic_drop_prob=0.15,
            rgb_bypass_prob=0.10,
            tiny_pos_boost=1.6,
            tiny_neg_boost=1.35,
            extra_train_index=EXTRA_INDEX,
            seed=seed,
        )
        train_v11_run(cfg, OUT_ROOT / name, device="cuda", save_epoch_emas=True)
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
