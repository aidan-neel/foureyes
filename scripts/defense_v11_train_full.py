"""Phase 2 full Defense v11 cascade trainer (ConvNeXt-S + SwinV2-T + winning v11 evidence heads)."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import torch

from scripts.defense_v11_eval_dev import eval_dev_bundle, format_dev_summary_row
from yolo_patch_forge.defense.detectors.segnet_v3 import (
    ScoreRule,
    V3DetectorEngine,
    V3InferenceConfig,
)
from yolo_patch_forge.defense.v11_train import V11TrainConfig, train_v11_run

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

V6_CONVNEXT_INIT = Path("runs/defense_v6/soups/r11a_soup_a50.pt")
V6_SWIN_INIT = Path("runs/defense_v6/soups/r11b_soup_a50.pt")
EXTRA_INDEX = ",".join(
    [
        "runs/defense_v3/cache/photoreal_real_index.jsonl",
        "runs/defense_v4/cache/v4_train/index.jsonl",
        "runs/defense_v4/cache/v4_train_hard_phys/index.jsonl",
        "runs/defense_v5/cache/v5_train_webcam/index.jsonl",
        "runs/defense_v11/cache/v11_train_motion/index.jsonl",
    ]
)
OUT_ROOT = Path("runs/defense_v11/train_runs")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--use-yolo", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--use-forensics", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--samples-per-epoch", type=int, default=8192)
    parser.add_argument("--warmup-steps", type=int, default=500)
    parser.add_argument("--only", choices=("all", "convnext", "swin"), default="all")
    parser.add_argument("--tag", type=str, default="v11")
    args = parser.parse_args()

    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    runs = []
    if args.only in ("all", "convnext"):
        runs.append((f"r14a_convnext_s_{args.tag}", "convnext_small_fpn", V6_CONVNEXT_INIT, 1101))
    if args.only in ("all", "swin"):
        runs.append((f"r14b_swinv2_t_{args.tag}", "swinv2_t_fpn", V6_SWIN_INIT, 1102))

    summary: dict[str, dict] = {}
    for name, arch, init_p, seed in runs:
        print(
            f"\n=== Training {name} (arch={arch}, yolo={args.use_yolo}, "
            f"for={args.use_forensics}) ===",
            flush=True,
        )
        cfg = V11TrainConfig(
            name=name,
            arch=arch,  # type: ignore[arg-type]
            use_v11_yolo=args.use_yolo,
            use_v11_forensics=args.use_forensics,
            init_rgb_from=init_p,
            epochs=args.epochs,
            samples_per_epoch=args.samples_per_epoch,
            micro_batch_size=2,
            grad_accum_steps=4,
            warmup_evidence_steps=args.warmup_steps if (args.use_yolo or args.use_forensics) else 0,
            full_frame_prob=0.80,
            full_frame_sizes=(512, 576, 640),
            backbone_lr=1.5e-5,
            decoder_lr=8e-5,
            evidence_lr=3e-4,
            ema_decay=0.998,
            photoreal_real_pos_share=0.07,
            photoreal_real_neg_share=0.07,
            v4_train_pos_share=0.07,
            v4_train_neg_share=0.07,
            v5_webcam_pos_share=0.08,
            v5_webcam_neg_share=0.08,
            v11_motion_start_share=0.22,
            v11_motion_end_share=0.32,
            extra_train_index=EXTRA_INDEX,
            seed=seed,
        )
        ckpt = train_v11_run(cfg, OUT_ROOT / name, device="cuda", save_epoch_emas=True)
        eng = V3DetectorEngine(
            V3InferenceConfig(checkpoints=(ckpt,), score_rule=ScoreRule(kind="pool12")),
            device="cuda",
        )
        rep = eval_dev_bundle(name, eng)
        print(format_dev_summary_row(rep), flush=True)
        summary[name] = rep
        (OUT_ROOT / f"{name}_dev_summary.json").write_text(json.dumps(rep, indent=2))
        del eng
        torch.cuda.empty_cache()

    (OUT_ROOT / f"summary_{args.tag}.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
