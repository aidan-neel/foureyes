"""Phase 1 ConvNeXt-Tiny ablation (A0..A4) proving motion data + YOLO11n + Forensics lift."""

from __future__ import annotations

import json
import logging
from pathlib import Path

import torch

from scripts.defense_v11_eval_dev import eval_dev_bundle, format_dev_summary_row
from yolo_patch_forge.defense.detectors.segnet_v3 import (
    ScoreRule,
    V3DetectorEngine,
    V3InferenceConfig,
    load_v3_checkpoint,
)
from yolo_patch_forge.defense.v11_train import V11TrainConfig, train_v11_run

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

V6_TINY_INIT = Path("runs/defense_v6/soups/r11c_soup_a50.pt")
EXTRA_INDEX = ",".join(
    [
        "runs/defense_v3/cache/photoreal_real_index.jsonl",
        "runs/defense_v4/cache/v4_train/index.jsonl",
        "runs/defense_v4/cache/v4_train_hard_phys/index.jsonl",
        "runs/defense_v5/cache/v5_train_webcam/index.jsonl",
        "runs/defense_v11/cache/v11_train_motion/index.jsonl",
    ]
)
OUT_ROOT = Path("runs/defense_v11/phase1_ablation")


def main() -> None:
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    results: dict[str, dict] = {}
    score_rule = ScoreRule(kind="pool12")

    # A0: Frozen v6 ConvNeXt-Tiny baseline (before v11 motion data / YOLO11n / SafeForensics)
    print("\n=== Evaluating A0: frozen v6 r11c_soup_a50 (ConvNeXt-Tiny) ===", flush=True)
    a0_model = load_v3_checkpoint(V6_TINY_INIT, "cuda")
    a0_eng = V3DetectorEngine(
        V3InferenceConfig(score_rule=score_rule), device="cuda", models=(a0_model,)
    )
    results["A0_v6_ref_tiny"] = eval_dev_bundle("A0_v6_ref_tiny", a0_eng)
    print(format_dev_summary_row(results["A0_v6_ref_tiny"]), flush=True)
    del a0_eng, a0_model
    torch.cuda.empty_cache()

    arms = [
        ("A1_v11data_rgb", False, False, 0),
        ("A2_v11data_for", False, True, 250),
        ("A3_v11data_yolo", True, False, 250),
        ("A4_v11data_yolo_for", True, True, 250),
    ]
    for name, use_yolo, use_for, warmup in arms:
        print(f"\n=== Training {name} (yolo={use_yolo}, for={use_for}) ===", flush=True)
        cfg = V11TrainConfig(
            name=name,
            arch="convnext_tiny_fpn",
            use_v11_yolo=use_yolo,
            use_v11_forensics=use_for,
            init_rgb_from=V6_TINY_INIT,
            epochs=2,
            samples_per_epoch=4096,
            micro_batch_size=2,
            grad_accum_steps=4,
            warmup_evidence_steps=warmup,
            full_frame_prob=0.80,
            full_frame_sizes=(512, 576, 640),
            backbone_lr=2e-5,
            decoder_lr=1e-4,
            evidence_lr=4e-4,
            ema_decay=0.996,
            v11_motion_start_share=0.28,
            v11_motion_end_share=0.36,
            extra_train_index=EXTRA_INDEX,
            seed=1101,
        )
        run_dir = OUT_ROOT / name
        ckpt = train_v11_run(cfg, run_dir, device="cuda", save_epoch_emas=True)
        eng = V3DetectorEngine(
            V3InferenceConfig(checkpoints=(ckpt,), score_rule=score_rule), device="cuda"
        )
        results[name] = eval_dev_bundle(name, eng)
        print(format_dev_summary_row(results[name]), flush=True)
        (OUT_ROOT / "ablation_results.json").write_text(json.dumps(results, indent=2))
        del eng
        torch.cuda.empty_cache()

    print("\n=== PHASE 1 ABLATION SUMMARY ===", flush=True)
    for row in results.values():
        print(format_dev_summary_row(row), flush=True)


if __name__ == "__main__":
    main()
