"""CLI for Defense Haiku bakeoff, distillation training, and BN-folded TorchScript export."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from yolo_patch_forge.defense.detectors.segnet_v3 import (
    PatchSegNetV3,
    load_v3_checkpoint,
    save_v3_checkpoint,
)
from yolo_patch_forge.defense.detectors.v6_haiku import FusedHaikuGuard, fold_bn_eval
from yolo_patch_forge.defense.v3_schema import V3_CACHE_DIR
from yolo_patch_forge.defense.v6_haiku_train import (
    HaikuTrainConfig,
    run_haiku_bakeoff,
    train_haiku,
)


def _export_folded(ckpt: Path, output_dir: Path, input_size: int, device: str) -> dict:
    model = load_v3_checkpoint(ckpt, device)
    if not isinstance(model, PatchSegNetV3):
        raise ValueError("export-folded requires a PatchSegNetV3 checkpoint")
    folded = fold_bn_eval(model)
    assert isinstance(folded, PatchSegNetV3)

    torch.manual_seed(0)
    sample = torch.rand(1, 3, input_size, input_size, device=device)
    with torch.inference_mode():
        fp32_diff = float((model.float()(sample) - folded(sample)).abs().max().item())
    if fp32_diff >= 1e-3:
        raise RuntimeError(f"BN fold FP32 parity failed: max_abs_diff={fp32_diff:.6g}")

    # Verify finite FP16 outputs on black, white, constant 114 gray, and random inputs.
    folded_fp16 = fold_bn_eval(model).half().to(device)
    for label, tensor in [
        ("black", torch.zeros_like(sample, dtype=torch.float16)),
        ("white", torch.ones_like(sample, dtype=torch.float16)),
        ("gray114", torch.full_like(sample, 114.0 / 255.0, dtype=torch.float16)),
        ("random", sample.half()),
    ]:
        with torch.inference_mode():
            out = folded_fp16(tensor)
        if not torch.isfinite(out).all():
            raise RuntimeError(f"non-finite FP16 logits on {label} input")

    output_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{ckpt.stem}_{input_size}_folded"
    folded_pt = output_dir / f"{stem}.pt"
    ts_pt = output_dir / f"{stem}_ts.pt"
    save_v3_checkpoint(folded_pt, folded, {"folded_bn": True, "input_size": input_size})

    guard = FusedHaikuGuard(folded.eval()).eval()
    traced = torch.jit.trace(guard, sample)
    traced.save(str(ts_pt))
    reloaded = torch.jit.load(str(ts_pt), map_location=device)
    with torch.inference_mode():
        ref = guard(sample)
        got = reloaded(sample)
        ts_diff = max(float((a - b).abs().max().item()) for a, b in zip(ref, got, strict=True))
    if ts_diff >= 1e-4:
        raise RuntimeError(f"TorchScript parity failed: max_abs_diff={ts_diff:.6g}")

    result = {
        "checkpoint": str(ckpt),
        "input_size": input_size,
        "folded_pt": str(folded_pt),
        "torchscript_pt": str(ts_pt),
        "bn_fold_fp32_max_abs_diff": fp32_diff,
        "torchscript_max_abs_diff": ts_diff,
        "fp16_finite_checks": "passed (black, white, gray114, random)",
    }
    print(json.dumps(result, indent=2))
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    t = sub.add_parser("train", help="train one Haiku student")
    t.add_argument("--config", type=Path, required=True)
    t.add_argument("--defense-dir", type=Path, required=True)
    t.add_argument("--cache-dir", type=Path, default=V3_CACHE_DIR)
    t.add_argument("--device", default="cuda")

    b = sub.add_parser("bakeoff", help="train two Haiku candidates with one shared teacher pass")
    b.add_argument("--config-a", type=Path, required=True)
    b.add_argument("--config-b", type=Path, required=True)
    b.add_argument("--defense-dir", type=Path, required=True)
    b.add_argument("--cache-dir", type=Path, default=V3_CACHE_DIR)
    b.add_argument("--device", default="cuda")

    e = sub.add_parser("export-folded", help="fold BN and export TorchScript with parity checks")
    e.add_argument("checkpoint", type=Path)
    e.add_argument("--output-dir", type=Path, required=True)
    e.add_argument("--input-size", type=int, default=512)
    e.add_argument("--device", default="cpu")

    args = parser.parse_args()
    if args.cmd == "train":
        cfg = HaikuTrainConfig.model_validate_json(args.config.read_text(encoding="utf-8"))
        print(train_haiku(cfg, args.cache_dir, args.defense_dir, args.device))
        return 0
    if args.cmd == "bakeoff":
        cfg_a = HaikuTrainConfig.model_validate_json(args.config_a.read_text(encoding="utf-8"))
        cfg_b = HaikuTrainConfig.model_validate_json(args.config_b.read_text(encoding="utf-8"))
        print(
            json.dumps(
                run_haiku_bakeoff(cfg_a, cfg_b, args.cache_dir, args.defense_dir, args.device),
                indent=2,
            )
        )
        return 0
    _export_folded(args.checkpoint, args.output_dir, args.input_size, args.device)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
