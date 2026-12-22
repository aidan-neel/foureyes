"""Phase 3 Defense v11 RGB-soup, multi-scale cascade selection, and single-file bundle freeze."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import torch

from scripts.defense_v11_eval_dev import eval_dev_bundle, format_dev_summary_row
from yolo_patch_forge.defense.detectors.segnet_v3 import (
    ScoreRule,
    V3DetectorEngine,
    V3InferenceConfig,
)
from yolo_patch_forge.defense.detectors.segnet_v11 import (
    PatchSegNetV11,
    load_v11_checkpoint,
    save_v11_checkpoint,
    v11_checkpoint_payload,
)

V11_DIR = Path("runs/defense_v11")
V6_CONVNEXT_INIT = Path("runs/defense_v6/soups/r11a_soup_a50.pt")
V6_SWIN_INIT = Path("runs/defense_v6/soups/r11b_soup_a50.pt")


def make_rgb_soup(v11_ckpt: Path, rgb_init_ckpt: Path, alpha: float, out_path: Path) -> Path:
    """Blend `net.*` RGB weights (`alpha * v11 + (1-alpha) * init`) while keeping v11 evidence."""
    model = load_v11_checkpoint(v11_ckpt, "cpu")
    fresh_sd = PatchSegNetV11(
        model.arch,
        pretrained_backbone=False,
        use_v11_yolo=model.use_v11_yolo,
        use_v11_forensics=model.use_v11_forensics,
    ).state_dict()
    cur_sd = model.state_dict()
    init_sd = (
        torch.load(rgb_init_ckpt, map_location="cpu", weights_only=True) if alpha < 0.999 else None
    )
    if init_sd is not None:
        init_sd = init_sd.get("state_dict", init_sd)
    blended = {}
    for k, v in cur_sd.items():
        if not v.is_floating_point() and k in fresh_sd:
            blended[k] = fresh_sd[k].clone()
        elif (
            init_sd is not None
            and k.startswith("net.")
            and k in init_sd
            and init_sd[k].shape == v.shape
            and v.is_floating_point()
        ):
            blended[k] = (alpha * v.float() + (1.0 - alpha) * init_sd[k].float()).to(v.dtype)
        else:
            blended[k] = v
    model.load_state_dict(blended)
    save_v11_checkpoint(out_path, model, {"soup_alpha": alpha, "source": str(v11_ckpt)})
    return out_path


def freeze_v11_bundle(
    m0_ckpt: Path,
    m1_ckpt: Path,
    bundle_path: Path,
    operating_points: dict,
    op_path: Path,
) -> str:
    """Pack both v11 models into one single-file cascade bundle + SHA-256 + operating points."""
    m0: PatchSegNetV11 = load_v11_checkpoint(m0_ckpt, "cpu")
    m1: PatchSegNetV11 = load_v11_checkpoint(m1_ckpt, "cpu")
    payload = {
        "bundle": "cascade",
        "version": "defense_v11",
        "models": [v11_checkpoint_payload(m0), v11_checkpoint_payload(m1)],
        "operating_points": operating_points,
    }
    bundle_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, bundle_path)
    sha = hashlib.sha256(bundle_path.read_bytes()).hexdigest()
    op_out = {**operating_points, "bundle_path": str(bundle_path), "sha256": sha}
    op_path.write_text(json.dumps(op_out, indent=2))
    return sha


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--convnext-dir", type=Path, required=True)
    parser.add_argument("--swin-dir", type=Path, required=True)
    parser.add_argument("--epochs", type=str, default="4,5,6")
    parser.add_argument("--alphas", type=str, default="0.70,0.85,1.00")
    args = parser.parse_args()

    soup_dir = V11_DIR / "soups"
    soup_dir.mkdir(parents=True, exist_ok=True)
    ep_list = [int(x) for x in args.epochs.split(",") if x.strip()]
    alpha_list = [float(x) for x in args.alphas.split(",") if x.strip()]
    score_rule = ScoreRule(kind="pool12")
    results: dict[str, dict] = {}

    # 1. Pick best single epoch + RGB soup alpha for each backbone on dev suites
    best_ckpts: dict[str, tuple[float, Path]] = {}
    for label, run_dir, init_p in (
        ("convnext", args.convnext_dir, V6_CONVNEXT_INIT),
        ("swin", args.swin_dir, V6_SWIN_INIT),
    ):
        best_rank = -1.0
        best_p = run_dir / "last_ema.pt"
        for ep in ep_list:
            ep_p = run_dir / f"epoch_{ep:02d}_ema.pt"
            if not ep_p.is_file():
                continue
            for alpha in alpha_list:
                tag = f"{label}_e{ep}_a{int(round(alpha * 100))}"
                sp = make_rgb_soup(ep_p, init_p, alpha, soup_dir / f"{tag}.pt")
                eng = V3DetectorEngine(
                    V3InferenceConfig(checkpoints=(sp,), score_rule=score_rule), device="cuda"
                )
                rep = eval_dev_bundle(tag, eng)
                print(format_dev_summary_row(rep), flush=True)
                results[tag] = rep
                s = rep["suites"]
                b45 = s["val_v11_blur_sweep"]["cells"]["blur_45px"]["tpr_at_5"] or 0.0
                rank = (
                    0.30 * rep["val"]["tpr_at_5"]
                    + 0.25 * s["val_motion_stress"]["fixed_tpr_at_5"]
                    + 0.20 * s["val_webcam_stress"]["fixed_tpr_at_5"]
                    + 0.15 * b45
                    + 0.10 * s["val_physical_stress"]["matched_tpr_at_5"]
                    - 0.50 * max(0.0, rep["val"]["clean_coco_fpr"] - 0.015)
                )
                if rank > best_rank:
                    best_rank, best_p = rank, sp
                del eng
                torch.cuda.empty_cache()
        best_ckpts[label] = (best_rank, best_p)
        print(f"Best {label}: {best_p.name} (rank={best_rank:.4f})", flush=True)

    c_ckpt = best_ckpts["convnext"][1]
    s_ckpt = best_ckpts["swin"][1]

    # 2. Sweep cascade inference recipes on dev suites
    recipes = [
        ("casc_512_prob", 512, (1.0,), "prob", "mean", None),
        ("casc_576_prob", 576, (1.0,), "prob", "mean", None),
        ("casc_640_prob", 640, (1.0,), "prob", "mean", None),
        ("casc_512_640_max_prob", 640, (0.8, 1.0), "prob", "max", None),
        ("casc_512_640_max_softor", 640, (0.8, 1.0), "soft_or", "max", None),
        ("casc_512_640_max_gz", 640, (0.8, 1.0), "prob", "max", (-2.0, 5.5)),
        ("casc_640_gz", 640, (1.0,), "prob", "mean", (-2.0, 5.5)),
    ]
    for rname, isz, scales, fmode, sfusion, gz in recipes:
        cfg = V3InferenceConfig(
            checkpoints=(c_ckpt, s_ckpt),
            input_size=isz,
            scales=scales,
            fusion_mode=fmode,  # type: ignore[arg-type]
            scale_fusion=sfusion,  # type: ignore[arg-type]
            cascade_gray_zone=gz,
            score_rule=score_rule,
        )
        eng = V3DetectorEngine(cfg, device="cuda")
        rep = eval_dev_bundle(rname, eng, batch_size=4)
        print(format_dev_summary_row(rep), flush=True)
        results[rname] = rep
        del eng
        torch.cuda.empty_cache()

    out_json = V11_DIR / "phase3_selection.json"
    out_json.write_text(json.dumps(results, indent=2))
    print(f"\nSaved {out_json}", flush=True)


if __name__ == "__main__":
    main()
