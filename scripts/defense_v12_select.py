"""Defense v12 DEV-ONLY selection across fixed-inference v11 & v12 continuation + v6 RGB soups.

Fixes every v11 inference/plumbing defect:
- `input_size=None` with `scales=(0.8, 1.0)` -> TRUE native 512 + native 640 receptive fields!
- `cascade_gray_zone=(None, 8.5)` + `cascade_fade_width=2.5` -> NO low-side exit, zero jump!
- `RoI trigger_prob=0.06, blend_alpha=0.30, skip_yolo_on_roi=True` (honored by PatchSegNetV11!).
- `neg_residual_scale=0.25` (limits negative evidence suppression to -1.0 logit).
- Explicitly scores `<2000px` small-patch `val` recall and `val_physical_stress` matched-FPR!
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import torch
from PIL import ImageFile

from scripts.defense_v11_eval_dev import eval_dev_bundle, format_dev_summary_row
from scripts.defense_v11_select import V6_CONVNEXT_INIT, V6_SWIN_INIT
from yolo_patch_forge.defense.detectors.segnet_v3 import (
    ScoreRule,
    V3DetectorEngine,
    V3InferenceConfig,
)
from yolo_patch_forge.defense.detectors.segnet_v11 import (
    PatchSegNetV11,
    load_v11_checkpoint,
    save_v11_checkpoint,
)
from yolo_patch_forge.defense.detectors.v3_roi_refine import RoiRefineConfig

ImageFile.LOAD_TRUNCATED_IMAGES = True

V12_DIR = Path("runs/defense_v12")
V11_C = Path("runs/defense_v11/soups/convnext_e6_a100.pt")
V11_S = Path("runs/defense_v11/soups/swin_e4_a100.pt")
V12_C = V12_DIR / "train_runs/r15a_convnext_s_v12/last_ema.pt"
V12_S = V12_DIR / "train_runs/r15b_swinv2_t_v12/last_ema.pt"


def build_v12_soup(
    src_ckpt: Path, rgb_anchor: Path, alpha: float, neg_scale: float, out_path: Path
) -> Path:
    """Blend floating `net.*` weights with `rgb_anchor`, preserving canonical integer buffers."""
    model = load_v11_checkpoint(src_ckpt, "cpu")
    out_model = PatchSegNetV11(
        model.arch,
        pretrained_backbone=False,
        use_v11_yolo=model.use_v11_yolo,
        use_v11_forensics=model.use_v11_forensics,
        fusion_bound=model.fusion_bound,
        neg_residual_scale=neg_scale,
    )
    fresh_sd = out_model.state_dict()
    cur_sd = model.state_dict()
    init_sd = (
        torch.load(rgb_anchor, map_location="cpu", weights_only=True) if alpha < 0.999 else None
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
    out_model.load_state_dict(blended)
    save_v11_checkpoint(
        out_path,
        out_model,
        {"soup_alpha": alpha, "neg_residual_scale": neg_scale, "src": str(src_ckpt)},
    )
    return out_path


def main() -> None:
    soup_dir = V12_DIR / "soups"
    soup_dir.mkdir(parents=True, exist_ok=True)
    rule = ScoreRule(kind="pool12")
    roi_light = RoiRefineConfig(
        trigger_prob=0.06,
        max_rois=2,
        crop_size=160,
        roi_input_size=320,
        blend_alpha=0.30,
        skip_yolo_on_roi=True,
        skip_above_logit=4.0,
    )

    # Prepare candidate checkpoint pairs (both v11-fixed and v12-continuation + v6 RGB anchor soups)
    pairs = {
        "v11_a100_n25": (
            build_v12_soup(V11_C, V6_CONVNEXT_INIT, 1.00, 0.25, soup_dir / "v11_c_a100_n25.pt"),
            build_v12_soup(V11_S, V6_SWIN_INIT, 1.00, 0.25, soup_dir / "v11_s_a100_n25.pt"),
        ),
        "v11_a80_n25": (
            build_v12_soup(V11_C, V6_CONVNEXT_INIT, 0.80, 0.25, soup_dir / "v11_c_a80_n25.pt"),
            build_v12_soup(V11_S, V6_SWIN_INIT, 0.80, 0.25, soup_dir / "v11_s_a80_n25.pt"),
        ),
        "v12_a100_n25": (
            build_v12_soup(V12_C, V6_CONVNEXT_INIT, 1.00, 0.25, soup_dir / "v12_c_a100_n25.pt"),
            build_v12_soup(V12_S, V6_SWIN_INIT, 1.00, 0.25, soup_dir / "v12_s_a100_n25.pt"),
        ),
        "v12_a85_n25": (
            build_v12_soup(V12_C, V6_CONVNEXT_INIT, 0.85, 0.25, soup_dir / "v12_c_a85_n25.pt"),
            build_v12_soup(V12_S, V6_SWIN_INIT, 0.85, 0.25, soup_dir / "v12_s_a85_n25.pt"),
        ),
        "v12_a70_n25": (
            build_v12_soup(V12_C, V6_CONVNEXT_INIT, 0.70, 0.25, soup_dir / "v12_c_a70_n25.pt"),
            build_v12_soup(V12_S, V6_SWIN_INIT, 0.70, 0.25, soup_dir / "v12_s_a70_n25.pt"),
        ),
    }

    candidates = [
        ("v11_a100_native_prob", "v11_a100_n25", (0.55, 0.45), "prob", roi_light),
        ("v12_a100_native_prob", "v12_a100_n25", (0.55, 0.45), "prob", roi_light),
        ("v12_a100_native_sor", "v12_a100_n25", (0.50, 0.50), "soft_or", roi_light),
        ("v12_a85_native_prob", "v12_a85_n25", (0.55, 0.45), "prob", roi_light),
        ("v12_a85_native_sor", "v12_a85_n25", (0.50, 0.50), "soft_or", roi_light),
        ("v12_a70_native_sor", "v12_a70_n25", (0.50, 0.50), "soft_or", roi_light),
    ]

    out_p = V12_DIR / "dev_selection.json"
    results = json.loads(out_p.read_text()) if out_p.is_file() else {}
    for cname, pkey, wts, fmode, roi in candidates:
        if cname in results:
            print(format_dev_summary_row(results[cname]), flush=True)
            continue
        t0 = time.perf_counter()
        cfg = V3InferenceConfig(
            checkpoints=pairs[pkey],
            weights=wts,
            input_size=None,  # TRUE native 512 + native 640!
            scales=(0.8, 1.0),
            hflip=False,
            fusion_mode=fmode,  # type: ignore[arg-type]
            scale_fusion="max",
            cascade_gray_zone=(None, 6.5),  # NO low-side exit; fast high-side skip!
            cascade_fade_width=2.0,  # Smooth Hermite cubic fade [4.5, 6.5]
            roi_refine=roi,
            score_rule=rule,
        )
        eng = V3DetectorEngine(cfg, device="cuda")
        rep = eval_dev_bundle(cname, eng, batch_size=8)
        rep["pair_key"] = pkey
        rep["checkpoints"] = [str(p) for p in pairs[pkey]]
        rep["weights"] = list(wts)
        rep["fusion_mode"] = fmode
        rep["cascade_gray_zone"] = [None, 6.5]
        rep["cascade_fade_width"] = 2.0
        rep["sec_rate"] = round(eng.cascade_secondary_calls / max(1, eng.cascade_total_frames), 4)
        rep["eval_seconds"] = round(time.perf_counter() - t0, 1)
        results[cname] = rep
        out_p.write_text(json.dumps(results, indent=2))
        wc = rep["suites"]["val_webcam_stress"]["cells"]
        phy = rep["suites"]["val_physical_stress"]
        sm = wc["closeup_smooth_board"]["tpr_at_5"] * 100
        bl = wc["backlit_indoor_window"]["tpr_at_5"] * 100
        print(
            f"{format_dev_summary_row(rep)} | sm={sm:.0f}% bl={bl:.0f}% "
            f"phy_f={phy['fixed_fpr_at_5'] * 100:.1f}% sec={rep['sec_rate'] * 100:.0f}%",
            flush=True,
        )
        del eng
        torch.cuda.empty_cache()

    print("\nSaved", out_p, flush=True)


if __name__ == "__main__":
    main()
