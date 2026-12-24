"""Dev-only soup selection and cascade gray-zone ablation for Defense v14.

Strictly evaluates on `val` and the 4 dev stress suites (`val_webcam_stress`, `val_motion_stress`,
`val_v11_blur_sweep`, `val_physical_stress`). Never touches `val_confirm*` or held-out suites.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from PIL import ImageFile

from scripts.defense_v11_eval_dev import eval_dev_bundle, format_dev_summary_row
from yolo_patch_forge.defense.detectors.segnet_v3 import (
    ScoreRule,
    V3DetectorEngine,
    V3InferenceConfig,
)
from yolo_patch_forge.defense.detectors.v3_roi_refine import RoiRefineConfig
from yolo_patch_forge.defense.lineage import sha256_file

ImageFile.LOAD_TRUNCATED_IMAGES = True

V12_C = Path("runs/defense_v12/soups/v12_c_a85_n25.pt")
V12_S = Path("runs/defense_v12/soups/v12_s_a85_n25.pt")
V14_DIR = Path("runs/defense_v14")
SOUPS_DIR = V14_DIR / "soups"


def make_soup(base_path: Path, new_path: Path, alpha: float, out_path: Path) -> Path:
    """Linearly interpolate floating weights `(1-alpha)*base + alpha*new`, keeping int64 buffers."""
    base = torch.load(base_path, map_location="cpu", weights_only=True)
    new = torch.load(new_path, map_location="cpu", weights_only=True)
    sd_b, sd_n = base["state_dict"], new["state_dict"]
    merged: dict[str, torch.Tensor] = {}
    for k, vb in sd_b.items():
        vn = sd_n[k]
        if vb.is_floating_point():
            merged[k] = ((1.0 - alpha) * vb.float() + alpha * vn.float()).to(vb.dtype)
        else:
            merged[k] = vb.clone()
    payload = dict(new)
    payload["state_dict"] = merged
    meta = dict(payload.get("metadata") or {})
    meta.update({"soup_base": str(base_path), "soup_new": str(new_path), "alpha": alpha})
    payload["metadata"] = meta
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, out_path)
    return out_path


def _check_guardrails(rep: dict) -> tuple[bool, list[str]]:
    """Enforce Opus 5.6 + Carbon dev guardrails before promoting any v14 soup."""
    fails: list[str] = []
    val = rep["val"]
    web_cells = rep["suites"].get("val_webcam_stress", {}).get("cells", {})
    phy = rep["suites"].get("val_physical_stress", {})
    phy_cells = phy.get("cells", {})
    mot = rep["suites"].get("val_motion_stress", {})
    swp = rep["suites"].get("val_v11_blur_sweep", {})

    if val["clean_coco_fpr"] > 0.0075:
        fails.append(f"clean_coco_fpr={val['clean_coco_fpr']:.4f} > 0.0075")
    if val["tpr_at_5"] < 0.958:
        fails.append(f"val_tpr5={val['tpr_at_5']:.4f} < 0.958")
    backlit = (web_cells.get("backlit_indoor_window") or {}).get("tpr_at_5")
    if backlit is not None and backlit < 0.93:
        fails.append(f"backlit_indoor_window={backlit:.3f} < 0.93")
    closeup = (web_cells.get("closeup_smooth_board") or {}).get("tpr_at_5")
    if closeup is not None and closeup < 0.94:
        fails.append(f"closeup_smooth_board={closeup:.3f} < 0.94")
    sm_blur = (phy_cells.get("smooth_blur") or {}).get("tpr_at_5")
    if sm_blur is not None and sm_blur < 0.906:
        fails.append(f"physical.smooth_blur={sm_blur:.3f} < 0.906")
    if phy.get("fixed_tpr_at_5", 0.0) < 0.86:
        fails.append(f"physical.pooled_tpr5={phy.get('fixed_tpr_at_5', 0):.3f} < 0.86")
    if mot.get("fixed_tpr_at_5", 0.0) < 0.971:
        fails.append(f"motion.tpr5={mot.get('fixed_tpr_at_5', 0):.3f} < 0.971")
    b65 = (swp.get("cells", {}).get("blur_65px") or {}).get("tpr_at_5")
    if b65 is not None and b65 < 0.868:
        fails.append(f"blur_65px={b65:.3f} < 0.868")
    return len(fails) == 0, fails


def build_pair_engine(
    ckpt_c: Path, ckpt_s: Path, cgz_hi: float, device: str = "cuda"
) -> V3DetectorEngine:
    roi = RoiRefineConfig(
        trigger_prob=0.06,
        max_rois=2,
        crop_size=160,
        roi_input_size=320,
        blend_alpha=0.30,
        window_kind="flat_top",
        skip_yolo_on_roi=True,
        skip_above_logit=4.0,
    )
    cfg = V3InferenceConfig(
        checkpoints=(ckpt_c, ckpt_s),
        weights=(0.55, 0.45),
        scales=(1.0,),
        hflip=False,
        roi_refine=roi,
        score_rule=ScoreRule(kind="pool12"),
        fusion_mode="prob",
        scale_fusion="mean",
        cascade_gray_zone=(None, cgz_hi),
        cascade_fade_width=1.5,
        input_size=576,
        mps_fp16=True,
        native_fp16=True,
        cuda_graph=True,
        collapse_fpn=True,
    )
    return V3DetectorEngine(cfg, device=device)


def _eval_pair(name: str, ckpt_c: Path, ckpt_s: Path, cgz_hi: float, device: str) -> dict:
    eng = build_pair_engine(ckpt_c, ckpt_s, cgz_hi, device)
    rep = eval_dev_bundle(name, eng, batch_size=8)
    rep["sec_rate"] = round(eng.cascade_secondary_calls / max(1, eng.cascade_total_frames), 4)
    ok, fails = _check_guardrails(rep)
    rep["guardrails_ok"] = ok
    rep["guardrail_fails"] = fails
    rep["ckpt_c"] = str(ckpt_c)
    rep["ckpt_s"] = str(ckpt_s)
    rep["sha256_c"] = sha256_file(ckpt_c)
    rep["sha256_s"] = sha256_file(ckpt_s)
    rep["cgz_hi"] = cgz_hi
    del eng
    torch.cuda.empty_cache()
    return rep


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--c-ckpt", type=Path, default=V14_DIR / "train_runs/r16a_convnext_s_v14/epoch_03_ema.pt"
    )
    parser.add_argument(
        "--s-ckpt", type=Path, default=V14_DIR / "train_runs/r16b_swinv2_t_v14/epoch_03_ema.pt"
    )
    parser.add_argument("--alphas", type=str, default="0.5,0.7,0.85,1.0")
    parser.add_argument(
        "--pairs", type=str, default="", help="Per-backbone alphas, e.g. `0.3:0.7,0.5:0.85`"
    )
    parser.add_argument("--cgz-hi", type=str, default="4.0,8.5")
    parser.add_argument("--out", type=Path, default=V14_DIR / "soup_select.json")
    args = parser.parse_args()

    if args.pairs:
        pairs = [tuple(float(x) for x in pair.split(":")) for pair in args.pairs.split(",")]
    else:
        pairs = [(float(x), float(x)) for x in args.alphas.split(",")]
    cgz_vals = [float(x) for x in args.cgz_hi.split(",")]
    results: list[dict] = []

    for a_c, a_s in pairs:
        tag_c, tag_s = (f"a{int(round(a * 100)):03d}" for a in (a_c, a_s))
        tag = tag_c if a_c == a_s else f"c{tag_c[1:]}s{tag_s[1:]}"
        sc = make_soup(V12_C, args.c_ckpt, a_c, SOUPS_DIR / f"v14_c_{args.c_ckpt.stem}_{tag_c}.pt")
        ss = make_soup(V12_S, args.s_ckpt, a_s, SOUPS_DIR / f"v14_s_{args.s_ckpt.stem}_{tag_s}.pt")
        for cgz_hi in cgz_vals:
            cname = f"v14_{tag}_cgz{cgz_hi:g}"
            rep = _eval_pair(cname, sc, ss, cgz_hi, "cuda")
            results.append(rep)
            v = rep["val"]
            phy = rep["suites"].get("val_physical_stress", {})
            ec = (
                rep["suites"].get("val_webcam_stress", {}).get("cells", {}).get("edge_crop_board")
                or {}
            ).get("fpr_at_5", 0.0)
            bl = (phy.get("cells", {}).get("backlight_dark") or {}).get("fpr_at_5", 0.0)
            wc = (phy.get("cells", {}).get("webcam_combo") or {}).get("fpr_at_5", 0.0)
            print(
                f"{format_dev_summary_row(rep)} | val@1={v['tpr_at_1'] * 100:5.1f}% "
                f"thr1={rep['thr_at_1']:5.2f} ec={ec * 100:4.1f}% "
                f"bl={bl * 100:4.1f}% wc={wc * 100:4.1f}% "
                f"sec={rep['sec_rate']:.2f} ok={rep['guardrails_ok']} {rep['guardrail_fails']}",
                flush=True,
            )

    args.out.write_text(json.dumps(results, indent=2))
    print(f"\nSaved {len(results)} soup candidates -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
