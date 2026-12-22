"""Strictly DEV-ONLY ablation runner for Defense v13 Rounds 9-11.

Evaluates each candidate on:
- `val` (calibration of `thr@5%` and `thr@1%`, `clean_coco` FPR)
- `val_webcam_stress`, `val_motion_stress`, `val_v11_blur_sweep`, `val_physical_stress`
- Single-frame GPU latency (`noise`, `clean_val`, `pos_val` with CUDA Graphs enabled)

NEVER touches held-out suites (`coco_reserved`, `test_id`, `dust2_*`, `photoreal`, `apricot`,
`recorded`).
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
from PIL import ImageFile

from scripts.defense_v11_eval_dev import eval_dev_bundle, format_dev_summary_row
from scripts.defense_v13_bench import bench_suite, build_engine, load_val_probe_frames

ImageFile.LOAD_TRUNCATED_IMAGES = True

V12_OP = Path("runs/defense_v12/frozen_operating_points.json")
V13_DIR = Path("runs/defense_v13")

ROI_V12 = {
    "trigger_prob": 0.06,
    "max_rois": 2,
    "crop_size": 160,
    "roi_input_size": 320,
    "blend_alpha": 0.30,
    "window_kind": "flat_top",
    "skip_yolo_on_roi": True,
    "skip_above_logit": 4.0,
}

ROI_FAST = {
    "trigger_prob": 0.06,
    "max_rois": 1,
    "crop_size": 160,
    "roi_input_size": 256,
    "blend_alpha": 0.30,
    "window_kind": "flat_top",
    "skip_yolo_on_roi": True,
    "skip_above_logit": 4.0,
}


def run_candidate(
    name: str,
    base_inf: dict,
    overrides: dict,
    clean_imgs: list[torch.Tensor],
    pos_imgs: list[torch.Tensor],
    *,
    batch_size: int = 8,
) -> dict:
    t0 = time.perf_counter()
    # Evaluate accuracy with batch_size=8 (CUDA graphs automatically fallback for B>1)
    eng = build_engine(base_inf, overrides)
    rep = eval_dev_bundle(name, eng, batch_size=batch_size)
    sec_rate = round(eng.cascade_secondary_calls / max(1, eng.cascade_total_frames), 4)
    # Benchmark B=1 live latency (uses CUDA graphs if enabled)
    lat, _ = bench_suite(eng, clean_imgs, pos_imgs, noise_iters=24, val_repeats=2)
    del eng
    torch.cuda.empty_cache()

    rep["overrides"] = overrides
    rep["sec_rate"] = sec_rate
    rep["latency"] = lat
    rep["eval_seconds"] = round(time.perf_counter() - t0, 1)
    wc = rep["suites"]["val_webcam_stress"]["cells"]
    phy = rep["suites"]["val_physical_stress"]
    sm = wc["closeup_smooth_board"]["tpr_at_5"] * 100
    bl = wc["backlit_indoor_window"]["tpr_at_5"] * 100
    print(
        f"{format_dev_summary_row(rep)} | sm={sm:.0f}% bl={bl:.0f}% "
        f"phy={phy['fixed_tpr_at_5'] * 100:.1f}%/{phy['auroc']:.4f} | "
        f"clean={lat['clean_val']['p50_ms']:.1f}ms ({lat['clean_val']['fps']:.1f}fps) "
        f"noise={lat['noise']['p50_ms']:.1f}ms pos={lat['pos_val']['p50_ms']:.1f}ms "
        f"sec={sec_rate * 100:.0f}% ({rep['eval_seconds']:.0f}s)",
        flush=True,
    )
    return rep


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=("r9", "r10", "r11", "opus"), required=True)
    args = parser.parse_args()

    op = json.loads(V12_OP.read_text())
    fable_base = op["inference"]
    opus_base = op["fast_inference"]
    clean_imgs, pos_imgs = load_val_probe_frames(12)

    out_path = V13_DIR / f"ablate_{args.phase}.json"
    results = json.loads(out_path.read_text()) if out_path.is_file() else {}

    common = {"collapse_fpn": True, "native_fp16": True, "cuda_graph": True}

    if args.phase == "r9":
        specs = [
            ("R8_lossless_512_640", fable_base, {**common}),
            (
                "R9a_single_576_roi",
                fable_base,
                {**common, "input_size": 576, "scales": [1.0], "scale_fusion": "mean"},
            ),
            (
                "R9b_single_512_roi",
                fable_base,
                {**common, "input_size": 512, "scales": [1.0], "scale_fusion": "mean"},
            ),
            (
                "R9c_single_640_roi",
                fable_base,
                {**common, "input_size": 640, "scales": [1.0], "scale_fusion": "mean"},
            ),
        ]
    elif args.phase == "r10":
        specs = [
            (
                "R10a_576_no_roi",
                fable_base,
                {
                    **common,
                    "input_size": 576,
                    "scales": [1.0],
                    "scale_fusion": "mean",
                    "roi_refine": None,
                },
            ),
            (
                "R10b_576_fast_roi",
                fable_base,
                {
                    **common,
                    "input_size": 576,
                    "scales": [1.0],
                    "scale_fusion": "mean",
                    "roi_refine": ROI_FAST,
                },
            ),
            (
                "R10c_512_no_roi",
                fable_base,
                {
                    **common,
                    "input_size": 512,
                    "scales": [1.0],
                    "scale_fusion": "mean",
                    "roi_refine": None,
                },
            ),
        ]
    elif args.phase == "r11":
        specs = [
            (
                "R11a_576_no_roi_cgz40",
                fable_base,
                {
                    **common,
                    "input_size": 576,
                    "scales": [1.0],
                    "scale_fusion": "mean",
                    "roi_refine": None,
                    "cascade_gray_zone": [None, 4.0],
                    "cascade_fade_width": 1.5,
                },
            ),
            (
                "R11b_576_no_roi_cgz50",
                fable_base,
                {
                    **common,
                    "input_size": 576,
                    "scales": [1.0],
                    "scale_fusion": "mean",
                    "roi_refine": None,
                    "cascade_gray_zone": [None, 5.0],
                    "cascade_fade_width": 1.5,
                },
            ),
            (
                "R11_opus_512_no_roi",
                opus_base,
                {**common, "roi_refine": None},
            ),
            (
                "R11_opus_576_no_roi",
                opus_base,
                {**common, "input_size": 576, "roi_refine": None},
            ),
        ]
    else:  # opus
        specs = [
            ("R11_opus_512_roi", opus_base, {**common}),
            ("R11_opus_512_no_roi", opus_base, {**common, "roi_refine": None}),
            (
                "R11_opus_576_no_roi",
                opus_base,
                {**common, "input_size": 576, "roi_refine": None},
            ),
        ]

    for cname, base_inf, ov in specs:
        if cname in results:
            r = results[cname]
            lat = r["latency"]
            print(
                f"[cached] {format_dev_summary_row(r)} | "
                f"clean={lat['clean_val']['p50_ms']:.1f}ms noise={lat['noise']['p50_ms']:.1f}ms",
                flush=True,
            )
            continue
        results[cname] = run_candidate(cname, base_inf, ov, clean_imgs, pos_imgs)
        out_path.write_text(json.dumps(results, indent=2))
    print(f"Saved {out_path}", flush=True)


if __name__ == "__main__":
    main()
