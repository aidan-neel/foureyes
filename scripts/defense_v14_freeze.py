"""Freeze Defense v14 FP16 packages (`v14_fable.pt`, `v14_opus.pt`) & calibrate on `val`."""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import shutil
import subprocess
import time
from pathlib import Path

import torch
from PIL import ImageFile

from scripts.defense_v11_eval_dev import _summarize_val_report, eval_dev_bundle
from scripts.defense_v13_bench import bench_suite, load_val_probe_frames
from scripts.defense_v13_freeze import _verify_v13_bundle_integrity
from scripts.defense_v14_select import _check_guardrails
from yolo_patch_forge.defense.detectors.segnet_v3 import (
    ScoreRule,
    V3DetectorEngine,
    V3InferenceConfig,
)
from yolo_patch_forge.defense.detectors.v3_roi_refine import RoiRefineConfig
from yolo_patch_forge.defense.detectors.v13_fast import cast_payload_fp16
from yolo_patch_forge.defense.local_runner import save_cascade_bundle
from yolo_patch_forge.defense.v3_metrics import evaluate_v3
from yolo_patch_forge.defense.v3_schema import V3_CACHE_DIR
from yolo_patch_forge.defense.v14_gate import load_selected

ImageFile.LOAD_TRUNCATED_IMAGES = True
V14_DIR = Path("runs/defense_v14")
MAX_VAL_DRIFT = 0.005


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _git_head() -> tuple[str, bool]:
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    dirty = bool(subprocess.check_output(["git", "status", "--porcelain"], text=True).strip())
    return head, dirty


def check_frozen_matches_selection(selected: dict, frozen: dict) -> None:
    """The packed FP16 bundle must behave like the soup pair that was selected."""
    ok, fails = _check_guardrails(frozen)
    if not ok:
        raise SystemExit(f"packed bundle fails dev guardrails: {fails}")
    for key in ("tpr_at_5", "tpr_at_1"):
        drift = abs(selected["val"][key] - frozen["val"][key])
        if drift > MAX_VAL_DRIFT:
            raise SystemExit(f"packed bundle moved val {key} by {drift:.4f}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--select", type=Path, required=True, help="Sweep JSON to freeze from")
    parser.add_argument("--candidate", type=str, required=True, help="Candidate name in --select")
    parser.add_argument("--fill", type=str, default="gray")
    args = parser.parse_args()

    selected = load_selected(args.select, args.candidate)
    soup_c, soup_s = Path(selected["ckpt_c"]), Path(selected["ckpt_s"])
    cgz_hi = float(selected["cgz_hi"])

    device = "cuda"
    exports = V14_DIR / "exports"
    exports.mkdir(parents=True, exist_ok=True)
    bundle_path = exports / "v14_fable.pt"
    opus_path = exports / "v14_opus.pt"

    save_cascade_bundle(
        bundle_path, (soup_c, soup_s), version="v14", label="v14_fable", fp16_weights=True
    )
    opus_payload = cast_payload_fp16(torch.load(soup_c, map_location="cpu", weights_only=True))
    torch.save(opus_payload, opus_path)

    fable_mb = round(bundle_path.stat().st_size / (1024 * 1024), 2)
    opus_mb = round(opus_path.stat().st_size / (1024 * 1024), 2)
    integrity = _verify_v13_bundle_integrity(bundle_path, device)
    print(f"Packed v14_fable.pt={fable_mb}MB, v14_opus.pt={opus_mb}MB | integrity OK", flush=True)

    roi_dict = {
        "trigger_prob": 0.06,
        "max_rois": 2,
        "crop_size": 160,
        "roi_input_size": 320,
        "blend_alpha": 0.30,
        "window_kind": "flat_top",
        "skip_yolo_on_roi": True,
        "skip_above_logit": 4.0,
    }
    rule_dict = {"kind": "pool12"}
    inf_dict = {
        "checkpoints": [str(bundle_path)],
        "weights": [0.55, 0.45],
        "scales": [1.0],
        "hflip": False,
        "roi_refine": roi_dict,
        "score_rule": rule_dict,
        "fusion_mode": "prob",
        "scale_fusion": "mean",
        "cascade_gray_zone": [None, cgz_hi],
        "cascade_fade_width": 1.5,
        "input_size": 576,
        "mps_fp16": True,
        "native_fp16": True,
        "cuda_graph": True,
        "compile_models": False,
        "collapse_fpn": True,
    }
    fast_inf_dict = {
        "checkpoints": [str(opus_path)],
        "weights": [1.0],
        "scales": [1.0],
        "hflip": False,
        "roi_refine": roi_dict,
        "score_rule": rule_dict,
        "fusion_mode": "prob",
        "scale_fusion": "mean",
        "cascade_gray_zone": None,
        "cascade_fade_width": 0.0,
        "input_size": 512,
        "mps_fp16": True,
        "native_fp16": True,
        "cuda_graph": True,
        "compile_models": False,
        "collapse_fpn": True,
    }

    clean_imgs, pos_imgs = load_val_probe_frames(12)
    t0 = time.perf_counter()
    eng = V3DetectorEngine(
        V3InferenceConfig(
            checkpoints=(bundle_path,),
            weights=(0.55, 0.45),
            scales=(1.0,),
            hflip=False,
            roi_refine=RoiRefineConfig(**roi_dict),
            score_rule=ScoreRule(**rule_dict),
            fusion_mode="prob",
            scale_fusion="mean",
            cascade_gray_zone=(None, cgz_hi),
            cascade_fade_width=1.5,
            input_size=576,
            mps_fp16=True,
            native_fp16=True,
            cuda_graph=True,
            collapse_fpn=True,
        ),
        device=device,
    )
    fable_load_s = round(time.perf_counter() - t0, 3)
    dev_rep = eval_dev_bundle("v14_fable_576_fp16_cg", eng, batch_size=8)
    check_frozen_matches_selection(selected, dev_rep)
    dev_rep["sec_rate"] = round(eng.cascade_secondary_calls / max(1, eng.cascade_total_frames), 4)
    fable_bench, _ = bench_suite(eng, clean_imgs, pos_imgs, noise_iters=30, val_repeats=3)
    del eng
    torch.cuda.empty_cache()

    t1 = time.perf_counter()
    fast_eng = V3DetectorEngine(
        V3InferenceConfig(
            checkpoints=(opus_path,),
            weights=(1.0,),
            scales=(1.0,),
            hflip=False,
            roi_refine=RoiRefineConfig(**roi_dict),
            score_rule=ScoreRule(**rule_dict),
            fusion_mode="prob",
            scale_fusion="mean",
            cascade_gray_zone=None,
            input_size=512,
            mps_fp16=True,
            native_fp16=True,
            cuda_graph=True,
            collapse_fpn=True,
        ),
        device=device,
    )
    opus_load_s = round(time.perf_counter() - t1, 3)
    fast_val = evaluate_v3(fast_eng, "val", cache_dir=V3_CACHE_DIR, batch_size=8)
    fast_summary = _summarize_val_report(fast_val)
    fast_bench, _ = bench_suite(fast_eng, clean_imgs, pos_imgs, noise_iters=30, val_repeats=3)
    del fast_eng
    torch.cuda.empty_cache()

    git_head, git_dirty = _git_head()
    fable_sha, opus_sha = _sha256(bundle_path), _sha256(opus_path)
    op = {
        "version": "defense_v14",
        "release_prefix": "v14",
        "label": "v14_fable",
        "candidate": f"v14_fable_576_fp16_cg_cgz{cgz_hi:g}",
        "frozen_utc": dt.datetime.now(dt.UTC).isoformat(),
        "git_head": git_head,
        "git_dirty": git_dirty,
        "bundle_path": str(bundle_path),
        "sha256": fable_sha,
        "checkpoints": {str(bundle_path): fable_sha, str(opus_path): opus_sha},
        "selection": {"file": str(args.select), "candidate": args.candidate},
        "sources": {str(soup_c): _sha256(soup_c), str(soup_s): _sha256(soup_s)},
        "package": {
            "v14_fable_mb": fable_mb,
            "v14_opus_mb": opus_mb,
            "fable_load_s": fable_load_s,
            "opus_load_s": opus_load_s,
            "weight_dtype": "float16",
        },
        "inference": inf_dict,
        "fast_inference": fast_inf_dict,
        "val": {
            "thr_at_1": float(dev_rep["thr_at_1"]),
            "thr_at_5": float(dev_rep["thr_at_5"]),
            "fast_thr_at_1": float(fast_val.thr_at_1),
            "fast_thr_at_5": float(fast_val.thr_at_5),
            "fast_val_recall_at_5": float(fast_summary["tpr_at_5"]),
            "fast_val_clean_coco_fpr": float(fast_summary["clean_coco_fpr"]),
            "pixel_threshold": 0.30,
            "flagged_pixel_threshold": 0.15,
            "candidate": f"v14_fable_576_fp16_cg_cgz{cgz_hi:g}",
            "dev_bundle": dev_rep,
            "bench": fable_bench,
            "fast_bench": fast_bench,
        },
        "mitigation": {
            "gate_fpr": 0.05,
            "dilation_px": 12,
            "fill": args.fill,
            "alt_fill": "bleed" if args.fill != "bleed" else "gray",
            "suppress_inside": True,
        },
        "export": integrity,
    }
    op_path = V14_DIR / "frozen_operating_points.json"
    op_path.write_text(json.dumps(op, indent=2))

    rel_dir = V14_DIR / "release"
    rel_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(bundle_path, rel_dir / "v14_fable.pt")
    shutil.copy2(opus_path, rel_dir / "v14_opus.pt")
    shutil.copy2(op_path, rel_dir / "v14_operating_points.json")
    sums = [
        f"{_sha256(rel_dir / name)}  {name}"
        for name in ("v14_fable.pt", "v14_opus.pt", "v14_operating_points.json")
    ]
    (rel_dir / "SHA256SUMS.txt").write_text("\n".join(sums) + "\n")
    v5, v1 = dev_rep["val"]["tpr_at_5"] * 100, dev_rep["val"]["tpr_at_1"] * 100
    print(f"Froze v14 -> {op_path} (val@5={v5:.2f}%, val@1={v1:.2f}%)", flush=True)


if __name__ == "__main__":
    main()
