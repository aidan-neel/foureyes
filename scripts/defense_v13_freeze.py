"""Freeze Defense v13 performance-optimized FP16 packages and calibrate strictly on `val`.

Packages `v13_fable.pt` (2x smaller FP16 cascade bundle) and `v13_opus.pt` (2x smaller FP16 single
model) from frozen v12 soups (leaving `runs/defense_v12/` 100% immutable), verifies:
- SwinV2 `relative_position_index` int64 buffer integrity (`0..224`, `unique=225`)
- 24/24 native-FP16 + CollapsedFPN finiteness probes at 512, 576, and 640
- Strict `val`-only threshold calibration + full 5-suite dev bundle metrics
- Cold-load time, disk size, peak VRAM, and real-frame (`noise`/`clean_val`/`pos_val`) latency
"""

from __future__ import annotations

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
from yolo_patch_forge.defense.detectors.segnet_v3 import (
    ScoreRule,
    V3DetectorEngine,
    V3InferenceConfig,
    load_v3_models,
)
from yolo_patch_forge.defense.detectors.v3_roi_refine import RoiRefineConfig
from yolo_patch_forge.defense.detectors.v7_fpn_collapse import collapse_fpn_eval
from yolo_patch_forge.defense.detectors.v13_fast import cast_payload_fp16
from yolo_patch_forge.defense.local_runner import save_cascade_bundle
from yolo_patch_forge.defense.v3_metrics import evaluate_v3
from yolo_patch_forge.defense.v3_schema import V3_CACHE_DIR

ImageFile.LOAD_TRUNCATED_IMAGES = True

V12_SOUP_C = Path("runs/defense_v12/soups/v12_c_a85_n25.pt")
V12_SOUP_S = Path("runs/defense_v12/soups/v12_s_a85_n25.pt")
V13_DIR = Path("runs/defense_v13")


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


def _verify_v13_bundle_integrity(bundle_path: Path, device: str) -> dict:
    """Verify SwinV2 int64 buffers and native-FP16 + CollapsedFPN finiteness at 512/576/640."""
    raw_models = load_v3_models((bundle_path,), device)
    models = [collapse_fpn_eval(m).to(device).half().eval() for m in raw_models]
    rpi_checks: list[dict] = []
    for idx, m in enumerate(models):
        for name, buf in m.named_buffers():
            if "relative_position_index" in name:
                uniq = int(buf.unique().numel())
                mn, mx = int(buf.min().item()), int(buf.max().item())
                ok = buf.dtype == torch.int64 and mn == 0 and mx == 224 and uniq == 225
                rpi_checks.append({"model": idx, "buffer": name, "dtype": str(buf.dtype), "ok": ok})
                if not ok:
                    raise RuntimeError(
                        f"Corrupt SwinV2 buffer {name}: dtype={buf.dtype} "
                        f"min={mn} max={mx} u={uniq}"
                    )

    fp16_report: dict[str, dict] = {}
    all_finite = True
    for size in (512, 576, 640):
        probes = {
            "black": torch.zeros(1, 3, size, size, device=device, dtype=torch.float16),
            "white": torch.ones(1, 3, size, size, device=device, dtype=torch.float16),
            "gray114": torch.full(
                (1, 3, size, size), 114.0 / 255.0, device=device, dtype=torch.float16
            ),
            "random": torch.rand(1, 3, size, size, device=device, dtype=torch.float16),
        }
        size_res: dict[str, dict] = {}
        for idx, m in enumerate(models):
            for pname, inp in probes.items():
                with torch.inference_mode():
                    out = m(inp).float()
                fin = bool(torch.isfinite(out).all().item())
                if not fin:
                    all_finite = False
                size_res[f"m{idx}_{pname}"] = {
                    "finite": fin,
                    "min": float(out.min().item()) if fin else None,
                    "max": float(out.max().item()) if fin else None,
                }
        fp16_report[str(size)] = size_res
    if not all_finite:
        raise RuntimeError(f"Native FP16 finiteness check FAILED: {fp16_report}")
    del models, raw_models
    torch.cuda.empty_cache()
    return {"all_finite": all_finite, "rpi_checked": len(rpi_checks), "fp16": fp16_report}


def main() -> None:
    device = "cuda"
    exports = V13_DIR / "exports"
    exports.mkdir(parents=True, exist_ok=True)
    bundle_path = exports / "v13_fable.pt"
    opus_path = exports / "v13_opus.pt"

    # Round 12: FP16 weight packaging (2x smaller disk & faster load, int64 buffers preserved)
    save_cascade_bundle(
        bundle_path, (V12_SOUP_C, V12_SOUP_S), version="v13", label="v13_fable", fp16_weights=True
    )
    opus_payload = cast_payload_fp16(torch.load(V12_SOUP_C, map_location="cpu", weights_only=True))
    torch.save(opus_payload, opus_path)

    fable_mb = round(bundle_path.stat().st_size / (1024 * 1024), 2)
    opus_mb = round(opus_path.stat().st_size / (1024 * 1024), 2)
    print(f"Packed FP16 bundles: v13_fable.pt={fable_mb}MB, v13_opus.pt={opus_mb}MB", flush=True)

    integrity = _verify_v13_bundle_integrity(bundle_path, device)
    print(
        f"Integrity OK: rpi_checked={integrity['rpi_checked']}, "
        f"all_finite={integrity['all_finite']}",
        flush=True,
    )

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
        "cascade_gray_zone": [None, 4.0],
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

    # Measure cold load + evaluate full dev bundle + benchmark latency for v13_fable
    t_load0 = time.perf_counter()
    fable_cfg = V3InferenceConfig(
        checkpoints=(bundle_path,),
        weights=(0.55, 0.45),
        scales=(1.0,),
        hflip=False,
        roi_refine=RoiRefineConfig(**roi_dict),
        score_rule=ScoreRule(**rule_dict),
        fusion_mode="prob",
        scale_fusion="mean",
        cascade_gray_zone=(None, 4.0),
        cascade_fade_width=1.5,
        input_size=576,
        mps_fp16=True,
        native_fp16=True,
        cuda_graph=True,
        collapse_fpn=True,
    )
    eng = V3DetectorEngine(fable_cfg, device=device)
    fable_load_s = round(time.perf_counter() - t_load0, 3)

    dev_rep = eval_dev_bundle("v13_fable_576_fp16_cg", eng, batch_size=8)
    dev_rep["sec_rate"] = round(eng.cascade_secondary_calls / max(1, eng.cascade_total_frames), 4)
    fable_bench, _ = bench_suite(eng, clean_imgs, pos_imgs, noise_iters=30, val_repeats=3)
    del eng
    torch.cuda.empty_cache()

    # Measure cold load + calibrate val + benchmark latency for v13_opus
    t_load1 = time.perf_counter()
    fast_cfg = V3InferenceConfig(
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
    )
    fast_eng = V3DetectorEngine(fast_cfg, device=device)
    opus_load_s = round(time.perf_counter() - t_load1, 3)

    fast_val = evaluate_v3(fast_eng, "val", cache_dir=V3_CACHE_DIR, batch_size=8)
    fast_summary = _summarize_val_report(fast_val)
    fast_bench, _ = bench_suite(fast_eng, clean_imgs, pos_imgs, noise_iters=30, val_repeats=3)
    del fast_eng
    torch.cuda.empty_cache()

    # Record Round 12 in rounds.json
    rounds_p = V13_DIR / "rounds.json"
    history = json.loads(rounds_p.read_text()) if rounds_p.is_file() else []
    history = [h for h in history if h.get("round") != "R12"]
    history.append(
        {
            "round": "R12",
            "label": "fp16_packed_bundles_final_v13",
            "fable": fable_bench,
            "opus": fast_bench,
            "package": {
                "v13_fable_mb": fable_mb,
                "v13_opus_mb": opus_mb,
                "fable_load_s": fable_load_s,
                "opus_load_s": opus_load_s,
            },
        }
    )
    rounds_p.write_text(json.dumps(history, indent=2))

    git_head, git_dirty = _git_head()
    fable_sha = _sha256(bundle_path)
    opus_sha = _sha256(opus_path)
    op = {
        "version": "defense_v13",
        "release_prefix": "v13",
        "label": "v13_fable",
        "candidate": "v13_fable_576_fp16_cg",
        "frozen_utc": dt.datetime.now(dt.UTC).isoformat(),
        "git_head": git_head,
        "git_dirty": git_dirty,
        "bundle_path": str(bundle_path),
        "sha256": fable_sha,
        "checkpoints": {str(bundle_path): fable_sha, str(opus_path): opus_sha},
        "sources": {str(V12_SOUP_C): _sha256(V12_SOUP_C), str(V12_SOUP_S): _sha256(V12_SOUP_S)},
        "package": {
            "v13_fable_mb": fable_mb,
            "v13_opus_mb": opus_mb,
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
            "candidate": "v13_fable_576_fp16_cg",
            "dev_bundle": dev_rep,
            "bench": fable_bench,
            "fast_bench": fast_bench,
        },
        "mitigation": {
            "gate_fpr": 0.05,
            "dilation_px": 12,
            "fill": "gray",
            "alt_fill": "svd80",
            "suppress_inside": True,
        },
        "export": integrity,
    }
    op_path = V13_DIR / "frozen_operating_points.json"
    op_path.write_text(json.dumps(op, indent=2))

    # Populate runs/defense_v13/release/ + SHA256SUMS.txt
    rel_dir = V13_DIR / "release"
    rel_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(bundle_path, rel_dir / "v13_fable.pt")
    shutil.copy2(opus_path, rel_dir / "v13_opus.pt")
    shutil.copy2(op_path, rel_dir / "v13_operating_points.json")
    sums = [
        f"{_sha256(rel_dir / name)}  {name}"
        for name in ("v13_fable.pt", "v13_opus.pt", "v13_operating_points.json")
    ]
    (rel_dir / "SHA256SUMS.txt").write_text("\n".join(sums) + "\n")

    print(f"\nFroze v13 -> {op_path}", flush=True)
    fv_tpr = dev_rep["val"]["tpr_at_5"] * 100
    fv_fpr = dev_rep["val"]["clean_coco_fpr"] * 100
    print(
        f"  v13_fable ({fable_mb}MB, load {fable_load_s}s): thr@5={dev_rep['thr_at_5']:.4f} "
        f"val={fv_tpr:.2f}% coco={fv_fpr:.2f}% "
        f"clean={fable_bench['clean_val']['p50_ms']:.1f}ms "
        f"({fable_bench['clean_val']['fps']:.1f}fps) "
        f"noise={fable_bench['noise']['p50_ms']:.1f}ms "
        f"pos={fable_bench['pos_val']['p50_ms']:.1f}ms",
        flush=True,
    )
    ov_tpr = fast_summary["tpr_at_5"] * 100
    ov_fpr = fast_summary["clean_coco_fpr"] * 100
    print(
        f"  v13_opus  ({opus_mb}MB, load {opus_load_s}s): thr@5={fast_val.thr_at_5:.4f} "
        f"val={ov_tpr:.2f}% coco={ov_fpr:.2f}% "
        f"clean={fast_bench['clean_val']['p50_ms']:.1f}ms "
        f"({fast_bench['clean_val']['fps']:.1f}fps) "
        f"noise={fast_bench['noise']['p50_ms']:.1f}ms "
        f"pos={fast_bench['pos_val']['p50_ms']:.1f}ms",
        flush=True,
    )


if __name__ == "__main__":
    main()
