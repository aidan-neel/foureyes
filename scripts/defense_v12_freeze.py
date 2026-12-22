"""Freeze the selected Defense v12 candidate into single-file bundles and operating points.

Verifies:
- SwinV2 integer `relative_position_index` buffer integrity (`int64`, `0..224`, `unique=225`).
- FP16 finiteness across 512, 576, and 640 on black, white, gray114, and random tensors.
- Single-model `v12_opus` fast operating point calibrated strictly on `val`.
- Canonical `defense_live_versions.py`-compatible `runs/defense_v12/frozen_operating_points.json`.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import shutil
import subprocess
import time
from pathlib import Path

import numpy as np
import torch
from PIL import ImageFile

from scripts.defense_v11_eval_dev import _summarize_val_report
from yolo_patch_forge.defense.detectors.segnet_v3 import (
    ScoreRule,
    V3DetectorEngine,
    V3InferenceConfig,
    load_v3_models,
)
from yolo_patch_forge.defense.detectors.v3_roi_refine import RoiRefineConfig
from yolo_patch_forge.defense.local_runner import save_cascade_bundle
from yolo_patch_forge.defense.v3_metrics import evaluate_v3
from yolo_patch_forge.defense.v3_schema import V3_CACHE_DIR

ImageFile.LOAD_TRUNCATED_IMAGES = True

V12_DIR = Path("runs/defense_v12")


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


def _verify_bundle_integrity(bundle_path: Path, device: str) -> dict:
    """Check SwinV2 relative_position_index and FP16 finiteness at 512/576/640."""
    models = load_v3_models((bundle_path,), device)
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
                        f"Corrupt SwinV2 buffer {name}: "
                        f"dtype={buf.dtype} min={mn} max={mx} uniq={uniq}"
                    )

    fp16_report: dict[str, dict] = {}
    all_finite = True
    dev_type = torch.device(device).type
    for size in (512, 576, 640):
        probes = {
            "black": torch.zeros(1, 3, size, size, device=device, dtype=torch.float32),
            "white": torch.ones(1, 3, size, size, device=device, dtype=torch.float32),
            "gray114": torch.full(
                (1, 3, size, size), 114.0 / 255.0, device=device, dtype=torch.float32
            ),
            "random": torch.rand(1, 3, size, size, device=device, dtype=torch.float32),
        }
        size_res: dict[str, dict] = {}
        for idx, m in enumerate(models):
            m.eval()
            for pname, inp in probes.items():
                with torch.inference_mode(), torch.autocast(dev_type, dtype=torch.float16):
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
        raise RuntimeError(f"FP16 finiteness check FAILED: {fp16_report}")
    del models
    torch.cuda.empty_cache()
    return {"all_finite": all_finite, "rpi_checked": len(rpi_checks), "fp16": fp16_report}


def _bench_engine(eng: V3DetectorEngine, *, warmup: int = 10, iters: int = 80) -> dict:
    sample = torch.rand(1, 3, 640, 640, device=eng.device)
    eng.cascade_secondary_calls = 0
    eng.cascade_total_frames = 0
    with torch.inference_mode():
        for _ in range(warmup):
            eng(sample)
        torch.cuda.synchronize()
        times: list[float] = []
        for _ in range(iters):
            t0 = time.perf_counter()
            eng(sample)
            torch.cuda.synchronize()
            times.append((time.perf_counter() - t0) * 1000.0)
    arr = np.asarray(times, dtype=np.float64)
    p50 = float(np.percentile(arr, 50))
    return {
        "frames": iters,
        "p50_ms": round(p50, 3),
        "p95_ms": round(float(np.percentile(arr, 95)), 3),
        "fps_p50": round(1000.0 / max(p50, 1e-6), 2),
        "secondary_rate": round(eng.cascade_secondary_calls / max(1, eng.cascade_total_frames), 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--candidate", type=str, required=True)
    parser.add_argument("--sel-json", type=Path, default=V12_DIR / "dev_selection.json")
    parser.add_argument("--device", type=str, default="cuda")
    args = parser.parse_args()

    sel = json.loads(args.sel_json.read_text())
    if args.candidate not in sel:
        raise SystemExit(f"Unknown candidate '{args.candidate}'. Available: {list(sel)}")
    cand = sel[args.candidate]
    p1, p2 = Path(cand["checkpoints"][0]), Path(cand["checkpoints"][1])
    wts = tuple(float(w) for w in cand["weights"])
    fmode = str(cand["fusion_mode"])
    cgz_raw = cand.get("cascade_gray_zone", [None, 6.5])
    cgz = tuple(cgz_raw) if cgz_raw is not None else None
    cfw = float(cand.get("cascade_fade_width", 2.0))

    exports = V12_DIR / "exports"
    exports.mkdir(parents=True, exist_ok=True)
    bundle_path = exports / "v12_fable.pt"
    opus_path = exports / "v12_opus.pt"
    save_cascade_bundle(bundle_path, (p1, p2), version="v12", label="v12_fable")
    shutil.copy2(p1, opus_path)

    integrity = _verify_bundle_integrity(bundle_path, args.device)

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
        "weights": list(wts),
        "scales": [0.8, 1.0],
        "hflip": False,
        "roi_refine": roi_dict,
        "score_rule": rule_dict,
        "fusion_mode": fmode,
        "scale_fusion": "max",
        "cascade_gray_zone": list(cgz) if cgz is not None else None,
        "cascade_fade_width": cfw,
        "input_size": None,
        "mps_fp16": True,
        "compile_models": False,
        "collapse_fpn": False,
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
        "compile_models": False,
        "collapse_fpn": False,
    }

    # Verify bit-exact bundle parity on `val` & benchmark speed
    fable_cfg = V3InferenceConfig(
        checkpoints=(bundle_path,),
        weights=wts,
        scales=(0.8, 1.0),
        hflip=False,
        roi_refine=RoiRefineConfig(**roi_dict),
        score_rule=ScoreRule(kind="pool12"),
        fusion_mode=fmode,  # type: ignore[arg-type]
        scale_fusion="max",
        cascade_gray_zone=cgz,
        cascade_fade_width=cfw,
        input_size=None,
    )
    eng = V3DetectorEngine(fable_cfg, device=args.device)
    fable_val = evaluate_v3(eng, "val", cache_dir=V3_CACHE_DIR, pixel_threshold=0.25)
    thr5_diff = abs(float(fable_val.thr_at_5) - float(cand["thr_at_5"]))
    if thr5_diff > 5e-3:
        raise RuntimeError(
            f"Bundle parity mismatch on val: packed thr5={fable_val.thr_at_5:.5f} "
            f"vs selected thr5={cand['thr_at_5']:.5f} (diff={thr5_diff:.5f})"
        )
    dev_rep = dict(cand)
    dev_rep["thr_at_5"] = float(fable_val.thr_at_5)
    dev_rep["thr_at_1"] = float(fable_val.thr_at_1)
    dev_rep["bundle_parity_thr5_diff"] = thr5_diff
    fable_bench = _bench_engine(eng)
    del eng
    torch.cuda.empty_cache()

    # Calibrate fast single-model v12_opus strictly on `val`
    fast_cfg = V3InferenceConfig(
        checkpoints=(opus_path,),
        weights=(1.0,),
        scales=(1.0,),
        hflip=False,
        roi_refine=RoiRefineConfig(**roi_dict),
        score_rule=ScoreRule(kind="pool12"),
        fusion_mode="prob",
        scale_fusion="mean",
        cascade_gray_zone=None,
        input_size=512,
    )
    fast_eng = V3DetectorEngine(fast_cfg, device=args.device)
    fast_val = evaluate_v3(fast_eng, "val", cache_dir=V3_CACHE_DIR, batch_size=8)
    fast_summary = _summarize_val_report(fast_val)
    fast_bench = _bench_engine(fast_eng)
    del fast_eng
    torch.cuda.empty_cache()

    git_head, git_dirty = _git_head()
    op = {
        "version": "defense_v12",
        "release_prefix": "v12",
        "label": "v12_fable",
        "candidate": args.candidate,
        "frozen_utc": dt.datetime.now(dt.UTC).isoformat(),
        "git_head": git_head,
        "git_dirty": git_dirty,
        "bundle_path": str(bundle_path),
        "sha256": _sha256(bundle_path),
        "checkpoints": {
            str(bundle_path): _sha256(bundle_path),
            str(opus_path): _sha256(opus_path),
        },
        "sources": {str(p1): _sha256(p1), str(p2): _sha256(p2)},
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
            "candidate": args.candidate,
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
    op_path = V12_DIR / "frozen_operating_points.json"
    op_path.write_text(json.dumps(op, indent=2))
    print(f"Froze v12 -> {op_path}", flush=True)
    print(
        f"  v12_fable: thr@5={dev_rep['thr_at_5']:.4f} "
        f"val={dev_rep['val']['tpr_at_5'] * 100:.2f}% "
        f"(parity_diff={dev_rep['bundle_parity_thr5_diff']:.2e}) "
        f"bench={fable_bench['p50_ms']:.1f}ms ({fable_bench['fps_p50']:.1f} FPS)",
        flush=True,
    )
    print(
        f"  v12_opus:  thr@5={fast_val.thr_at_5:.4f} val={fast_summary['tpr_at_5'] * 100:.2f}% "
        f"bench={fast_bench['p50_ms']:.1f}ms ({fast_bench['fps_p50']:.1f} FPS)",
        flush=True,
    )


if __name__ == "__main__":
    main()
