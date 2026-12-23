"""Reusable GPU latency & v12-parity benchmark harness for Defense v13 performance rounds."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from yolo_patch_forge.defense.detectors.segnet_v3 import (
    ScoreRule,
    V3DetectorEngine,
    V3InferenceConfig,
)
from yolo_patch_forge.defense.detectors.v3_roi_refine import RoiRefineConfig
from yolo_patch_forge.defense.v3_letterbox import letterbox_rgb

V12_OP = Path("runs/defense_v12/frozen_operating_points.json")
V13_DIR = Path("runs/defense_v13")
REF_PATH = V13_DIR / "v12_ref_outputs.pt"
ROUNDS_JSON = V13_DIR / "rounds.json"
VAL_IDX = Path("runs/defense_v4/cache/v3_shadow/val/index.jsonl")


def load_val_probe_frames(n_each: int = 12) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    clean_imgs: list[torch.Tensor] = []
    pos_imgs: list[torch.Tensor] = []
    for line in VAL_IDX.read_text().splitlines():
        rec = json.loads(line)
        p = Path(rec["image_path"])
        if not p.is_file():
            p = VAL_IDX.parent / p
        if not p.is_file():
            continue
        lbl = rec.get("label")
        if lbl == 0 and len(clean_imgs) < n_each:
            arr = np.asarray(Image.open(p).convert("RGB"))
            canv, _ = letterbox_rgb(arr, 640)
            t = torch.from_numpy(canv.copy()).permute(2, 0, 1).float().div(255.0).unsqueeze(0)
            clean_imgs.append(t.cuda())
        elif lbl == 1 and len(pos_imgs) < n_each:
            arr = np.asarray(Image.open(p).convert("RGB"))
            canv, _ = letterbox_rgb(arr, 640)
            t = torch.from_numpy(canv.copy()).permute(2, 0, 1).float().div(255.0).unsqueeze(0)
            pos_imgs.append(t.cuda())
        if len(clean_imgs) >= n_each and len(pos_imgs) >= n_each:
            break
    return clean_imgs, pos_imgs


def build_engine(inf_dict: dict, overrides: dict | None = None) -> V3DetectorEngine:
    d = dict(inf_dict)
    if overrides:
        d.update(overrides)
    d["checkpoints"] = tuple(Path(p) for p in d["checkpoints"])
    if isinstance(d.get("roi_refine"), dict):
        d["roi_refine"] = RoiRefineConfig(**d["roi_refine"])
    elif d.get("roi_refine") is None:
        d["roi_refine"] = None
    if isinstance(d.get("score_rule"), dict):
        d["score_rule"] = ScoreRule(**d["score_rule"])
    return V3DetectorEngine(V3InferenceConfig(**d), device="cuda")


def bench_suite(
    eng: V3DetectorEngine,
    clean_imgs: list[torch.Tensor],
    pos_imgs: list[torch.Tensor],
    *,
    noise_iters: int = 30,
    val_repeats: int = 3,
    ref_scores: torch.Tensor | None = None,
) -> tuple[dict, torch.Tensor]:
    g = torch.Generator(device="cuda").manual_seed(1337)
    noise_pool = [torch.rand(1, 3, 640, 640, device="cuda", generator=g) for _ in range(8)]

    with torch.inference_mode():
        for i in range(8):
            eng(noise_pool[i % len(noise_pool)])
        torch.cuda.synchronize()

    out: dict[str, object] = {}
    scores_all: list[float] = []
    for tag, samples in [
        ("noise", [noise_pool[i % len(noise_pool)] for i in range(noise_iters)]),
        ("clean_val", clean_imgs * val_repeats),
        ("pos_val", pos_imgs * val_repeats),
    ]:
        eng.reset_cascade_stats()
        torch.cuda.reset_peak_memory_stats()
        times: list[float] = []
        with torch.inference_mode():
            for idx, s in enumerate(samples):
                t0 = time.perf_counter()
                _, _, sc = eng(s)
                torch.cuda.synchronize()
                times.append((time.perf_counter() - t0) * 1000.0)
                if tag in ("clean_val", "pos_val") and idx < 12:
                    scores_all.append(float(sc.reshape(-1)[0].item()))
        arr = np.asarray(times, dtype=np.float64)
        p50 = float(np.percentile(arr, 50))
        p95 = float(np.percentile(arr, 95))
        out[tag] = {
            "p50_ms": round(p50, 2),
            "p95_ms": round(p95, 2),
            "mean_ms": round(float(arr.mean()), 2),
            "fps": round(1000.0 / max(p50, 1e-6), 1),
            "sec_rate": round(eng.cascade_secondary_calls / max(1, eng.cascade_total_frames), 3),
            "vram_mb": round(torch.cuda.max_memory_allocated() / 1048576.0, 1),
        }
    scores_t = torch.tensor(scores_all, dtype=torch.float32)
    if ref_scores is not None:
        diff = (scores_t - ref_scores).abs()
        out["parity"] = {
            "max_abs_score_diff": round(float(diff.max().item()), 6),
            "mean_abs_score_diff": round(float(diff.mean().item()), 6),
        }
    return out, scores_t


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--round", required=True)
    parser.add_argument("--label", required=True)
    parser.add_argument("--save-ref", action="store_true")
    parser.add_argument("--fable-override", type=str, default="{}")
    parser.add_argument("--opus-override", type=str, default="{}")
    args = parser.parse_args()

    op = json.loads(V12_OP.read_text())
    fable_ov = json.loads(args.fable_override)
    opus_ov = json.loads(args.opus_override)
    clean_imgs, pos_imgs = load_val_probe_frames(12)
    ref = torch.load(REF_PATH, map_location="cpu", weights_only=True) if REF_PATH.is_file() else {}

    row: dict[str, object] = {
        "round": args.round,
        "label": args.label,
        "fable_override": fable_ov,
        "opus_override": opus_ov,
    }
    new_ref: dict[str, torch.Tensor] = {}

    for tier, key, ov in [
        ("fable", "inference", fable_ov),
        ("opus", "fast_inference", opus_ov),
    ]:
        eng = build_engine(op[key], ov)
        res, sc = bench_suite(eng, clean_imgs, pos_imgs, ref_scores=ref.get(tier))
        row[tier] = res
        new_ref[tier] = sc
        p = res.get("parity") or {}
        d_str = f" max_d={p['max_abs_score_diff']:.5f}" if p else ""
        print(
            f"[{args.round} {args.label}] {tier:5s} | "
            f"noise={res['noise']['p50_ms']:6.2f}ms ({res['noise']['fps']:5.1f}fps) | "
            f"clean={res['clean_val']['p50_ms']:6.2f}ms ({res['clean_val']['fps']:5.1f}fps) | "
            f"pos={res['pos_val']['p50_ms']:6.2f}ms ({res['pos_val']['fps']:5.1f}fps) | "
            f"vram={res['noise']['vram_mb']:.0f}MB{d_str}",
            flush=True,
        )
        del eng
        torch.cuda.empty_cache()

    if args.save_ref:
        REF_PATH.parent.mkdir(parents=True, exist_ok=True)
        torch.save(new_ref, REF_PATH)

    history = json.loads(ROUNDS_JSON.read_text()) if ROUNDS_JSON.is_file() else []
    history = [h for h in history if h.get("round") != args.round]
    history.append(row)
    ROUNDS_JSON.write_text(json.dumps(history, indent=2))


if __name__ == "__main__":
    main()
