"""Paired bootstrap of strict-gate (FPR 1%) and live-gate (FPR 5%) recall between two soup pairs.

`val` only. Each replicate resamples whole patch lineages and whole negative backgrounds, then
recalibrates both detectors' thresholds, so the interval covers calibration noise too.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from scripts.defense_v14_select import build_pair_engine
from yolo_patch_forge.defense.detectors.v3_scoring import score_logits
from yolo_patch_forge.defense.lineage import sha256_file
from yolo_patch_forge.defense.v3_metrics import _cached_ensemble, _ValData
from yolo_patch_forge.defense.v3_schema import V3_CACHE_DIR, read_v3_fit_index
from yolo_patch_forge.defense.v14_gate import paired_bootstrap

SCORES_DIR = Path("runs/defense_v14/scores")


def val_scores(rec: dict) -> dict[str, float]:
    """Per-sample `val` scores for one sweep record, cached by weights and cascade setting."""
    key = f"{sha256_file(Path(rec['ckpt_c']))[:12]}_{sha256_file(Path(rec['ckpt_s']))[:12]}"
    path = SCORES_DIR / f"{key}_cgz{rec['cgz_hi']:g}.json"
    if path.is_file():
        return json.loads(path.read_text())
    eng = build_pair_engine(Path(rec["ckpt_c"]), Path(rec["ckpt_s"]), float(rec["cgz_hi"]))
    data = _ValData("val", V3_CACHE_DIR)
    scores: list[float] = []
    with torch.inference_mode():
        for images, _ in DataLoader(data, batch_size=8):
            logits = _cached_ensemble(eng, images, [])
            scores.extend(score_logits(logits, eng.config.score_rule).cpu().tolist())
    out = {r.sample_id: s for r, s in zip(data.records, scores, strict=True)}
    del eng
    torch.cuda.empty_cache()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out))
    return out


def _load(spec: str) -> dict:
    path, name = spec.rsplit("::", 1)
    return next(r for r in json.loads(Path(path).read_text()) if r["name"] == name)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--a", required=True, help="Baseline as `<select.json>::<candidate>`")
    parser.add_argument("--b", required=True, help="Challenger as `<select.json>::<candidate>`")
    parser.add_argument("--reps", type=int, default=2000)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    records = read_v3_fit_index("val", V3_CACHE_DIR)
    rep = paired_bootstrap(records, val_scores(_load(args.a)), val_scores(_load(args.b)), args.reps)
    rep |= {"a": args.a, "b": args.b}
    args.out.write_text(json.dumps(rep, indent=2))
    print(json.dumps(rep, indent=2), flush=True)


if __name__ == "__main__":
    main()
