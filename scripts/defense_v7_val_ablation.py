"""Defense v7 phase-1 ablation, strictly on validation suites.

Scores every candidate on `val`, `val_physical_stress`, `val_webcam_stress` and
`val_motion_stress` only. Operating thresholds come from `val` with the frozen domain-balanced
protocol (`v3_val_report`, pixel threshold 0.30) and are applied unchanged to every stress cell.
Per-sample image logits (pool12 scores) and mask stats are cached per model configuration and
per fused ensemble, so sweeps never recompute or collide. Held-out suites are never read.
"""

from __future__ import annotations

import argparse
import copy
import functools
import hashlib
import json
import time
from collections import defaultdict
from pathlib import Path
from typing import NamedTuple

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from yolo_patch_forge.defense.detectors.segnet_v3 import (
    PatchSegNetV3,
    V3DetectorEngine,
    V3InferenceConfig,
    load_v3_checkpoint,
)
from yolo_patch_forge.defense.detectors.v3_roi_refine import RoiRefineConfig
from yolo_patch_forge.defense.detectors.v3_scoring import ScoreRule, _fuse_logits, score_logits
from yolo_patch_forge.defense.detectors.v7_fpn_collapse import collapse_fpn_eval
from yolo_patch_forge.defense.lineage import sha256_file
from yolo_patch_forge.defense.v3_metrics import sample_result
from yolo_patch_forge.defense.v3_schema import load_v3_sample
from yolo_patch_forge.defense.v7_ablation import (
    PIXEL_THRESHOLD,
    STRESS,
    VAL_CACHE,
    ValFrames,
    load_val_suite,
    markdown_table,
    paired_bootstrap,
    stress_metrics,
    val_metrics,
)

FROZEN_V6 = Path("runs/defense_v6/frozen_operating_points.json")
FROZEN = "v6_fable_frozen"
CKPTS = {
    "r11a_soup": "runs/defense_v6/soups/r11a_soup_a50.pt",
    "r11b_soup": "runs/defense_v6/soups/r11b_soup_a50.pt",
    "r11c": "runs/defense_v6/train_runs/r11c_convnext_t_v6_distilled/last_ema.pt",
    "r10b": "runs/defense_v5/train_runs/r10b_convnext_s_v5_comp/last_ema.pt",
    "r10c": "runs/defense_v5/train_runs/r10c_swinv2_t_v5_comp/last_ema.pt",
}
POOL12 = ScoreRule(kind="pool12")
BASELINE = "S r11a@512"


class Member(NamedTuple):
    alias: str
    size: int | None = 512
    roi: float | None = None
    collapse: bool = True
    drop_forensics: bool = False


class Candidate(NamedTuple):
    name: str
    members: tuple[Member, ...]
    fusion: str = "logit"


def _candidates(collapse: bool) -> list[Candidate]:
    def m(alias: str, size: int = 512, roi: float | None = None, drop: bool = False) -> Member:
        return Member(alias, size, roi, collapse, drop)

    s, t, v2, r10b = m("r11a_soup"), m("r11c"), m("r11b_soup"), m("r10b")
    out = [
        Candidate(BASELINE, (s,)),
        Candidate("S r11a@576", (m("r11a_soup", 576),)),
        Candidate("S r11a@640", (m("r11a_soup", 640),)),
        Candidate("S r11a@512 -forensics", (m("r11a_soup", drop=True),)),
        Candidate("S r10b@512", (r10b,)),
        Candidate("T r11c@512", (t,)),
        Candidate("T r11c@640", (m("r11c", 640),)),
        Candidate("V2 r11b@512", (v2,)),
        Candidate("V2 r10c@512", (m("r10c"),)),
        Candidate("S r11a@512 RoI a0.30", (m("r11a_soup", roi=0.30),)),
        Candidate("S r11a@512 RoI a0.65", (m("r11a_soup", roi=0.65),)),
    ]
    if collapse:
        out.append(Candidate("S r11a@512 uncollapsed", (s._replace(collapse=False),)))
    for partner, modes in ((s, ("prob", "logit", "soft_or")), (r10b, ("prob", "logit", "soft_or"))):
        out += [Candidate(f"T+{partner.alias}@512 {f}", (t, partner), f) for f in modes]
    out += [Candidate(f"T+r11b_soup@512 {f}", (t, v2), f) for f in ("prob", "logit")]
    out.append(Candidate("v6_fable frozen", (Member(FROZEN, None, 0.65, False),), "soft_or"))
    return out


@functools.cache
def _sha(path: str) -> str:
    return sha256_file(Path(path))[:16]


def _frozen_config() -> V3InferenceConfig:
    return V3InferenceConfig.model_validate(json.loads(FROZEN_V6.read_text())["inference"])


def _member_key(m: Member) -> tuple:
    paths = (
        [str(p) for p in _frozen_config().checkpoints] if m.alias == FROZEN else [CKPTS[m.alias]]
    )
    roi = "none" if m.roi is None else f"a{m.roi:.2f}"
    return (tuple(_sha(p) for p in paths), m.size, roi, m.collapse, m.drop_forensics)


def _cache_name(c: Candidate, max_per_cell: int) -> str:
    fusion = c.fusion if len(c.members) > 1 else "single"
    key = (tuple(_member_key(m) for m in c.members), fusion, max_per_cell, PIXEL_THRESHOLD)
    return hashlib.sha256(repr(key).encode()).hexdigest()[:24] + ".npz"


class _Models:
    def __init__(self, device: str) -> None:
        self.device = device
        self.base: dict[str, nn.Module] = {}
        self.ready: dict[tuple, nn.Module] = {}

    def get(self, m: Member) -> nn.Module:
        key = (m.alias, m.collapse, m.drop_forensics)
        if key not in self.ready:
            if m.alias not in self.base:
                self.base[m.alias] = load_v3_checkpoint(Path(CKPTS[m.alias]), self.device)
            model = self.base[m.alias]
            if m.drop_forensics and isinstance(model, PatchSegNetV3):
                model = copy.deepcopy(model)
                model.use_forensics, model.forensics, model.forensic_proj = False, None, None
            self.ready[key] = collapse_fpn_eval(model) if m.collapse else model
        return self.ready[key]


def _engine(members: tuple[Member, ...], fusion: str, models: _Models, device: str):
    if members[0].alias == FROZEN:
        return V3DetectorEngine(_frozen_config(), device)
    roi = members[0].roi
    cfg = V3InferenceConfig(
        weights=(1.0,) * len(members),
        input_size=members[0].size,
        roi_refine=None if roi is None else RoiRefineConfig(blend_alpha=roi, skip_above_logit=4.0),
        score_rule=POOL12,
        fusion_mode=fusion,
    )
    return V3DetectorEngine(cfg, device, models=[models.get(m) for m in members])


@torch.no_grad()
def _score_suite(suite: str, cands: list[Candidate], data, models: _Models, args) -> dict:
    records, _, folder = data
    root = args.output_dir / "cache" / suite
    root.mkdir(parents=True, exist_ok=True)
    out, todo = {}, []
    for c in cands:
        path = root / _cache_name(c, args.max_per_cell)
        if path.exists():
            out[c.name] = dict(np.load(path))
        else:
            todo.append((c, path))
    if not todo:
        return out

    members = list(dict.fromkeys(m for c, _ in todo for m in c.members))
    engines = {m: _engine((m,), "logit", models, args.device) for m in members}
    rows = {c.name: defaultdict(list) for c, _ in todo}
    loader = DataLoader(
        ValFrames(records, folder), batch_size=args.batch_size, num_workers=args.num_workers
    )
    cursor = 0
    for images, masks in loader:
        batch = images.float() / 255
        logits = {m: engine(batch)[1].float() for m, engine in engines.items()}
        recs, cursor = records[cursor : cursor + len(images)], cursor + len(images)
        for c, _ in todo:
            maps = [logits[m] for m in c.members]
            n = len(maps)
            fused = maps[0] if n == 1 else _fuse_logits(maps, (1 / n,) * n, c.fusion)
            scores = score_logits(fused, POOL12).cpu().numpy()
            preds = (fused.sigmoid() >= PIXEL_THRESHOLD).cpu().numpy()[:, 0]
            row = rows[c.name]
            for rec, pred, truth, score in zip(recs, preds, masks.numpy(), scores, strict=True):
                result = sample_result(rec, pred, truth, float(score))
                row["score"].append(result.score)
                row["iou"].append(np.nan if result.iou is None else result.iou)
                row["pred_pixels"].append(result.pred_pixels)
                row["fp_pixels"].append(result.fp_pixels_outside_gt)
    for c, path in todo:
        out[c.name] = {k: np.asarray(v) for k, v in rows[c.name].items()}
        np.savez(path, **out[c.name])
    del engines
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return out


@torch.no_grad()
def _bench(c: Candidate, models: _Models, args, canvases: list[np.ndarray]) -> dict:
    engine = _engine(c.members, c.fusion, models, args.device)

    def predict_canvas(canvas: np.ndarray) -> float:
        start = time.perf_counter()
        tensor = torch.from_numpy(canvas).permute(2, 0, 1).float().div(255.0).unsqueeze(0)
        probs, _, scores = engine(tensor)
        probs[0, 0].to("cpu", torch.float32).numpy()
        float(scores.reshape(-1)[0].item())
        return (time.perf_counter() - start) * 1000.0

    for canvas in canvases[:20]:
        predict_canvas(canvas)
    engine.reset_cascade_stats()
    times = np.asarray([predict_canvas(canvas) for canvas in canvases])
    p50, p95 = np.percentile(times, [50, 95]).tolist()
    return {
        "frames": len(times),
        "p50_ms": p50,
        "p95_ms": p95,
        "fps_p50": 1000.0 / max(p50, 1e-6),
        "cascade_secondary_calls": engine.cascade_secondary_calls,
        "cascade_total_frames": engine.cascade_total_frames,
    }


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--output-dir", type=Path, default=Path("runs/defense_v7/ablation"))
    parser.add_argument("--max-per-cell", type=int, default=0, help="0 keeps every sample")
    parser.add_argument("--skip-bench", action="store_true", help="skip the 200-frame latency run")
    parser.add_argument("--bench-frames", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--bootstrap", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--collapse-fpn", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--only", help="comma-separated candidate names (baseline always kept)")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    cands = _candidates(args.collapse_fpn)
    if args.only:
        keep = {BASELINE, *(name.strip() for name in args.only.split(","))}
        cands = [c for c in cands if c.name in keep]
    models = _Models(args.device)
    data = {suite: load_val_suite(suite, args.max_per_cell) for suite in ("val", *STRESS)}
    scores = {suite: _score_suite(suite, cands, data[suite], models, args) for suite in data}

    report, strata = {}, {}
    for c in cands:
        val = val_metrics(data["val"][0], scores["val"][c.name])
        entry = {"members": [m._asdict() for m in c.members], "fusion": c.fusion, "val": val}
        entry["stress"], strata[c.name] = {}, {}
        for suite in STRESS:
            records, cells, _ = data[suite]
            summary, cell_strata = stress_metrics(
                records, cells, scores[suite][c.name], val["thr_at_5"]
            )
            entry["stress"][suite] = summary
            strata[c.name].update({(suite, cell): v for cell, v in cell_strata.items()})
        report[c.name] = entry
    base_thr = report[BASELINE]["val"]["thr_at_5"]
    for c in cands:
        report[c.name]["bootstrap_vs_baseline"] = paired_bootstrap(
            strata[c.name],
            strata[BASELINE],
            report[c.name]["val"]["thr_at_5"],
            base_thr,
            args.bootstrap,
            args.seed,
        )
    if not args.skip_bench:
        val_records = data["val"][0]
        step = max(1, len(val_records) // args.bench_frames)
        picks = val_records[::step][: args.bench_frames]
        canvases = [load_v3_sample(r, VAL_CACHE).image for r in picks]
        for c in cands:
            report[c.name]["bench"] = _bench(c, models, args, canvases)

    frozen_val = json.loads(FROZEN_V6.read_text())["val"]
    payload = {
        "protocol": {
            "suites": ["val", *STRESS],
            "calibration": "v3_val_report domain-balanced val quantiles (frozen protocol)",
            "pixel_threshold": PIXEL_THRESHOLD,
            "score_rule": POOL12.model_dump(),
            "max_per_cell": args.max_per_cell,
            "device": args.device,
            "frozen_v6_fable_val": frozen_val,
        },
        "baseline": BASELINE,
        "candidates": report,
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    path = args.output_dir / "val_ablation_report.json"
    path.write_text(json.dumps(payload, indent=2) + "\n")
    print(markdown_table(report))
    print(f"\nwrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
