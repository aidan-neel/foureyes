"""Defense v7 Round 2: pre-registered pure-RGB candidates against the frozen v6 Fable reference.

The recall-first gate reads only `val`, `val_*_stress` and `val_confirm*`. It reports val
Recall@5% with a paired bootstrap CI against `v6_fable_ref`, worst-20%-lineage recall, stress
TPR at the reference's own FPR, and every confirm suite at unchanged val thresholds.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import torch

from yolo_patch_forge.defense.detectors.segnet_v3 import V3DetectorEngine, V3InferenceConfig
from yolo_patch_forge.defense.lineage import sha256_file
from yolo_patch_forge.defense.v3_schema import (
    POSITIVE_VAL_DOMAINS,
    V3SampleRecord,
    load_v3_sample,
)
from yolo_patch_forge.defense.v7_ablation import (
    PIXEL_THRESHOLD,
    STRESS,
    VAL_CACHE,
    load_val_suite,
    stress_metrics,
    val_metrics,
)
from yolo_patch_forge.defense.v7_eval import (
    CONFIRM,
    POOL12,
    V7_DIR,
    FusedV7Guard,
    bench_engine,
    cap_per_cell,
    export_rgb_only_checkpoint,
    fixed_threshold_metrics,
    fp16_finite_report,
    load_confirm_suite,
    matched_fpr_recall,
    score_suite,
    suite_cache_path,
    v7_config,
    worst_lineage_recall,
)

R2_DIR = V7_DIR / "round2"
V6_FROZEN = Path("runs/defense_v6/frozen_operating_points.json")
REF = "v6_fable_ref"
STRIP_SOURCES = {
    "r11a_rgb": Path("runs/defense_v6/soups/r11a_soup_a50.pt"),
    "r11b_rgb": Path("runs/defense_v6/soups/r11b_soup_a50.pt"),
}
TINY_PIXELS = 1024


@dataclass(frozen=True)
class Member:
    """One engine whose logits are shared by every candidate that lists it."""

    config: V3InferenceConfig
    drop_forensics: bool


@dataclass(frozen=True)
class Candidate:
    members: tuple[str, ...]
    fusion: str
    config: V3InferenceConfig


def load_val_data(max_per_cell: int) -> dict:
    """`val`, `val_*_stress` and `val_confirm*` records, cells and folders (no held-out data)."""
    data = {suite: load_val_suite(suite, max_per_cell) for suite in ("val", *STRESS)}
    for suite in CONFIRM:
        records, cells, folder = load_confirm_suite(suite)
        data[suite] = (*cap_per_cell(records, cells, max_per_cell), folder)
    return data


def bench_canvases(records: list[V3SampleRecord], frames: int) -> list[np.ndarray]:
    step = max(1, len(records) // frames)
    return [load_v3_sample(r, VAL_CACHE).image for r in records[::step][:frames]]


def prepare_stripped(out_dir: Path, sources: dict[str, Path] = STRIP_SOURCES) -> dict[str, Path]:
    """Pure-RGB copies in `<out_dir>/stripped/<stem>_rgb.pt`; existing files are reused."""
    paths = {}
    for key, src in sources.items():
        dst = out_dir / "stripped" / f"{src.stem}_rgb.pt"
        if not dst.is_file():
            if not src.is_file():
                raise FileNotFoundError(f"missing source checkpoint {src}")
            export_rgb_only_checkpoint(src, dst)
        paths[key] = dst
    return paths


def round2_plan(
    stripped: dict[str, Path], v6_inference: dict
) -> tuple[dict[str, Member], dict[str, Candidate]]:
    """The 7 pre-registered Round 2 candidates and the member engines they share."""
    ref = V3InferenceConfig.model_validate(v6_inference)
    if ref.score_rule != POOL12:
        raise ValueError("v6 reference must score with pool12 to share the v7 scorer")
    a, b = [stripped["r11a_rgb"]], [stripped["r11b_rgb"]]
    members = {
        "v6_ref": Member(ref, False),
        "a512_roi030": Member(v7_config(a, input_size=512, roi_alpha=0.30), True),
        "a512_roi045": Member(v7_config(a, input_size=512, roi_alpha=0.45), True),
        "a512_roi065": Member(v7_config(a, input_size=512, roi_alpha=0.65), True),
        "a576_roi030": Member(v7_config(a, input_size=576, roi_alpha=0.30), True),
        "a640": Member(v7_config(a, input_size=640), True),
        "a512": Member(v7_config(a, input_size=512), True),
        "b512": Member(v7_config(b, input_size=512), True),
    }
    singles = {
        REF: "v6_ref",
        "S_r11a_rgb@512_roi030": "a512_roi030",
        "S_r11a_rgb@512_roi045": "a512_roi045",
        "S_r11a_rgb@512_roi065": "a512_roi065",
        "S_r11a_rgb@576_roi030": "a576_roi030",
        "S_r11a_rgb@640_noRoI": "a640",
    }
    cands = {name: Candidate((key,), "logit", members[key].config) for name, key in singles.items()}
    pair = v7_config([*a, *b], fusion_mode="prob", input_size=512)
    cands["S+V2_r11ab_rgb@512_prob"] = Candidate(("a512", "b512"), "prob", pair)
    return members, cands


def candidate_cache(
    root: Path, suite: str, name: str, cand: Candidate, members: dict[str, Member], cap: int
) -> Path:
    used = [members[k] for k in cand.members]
    cfg = cand.config
    return suite_cache_path(
        root,
        suite,
        name,
        [p for m in used for p in m.config.checkpoints],
        cand.fusion if len(used) > 1 else cfg.fusion_mode,
        input_size=cfg.input_size,
        roi_alpha=cfg.roi_refine.blend_alpha if cfg.roi_refine else None,
        collapse_fpn=cfg.collapse_fpn,
        drop_forensics=all(m.drop_forensics for m in used),
        max_per_cell=cap,
        extra=tuple(m.config.model_dump_json() for m in used),
    )


def _free(device: str) -> None:
    if device.startswith("cuda"):
        torch.cuda.empty_cache()


def score_round2(
    data: dict, members: dict[str, Member], cands: dict[str, Candidate], root: Path, args
) -> dict[str, dict[str, dict]]:
    """Per-suite, per-candidate score arrays, cached by `candidate_cache`."""
    out: dict[str, dict[str, dict]] = {}
    engines: dict[str, V3DetectorEngine] = {}
    for suite, (records, _, folder) in data.items():
        out[suite], todo = {}, {}
        for name, cand in cands.items():
            path = candidate_cache(root, suite, name, cand, members, args.max_per_cell)
            if path.is_file():
                out[suite][name] = dict(np.load(path))
            else:
                todo[name] = (cand, path)
        need = {k for cand, _ in todo.values() for k in cand.members}
        for key in need - engines.keys():
            engines[key] = V3DetectorEngine(members[key].config, args.device)
        if not todo:
            continue
        scored = score_suite(
            records,
            folder,
            {k: engines[k] for k in need},
            {name: (cand.members, cand.fusion) for name, (cand, _) in todo.items()},
            batch_size=args.batch_size,
            num_workers=args.num_workers,
        )
        for name, (_, path) in todo.items():
            path.parent.mkdir(parents=True, exist_ok=True)
            np.savez(path, **scored[name])
            out[suite][name] = scored[name]
        print(f"[select-r2] scored {suite}: {len(records)} frames x {len(todo)} candidates")
    engines.clear()
    _free(args.device)
    return out


def _recall(scores: np.ndarray, mask: np.ndarray, thr: float) -> float | None:
    return float((scores[mask] >= thr).mean()) if mask.any() else None


def paired_recall_ci(
    cand: np.ndarray, base: np.ndarray, thr_c: float, thr_b: float, n: int = 2000, seed: int = 0
) -> list[float]:
    """Observed Recall delta and a paired percentile 95% CI over resampled positives."""
    hit_c, hit_b = (cand >= thr_c).astype(float), (base >= thr_b).astype(float)
    idx = np.random.default_rng(seed).integers(len(hit_c), size=(n, len(hit_c)))
    deltas = hit_c[idx].mean(1) - hit_b[idx].mean(1)
    lo, hi = np.percentile(deltas, [2.5, 97.5]).tolist()
    return [float(hit_c.mean() - hit_b.mean()), lo, hi]


def val_block(
    records: list[V3SampleRecord], arrays: dict, ref: dict | None, ref_thr5: float | None
) -> dict:
    """val metrics plus the Round 2 recall-first extras; `ref=None` marks the reference row."""
    base = val_metrics(records, arrays)
    thr5, thr1, scores = base["thr_at_5"], base["thr_at_1"], arrays["score"]
    pos = np.array([bool(r.label) and r.domain in POSITIVE_VAL_DOMAINS for r in records])
    tiny = pos & np.array([0 < r.visible_pixels < TINY_PIXELS for r in records])
    domain = np.array([r.domain for r in records])
    return {
        **base,
        "recall_at_5_delta_ci_vs_ref": [0.0, 0.0, 0.0]
        if ref is None or ref_thr5 is None
        else paired_recall_ci(scores[pos], ref["score"][pos], thr5, ref_thr5),
        "tiny_at_5": _recall(scores, tiny, thr5),
        "dust2_shirt_at_5": _recall(scores, pos & (domain == "dust2_shirt"), thr5),
        "cross_arch_at_5": _recall(scores, pos & (domain == "cross_arch"), thr5),
        "worst20_lineage_at_5": worst_lineage_recall(records, scores, thr5),
        "recall_at_1": _recall(scores, pos, thr1),
    }


def stress_block(records, cells, arrays: dict, thr5: float, target_fpr: float | None) -> dict:
    summary, _ = stress_metrics(records, cells, arrays, thr5)
    labels = np.array([bool(r.label) for r in records])
    pos, neg = arrays["score"][labels], arrays["score"][~labels]
    fpr = float((neg >= thr5).mean()) if len(neg) else None
    matched = None
    if target_fpr is not None and len(pos) and len(neg):
        matched = matched_fpr_recall(pos, neg, target_fpr)
    return {
        "tpr_at_5": float((pos >= thr5).mean()) if len(pos) else None,
        "fpr_at_5": fpr,
        "matched_fpr": target_fpr,
        "matched_tpr": matched,
        **{k: summary[k] for k in ("mean_recall", "worst_cell", "worst_recall", "mean_fpr")},
    }


def round2_report(
    data: dict, scores: dict, cands: dict[str, Candidate], members: dict[str, Member]
) -> dict[str, dict]:
    """Val, stress (fixed + matched-FPR) and confirm metrics; the reference row goes first."""
    order = [REF, *(n for n in cands if n != REF)]
    report: dict[str, dict] = {}
    for name in order:
        cand = cands[name]
        is_ref = name == REF
        ref_arrays = None if is_ref else scores["val"][REF]
        ref_thr = None if is_ref else report[REF]["val"]["thr_at_5"]
        val = val_block(data["val"][0], scores["val"][name], ref_arrays, ref_thr)
        paths = [p for k in cand.members for p in members[k].config.checkpoints]
        cfg = cand.config
        fusion = cand.fusion if len(cand.members) > 1 else cfg.fusion_mode
        entry: dict = {
            "members": [{"path": str(p), "sha256": sha256_file(Path(p))} for p in paths],
            "fusion": "single" if len(paths) == 1 else fusion,
            "input_size": cfg.input_size,
            "roi_alpha": cfg.roi_refine.blend_alpha if cfg.roi_refine else None,
            "inference": cfg.model_dump(mode="json"),
            "val": val,
            "stress": {},
            "confirm": {},
        }
        for suite in STRESS:
            records, cells, _ = data[suite]
            target = None if is_ref else report[REF]["stress"][suite]["fpr_at_5"]
            block = stress_block(records, cells, scores[suite][name], val["thr_at_5"], target)
            if is_ref:
                block |= {"matched_fpr": block["fpr_at_5"], "matched_tpr": block["tpr_at_5"]}
            entry["stress"][suite] = block
        for suite in CONFIRM:
            records, cells, _ = data[suite]
            entry["confirm"][suite] = fixed_threshold_metrics(
                records, cells, scores[suite][name]["score"], val["thr_at_5"], val["thr_at_1"]
            )
        report[name] = entry
    return report


def bench_round2(
    report: dict, cands: dict[str, Candidate], canvases: list[np.ndarray], device: str
) -> None:
    """200-frame latency for every candidate; FP16 finiteness of each coarse v7 guard."""
    for name, cand in cands.items():
        engine = V3DetectorEngine(cand.config, device)
        report[name]["bench"] = bench_engine(engine, canvases)
        if name == REF:
            report[name]["fp16"] = None
        else:
            guard = FusedV7Guard(engine.models, cand.fusion)
            report[name]["fp16"] = fp16_finite_report(guard, cand.config.input_size or 640, device)
        del engine
        _free(device)


def select_r2(args) -> tuple[dict, str]:
    """Run the full Round 2 val protocol; returns the JSON payload and the markdown table."""
    sources = {"r11a_rgb": args.r11a_soup, "r11b_rgb": args.r11b_soup}
    stripped = prepare_stripped(args.output_dir, sources)
    v6 = json.loads(args.v6_frozen.read_text())
    members, cands = round2_plan(stripped, v6["inference"])
    data = load_val_data(args.max_per_cell)
    scores = score_round2(data, members, cands, args.output_dir / "selection_cache", args)
    report = round2_report(data, scores, cands, members)
    ref_thr, frozen_thr = report[REF]["val"]["thr_at_5"], float(v6["val"]["thr_at_5"])
    if abs(ref_thr - frozen_thr) > 1e-3:
        print(f"[select-r2] WARNING: v6 ref thr@5 {ref_thr:.4f} != frozen {frozen_thr:.4f}")
    if not args.skip_bench:
        bench_round2(report, cands, bench_canvases(data["val"][0], args.bench_frames), args.device)
    protocol = {
        "round": 2,
        "reference": REF,
        "v6_frozen": {"path": str(args.v6_frozen), "sha256": sha256_file(args.v6_frozen)},
        "suites": ["val", *STRESS, *CONFIRM],
        "calibration": "v3_val_report domain-balanced val quantiles; unchanged elsewhere",
        "recall_ci": "paired bootstrap over val positives, thresholds fixed, 2000 draws",
        "matched_fpr": "stress TPR at each suite's v6_fable_ref FPR@5 (negative quantile)",
        "worst_lineage": "mean Recall@5 of the lowest ceil(20%) val positive lineages",
        "stripped": {k: str(v) for k, v in stripped.items()},
        "pixel_threshold": PIXEL_THRESHOLD,
        "max_per_cell": args.max_per_cell,
        "device": args.device,
        "created_utc": datetime.now(UTC).isoformat(),
    }
    return {"protocol": protocol, "candidates": report}, round2_table(report)


def _pct(value: float | None) -> str:
    return "n/a" if value is None else f"{value * 100:.1f}"


def round2_table(report: dict) -> str:
    head = (
        "| Candidate | thr@5 | Recall@5 | dRecall@5 vs ref [95% CI] | F1@5 | Tiny@5 | shirt@5 "
        "| cross@5 | worst20 lin@5 | Recall@1 | COCO FPR@5 | Phys/Web/Motion TPR (matched) "
        "| Confirm min TPR@5 / max FPR@5 | p50/p95 ms | FP16 |"
    )
    lines = [head, "|---" * 15 + "|"]
    for name, e in report.items():
        v, st, cf = e["val"], e["stress"], e["confirm"].values()
        d = v["recall_at_5_delta_ci_vs_ref"]
        stress = "/".join(
            f"{_pct(st[s]['tpr_at_5'])} ({_pct(st[s]['matched_tpr'])})" for s in STRESS
        )
        tprs = [c["tpr_at_5"] for c in cf if c["tpr_at_5"] is not None]
        fprs = [c["fpr_at_5"] for c in cf if c["fpr_at_5"] is not None]
        conf = f"{_pct(min(tprs, default=None))} / {_pct(max(fprs, default=None))}"
        bench = e.get("bench")
        ms = f"{bench['p50_ms']:.1f}/{bench['p95_ms']:.1f}" if bench else "skipped"
        fp16 = e.get("fp16")
        ok = "ref" if name == REF else "skipped" if fp16 is None else fp16["all_finite"]
        lines.append(
            f"| {name} | {v['thr_at_5']:.3f} | {_pct(v['recall_at_5'])} "
            f"| {d[0] * 100:+.1f} [{d[1] * 100:+.1f}, {d[2] * 100:+.1f}] | {_pct(v['f1_at_5'])} "
            f"| {_pct(v['tiny_at_5'])} | {_pct(v['dust2_shirt_at_5'])} "
            f"| {_pct(v['cross_arch_at_5'])} | {_pct(v['worst20_lineage_at_5'])} "
            f"| {_pct(v['recall_at_1'])} | {_pct(v['clean_coco_fpr_at_5'])} | {stress} "
            f"| {conf} | {ms} | {'ok' if ok is True else 'FAIL' if ok is False else ok} |"
        )
    return "\n".join(lines)
