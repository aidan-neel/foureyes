"""Defense v8 Fable: pure-RGB single-scale collapsed ConvNeXt-S + SwinV2-T pairs.

Every v8 candidate pairs the stripped r11a (ConvNeXt-S) and r11b (SwinV2-T) soups at one
`input_size` with `collapse_fpn=True`, `scales=(1.0,)`, pool12 scoring and the deployed
high-only cascade `(None, 4.0)`. `val` is scored with that exact cascade, so selection matches
deployment; each pair also gets a no-cascade twin that measures what the cascade changes.
"""

from __future__ import annotations

import json
import shutil
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import torch

from yolo_patch_forge.defense.detectors.segnet_v3 import V3DetectorEngine, V3InferenceConfig
from yolo_patch_forge.defense.lineage import sha256_file
from yolo_patch_forge.defense.v7_ablation import PIXEL_THRESHOLD, STRESS, val_metrics
from yolo_patch_forge.defense.v7_eval import (
    CONFIRM,
    GUARD_FUSIONS,
    POOL12,
    FusedV7Guard,
    bench_engine,
    export_rgb_only_checkpoint,
    fp16_finite_report,
    score_suite,
    suite_cache_path,
    v7_config,
)
from yolo_patch_forge.defense.v7_round2 import (
    REF,
    Candidate,
    Member,
    bench_canvases,
    candidate_cache,
    load_val_data,
    round2_report,
    round2_table,
)

V8_DIR = Path("runs/defense_v8")
V7_R2_CACHE = Path("runs/defense_v7/round2/selection_cache")
PRIOR_RESULTS = (
    Path("runs/defense_v7/held_out_results.json"),
    Path("runs/defense_v7/round2/held_out_results.json"),
)
CASCADE_HI = 4.0
NOCASCADE = "|nocascade"
REQUIRED_STRIP = {
    "r11a_soup_a50_rgb": Path("runs/defense_v6/soups/r11a_soup_a50.pt"),
    "r11b_soup_a50_rgb": Path("runs/defense_v6/soups/r11b_soup_a50.pt"),
}
EXTRA_STRIP = {
    "r10b_rgb": Path("runs/defense_v5/train_runs/r10b_convnext_s_v5_comp/last_ema.pt"),
    "r10c_rgb": Path("runs/defense_v5/train_runs/r10c_swinv2_t_v5_comp/last_ema.pt"),
}
PAIRS = (  # name, input_size, fusion, roi_alpha
    ("v6_SV2_rgb@512_prob_noRoI", 512, "prob", None),
    ("v6_SV2_rgb@512_softor_noRoI", 512, "soft_or", None),
    ("v6_SV2_rgb@576_prob_noRoI", 576, "prob", None),
    ("v6_SV2_rgb@576_softor_noRoI", 576, "soft_or", None),
    ("v6_SV2_rgb@640_prob_noRoI", 640, "prob", None),
    ("v6_SV2_rgb@640_softor_noRoI", 640, "soft_or", None),
    ("v6_SV2_rgb@512_prob_roi030", 512, "prob", 0.30),
    ("v6_SV2_rgb@576_prob_roi030", 576, "prob", 0.30),
)


def v8_config(
    checkpoints=(),
    *,
    fusion_mode: str = "prob",
    input_size: int = 512,
    roi_alpha: float | None = None,
    cascade_hi: float | None = CASCADE_HI,
) -> V3InferenceConfig:
    """The v7 single-scale collapsed shape plus soft_or and the high-only `(None, hi)` cascade."""
    if fusion_mode not in GUARD_FUSIONS:
        raise ValueError(f"v8 fusion must be one of {GUARD_FUSIONS}")
    base = v7_config(checkpoints, input_size=input_size, roi_alpha=roi_alpha).model_dump()
    zone = None if cascade_hi is None else (None, cascade_hi)
    return V3InferenceConfig.model_validate(
        {**base, "fusion_mode": fusion_mode, "cascade_gray_zone": zone}
    )


def cascade_hi_of(config: V3InferenceConfig) -> float | None:
    return config.cascade_gray_zone[1] if config.cascade_gray_zone else None


def prepare_v8_stripped(
    out_dir: Path,
    required: dict[str, Path] = REQUIRED_STRIP,
    extra: dict[str, Path] = EXTRA_STRIP,
) -> tuple[dict[str, Path], dict[str, str]]:
    """Pure-RGB copies at `<out_dir>/stripped/<key>.pt`; `extra` failures are only reported."""
    paths: dict[str, Path] = {}
    errors: dict[str, str] = {}
    for key, src in {**required, **extra}.items():
        dst = out_dir / "stripped" / f"{key}.pt"
        try:
            if not dst.is_file():
                export_rgb_only_checkpoint(src, dst)
            paths[key] = dst
        except (FileNotFoundError, ValueError) as error:
            if key in required:
                raise
            errors[key] = str(error)
    return paths, errors


def v8_plan(
    stripped: dict[str, Path], v6_inference: dict, cascade_hi: float | None = CASCADE_HI
) -> tuple[dict[str, Member], dict[str, Candidate]]:
    """`v6_fable_ref` plus the 8 pre-registered pure-RGB ConvNeXt-S + SwinV2-T pairs."""
    ref = V3InferenceConfig.model_validate(v6_inference)
    if ref.score_rule != POOL12:
        raise ValueError("v6 reference must score with pool12 to share the v7 scorer")
    pair = (("a", stripped["r11a_soup_a50_rgb"]), ("b", stripped["r11b_soup_a50_rgb"]))
    members = {"v6_ref": Member(ref, False)}
    cands = {REF: Candidate(("v6_ref",), "logit", ref)}
    for name, size, fusion, roi in PAIRS:
        keys = []
        for tag, path in pair:
            key = f"{tag}{size}" + ("" if roi is None else f"_roi{round(roi * 100):03d}")
            members.setdefault(key, Member(v7_config([path], input_size=size, roi_alpha=roi), True))
            keys.append(key)
        cfg = v8_config(
            [p for _, p in pair],
            fusion_mode=fusion,
            input_size=size,
            roi_alpha=roi,
            cascade_hi=cascade_hi,
        )
        cands[name] = Candidate(tuple(keys), fusion, cfg)
    return members, cands


def with_twins(cands: dict[str, Candidate]) -> dict[str, Candidate]:
    """Add a no-cascade twin of every cascaded pair (shares member logits, so it is free)."""
    out = dict(cands)
    for name, cand in cands.items():
        if len(cand.members) == 2 and cand.config.cascade_gray_zone is not None:
            twin = cand.config.model_copy(update={"cascade_gray_zone": None})
            out[name + NOCASCADE] = Candidate(cand.members, cand.fusion, twin)
    return out


def v8_cache(
    root: Path, suite: str, name: str, cand: Candidate, members: dict[str, Member], cap: int
) -> Path:
    """`v6_fable_ref` keeps the Round 2 key (so its cache is reusable); pairs add the cascade."""
    if len(cand.members) == 1:
        return candidate_cache(root, suite, name, cand, members, cap)
    used = [members[k] for k in cand.members]
    cfg = cand.config
    return suite_cache_path(
        root,
        suite,
        name,
        [p for m in used for p in m.config.checkpoints],
        cand.fusion,
        input_size=cfg.input_size,
        roi_alpha=cfg.roi_refine.blend_alpha if cfg.roi_refine else None,
        collapse_fpn=cfg.collapse_fpn,
        drop_forensics=all(m.drop_forensics for m in used),
        max_per_cell=cap,
        extra=(tuple(m.config.model_dump_json() for m in used), cfg.cascade_gray_zone),
    )


def _free(device: str) -> None:
    if device.startswith("cuda"):
        torch.cuda.empty_cache()


def _cached(root: Path, reuse: Path | None, suite: str, name: str, cand, members, cap: int):
    path = v8_cache(root, suite, name, cand, members, cap)
    old = None if reuse is None else v8_cache(reuse, suite, name, cand, members, cap)
    if not path.is_file() and old is not None and old.is_file():
        path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(old, path)
    return path


def score_v8(
    data: dict, members: dict[str, Member], cands: dict[str, Candidate], root: Path, args
) -> dict[str, dict[str, dict]]:
    """Per-suite score arrays; pairs are fused with their exact deployed cascade."""
    out: dict[str, dict[str, dict]] = {}
    engines: dict[str, V3DetectorEngine] = {}
    for suite, (records, _, folder) in data.items():
        out[suite], todo = {}, {}
        for name, cand in cands.items():
            path = _cached(root, args.reuse_cache, suite, name, cand, members, args.max_per_cell)
            if path.is_file():
                out[suite][name] = dict(np.load(path))
            else:
                todo[name] = (cand, path)
        if not todo:
            continue
        need = {k for cand, _ in todo.values() for k in cand.members}
        for key in need - engines.keys():
            engines[key] = V3DetectorEngine(members[key].config, args.device)
        specs = {n: (c.members, c.fusion, cascade_hi_of(c.config)) for n, (c, _) in todo.items()}
        scored = score_suite(
            records,
            folder,
            {k: engines[k] for k in need},
            specs,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
        )
        for name, (_, path) in todo.items():
            path.parent.mkdir(parents=True, exist_ok=True)
            np.savez(path, **scored[name])
            out[suite][name] = scored[name]
        print(f"[select] scored {suite}: {len(records)} frames x {len(todo)} candidates")
    engines.clear()
    _free(args.device)
    return out


def cascade_check(records, cascaded: dict, full: dict, cascaded_recall: float) -> dict:
    """How much the `(None, hi)` cascade moves `val` scores and Recall@5 vs full fusion."""
    diff = np.abs(np.asarray(cascaded["score"]) - np.asarray(full["score"]))
    nocascade = val_metrics(records, full)
    return {
        "frames_changed": float((diff > 1e-6).mean()),
        "max_abs_score_diff": float(diff.max()),
        "thr_at_5_nocascade": nocascade["thr_at_5"],
        "recall_at_5_nocascade": nocascade["recall_at_5"],
        "recall_at_5_delta": cascaded_recall - nocascade["recall_at_5"],
    }


def bench_v8(
    report: dict,
    cands: dict[str, Candidate],
    canvases: list[np.ndarray],
    device: str,
    compile_bench: bool,
) -> None:
    """Eager (and optionally `torch.compile`) latency, cascade 2nd-model rate, FP16 finiteness."""
    for name, cand in cands.items():
        engine = V3DetectorEngine(cand.config, device)
        bench = bench_engine(engine, canvases)
        if engine.cascade_total_frames:
            bench["secondary_rate"] = engine.cascade_secondary_calls / engine.cascade_total_frames
        report[name]["bench"] = bench
        report[name]["fp16"] = None
        if name != REF:
            guard = FusedV7Guard(engine.models, cand.fusion, cascade_hi_of(cand.config))
            report[name]["fp16"] = fp16_finite_report(guard, cand.config.input_size or 640, device)
        del engine
        _free(device)
        report[name]["compiled_bench"] = None
        if not (compile_bench and device.startswith("cuda")):
            continue
        try:
            compiled = V3DetectorEngine(
                cand.config.model_copy(update={"compile_models": True}), device
            )
            report[name]["compiled_bench"] = bench_engine(compiled, canvases, warmup=40)
            del compiled
        except Exception as error:  # noqa: BLE001 - a compile failure must not lose eager results
            report[name]["compiled_bench"] = {"error": str(error).splitlines()[0][:200]}
        _free(device)


def _ms(bench: dict | None) -> str:
    if not bench:
        return "skipped"
    if "error" in bench:
        return "error"
    return f"{bench['p50_ms']:.1f}/{bench['p95_ms']:.1f}"


def v8_table(report: dict) -> str:
    """The Round 2 recall-first table plus compiled latency and the cascade check."""
    lines = round2_table(report).splitlines()
    lines[0] += " compiled p50/p95 ms | 2nd-model rate | cascade: frames changed / dRecall@5 |"
    lines[1] += "---|---|---|"
    for row, entry in enumerate(report.values(), start=2):
        rate = (entry.get("bench") or {}).get("secondary_rate")
        check = entry.get("cascade_check")
        cell = (
            "n/a"
            if check is None
            else f"{check['frames_changed'] * 100:.1f}% / {check['recall_at_5_delta'] * 100:+.2f}"
        )
        rate_cell = "n/a" if rate is None else f"{rate * 100:.1f}%"
        lines[row] += f" {_ms(entry.get('compiled_bench'))} | {rate_cell} | {cell} |"
    return "\n".join(lines)


def select_v8(args) -> tuple[dict, str]:
    """Run the full v8 val protocol; returns the JSON payload and the markdown table."""
    sources = {"r11a_soup_a50_rgb": args.r11a_soup, "r11b_soup_a50_rgb": args.r11b_soup}
    extra = {"r10b_rgb": args.r10b, "r10c_rgb": args.r10c}
    stripped, strip_errors = prepare_v8_stripped(args.output_dir, sources, extra)
    v6 = json.loads(args.v6_frozen.read_text())
    members, cands = v8_plan(stripped, v6["inference"], args.cascade_hi)
    data = load_val_data(args.max_per_cell)
    scored = with_twins(cands)
    scores = score_v8(data, members, scored, args.output_dir / "selection_cache", args)
    report = round2_report(data, scores, cands, members)
    for name, cand in cands.items():
        report[name]["cascade_hi"] = cascade_hi_of(cand.config) if name != REF else None
        twin = scores["val"].get(name + NOCASCADE)
        if twin is not None:
            recall = report[name]["val"]["recall_at_5"]
            report[name]["cascade_check"] = cascade_check(
                data["val"][0], scores["val"][name], twin, recall
            )
    ref_thr, frozen_thr = report[REF]["val"]["thr_at_5"], float(v6["val"]["thr_at_5"])
    if abs(ref_thr - frozen_thr) > 1e-3:
        print(f"[select] WARNING: v6 ref thr@5 {ref_thr:.4f} != frozen {frozen_thr:.4f}")
    if not args.skip_bench:
        canvases = bench_canvases(data["val"][0], args.bench_frames)
        bench_v8(report, cands, canvases, args.device, args.bench_compile)
    protocol = {
        "version": "defense_v8",
        "reference": REF,
        "v6_frozen": {"path": str(args.v6_frozen), "sha256": sha256_file(args.v6_frozen)},
        "reuse_cache": None if args.reuse_cache is None else str(args.reuse_cache),
        "suites": ["val", *STRESS, *CONFIRM],
        "calibration": "v3_val_report domain-balanced val quantiles; unchanged elsewhere",
        "cascade": f"pairs scored with the deployed cascade_gray_zone=(None, {args.cascade_hi})",
        "cascade_check": "val score/Recall@5 change vs the same pair with full fusion",
        "recall_ci": "paired bootstrap over val positives, thresholds fixed, 2000 draws",
        "matched_fpr": "stress TPR at each suite's v6_fable_ref FPR@5 (negative quantile)",
        "stripped": {k: str(v) for k, v in stripped.items()},
        "strip_errors": strip_errors,
        "pixel_threshold": PIXEL_THRESHOLD,
        "max_per_cell": args.max_per_cell,
        "device": args.device,
        "bench_compile": bool(args.bench_compile),
        "created_utc": datetime.now(UTC).isoformat(),
    }
    return {"protocol": protocol, "candidates": report}, v8_table(report)
