"""Defense v7 Fable: val-only selection, freeze + fused export, and one-shot held-out evaluation.

`select`   scores candidates on `val`, `val_*_stress` and `val_confirm*` only (val thresholds,
           unchanged on every other suite), benches 200 frames and checks FP16 finiteness.
`select-r2` scores the 7 pre-registered Round 2 pure-RGB candidates against `v6_fable_ref`.
`freeze`   bundles the chosen checkpoints, exports a fused TorchScript guard with FP32 parity
           and FP16 finite checks, and writes `frozen_operating_points.json`.
`held-out` reads only the frozen file and scores every held-out suite plus the 22-frame
           `recorded` anti-regression gate, exactly once.
"""

from __future__ import annotations

import argparse
import json
import shutil
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from yolo_patch_forge.defense.calibrate import git_state
from yolo_patch_forge.defense.lineage import sha256_file
from yolo_patch_forge.defense.v7_ablation import (
    PIXEL_THRESHOLD,
    STRESS,
    stress_metrics,
    val_metrics,
)
from yolo_patch_forge.defense.v7_eval import (
    CONFIRM,
    FUSIONS,
    V7_DIR,
    FusedV7Guard,
    bench_engine,
    engine_parity,
    export_torchscript,
    fixed_threshold_metrics,
    fp16_finite_report,
    load_collapsed,
    score_suite,
    selection_table,
    soup_checkpoints,
    suite_cache_path,
    v7_config,
    v7_engine,
)
from yolo_patch_forge.defense.v7_round2 import bench_canvases, load_val_data

FROZEN_NAME = "frozen_operating_points.json"
RESULTS_NAME = "held_out_results.json"
DOCS_COPY = Path("docs/DEFENSE_V7_OPERATING_POINTS.json")
TRAIN = V7_DIR / "train_runs"
DEFAULTS = {
    "r12a": TRAIN / "r12a_convnext_s_v7" / "last_ema.pt",
    "r12b": TRAIN / "r12b_convnext_t_v7" / "last_ema.pt",
    "r11a_soup": Path("runs/defense_v6/soups/r11a_soup_a50.pt"),
    "r11c": Path("runs/defense_v6/train_runs/r11c_convnext_t_v6_distilled/last_ema.pt"),
}
MITIGATION = {
    "gate_fpr": 0.05,
    "dilation_px": 12,
    "fill": "gray",
    "alt_fill": "svd80",
    "suppress_inside": True,
}
PARITY_TOL = 1e-4


def _write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def _candidates(args) -> tuple[dict[str, Path], dict[str, tuple[tuple[str, ...], str]]]:
    paths = {"r12a": args.r12a, "r12b": args.r12b}
    cands = {"S r12a@512": (("r12a",), "logit"), "T r12b@512": (("r12b",), "logit")}
    for fusion in FUSIONS:
        cands[f"T+S r12b+r12a@512 {fusion}"] = (("r12b", "r12a"), fusion)
    if args.soups:
        soups = args.output_dir / "soups"
        paths["s_soup"] = soup_checkpoints(args.r12a, args.r11a_soup, soups / "r12a_r11a_a50.pt")
        paths["t_soup"] = soup_checkpoints(args.r12b, args.r11c, soups / "r12b_r11c_a50.pt")
        cands["S soup(r12a,r11a)@512"] = (("s_soup",), "logit")
        cands["T soup(r12b,r11c)@512"] = (("t_soup",), "logit")
        for fusion in FUSIONS:
            cands[f"T+S soups@512 {fusion}"] = (("t_soup", "s_soup"), fusion)
    missing = [str(p) for p in paths.values() if not p.is_file()]
    if missing:
        raise SystemExit(f"missing checkpoints: {', '.join(missing)}")
    return paths, cands


def _score_all(args, paths, cands, data) -> dict[str, dict[str, dict]]:
    models: dict[str, object] = {}
    engines: dict = {}
    root = args.output_dir / "selection_cache"
    out: dict[str, dict[str, dict]] = {}
    for suite, (records, _, folder) in data.items():
        out[suite], todo = {}, {}
        for name, (keys, fusion) in cands.items():
            path = suite_cache_path(
                root,
                suite,
                name,
                [paths[k] for k in keys],
                fusion,
                input_size=args.input_size,
                max_per_cell=args.max_per_cell,
            )
            if path.is_file():
                out[suite][name] = dict(np.load(path))
            else:
                todo[name] = ((keys, fusion), path)
        if not todo:
            continue
        for key in {k for (keys, _), _ in todo.values() for k in keys}:
            if key not in models:
                models[key] = load_collapsed([paths[key]], args.device)[0]
                engines[key] = v7_engine([models[key]], args.device, input_size=args.input_size)
        need = {k for (keys, _), _ in todo.values() for k in keys}
        scored = score_suite(
            records,
            folder,
            {k: engines[k] for k in need},
            {name: spec for name, (spec, _) in todo.items()},
            batch_size=args.batch_size,
            num_workers=args.num_workers,
        )
        for name, (_, path) in todo.items():
            path.parent.mkdir(parents=True, exist_ok=True)
            np.savez(path, **scored[name])
            out[suite][name] = scored[name]
        print(f"[select] scored {suite}: {len(records)} frames x {len(todo)} candidates")
    return out


def cmd_select(args) -> int:
    paths, cands = _candidates(args)
    data = load_val_data(args.max_per_cell)
    scores = _score_all(args, paths, cands, data)

    report = {}
    for name, (keys, fusion) in cands.items():
        val = val_metrics(data["val"][0], scores["val"][name])
        entry: dict = {
            "members": [
                {"key": k, "path": str(paths[k]), "sha256": sha256_file(paths[k])} for k in keys
            ],
            "fusion": fusion if len(keys) > 1 else "single",
            "input_size": args.input_size,
            "val": val,
            "stress": {},
            "confirm": {},
        }
        for suite in STRESS:
            records, cells, _ = data[suite]
            entry["stress"][suite] = stress_metrics(
                records, cells, scores[suite][name], val["thr_at_5"]
            )[0]
        for suite in CONFIRM:
            records, cells, _ = data[suite]
            entry["confirm"][suite] = fixed_threshold_metrics(
                records, cells, scores[suite][name]["score"], val["thr_at_5"], val["thr_at_1"]
            )
        report[name] = entry

    if not args.skip_bench:
        canvases = bench_canvases(data["val"][0], args.bench_frames)
        for name, (keys, fusion) in cands.items():
            models = load_collapsed([paths[k] for k in keys], args.device)
            engine = v7_engine(models, args.device, fusion_mode=fusion, input_size=args.input_size)
            report[name]["bench"] = bench_engine(engine, canvases)
            guard = FusedV7Guard(models, fusion)
            report[name]["fp16"] = fp16_finite_report(guard, args.input_size, args.device)

    payload = {
        "protocol": {
            "suites": ["val", *STRESS, *CONFIRM],
            "calibration": "v3_val_report domain-balanced val quantiles; unchanged elsewhere",
            "pixel_threshold": PIXEL_THRESHOLD,
            "inference": v7_config(input_size=args.input_size).model_dump(mode="json"),
            "max_per_cell": args.max_per_cell,
            "device": args.device,
            "created_utc": datetime.now(UTC).isoformat(),
        },
        "candidates": report,
    }
    path = args.output_dir / "val_selection_summary.json"
    _write_json(path, payload)
    print(selection_table(report))
    print(f"\nwrote {path}")
    return 0


def cmd_select_r2(args) -> int:
    from yolo_patch_forge.defense.v7_round2 import select_r2

    payload, table = select_r2(args)
    path = args.output_dir / "val_selection_r2.json"
    _write_json(path, payload)
    print(table)
    print(f"\nwrote {path}")
    return 0


def _match_summary(
    summary: dict, shas: list[str], fusion: str, input_size: int, roi_alpha: float | None
) -> tuple[str, dict] | None:
    want_fusion = fusion if len(shas) > 1 else "single"
    for name, entry in summary.get("candidates", {}).items():
        have = sorted(m["sha256"] for m in entry["members"])
        same = (entry.get("input_size", input_size), entry.get("roi_alpha")) == (
            input_size,
            roi_alpha,
        )
        if same and have == sorted(shas) and entry["fusion"] == want_fusion:
            return name, entry
    return None


def cmd_freeze(args) -> int:
    out_dir: Path = args.output_dir
    if (out_dir / RESULTS_NAME).exists():
        raise SystemExit(f"{out_dir / RESULTS_NAME} exists: refusing to re-freeze after held-out")
    sources = [Path(p) for p in args.checkpoints.split(",") if p.strip()]
    if args.roi_alpha is not None and len(sources) != 1:
        raise SystemExit("--roi-alpha needs exactly one checkpoint")
    head, dirty = git_state(Path("."))
    if dirty and not args.allow_dirty:
        raise SystemExit("commit defense code before freezing (or pass --allow-dirty)")
    if not 1 <= len(sources) <= 2 or not all(p.is_file() for p in sources):
        raise SystemExit("--checkpoints needs one or two existing checkpoint paths")
    source_shas = {str(p): sha256_file(p) for p in sources}

    exports = out_dir / "exports"
    bundle = exports / f"{args.label}.pt"
    if len(sources) == 2:
        from yolo_patch_forge.defense.local_runner import save_cascade_bundle

        save_cascade_bundle(
            bundle, (sources[0], sources[1]), version="defense_v7", label=args.label
        )
    else:
        exports.mkdir(parents=True, exist_ok=True)
        shutil.copy2(sources[0], bundle)

    from yolo_patch_forge.defense.detectors.segnet_v3 import load_v3_models

    models = load_collapsed([bundle], "cpu")
    if len(models) != len(sources):
        raise SystemExit(f"{bundle} unpacked {len(models)} models, expected {len(sources)}")
    guard = FusedV7Guard(models, args.fusion_mode)
    ts = export_torchscript(guard, args.input_size, exports / f"{args.label}_ts.pt")
    engine = v7_engine(
        load_v3_models([bundle], "cpu"),
        "cpu",
        fusion_mode=args.fusion_mode,
        input_size=args.input_size,
    )
    ts["engine_parity_max_abs_diff"] = engine_parity(guard, engine, args.input_size)
    ts["scope"] = "full" if args.roi_alpha is None else "coarse (RoI refine runs in the engine)"
    fp16 = fp16_finite_report(guard, args.input_size, args.device)
    print(
        f"[freeze] torchscript parity {ts['max_abs_diff']:.2e}, engine parity "
        f"{ts['engine_parity_max_abs_diff']:.2e}, fp16 finite {fp16['all_finite']}"
    )
    if max(ts["max_abs_diff"], ts["engine_parity_max_abs_diff"]) >= PARITY_TOL:
        raise SystemExit(f"FP32 parity failed (>= {PARITY_TOL}): {ts}")
    if not fp16["all_finite"]:
        raise SystemExit(f"FP16 outputs are not finite: {fp16}")

    summary = json.loads(args.val_summary.read_text())
    match = _match_summary(
        summary, list(source_shas.values()), args.fusion_mode, args.input_size, args.roi_alpha
    )
    val = {
        "thr_at_1": args.thr_at_1,
        "thr_at_5": args.thr_at_5,
        "pixel_threshold": PIXEL_THRESHOLD,
        "flagged_pixel_threshold": 0.15,
    }
    if match is None:
        print(f"[freeze] WARNING: no candidate in {args.val_summary} matches these checkpoints")
    else:
        name, entry = match
        for key in ("thr_at_1", "thr_at_5"):
            if abs(entry["val"][key] - val[key]) > 1e-4:
                raise SystemExit(f"{key}={val[key]} disagrees with {name}: {entry['val'][key]}")
        val |= {"candidate": name, "val_metrics": entry["val"], "stress": entry["stress"]}
        val |= {"confirm": entry["confirm"], "bench": entry.get("bench")}

    config = v7_config(
        [bundle], fusion_mode=args.fusion_mode, input_size=args.input_size, roi_alpha=args.roi_alpha
    )
    roi = config.roi_refine.model_dump(mode="json") if config.roi_refine else None
    frozen = {
        "version": "defense_v7",
        "release_prefix": "v7",
        "label": args.label,
        "frozen_utc": datetime.now(UTC).isoformat(),
        "git_head": head,
        "git_dirty": dirty,
        "checkpoints": {str(bundle): sha256_file(bundle), ts["path"]: ts["sha256"]},
        "sources": source_shas,
        "collapse_fpn": True,
        "input_size": args.input_size,
        "roi_refine": roi,
        "scales": [1.0],
        "fusion_mode": args.fusion_mode,
        "inference": config.model_dump(mode="json"),
        "val": val,
        "val_summary": {"path": str(args.val_summary), "sha256": sha256_file(args.val_summary)},
        "mitigation": MITIGATION,
        "export": {"torchscript": ts, "fp16": fp16},
    }
    _write_json(out_dir / FROZEN_NAME, frozen)
    _write_json(args.docs_path, frozen)
    print(f"wrote {out_dir / FROZEN_NAME} and {args.docs_path}")
    return 0


def cmd_held_out(args) -> int:
    from yolo_patch_forge.defense.detectors.segnet_v3 import V3DetectorEngine, V3InferenceConfig
    from yolo_patch_forge.defense.v7_heldout import (
        GENUINE,
        HELD_OUT,
        load_held_out,
        per_frame_rows,
        physical_score,
        prior_recorded_hits,
        recorded_gate,
        render_recorded_contact,
        score_frames,
        suite_metrics,
    )

    out_dir: Path = args.output_dir
    frozen_path = out_dir / FROZEN_NAME
    if not frozen_path.is_file():
        raise SystemExit(f"{frozen_path} missing: run `freeze` before any held-out evaluation")
    if (out_dir / RESULTS_NAME).exists():
        raise SystemExit(f"{out_dir / RESULTS_NAME} exists: held-out evaluation is one-shot")
    if args.smoke and out_dir.resolve() == V7_DIR.resolve():
        raise SystemExit("--smoke is for debugging only and refuses the canonical v7 dir")
    frozen = json.loads(frozen_path.read_text())
    for name, digest in frozen["checkpoints"].items():
        if sha256_file(Path(name)) != digest:
            raise SystemExit(f"{name} changed since freeze; restore the frozen file")
    head, _ = git_state(Path("."))
    if head != frozen["git_head"]:
        print(f"[held-out] WARNING: HEAD {head[:10]} != frozen {frozen['git_head'][:10]}")

    thr5, thr1 = float(frozen["val"]["thr_at_5"]), float(frozen["val"]["thr_at_1"])
    pixel = float(frozen["val"]["pixel_threshold"])
    flagged = float(frozen["val"]["flagged_pixel_threshold"])
    engine = V3DetectorEngine(V3InferenceConfig.model_validate(frozen["inference"]), args.device)
    results: dict = {"label": frozen["label"], "thr_at_5": thr5, "thr_at_1": thr1, "suites": {}}
    rows: list[dict] = []
    for suite in (*HELD_OUT, "recorded"):
        records, cache = load_held_out(suite)
        if args.smoke and suite != "recorded":
            records = records[: args.smoke]
        keep = set(GENUINE) if suite == "recorded" else set()
        frames = score_frames(
            engine,
            suite,
            records,
            cache,
            thr5=thr5,
            pixel=pixel,
            flagged_pixel=flagged,
            keep_probs=keep,
        )
        rows += per_frame_rows(frames, thr5, thr1)
        print(f"[held-out] {suite}: {len(frames)} frames")
        if suite != "recorded":
            results["suites"][suite] = suite_metrics(frames, thr5, thr1)
            continue
        results["recorded"] = recorded_gate(frames, thr5, prior_recorded_hits())
        recipe = {**frozen["mitigation"], "flagged_pixel_threshold": flagged}
        sheet = out_dir / "visuals" / f"{frozen['label']}_recorded_contact.png"
        results["recorded"]["contact_sheet"] = str(
            render_recorded_contact(frames, cache, thr5, recipe, sheet)
        )

    rec = results["recorded"]
    apricot = results["suites"]["apricot"]["tpr_at_5"]
    results["physical_score"] = physical_score(apricot, rec["genuine_hits"] / rec["genuine_total"])
    results["frozen_sha256"] = sha256_file(frozen_path)
    results["scored_utc"] = datetime.now(UTC).isoformat()
    results["smoke"] = args.smoke or None
    (out_dir / "per_frame_scores.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    _write_json(out_dir / RESULTS_NAME, results)
    print(json.dumps({k: results[k] for k in ("physical_score", "suites")}, indent=1))
    print(f"recorded: {rec['genuine_hits']}/22, regressions {rec['regressions']}")
    return 0


def _unit_float(text: str) -> float:
    value = float(text)
    if not 0.0 <= value <= 1.0:
        raise argparse.ArgumentTypeError(f"{text} is not in [0, 1]")
    return value


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    sel = sub.add_parser("select", help="val-only candidate selection, bench and FP16 checks")
    sel.add_argument("--device", default="cuda")
    sel.add_argument("--output-dir", type=Path, default=V7_DIR)
    for key, path in DEFAULTS.items():
        sel.add_argument(f"--{key.replace('_', '-')}", dest=key, type=Path, default=path)
    sel.add_argument("--soups", action="store_true", help="add r12a/r11a and r12b/r11c soups")
    sel.add_argument("--input-size", type=int, default=512)
    sel.add_argument("--max-per-cell", type=int, default=0, help="0 keeps every sample")
    sel.add_argument("--skip-bench", action="store_true")
    sel.add_argument("--bench-frames", type=int, default=200)
    sel.add_argument("--batch-size", type=int, default=4)
    sel.add_argument("--num-workers", type=int, default=4)
    sel.set_defaults(func=cmd_select)

    frz = sub.add_parser("freeze", help="bundle, export TorchScript, write frozen operating points")
    frz.add_argument("--checkpoints", required=True, help="p1[,p2]")
    frz.add_argument("--fusion-mode", choices=FUSIONS, default="logit")
    frz.add_argument("--input-size", type=int, default=512)
    frz.add_argument("--thr-at-1", type=float, required=True)
    frz.add_argument("--thr-at-5", type=float, required=True)
    frz.add_argument("--val-summary", type=Path, required=True)
    frz.add_argument("--output-dir", type=Path, default=V7_DIR)
    frz.add_argument("--label", default="v7_fable")
    frz.add_argument("--docs-path", type=Path, default=DOCS_COPY)
    frz.add_argument("--device", default="cpu", help="device for the FP16 finite checks")
    frz.add_argument("--allow-dirty", action="store_true")
    frz.add_argument(
        "--roi-alpha", type=_unit_float, default=None, help="enable v6 RoI refine at this blend"
    )
    frz.set_defaults(func=cmd_freeze)

    r2 = sub.add_parser("select-r2", help="Round 2 pure-RGB candidates vs v6_fable_ref (val)")
    r2.add_argument("--device", default="cuda")
    r2.add_argument("--output-dir", type=Path, default=V7_DIR / "round2")
    r2.add_argument("--r11a-soup", type=Path, default=DEFAULTS["r11a_soup"])
    r2.add_argument(
        "--r11b-soup", type=Path, default=Path("runs/defense_v6/soups/r11b_soup_a50.pt")
    )
    r2.add_argument("--v6-frozen", type=Path, default=Path("runs/defense_v6/" + FROZEN_NAME))
    r2.add_argument("--max-per-cell", type=int, default=0, help="0 keeps every sample")
    r2.add_argument("--skip-bench", action="store_true")
    r2.add_argument("--bench-frames", type=int, default=200)
    r2.add_argument("--batch-size", type=int, default=4)
    r2.add_argument("--num-workers", type=int, default=4)
    r2.set_defaults(func=cmd_select_r2)

    held = sub.add_parser("held-out", help="one-shot held-out + recorded anti-regression eval")
    held.add_argument("--device", default="cuda")
    held.add_argument("--output-dir", type=Path, default=V7_DIR)
    held.add_argument("--smoke", type=int, default=0, help="debug: first N frames per suite")
    held.set_defaults(func=cmd_held_out)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
