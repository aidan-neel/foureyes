"""Defense v8 Fable Fast: pure-RGB single-scale collapsed ConvNeXt-S + SwinV2-T selection.

`select`   scores `v6_fable_ref` and the 8 pre-registered pure-RGB pairs on `val`,
           `val_*_stress` and `val_confirm*` only, each pair with its deployed high-only cascade
           `(None, 4.0)`, then benches eager (and `--bench-compile` CUDA) latency + FP16.
`freeze`   packs both pure-RGB models into one bundle, exports the fused cascade TorchScript
           with FP32 parity and FP16 finite checks, and writes `frozen_operating_points.json`.
`held-out` reads only the frozen file and scores every held-out suite plus the 22-frame
           `recorded` anti-regression gate (vs v3..v7), exactly once.
"""

from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path

from yolo_patch_forge.defense.calibrate import git_state
from yolo_patch_forge.defense.lineage import sha256_file
from yolo_patch_forge.defense.v7_ablation import PIXEL_THRESHOLD
from yolo_patch_forge.defense.v7_eval import GUARD_FUSIONS
from yolo_patch_forge.defense.v7_heldout import FROZEN_NAME, RESULTS_NAME, write_json
from yolo_patch_forge.defense.v8_eval import (
    CASCADE_HI,
    EXTRA_STRIP,
    REQUIRED_STRIP,
    V7_R2_CACHE,
    V8_DIR,
)

DOCS_COPY = Path("docs/DEFENSE_V8_OPERATING_POINTS.json")
SELECT_NAME = "val_selection_v8.json"
MITIGATION = {
    "gate_fpr": 0.05,
    "dilation_px": 12,
    "fill": "gray",
    "alt_fill": "svd80",
    "suppress_inside": True,
}
PARITY_TOL = 1e-4
SIZES = (512, 576, 640)


def cmd_select(args) -> int:
    from yolo_patch_forge.defense.v8_eval import select_v8

    if args.reuse_cache is not None and not args.reuse_cache.is_dir():
        print(f"[select] --reuse-cache {args.reuse_cache} not found; scoring the reference")
        args.reuse_cache = None
    payload, table = select_v8(args)
    path = args.output_dir / SELECT_NAME
    write_json(path, payload)
    print(table)
    print(f"\nwrote {path}")
    return 0


def _match_summary(summary: dict, shas: list[str], args) -> tuple[str, dict] | None:
    """The val candidate with these members, fusion, size, RoI and cascade, if any."""
    zone = None if args.cascade_hi is None else [None, args.cascade_hi]
    for name, entry in summary.get("candidates", {}).items():
        have = sorted(m["sha256"] for m in entry["members"])
        shape = (entry.get("input_size"), entry.get("roi_alpha"), entry.get("fusion"))
        cascade = (entry.get("inference") or {}).get("cascade_gray_zone")
        want = (args.input_size, args.roi_alpha, args.fusion_mode)
        if have == sorted(shas) and shape == want and cascade == zone:
            return name, entry
    return None


def _check_pure_rgb(models: list) -> None:
    impure = [i for i, m in enumerate(models) if getattr(m, "use_forensics", False)]
    if impure:
        raise SystemExit(f"models {impure} keep forensics; freeze needs pure-RGB checkpoints")


def cmd_freeze(args) -> int:
    from yolo_patch_forge.defense.detectors.segnet_v3 import V3DetectorEngine, load_v3_models
    from yolo_patch_forge.defense.local_runner import save_cascade_bundle
    from yolo_patch_forge.defense.v7_eval import (
        FusedV7Guard,
        engine_parity,
        export_torchscript,
        fp16_finite_report,
        load_collapsed,
    )
    from yolo_patch_forge.defense.v8_eval import v8_config

    out_dir: Path = args.output_dir
    if (out_dir / RESULTS_NAME).exists():
        raise SystemExit(f"{out_dir / RESULTS_NAME} exists: refusing to re-freeze after held-out")
    sources = [Path(p) for p in args.checkpoints.split(",") if p.strip()]
    if len(sources) != 2 or not all(p.is_file() for p in sources):
        raise SystemExit("--checkpoints needs exactly two existing pure-RGB checkpoint paths")
    head, dirty = git_state(Path("."))
    if dirty and not args.allow_dirty:
        raise SystemExit("commit defense code before freezing (or pass --allow-dirty)")
    source_shas = {str(p): sha256_file(p) for p in sources}

    exports = out_dir / "exports"
    bundle = exports / f"{args.label}.pt"
    save_cascade_bundle(bundle, (sources[0], sources[1]), version="defense_v8", label=args.label)
    models = load_collapsed([bundle], "cpu")
    if len(models) != 2:
        raise SystemExit(f"{bundle} unpacked {len(models)} models, expected 2")
    _check_pure_rgb(models)

    guard = FusedV7Guard(models, args.fusion_mode, args.cascade_hi)
    ts = export_torchscript(guard, args.input_size, exports / f"{args.label}_ts.pt")
    parity_cfg = v8_config(
        fusion_mode=args.fusion_mode, input_size=args.input_size, cascade_hi=args.cascade_hi
    )
    engine = V3DetectorEngine(parity_cfg, "cpu", models=load_v3_models([bundle], "cpu"))
    ts["engine_parity_max_abs_diff"] = engine_parity(guard, engine, args.input_size)
    ts["scope"] = (
        "full (fusion + cascade)"
        if args.roi_alpha is None
        else "coarse (RoI refine runs in the engine)"
    )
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
    match = _match_summary(summary, list(source_shas.values()), args)
    val = {
        "thr_at_1": args.thr_at_1,
        "thr_at_5": args.thr_at_5,
        "pixel_threshold": PIXEL_THRESHOLD,
        "flagged_pixel_threshold": 0.15,
    }
    if match is None:
        print(f"[freeze] WARNING: no candidate in {args.val_summary} matches these settings")
    else:
        name, entry = match
        for key in ("thr_at_1", "thr_at_5"):
            if abs(entry["val"][key] - val[key]) > 1e-4:
                raise SystemExit(f"{key}={val[key]} disagrees with {name}: {entry['val'][key]}")
        val |= {"candidate": name, "val_metrics": entry["val"], "stress": entry["stress"]}
        val |= {"confirm": entry["confirm"], "cascade_check": entry.get("cascade_check")}
        val |= {"bench": entry.get("bench"), "compiled_bench": entry.get("compiled_bench")}

    config = v8_config(
        [bundle],
        fusion_mode=args.fusion_mode,
        input_size=args.input_size,
        roi_alpha=args.roi_alpha,
        cascade_hi=args.cascade_hi,
    )
    roi = config.roi_refine.model_dump(mode="json") if config.roi_refine else None
    frozen = {
        "version": "defense_v8",
        "release_prefix": "v8",
        "label": args.label,
        "frozen_utc": datetime.now(UTC).isoformat(),
        "git_head": head,
        "git_dirty": dirty,
        "checkpoints": {str(bundle): sha256_file(bundle), ts["path"]: ts["sha256"]},
        "sources": source_shas,
        "use_forensics": False,
        "collapse_fpn": True,
        "input_size": args.input_size,
        "roi_refine": roi,
        "scales": [1.0],
        "fusion_mode": args.fusion_mode,
        "cascade_gray_zone": None if args.cascade_hi is None else [None, args.cascade_hi],
        "inference": config.model_dump(mode="json"),
        "val": val,
        "val_summary": {"path": str(args.val_summary), "sha256": sha256_file(args.val_summary)},
        "mitigation": MITIGATION,
        "export": {"torchscript": ts, "fp16": fp16},
    }
    write_json(out_dir / FROZEN_NAME, frozen)
    write_json(args.docs_path, frozen)
    print(f"wrote {out_dir / FROZEN_NAME} and {args.docs_path}")
    return 0


def cmd_held_out(args) -> int:
    from yolo_patch_forge.defense.v7_heldout import run_held_out
    from yolo_patch_forge.defense.v8_eval import PRIOR_RESULTS

    run_held_out(
        args.output_dir, args.device, args.smoke, canonical=V8_DIR, prior_results=PRIOR_RESULTS
    )
    return 0


def _unit_float(text: str) -> float | None:
    if text.lower() == "none":
        return None
    value = float(text)
    if not 0.0 <= value <= 1.0:
        raise argparse.ArgumentTypeError(f"{text} is not in [0, 1]")
    return value


def _optional_float(text: str) -> float | None:
    return None if text.lower() == "none" else float(text)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    sel = sub.add_parser("select", help="val-only v8 pair selection, eager/compiled bench, FP16")
    sel.add_argument("--device", default="cuda")
    sel.add_argument("--output-dir", type=Path, default=V8_DIR)
    sel.add_argument("--r11a-soup", type=Path, default=REQUIRED_STRIP["r11a_soup_a50_rgb"])
    sel.add_argument("--r11b-soup", type=Path, default=REQUIRED_STRIP["r11b_soup_a50_rgb"])
    sel.add_argument("--r10b", type=Path, default=EXTRA_STRIP["r10b_rgb"])
    sel.add_argument("--r10c", type=Path, default=EXTRA_STRIP["r10c_rgb"])
    sel.add_argument("--v6-frozen", type=Path, default=Path("runs/defense_v6/" + FROZEN_NAME))
    sel.add_argument(
        "--reuse-cache",
        type=Path,
        default=V7_R2_CACHE,
        help="score cache whose v6_fable_ref arrays are reused (key-checked)",
    )
    sel.add_argument("--cascade-hi", type=_optional_float, default=CASCADE_HI)
    sel.add_argument("--max-per-cell", type=int, default=0, help="0 keeps every sample")
    sel.add_argument("--skip-bench", action="store_true")
    sel.add_argument("--bench-compile", action="store_true", help="also bench torch.compile")
    sel.add_argument("--bench-frames", type=int, default=200)
    sel.add_argument("--batch-size", type=int, default=4)
    sel.add_argument("--num-workers", type=int, default=4)
    sel.set_defaults(func=cmd_select)

    frz = sub.add_parser("freeze", help="bundle, export fused TorchScript, write operating points")
    frz.add_argument("--checkpoints", required=True, help="p1,p2 (ConvNeXt-S first)")
    frz.add_argument("--fusion-mode", choices=GUARD_FUSIONS, default="prob")
    frz.add_argument("--input-size", type=int, choices=SIZES, default=512)
    frz.add_argument(
        "--roi-alpha", type=_unit_float, default=None, help="RoI refine blend, or None"
    )
    frz.add_argument("--cascade-hi", type=_optional_float, default=CASCADE_HI)
    frz.add_argument("--thr-at-1", type=float, required=True)
    frz.add_argument("--thr-at-5", type=float, required=True)
    frz.add_argument("--val-summary", type=Path, required=True)
    frz.add_argument("--output-dir", type=Path, default=V8_DIR)
    frz.add_argument("--label", default="v8_fable")
    frz.add_argument("--docs-path", type=Path, default=DOCS_COPY)
    frz.add_argument("--device", default="cpu", help="device for the FP16 finite checks")
    frz.add_argument("--allow-dirty", action="store_true")
    frz.set_defaults(func=cmd_freeze)

    held = sub.add_parser("held-out", help="one-shot held-out + recorded anti-regression eval")
    held.add_argument("--device", default="cuda")
    held.add_argument("--output-dir", type=Path, default=V8_DIR)
    held.add_argument("--smoke", type=int, default=0, help="debug: first N frames per suite")
    held.set_defaults(func=cmd_held_out)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
