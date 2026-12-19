"""Defense v9 Fable: bootstrap-gated epoch/soup selection against the frozen v8 pair.

`select`   scores `v8_init_ref` and the 6 pre-registered r13a/r13b epoch and 50/50 soup pairs
           (plus an optional control pair) on `val` and `val_*_stress` only, with
           lineage-clustered bootstrap gates.
`confirm`  one-shot: scores only `v8_init_ref` and one locked `--candidate` on `val_confirm*`.
`freeze`   bundles the confirmed pair, exports the fused cascade TorchScript (FP32 parity, FP16
           finite) and writes `frozen_operating_points.json` + the docs copy.
`held-out` reads only the frozen file and scores every held-out suite plus the 22-frame
           `recorded` anti-regression gate (vs v3..v8), exactly once.
"""

from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path

from yolo_patch_forge.defense.calibrate import git_state
from yolo_patch_forge.defense.lineage import sha256_file
from yolo_patch_forge.defense.v7_ablation import PIXEL_THRESHOLD
from yolo_patch_forge.defense.v7_heldout import FROZEN_NAME, RESULTS_NAME, write_json
from yolo_patch_forge.defense.v9_eval import (
    CASCADE_HI,
    CONFIRM_NAME,
    FUSION,
    INIT,
    INPUT_SIZE,
    REF,
    RUNS,
    SELECT_NAME,
    V8_FROZEN,
    V9_DIR,
)

DOCS_COPY = Path("docs/DEFENSE_V9_OPERATING_POINTS.json")
SCOREBOARD_NAME = "val_selection_v9.md"
MITIGATION = {
    "gate_fpr": 0.05,
    "dilation_px": 12,
    "fill": "gray",
    "alt_fill": "svd80",
    "suppress_inside": True,
}
PARITY_TOL = 1e-4
TABLE_KEYS = (
    "val_recall_at_5",
    "val_dust2_shirt_at_5",
    "val_cross_arch_at_5",
    "val_tiny_at_5",
    "val_worst20_lineage_at_5",
    "val_webcam_stress_mean_cell_tpr",
    "val_webcam_stress_worst_cell_tpr",
    "val_motion_stress_mean_cell_tpr",
    "val_motion_stress_worst_cell_tpr",
    "primary_physical_matched_fpr",
    "converged_physical_matched_fpr",
)
PRIMARY = "primary_physical_matched_fpr"


def _cell(gate: dict) -> str:
    if "delta" not in gate:
        return "n/a"
    lo, hi = gate["ci90"]
    flag = "" if gate.get("pass") is None else " PASS" if gate["pass"] else " FAIL"
    return f"{gate['delta'] * 100:+.1f} [{lo * 100:+.1f}, {hi * 100:+.1f}]{flag}"


def _coco_cell(entry: dict) -> str:
    coco = entry["gates"].get("val_clean_coco_fpr_at_5")
    if coco is None:
        return f"{entry['val']['clean_coco_fpr_at_5'] * 100:.2f}"
    verdict = "PASS" if coco["pass"] else "FAIL"
    return f"{coco['fpr'] * 100:.2f} ({coco['fp']}) {verdict}"


def selection_table(report: dict) -> str:
    """Markdown scoreboard: passing candidates first, ranked by the primary matched-FPR delta."""
    head = "| Rank | Candidate | Verdict | thr@5 | COCO FPR@5 % (FP) | " + " | ".join(TABLE_KEYS)
    lines = [head + " |", "|---" * (len(TABLE_KEYS) + 5) + "|"]
    ranked = sorted(
        (n for n in report if n != REF),
        key=lambda n: (not report[n]["passed"], -report[n]["gates"][PRIMARY].get("delta", -1.0)),
    )
    for rank, name in enumerate([REF, *ranked]):
        entry = report[name]
        verdict = "reference" if name == REF else "PASS" if entry["passed"] else "FAIL"
        cells = " | ".join("ref" if name == REF else _cell(entry["gates"][k]) for k in TABLE_KEYS)
        lines.append(
            f"| {rank or '-'} | {name} | {verdict} | {entry['val']['thr_at_5']:.3f} "
            f"| {_coco_cell(entry)} | {cells} |"
        )
    return "\n".join(lines)


def cmd_select(args) -> int:
    from yolo_patch_forge.defense.v9_eval import select_v9

    payload = select_v9(args)
    table = selection_table(payload["candidates"])
    write_json(args.output_dir / SELECT_NAME, payload)
    (args.output_dir / SCOREBOARD_NAME).write_text(table + "\n")
    print(table)
    print(f"\nwrote {args.output_dir / SELECT_NAME} and {args.output_dir / SCOREBOARD_NAME}")
    return 0


def cmd_confirm(args) -> int:
    from yolo_patch_forge.defense.v9_eval import confirm_v9

    payload = confirm_v9(args)
    for suite, entry in payload["suites"].items():
        for key, gate in entry["gates"].items():
            print(f"[confirm] {suite}:{key} {_cell(gate)}")
    verdict = "PASSED" if payload["passed"] else "FAILED"
    print(f"[confirm] {args.candidate} {verdict}; wrote {args.output_dir / CONFIRM_NAME}")
    return 0 if payload["passed"] else 1


def _locked_sources(confirm: dict) -> tuple[str, dict, list[Path]]:
    name = confirm["candidate"]
    entry = confirm["locked"][name]
    sources = [Path(m["path"]) for m in entry["members"]]
    for member in entry["members"]:
        if sha256_file(Path(member["path"])) != member["sha256"]:
            raise SystemExit(f"{member['path']} changed since confirmation")
    return name, entry, sources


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
    confirm_path = out_dir / CONFIRM_NAME
    confirm = json.loads(confirm_path.read_text())
    if not confirm["passed"] and not args.allow_failed_confirm:
        raise SystemExit(f"{confirm['candidate']} failed {CONFIRM_NAME}; refusing to freeze it")
    name, entry, sources = _locked_sources(confirm)
    head, dirty = git_state(Path("."))
    if dirty and not args.allow_dirty:
        raise SystemExit("commit defense code before freezing (or pass --allow-dirty)")

    exports = out_dir / "exports"
    bundle = exports / f"{args.label}.pt"
    save_cascade_bundle(bundle, (sources[0], sources[1]), version="defense_v9", label=args.label)
    models = load_collapsed([bundle], "cpu")
    if len(models) != 2:
        raise SystemExit(f"{bundle} unpacked {len(models)} models, expected 2")
    impure = [i for i, m in enumerate(models) if getattr(m, "use_forensics", False)]
    if impure:
        raise SystemExit(f"models {impure} keep forensics; freeze needs pure-RGB checkpoints")

    guard = FusedV7Guard(models, FUSION, CASCADE_HI)
    ts = export_torchscript(guard, INPUT_SIZE, exports / f"{args.label}_ts.pt")
    parity_cfg = v8_config(fusion_mode=FUSION, input_size=INPUT_SIZE, cascade_hi=CASCADE_HI)
    engine = V3DetectorEngine(parity_cfg, "cpu", models=load_v3_models([bundle], "cpu"))
    ts["engine_parity_max_abs_diff"] = engine_parity(guard, engine, INPUT_SIZE)
    ts["scope"] = "full (fusion + cascade)"
    fp16 = fp16_finite_report(guard, INPUT_SIZE, args.device)
    print(
        f"[freeze] torchscript parity {ts['max_abs_diff']:.2e}, engine parity "
        f"{ts['engine_parity_max_abs_diff']:.2e}, fp16 finite {fp16['all_finite']}"
    )
    if max(ts["max_abs_diff"], ts["engine_parity_max_abs_diff"]) >= PARITY_TOL:
        raise SystemExit(f"FP32 parity failed (>= {PARITY_TOL}): {ts}")
    if not fp16["all_finite"]:
        raise SystemExit(f"FP16 outputs are not finite: {fp16}")

    selection_path = out_dir / SELECT_NAME
    selected = json.loads(selection_path.read_text())["candidates"][name]
    val = {
        "thr_at_1": selected["val"]["thr_at_1"],
        "thr_at_5": selected["val"]["thr_at_5"],
        "pixel_threshold": PIXEL_THRESHOLD,
        "flagged_pixel_threshold": 0.15,
        "candidate": name,
        "val_metrics": selected["val"],
        "stress": selected["stress"],
        "gates": selected["gates"],
        "confirm": confirm["suites"],
    }
    config = v8_config([bundle], fusion_mode=FUSION, input_size=INPUT_SIZE, cascade_hi=CASCADE_HI)
    frozen = {
        "version": "defense_v9",
        "release_prefix": "v9",
        "label": args.label,
        "frozen_utc": datetime.now(UTC).isoformat(),
        "git_head": head,
        "git_dirty": dirty,
        "checkpoints": {str(bundle): sha256_file(bundle), ts["path"]: ts["sha256"]},
        "sources": {m["path"]: m["sha256"] for m in entry["members"]},
        "use_forensics": False,
        "collapse_fpn": True,
        "input_size": INPUT_SIZE,
        "roi_refine": None,
        "scales": [1.0],
        "fusion_mode": FUSION,
        "cascade_gray_zone": [None, CASCADE_HI],
        "inference": config.model_dump(mode="json"),
        "val": val,
        "val_summary": {"path": str(selection_path), "sha256": sha256_file(selection_path)},
        "val_confirm": {"path": str(confirm_path), "sha256": sha256_file(confirm_path)},
        "mitigation": MITIGATION,
        "export": {"torchscript": ts, "fp16": fp16},
    }
    write_json(out_dir / FROZEN_NAME, frozen)
    write_json(args.docs_path, frozen)
    print(f"wrote {out_dir / FROZEN_NAME} and {args.docs_path}")
    return 0


def cmd_held_out(args) -> int:
    from yolo_patch_forge.defense.v7_heldout import run_held_out
    from yolo_patch_forge.defense.v9_eval import PRIOR_RESULTS

    run_held_out(
        args.output_dir, args.device, args.smoke, canonical=V9_DIR, prior_results=PRIOR_RESULTS
    )
    return 0


def _scoring_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--output-dir", type=Path, default=V9_DIR)
    parser.add_argument("--max-per-cell", type=int, default=0, help="0 keeps every sample")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.set_defaults(reuse_cache=None)


def _parser() -> argparse.ArgumentParser:
    from yolo_patch_forge.defense.v4_build import V4_PATCHES_DIR

    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    sel = sub.add_parser("select", help="val + val_*_stress bootstrap-gated pair selection")
    _scoring_args(sel)
    sel.add_argument("--init-a", type=Path, default=INIT["a"], help="stripped v8 ConvNeXt-S")
    sel.add_argument("--init-b", type=Path, default=INIT["b"], help="stripped v8 SwinV2-T")
    sel.add_argument("--r13a-dir", type=Path, default=RUNS["a"])
    sel.add_argument("--r13b-dir", type=Path, default=RUNS["b"])
    sel.add_argument("--control-pair", default=None, help="optional p1,p2 control arm")
    sel.add_argument("--patches-dir", type=Path, default=V4_PATCHES_DIR)
    sel.add_argument("--v8-frozen", type=Path, default=V8_FROZEN)
    sel.set_defaults(func=cmd_select)

    con = sub.add_parser("confirm", help="one-shot locked val_confirm* check of one candidate")
    _scoring_args(con)
    con.add_argument("--candidate", required=True, help="a passing name from val_selection_v9")
    con.add_argument("--force", action="store_true", help="overwrite an existing confirmation")
    con.add_argument("--allow-failed-select", action="store_true")
    con.set_defaults(func=cmd_confirm)

    frz = sub.add_parser("freeze", help="bundle, export fused TorchScript, write operating points")
    frz.add_argument("--output-dir", type=Path, default=V9_DIR)
    frz.add_argument("--label", default="v9_fable")
    frz.add_argument("--docs-path", type=Path, default=DOCS_COPY)
    frz.add_argument("--device", default="cpu", help="device for the FP16 finite checks")
    frz.add_argument("--allow-failed-confirm", action="store_true")
    frz.add_argument("--allow-dirty", action="store_true")
    frz.set_defaults(func=cmd_freeze)

    held = sub.add_parser("held-out", help="one-shot held-out + recorded anti-regression eval")
    held.add_argument("--device", default="cuda")
    held.add_argument("--output-dir", type=Path, default=V9_DIR)
    held.add_argument("--smoke", type=int, default=0, help="debug: first N frames per suite")
    held.set_defaults(func=cmd_held_out)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
