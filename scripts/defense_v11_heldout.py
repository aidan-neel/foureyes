"""Locked confirm and one-shot held-out evaluator for Defense v11 (reusing v7 22/24/14 gate)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from scripts.defense_v11_eval_dev import eval_index_at_fixed_thr
from yolo_patch_forge.defense.detectors.segnet_v3 import (
    ScoreRule,
    V3DetectorEngine,
    V3InferenceConfig,
)
from yolo_patch_forge.defense.v3_schema import V3_CACHE_DIR
from yolo_patch_forge.defense.v7_heldout import (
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

V11_DIR = Path("runs/defense_v11")
CONFIRM_SUITES: dict[str, Path] = {
    "val_confirm_webcam": Path("runs/defense_v5/cache/val_confirm_webcam/index.jsonl"),
    "val_confirm_motion": Path("runs/defense_v6/cache/val_confirm_motion/index.jsonl"),
    "val_confirm_v11_blur_sweep": Path(
        "runs/defense_v11/cache/val_confirm_v11_blur_sweep/index.jsonl"
    ),
    "val_confirm_physical": Path("runs/defense_v4/cache/val_confirm_physical/index.jsonl"),
}


def _extract_op_fields(op: dict) -> tuple[dict, float, float, float, float, str, str]:
    """Support both flat v11 op dicts and canonical defense_live_versions.py schema."""
    inf = op.get("inference") or {}
    val = op.get("val") or {}
    thr5 = float(op["thr_at_5"] if "thr_at_5" in op else val["thr_at_5"])
    thr1 = float(op["thr_at_1"] if "thr_at_1" in op else val["thr_at_1"])
    pix = float(op.get("pixel_threshold", val.get("pixel_threshold", 0.30)))
    fpix = float(op.get("flagged_pixel_threshold", val.get("flagged_pixel_threshold", 0.15)))
    bundle_path = str(op.get("bundle_path") or inf["checkpoints"][0])
    label = str(op.get("label", "v12_fable"))
    return inf, thr5, thr1, pix, fpix, bundle_path, label


def _build_engine_from_op(op: dict, device: str) -> V3DetectorEngine:
    from yolo_patch_forge.defense.detectors.v3_roi_refine import RoiRefineConfig

    inf, _, _, _, _, bundle_path, _ = _extract_op_fields(op)
    src = inf if inf else op
    ckpts = tuple(Path(p) for p in src.get("checkpoints", [bundle_path]))
    gz = src.get("cascade_gray_zone")
    cfg = V3InferenceConfig(
        checkpoints=ckpts,
        weights=tuple(src["weights"]) if src.get("weights") else None,
        input_size=src.get("input_size"),
        scales=tuple(src.get("scales", (1.0,))),
        hflip=bool(src.get("hflip", False)),
        fusion_mode=src.get("fusion_mode", "prob"),
        scale_fusion=src.get("scale_fusion", "mean"),
        cascade_gray_zone=(tuple(gz) if gz is not None else None),
        cascade_fade_width=float(src.get("cascade_fade_width", 0.0)),
        roi_refine=RoiRefineConfig(**src["roi_refine"]) if src.get("roi_refine") else None,
        score_rule=ScoreRule(**src.get("score_rule", {"kind": "pool12"})),
        mps_fp16=bool(src.get("mps_fp16", True)),
        native_fp16=bool(src.get("native_fp16", False)),
        cuda_graph=bool(src.get("cuda_graph", False)),
        collapse_fpn=bool(src.get("collapse_fpn", False)),
    )
    return V3DetectorEngine(cfg, device=device)


def run_confirm(op: dict, device: str) -> dict:
    """Evaluate ALL val_confirm suites strictly at the frozen `val` thr_at_5 / thr_at_1."""
    from yolo_patch_forge.defense.metrics import auroc, rate_at_threshold, threshold_at_fpr
    from yolo_patch_forge.defense.v3_schema import load_v3_sample, read_v3_fit_index

    eng = _build_engine_from_op(op, device)
    _, thr5, thr1, _, _, bundle_path, _ = _extract_op_fields(op)
    vc_recs = read_v3_fit_index("val_confirm", V3_CACHE_DIR)
    pos_s: list[float] = []
    neg_s: list[float] = []
    coco_s: list[float] = []
    with torch.inference_mode():
        for rec in vc_recs:
            sample = load_v3_sample(rec, V3_CACHE_DIR)
            img = torch.from_numpy(sample.image).permute(2, 0, 1)[None].float() / 255.0
            _, _, sc_t = eng(img)
            sc = float(sc_t.reshape(-1)[0])
            if rec.label:
                pos_s.append(sc)
            else:
                neg_s.append(sc)
                if rec.domain == "clean_coco":
                    coco_s.append(sc)
    out: dict = {
        "bundle_path": bundle_path,
        "thr_at_5": thr5,
        "thr_at_1": thr1,
        "val_confirm": {
            "n_pos": len(pos_s),
            "n_neg": len(neg_s),
            "fixed_tpr_at_5": float(rate_at_threshold(pos_s, thr5) or 0.0),
            "fixed_fpr_at_5": float(rate_at_threshold(neg_s, thr5) or 0.0),
            "fixed_tpr_at_1": float(rate_at_threshold(pos_s, thr1) or 0.0),
            "fixed_fpr_at_1": float(rate_at_threshold(neg_s, thr1) or 0.0),
            "matched_tpr_at_5": float(
                rate_at_threshold(pos_s, threshold_at_fpr(neg_s, 0.05)) or 0.0
            ),
            "matched_tpr_at_1": float(
                rate_at_threshold(pos_s, threshold_at_fpr(neg_s, 0.01)) or 0.0
            ),
            "auroc": float(auroc(pos_s + neg_s, [1] * len(pos_s) + [0] * len(neg_s)) or 0.0),
            "clean_coco_fpr": float(rate_at_threshold(coco_s, thr5) or 0.0) if coco_s else 0.0,
        },
        "suites": {},
    }
    for name, path in CONFIRM_SUITES.items():
        if path.is_file():
            out["suites"][name] = eval_index_at_fixed_thr(eng, path, thr5, thr1, batch_size=4)
    del eng
    torch.cuda.empty_cache()
    return out


def run_held_out(op: dict, device: str, out_dir: Path) -> dict:
    eng = _build_engine_from_op(op, device)
    _, thr5, thr1, pix, fpix, bundle_path, label = _extract_op_fields(op)
    prefix = str(op.get("release_prefix") or label.split("_")[0])
    suites_out: dict[str, dict] = {}
    all_rows: list[dict] = []
    for sname in HELD_OUT:
        recs, cache = load_held_out(sname)
        frames = score_frames(eng, sname, recs, cache, thr5=thr5, pixel=pix, flagged_pixel=fpix)
        suites_out[sname] = suite_metrics(frames, thr5, thr1)
        all_rows.extend(per_frame_rows(frames, thr5, thr1))
        print(f"  [{sname:20s}] {suites_out[sname]}", flush=True)

    rec_recs, rec_cache = load_held_out("recorded")
    rec_frames = score_frames(
        eng,
        "recorded",
        rec_recs,
        rec_cache,
        thr5=thr5,
        pixel=pix,
        flagged_pixel=fpix,
        keep_probs=set(range(60)),
    )
    prior_paths = tuple(
        p
        for p in (
            Path("runs/defense_v7/held_out_results.json"),
            Path("runs/defense_v8/held_out_results.json"),
            Path("runs/defense_v11/held_out_results.json"),
            Path("runs/defense_v12/held_out_results.json"),
            Path("runs/defense_v13/held_out_results.json"),
        )
        if p.parent.resolve() != out_dir.resolve() and p.is_file()
    )
    prior = prior_recorded_hits(extra=prior_paths)
    gate = recorded_gate(rec_frames, thr5, prior)
    all_rows.extend(per_frame_rows(rec_frames, thr5, thr1))

    mit = op.get("mitigation") or {}
    recipe = {
        "flagged_pixel_threshold": fpix,
        "dilation_px": int(op.get("dilation_px", mit.get("dilation_px", 12))),
        "fill": str(op.get("fill", mit.get("fill", "gray"))),
    }
    contact_p = out_dir / "visuals" / f"recorded_{prefix}_contact.png"
    render_recorded_contact(rec_frames, rec_cache, thr5, recipe, contact_p, label=prefix)
    ap_tpr = float(suites_out["apricot"]["tpr_at_5"])
    rec_tpr = gate["genuine_hits"] / gate["genuine_total"]
    result = {
        "label": label,
        "bundle_path": bundle_path,
        "sha256": op.get("sha256") or (op.get("checkpoints") or {}).get(bundle_path),
        "thr_at_5": thr5,
        "thr_at_1": thr1,
        "suites": suites_out,
        "recorded": gate,
        "physical_score": physical_score(ap_tpr, rec_tpr),
        "contact_sheet": str(contact_p),
    }
    (out_dir / "held_out_per_frame.json").write_text(json.dumps(all_rows, indent=2))
    del eng
    torch.cuda.empty_cache()
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--op", type=Path, default=V11_DIR / "frozen_operating_points.json")
    parser.add_argument("--mode", choices=("confirm", "held-out"), required=True)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument(
        "--out-dir",
        type=Path,
        help="Write here instead of beside --op (frozen runs)",
    )
    args = parser.parse_args()

    out_dir = args.out_dir or args.op.parent
    out_dir.mkdir(parents=True, exist_ok=True)
    op = json.loads(args.op.read_text())
    prefix = str(op.get("release_prefix") or str(op.get("label", "v12")).split("_")[0])
    if args.mode == "confirm":
        rep = run_confirm(op, args.device)
        out_p = out_dir / f"val_confirm_{prefix}.json"
        out_p.write_text(json.dumps(rep, indent=2))
        print(json.dumps(rep, indent=2), flush=True)
    else:
        rep = run_held_out(op, args.device, out_dir)
        out_p = out_dir / "held_out_results.json"
        out_p.write_text(json.dumps(rep, indent=2))
        print(f"\nHeld-out complete. Physical score: {rep['physical_score']}", flush=True)
        rec_g = rep["recorded"]
        print(
            f"Recorded: {rec_g['genuine_hits']}/22, regressions={rec_g['regressions']}",
            flush=True,
        )
        print(f"Contact sheet: {rep['contact_sheet']}", flush=True)


if __name__ == "__main__":
    main()
