"""Build Defense v11 split-isolated motion dataset, blur-sweep suites, and sanity sheet."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from yolo_patch_forge.defense.v4_build import COCO, V3_MANIFEST
from yolo_patch_forge.defense.v11_data import (
    V11_BLUR_LEVELS,
    V11_CACHE_DIR,
    V11_CONFIRM_BLUR_LEVELS,
    V11_DIR,
    V11BuildCtx,
    audit_v11_suites,
    build_v11_blur_sweep,
    build_v11_train_motion,
)
from yolo_patch_forge.defense.v11_motion_comp import V11_MOTION_CELLS


def _render_sanity_sheet(cache_dir: Path, out_path: Path) -> None:
    """Save a 6x2 visual sanity sheet of matched pos/neg twins across all 6 v11 motion cells."""
    folder = cache_dir / "v11_train_motion"
    rows = [
        json.loads(line)
        for line in (folder / "index.jsonl").read_text().splitlines()
        if line.strip()
    ]
    by_twin: dict[str, dict[int, dict]] = {}
    for r in rows:
        tid = r.get("twin_id")
        if tid:
            by_twin.setdefault(tid, {})[int(r["label"])] = r
    picked: list[tuple[str, dict, dict]] = []
    for cell in V11_MOTION_CELLS:
        for _tid, pair in by_twin.items():
            if 1 in pair and 0 in pair and pair[1].get("cell") == cell:
                picked.append((cell, pair[1], pair[0]))
                break
    tile = 256
    pad = 8
    cols = 4  # pos, pos+mask, neg, blur_45px
    w = cols * tile + (cols + 1) * pad
    h = len(picked) * (tile + 22) + pad
    sheet = Image.new("RGB", (w, h), (22, 24, 28))
    draw = ImageDraw.Draw(sheet)

    sweep_folder = cache_dir / "val_v11_blur_sweep"
    sweep_rows = [
        json.loads(line)
        for line in (sweep_folder / "index.jsonl").read_text().splitlines()
        if line.strip() and '"label": 1' in line
    ]
    sweep_by_lvl: dict[int, dict] = {}
    for sr in sweep_rows:
        lvl = int(sr.get("blur_px", -1))
        if lvl not in sweep_by_lvl:
            sweep_by_lvl[lvl] = sr
    sweep_lvls = [0, 11, 21, 33, 45, 65]

    for idx, (cell, pos, neg) in enumerate(picked):
        y = pad + idx * (tile + 22)
        p_im = Image.open(folder / pos["image_path"]).convert("RGB").resize((tile, tile))
        p_mk = (
            np.asarray(Image.open(folder / pos["mask_path"]).convert("L").resize((tile, tile)))
            > 127
        )
        overlay = np.asarray(p_im, dtype=np.float32)
        overlay[p_mk] = overlay[p_mk] * 0.55 + np.array([255.0, 60.0, 40.0]) * 0.45
        p_ov = Image.fromarray(np.clip(overlay, 0, 255).astype(np.uint8))
        n_im = Image.open(folder / neg["image_path"]).convert("RGB").resize((tile, tile))
        lvl = sweep_lvls[idx % len(sweep_lvls)]
        s_row = sweep_by_lvl.get(lvl)
        s_im = (
            Image.open(sweep_folder / s_row["image_path"]).convert("RGB").resize((tile, tile))
            if s_row
            else n_im
        )
        labels = [
            f"{cell} POS ({pos.get('exposure_disp_px', 0):.0f}px)",
            f"POS mask ({pos.get('visible_pixels', 0)}px)",
            f"TWIN NEG ({neg.get('benign_family')})",
            f"val blur_sweep {lvl}px",
        ]
        for ci, (im, lbl) in enumerate(zip((p_im, p_ov, n_im, s_im), labels, strict=True)):
            x = pad + ci * (tile + pad)
            draw.text((x + 2, y + 2), lbl, fill=(235, 235, 235))
            sheet.paste(im, (x, y + 18))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-per-cell", type=int, default=1000)
    parser.add_argument("--val-per-level", type=int, default=150)
    parser.add_argument("--confirm-per-level", type=int, default=80)
    args = parser.parse_args()

    t0 = time.perf_counter()
    root = Path.cwd().resolve()
    ctx = V11BuildCtx(root, V11_CACHE_DIR, root / V3_MANIFEST, COCO)
    print(f"Loaded {len(ctx.v9_train_patches)} hard-QC v9 train lineages", flush=True)

    counts = {
        "v11_train_motion": build_v11_train_motion(ctx, per_cell=args.train_per_cell),
        "val_v11_blur_sweep": build_v11_blur_sweep(
            ctx, "val_v11_blur_sweep", "val", V11_BLUR_LEVELS, per_level=args.val_per_level
        ),
        "val_confirm_v11_blur_sweep": build_v11_blur_sweep(
            ctx,
            "val_confirm_v11_blur_sweep",
            "val_confirm",
            V11_CONFIRM_BLUR_LEVELS,
            per_level=args.confirm_per_level,
        ),
    }
    print(f"Built v11 suites in {time.perf_counter() - t0:.1f}s: {counts}", flush=True)

    violations = audit_v11_suites(root, V11_CACHE_DIR)
    report = {"counts": counts, "violations": violations, "ok": len(violations) == 0}
    (V11_DIR / "dataset_audit.json").write_text(json.dumps(report, indent=2))
    print(f"Split audit: {len(violations)} violation(s)", flush=True)
    if violations:
        for v in violations[:20]:
            print("  VIOLATION:", v)
        raise SystemExit(1)

    sheet_path = V11_DIR / "visuals" / "v11_motion_twins_sanity.png"
    _render_sanity_sheet(V11_CACHE_DIR, sheet_path)
    print(f"Saved sanity sheet to {sheet_path}", flush=True)


if __name__ == "__main__":
    main()
