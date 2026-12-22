"""Strict zero-leakage split & geometry auditor for Defense v11 suites."""

from __future__ import annotations

import json
from collections import defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np
from PIL import Image

from yolo_patch_forge.defense.v3_letterbox import MODEL_INPUT, PAD_GRAY
from yolo_patch_forge.defense.v4_build import V3_MANIFEST, bg_ids_for_split, read_v4_suite

V11_SUITES = ("v11_train_motion", "val_v11_blur_sweep", "val_confirm_v11_blur_sweep")
_SPLIT_FOR_SUITE = {
    "v11_train_motion": "train",
    "val_v11_blur_sweep": "val",
    "val_confirm_v11_blur_sweep": "val_confirm",
}


def audit_v11_suites(
    root: Path, cache_dir: Path = Path("runs/defense_v11/cache"), manifest_path: Path | None = None
) -> list[str]:
    """Verify strict split isolation, zero held-out leakage, mask sums, and letterbox bars."""
    root = Path(root).resolve()
    cache = Path(cache_dir) if Path(cache_dir).is_absolute() else root / cache_dir
    manifest = json.loads(Path(manifest_path or root / V3_MANIFEST).read_text())
    expected = {s: set(bg_ids_for_split(manifest, sp)) for s, sp in _SPLIT_FOR_SUITE.items()}
    reserved = {int(v) for v in manifest["partition"]["reserved_test"]}
    test_lin = {
        k for k, v in manifest.get("photoreal_lineage_split", {}).items() if v == "test_photoreal"
    }
    violations: list[str] = []
    split_bgs: dict[str, set[int]] = defaultdict(set)
    split_lin: dict[str, set[str]] = defaultdict(set)
    split_patch: dict[str, set[str]] = defaultdict(set)
    for suite in V11_SUITES:
        if not (cache / suite / "index.jsonl").is_file():
            violations.append(f"{suite}: missing index.jsonl")
            continue
        folder, rows = read_v4_suite(suite, cache)
        for rec, _raw in rows:
            bg = int(str(rec.background_id).removeprefix("coco:"))
            split_bgs[suite].add(bg)
            if bg not in expected[suite]:
                violations.append(f"{suite}/{rec.sample_id}: bg {bg} outside split")
            if rec.label:
                if rec.lineage_id in test_lin:
                    violations.append(f"{suite}/{rec.sample_id}: test_photoreal leak")
                if rec.lineage_id:
                    split_lin[suite].add(rec.lineage_id)
                if rec.patch_key:
                    split_patch[suite].add(rec.patch_key)
                if rec.visible_pixels < 200:
                    violations.append(
                        f"{suite}/{rec.sample_id}: visible_pixels={rec.visible_pixels}"
                    )
        for rec, raw in rows[:32]:
            with Image.open(folder / rec.image_path) as im:
                img = np.asarray(im.convert("RGB"), dtype=np.uint8)
            with Image.open(folder / rec.mask_path) as im:
                msk = np.asarray(im.convert("L")) > 127
            if img.shape != (MODEL_INPUT, MODEL_INPUT, 3) or int(msk.sum()) != rec.visible_pixels:
                violations.append(f"{suite}/{rec.sample_id}: shape/mask mismatch")
            rect = raw.get("active_rect")
            if rect:
                left, top, nw, nh = (int(v) for v in rect)
                ext = np.ones((MODEL_INPUT, MODEL_INPUT), dtype=bool)
                ext[top : top + nh, left : left + nw] = False
                if np.any(img[ext] != PAD_GRAY) or np.any(msk & ext):
                    violations.append(f"{suite}/{rec.sample_id}: exterior padding violation")
        if split_bgs[suite] & reserved:
            violations.append(f"{suite}: reserved_test background leak")
    for a, b in combinations(V11_SUITES, 2):
        for name, tbl in (
            ("background", split_bgs),
            ("lineage", split_lin),
            ("patch_key", split_patch),
        ):
            if tbl[a] & tbl[b]:
                violations.append(f"{name} overlap between {a} and {b}")
    return violations
