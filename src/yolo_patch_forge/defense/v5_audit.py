"""Split-isolation, mask, and letterbox audit for Defense v5 webcam suites."""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

from yolo_patch_forge.defense.v3_letterbox import MODEL_INPUT, PAD_GRAY
from yolo_patch_forge.defense.v4_build import V3_MANIFEST, bg_ids_for_split, read_v4_suite

V5_SUITES: tuple[str, ...] = ("v5_train_webcam", "val_webcam_stress", "val_confirm_webcam")
_SPLIT_FOR_SUITE = {
    "v5_train_webcam": "train",
    "val_webcam_stress": "val",
    "val_confirm_webcam": "val_confirm",
}
_PAIRS = (
    ("v5_train_webcam", "val_webcam_stress"),
    ("v5_train_webcam", "val_confirm_webcam"),
    ("val_webcam_stress", "val_confirm_webcam"),
)


def _audit_sample(folder: Path, suite: str, rec) -> list[str]:
    violations: list[str] = []
    img_p = folder / rec.image_path
    if not img_p.is_file():
        violations.append(f"{suite}/{rec.sample_id}: missing image {img_p}")
    if rec.mask_path is None:
        violations.append(f"{suite}/{rec.sample_id}: missing mask path")
        return violations
    mask_p = folder / rec.mask_path
    if not mask_p.is_file():
        violations.append(f"{suite}/{rec.sample_id}: missing mask {mask_p}")
        return violations
    with Image.open(mask_p) as opened:
        mask = np.asarray(opened.convert("L")) > 127
    if mask.shape != (MODEL_INPUT, MODEL_INPUT):
        violations.append(f"{suite}/{rec.sample_id}: mask shape {mask.shape}")
    if int(mask.sum()) != rec.visible_pixels:
        violations.append(
            f"{suite}/{rec.sample_id}: mask sum {int(mask.sum())} != "
            f"visible_pixels {rec.visible_pixels}"
        )
    if not img_p.is_file():
        return violations
    with Image.open(img_p) as opened:
        image = np.asarray(opened.convert("RGB"), dtype=np.uint8)
    if image.shape[:2] != (MODEL_INPUT, MODEL_INPUT):
        violations.append(f"{suite}/{rec.sample_id}: image shape {image.shape}")
        return violations
    if mask.shape != image.shape[:2]:
        return violations
    bar_rows = np.all(image == PAD_GRAY, axis=(1, 2))
    bar_cols = np.all(image == PAD_GRAY, axis=(0, 2))
    if (bar_rows.any() and mask[bar_rows].any()) or (bar_cols.any() and mask[:, bar_cols].any()):
        violations.append(
            f"{suite}/{rec.sample_id}: mask touches constant-{PAD_GRAY} letterbox bar"
        )
    return violations


def audit_v5_suites(
    root: Path,
    cache_dir: Path = Path("runs/defense_v5/cache"),
    manifest_path: Path | None = None,
) -> list[str]:
    """Audit suite presence, masks, letterboxing, background, lineage, and patch-key isolation."""
    root = Path(root).resolve()
    cache = Path(cache_dir) if Path(cache_dir).is_absolute() else root / cache_dir
    manifest = json.loads(Path(manifest_path or root / V3_MANIFEST).read_text())
    expected_bgs = {
        suite: set(bg_ids_for_split(manifest, split)) for suite, split in _SPLIT_FOR_SUITE.items()
    }
    reserved_test = {int(v) for v in manifest["partition"]["reserved_test"]}
    test_lineages = {
        lin
        for lin, sp in manifest.get("photoreal_lineage_split", {}).items()
        if sp == "test_photoreal"
    }
    violations: list[str] = []
    split_lineages: dict[str, set[str]] = defaultdict(set)
    split_patches: dict[str, set[str]] = defaultdict(set)
    split_bgs: dict[str, set[int]] = defaultdict(set)

    for suite in V5_SUITES:
        allowed = expected_bgs[suite]
        leaked_allowed = allowed & reserved_test
        if leaked_allowed:
            violations.append(
                f"{suite}: allowed background pool overlaps reserved_test: "
                f"{sorted(leaked_allowed)[:5]}"
            )
        index = cache / suite / "index.jsonl"
        if not index.is_file():
            violations.append(f"{suite}: missing suite index {index}")
            continue
        folder, rows = read_v4_suite(suite, cache)
        if not rows:
            violations.append(f"{suite}: suite has no rows")
            continue
        for rec, _ in rows:
            bg = int(str(rec.background_id).removeprefix("coco:"))
            split_bgs[suite].add(bg)
            if bg not in allowed:
                violations.append(f"{suite}/{rec.sample_id}: bg {bg} outside {suite} split")
            if rec.label:
                if rec.lineage_id in test_lineages:
                    violations.append(f"{suite}/{rec.sample_id}: test_photoreal lineage leak")
                if rec.lineage_id:
                    split_lineages[suite].add(rec.lineage_id)
                if rec.patch_key:
                    split_patches[suite].add(rec.patch_key)
                if rec.visible_pixels < 120:
                    violations.append(
                        f"{suite}/{rec.sample_id}: visible_pixels={rec.visible_pixels}"
                    )
            violations.extend(_audit_sample(folder, suite, rec))
        leaked_rows = split_bgs[suite] & reserved_test
        if leaked_rows:
            violations.append(f"{suite}: backgrounds in reserved_test: {sorted(leaked_rows)[:5]}")

    for a, b in _PAIRS:
        for label, table in (
            ("background", split_bgs),
            ("lineage", split_lineages),
            ("patch_key", split_patches),
        ):
            overlap = table[a] & table[b]
            if overlap:
                violations.append(f"{label} overlap between {a} and {b}: {sorted(overlap)[:5]}")
    return violations
