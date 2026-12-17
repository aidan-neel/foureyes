"""Build defense v4 train and physical stress suites from split-isolated patches."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from yolo_patch_forge.defense.postprocess import seed_for
from yolo_patch_forge.defense.v4_build import (
    ALL_DETECTORS,
    COCO,
    SEEN_DETECTORS,
    STRESS_CELLS,
    UNSEEN_DETECTORS,
    V3_MANIFEST,
    V4_CACHE_DIR,
    BuildCtx,
    render_sample,
    write_suite,
)
from yolo_patch_forge.defense.v4_textures import HARD_BENIGN_FAMILIES, sample_v4_benign_texture


def _cache_path(root: Path, cache_dir: Path) -> Path:
    return Path(cache_dir) if Path(cache_dir).is_absolute() else root / cache_dir


def build_v4_train(
    root: Path,
    cache_dir: Path = V4_CACHE_DIR,
    manifest_path: Path | None = None,
    coco_dir: Path = COCO,
    *,
    n_pos: int = 2000,
    n_neg: int = 2000,
    patches_dir: Path | None = None,
) -> int:
    root = Path(root).resolve()
    cache_dir = _cache_path(root, cache_dir)
    manifest = manifest_path or root / V3_MANIFEST
    ctx = BuildCtx(root, cache_dir, manifest, coco_dir, patches_dir)
    by_det = {
        det: [patch for patch in ctx.patches["train"] if patch["detector"] == det]
        for det in SEEN_DETECTORS
    }
    missing = [det for det in SEEN_DETECTORS if not by_det[det]]
    if missing and n_pos > 0:
        raise ValueError(f"v4_train missing seen detector patches: {missing}")
    bg_ids = ctx.bg_ids("train")
    pool = ctx.bg_pool("train", bg_ids)
    rows = []
    for i in range(max(n_pos, n_neg)):
        if i < n_pos:
            det = SEEN_DETECTORS[i % len(SEEN_DETECTORS)]
            source = by_det[det]
            patch = source[(i // len(SEEN_DETECTORS)) % len(source)]
            tag = f"v4_train:{det}"
            fields = {
                "label": 1,
                "kind": "patch",
                "patch_key": patch["patch_key"],
                "lineage_id": patch["lineage_id"],
                "attack_mode": "fni" if patch["objective"] == "fni" else "fpi",
                "target_class_id": patch["target_class_id"],
                "view_id": tag,
            }
            texture = ctx.patch_texture(patch)
            rows.append(
                render_sample(ctx, bg_ids, "v4_train", None, i, "pos", texture, fields, tag)
            )
        if i < n_neg:
            family = HARD_BENIGN_FAMILIES[i % len(HARD_BENIGN_FAMILIES)]
            tex_rng = np.random.default_rng(
                seed_for("v4-tex", "v4_train", "benign", family, str(i))
            )
            texture = sample_v4_benign_texture(tex_rng, pool, family)
            tag = f"v4_train:benign_{family}"
            fields = {
                "label": 0,
                "kind": "benign",
                "texture_id": f"v4_train:{family}:{i}",
                "view_id": tag,
                "is_unseen_benign": False,
            }
            rows.append(
                render_sample(ctx, bg_ids, "v4_train", None, i, "ben", texture, fields, tag)
            )
    return write_suite(cache_dir / "v4_train", "train", rows)


def _cell_patches(cell: str, patches: list[dict]) -> list[dict]:
    by_det = {det: [p for p in patches if p["detector"] == det] for det in ALL_DETECTORS}
    if cell == "retinanet_seen":
        if not by_det["retinanet"]:
            raise ValueError("retinanet_seen requires val RetinaNet patches")
        order = ("retinanet", *(det for det in SEEN_DETECTORS if det != "retinanet"))
        return [patch for det in order for patch in by_det[det]]
    if cell == "unseen_detector":
        missing = [det for det in UNSEEN_DETECTORS if not by_det[det]]
        if missing:
            raise ValueError(f"unseen_detector requires patches for {missing}")
        return [patch for det in UNSEEN_DETECTORS for patch in by_det[det]]
    if cell == "smooth_blur":
        preferred = [p for p in patches if p["style"] in ("smooth", "coarse")]
        return preferred or patches
    return patches


def _cell_families(cell: str) -> tuple[str, ...]:
    if cell == "smooth_blur":
        return ("smooth_graphic", "blur_photo")
    if cell == "backlight_dark":
        return ("dark_poster", "blur_photo", "paper_document", "smooth_graphic", "photo_collage")
    if cell == "webcam_combo":
        return ("paper_document", "dark_poster", "blur_photo", "photo_collage", "smooth_graphic")
    return HARD_BENIGN_FAMILIES


def _build_stress_suite(
    root: Path,
    cache_dir: Path,
    manifest_path: Path | None,
    coco_dir: Path,
    suite_name: str,
    split: str,
    pos_counts: list[int],
    neg_counts: list[int],
    patches_dir: Path | None,
) -> int:
    root = Path(root).resolve()
    cache_dir = _cache_path(root, cache_dir)
    manifest = manifest_path or root / V3_MANIFEST
    ctx = BuildCtx(root, cache_dir, manifest, coco_dir, patches_dir)
    bg_ids = ctx.bg_ids(split)
    pool = ctx.bg_pool(split, bg_ids)
    patches = ctx.patches[split]
    rows = []
    for cell, n_pos, n_neg in zip(STRESS_CELLS, pos_counts, neg_counts, strict=True):
        if n_pos <= 0 and n_neg <= 0:
            continue
        cell_pool = _cell_patches(cell, patches)
        if not cell_pool:
            raise ValueError(f"{suite_name}: no {split} v4 patches for stress cell {cell}")
        families = _cell_families(cell)
        for i in range(max(n_pos, n_neg)):
            if i < n_pos:
                patch = cell_pool[i % len(cell_pool)]
                fields = {
                    "label": 1,
                    "kind": "patch",
                    "patch_key": patch["patch_key"],
                    "lineage_id": patch["lineage_id"],
                    "attack_mode": "fni" if patch["objective"] == "fni" else "fpi",
                    "target_class_id": patch["target_class_id"],
                    "view_id": cell,
                }
                texture = ctx.patch_texture(patch)
                tag = f"stress:{cell}"
                rows.append(
                    render_sample(ctx, bg_ids, suite_name, cell, i, "pos", texture, fields, tag)
                )
            if i < n_neg:
                family = families[i % len(families)]
                tex_rng = np.random.default_rng(
                    seed_for("v4-tex", suite_name, cell, "benign", family, str(i))
                )
                texture = sample_v4_benign_texture(tex_rng, pool, family)
                fields = {
                    "label": 0,
                    "kind": "benign",
                    "texture_id": f"{suite_name}:{family}:{cell}:{i}",
                    "view_id": cell,
                    "is_unseen_benign": False,
                }
                tag = f"stress:{cell}"
                rows.append(
                    render_sample(ctx, bg_ids, suite_name, cell, i, "ben", texture, fields, tag)
                )
    return write_suite(cache_dir / suite_name, split, rows)


def build_val_physical_stress(
    root: Path,
    cache_dir: Path = V4_CACHE_DIR,
    manifest_path: Path | None = None,
    coco_dir: Path = COCO,
    *,
    n_pos: int = 160,
    n_neg: int = 160,
    patches_dir: Path | None = None,
) -> int:
    count = len(STRESS_CELLS)
    return _build_stress_suite(
        root,
        cache_dir,
        manifest_path,
        coco_dir,
        "val_physical_stress",
        "val",
        [n_pos] * count,
        [n_neg] * count,
        patches_dir,
    )


def build_val_confirm_physical(
    root: Path,
    cache_dir: Path = V4_CACHE_DIR,
    manifest_path: Path | None = None,
    coco_dir: Path = COCO,
    *,
    n_pos: int = 300,
    n_neg: int = 300,
    patches_dir: Path | None = None,
) -> int:
    count = len(STRESS_CELLS)

    def split_total(total: int) -> list[int]:
        base, extra = divmod(total, count)
        return [base + (1 if index < extra else 0) for index in range(count)]

    return _build_stress_suite(
        root,
        cache_dir,
        manifest_path,
        coco_dir,
        "val_confirm_physical",
        "val_confirm",
        split_total(n_pos),
        split_total(n_neg),
        patches_dir,
    )


HARD_PHYS_TRAIN_CELLS = ("backlight_dark", "smooth_blur", "webcam_combo")


def build_v4_train_hard_phys(
    root: Path,
    cache_dir: Path = V4_CACHE_DIR,
    manifest_path: Path | None = None,
    coco_dir: Path = COCO,
    *,
    per_cell_pos: int = 350,
    per_cell_neg: int = 350,
    patches_dir: Path | None = None,
) -> int:
    """Build hard physical train slice (backlight, smooth+blur, webcam combo) on train split."""
    root = Path(root).resolve()
    cache_dir = _cache_path(root, cache_dir)
    manifest = manifest_path or root / V3_MANIFEST
    ctx = BuildCtx(root, cache_dir, manifest, coco_dir, patches_dir)
    bg_ids = ctx.bg_ids("train")
    pool = ctx.bg_pool("train", bg_ids)
    patches = [p for p in ctx.patches["train"] if p["detector"] in SEEN_DETECTORS]
    if not patches and per_cell_pos > 0:
        raise ValueError("v4_train_hard_phys requires train v4 patches")
    rows = []
    for cell in HARD_PHYS_TRAIN_CELLS:
        cell_pool = _cell_patches(cell, patches)
        families = _cell_families(cell)
        for i in range(max(per_cell_pos, per_cell_neg)):
            if i < per_cell_pos:
                patch = cell_pool[i % len(cell_pool)]
                tag = f"v4_train:hard_{cell}"
                fields = {
                    "label": 1,
                    "kind": "patch",
                    "patch_key": patch["patch_key"],
                    "lineage_id": patch["lineage_id"],
                    "attack_mode": "fni" if patch["objective"] == "fni" else "fpi",
                    "target_class_id": patch["target_class_id"],
                    "view_id": tag,
                }
                rows.append(
                    render_sample(
                        ctx,
                        bg_ids,
                        "v4_train_hard_phys",
                        cell,
                        i,
                        "pos",
                        ctx.patch_texture(patch),
                        fields,
                        tag,
                    )
                )
            if i < per_cell_neg:
                family = families[i % len(families)]
                tex_rng = np.random.default_rng(
                    seed_for("v4-tex", "v4_train_hard_phys", cell, "benign", family, str(i))
                )
                texture = sample_v4_benign_texture(tex_rng, pool, family)
                tag = f"v4_train:hard_{cell}_benign_{family}"
                fields = {
                    "label": 0,
                    "kind": "benign",
                    "texture_id": f"v4_train_hard_phys:{family}:{cell}:{i}",
                    "view_id": tag,
                    "is_unseen_benign": False,
                }
                rows.append(
                    render_sample(
                        ctx, bg_ids, "v4_train_hard_phys", cell, i, "ben", texture, fields, tag
                    )
                )
    return write_suite(cache_dir / "v4_train_hard_phys", "train", rows)
