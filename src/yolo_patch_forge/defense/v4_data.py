"""Leak-free defense v4 physical stress datasets: public API facade."""

from __future__ import annotations

from yolo_patch_forge.defense.v4_audit import audit_v4_cache
from yolo_patch_forge.defense.v4_build import (
    ALL_DETECTORS,
    COCO,
    SEEN_DETECTORS,
    STRESS_CELLS,
    SUITE_SPLIT,
    UNSEEN_DETECTORS,
    V3_MANIFEST,
    V4_CACHE_DIR,
    V4_DIR,
    V4_PATCHES_DIR,
    BuildCtx,
    bg_ids_for_split,
    discover_v4_patches,
    load_v4_sample,
    read_v4_suite,
)
from yolo_patch_forge.defense.v4_stress_eval import eval_physical_stress
from yolo_patch_forge.defense.v4_suites import (
    build_v4_train,
    build_val_confirm_physical,
    build_val_physical_stress,
)
from yolo_patch_forge.defense.v4_textures import (
    HARD_BENIGN_FAMILIES,
    sample_v4_benign_texture,
)

__all__ = [
    "ALL_DETECTORS",
    "COCO",
    "HARD_BENIGN_FAMILIES",
    "SEEN_DETECTORS",
    "STRESS_CELLS",
    "SUITE_SPLIT",
    "UNSEEN_DETECTORS",
    "V3_MANIFEST",
    "V4_CACHE_DIR",
    "V4_DIR",
    "V4_PATCHES_DIR",
    "BuildCtx",
    "audit_v4_cache",
    "bg_ids_for_split",
    "build_val_confirm_physical",
    "build_val_physical_stress",
    "build_v4_train",
    "discover_v4_patches",
    "eval_physical_stress",
    "load_v4_sample",
    "read_v4_suite",
    "sample_v4_benign_texture",
]
