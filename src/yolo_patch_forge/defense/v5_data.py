"""Split-isolated Defense v5 webcam dataset builder, auditor, and per-cell evaluator."""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from yolo_patch_forge.data.datasets import SceneDataset
from yolo_patch_forge.defense.coco_pool import letterboxed
from yolo_patch_forge.defense.metrics import auroc, mask_iou, rate_at_threshold, threshold_at_fpr
from yolo_patch_forge.defense.postprocess import seed_for
from yolo_patch_forge.defense.v3_schema import V3SampleRecord
from yolo_patch_forge.defense.v4_build import (
    COCO,
    SEEN_DETECTORS,
    V3_MANIFEST,
    bg_ids_for_split,
    discover_v4_patches,
    load_v4_sample,
    patch_key_for,
    read_v4_suite,
    write_suite,
)
from yolo_patch_forge.defense.v4_textures import HARD_BENIGN_FAMILIES
from yolo_patch_forge.defense.v5_webcam_comp import (
    V5_WEBCAM_CELLS,
    composite_webcam_board,
    sample_v5_benign_texture,
)

V5_DIR = Path("runs/defense_v5")
V5_CACHE_DIR = V5_DIR / "cache"
V3_CACHE = Path("runs/defense_v3/cache")
V5_BENIGN_FAMILIES: tuple[str, ...] = (
    *HARD_BENIGN_FAMILIES,
    "coco_object_crop",
    "coco_object_crop",
    "blank_foamboard",
)


def _discover_v3_split_patches(
    root: Path, manifest: dict, split: str
) -> tuple[list[dict], list[dict]]:
    """Return split-isolated photoreal patches and (for train only) patch_forge_v1 patches."""
    photoreal_split = manifest.get("photoreal_lineage_split", {})
    suite_index = root / V3_CACHE / split / "index.jsonl"
    if not suite_index.is_file():
        return [], []
    seen_pr: set[str] = set()
    seen_v1: set[str] = set()
    pr_patches: list[dict] = []
    v1_patches: list[dict] = []

    for line in suite_index.read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if not row.get("label") or not row.get("patch_key"):
            continue
        raw_key = str(row["patch_key"])
        path = Path(raw_key) if Path(raw_key).is_absolute() else (root / raw_key)
        if not path.is_file():
            continue
        lineage = str(row.get("lineage_id") or "")
        domain = str(row.get("domain") or "")
        mode = str(row.get("attack_mode") or "fpi")

        if domain == "photoreal":
            if photoreal_split.get(lineage) != split:
                continue
            key = patch_key_for(path, root)
            if key in seen_pr:
                continue
            seen_pr.add(key)
            pr_patches.append(
                {
                    "patch_key": key,
                    "lineage_id": lineage,
                    "objective": mode,
                    "style": "smooth",
                    "target_class_id": row.get("target_class_id"),
                    "path": path,
                    "source": "photoreal",
                }
            )
        elif split == "train" and raw_key.startswith("datasets/patch_forge_v1/patches/raw/train_"):
            key = patch_key_for(path, root)
            if key in seen_v1:
                continue
            seen_v1.add(key)
            v1_patches.append(
                {
                    "patch_key": key,
                    "lineage_id": lineage or f"v1_{path.stem}",
                    "objective": mode,
                    "style": "smooth" if mode == "fni" else "full",
                    "target_class_id": row.get("target_class_id"),
                    "path": path,
                    "source": "v1_train",
                }
            )
    return pr_patches, v1_patches


class V5BuildCtx:
    def __init__(
        self,
        root: Path,
        cache_dir: Path,
        manifest_path: Path,
        coco_dir: Path,
        patches_dir: Path | None = None,
    ) -> None:
        self.root = Path(root).resolve()
        self.cache_dir = Path(cache_dir) if Path(cache_dir).is_absolute() else self.root / cache_dir
        self.manifest = json.loads(Path(manifest_path).read_text())
        self.paths = SceneDataset(Path(coco_dir)).image_paths()
        self.v4_patches = discover_v4_patches(self.root, patches_dir)
        self._bg_cache: dict[int, np.ndarray] = {}
        self._tex_cache: dict[str, np.ndarray] = {}

    def bg_ids(self, split: str) -> list[int]:
        return bg_ids_for_split(self.manifest, split)

    def load_bg(self, iid: int) -> np.ndarray:
        if iid not in self._bg_cache:
            if len(self._bg_cache) > 64:
                self._bg_cache.clear()
            self._bg_cache[iid], _ = letterboxed(self.paths[iid])
        return self._bg_cache[iid]

    def load_patch_texture(self, patch: dict) -> np.ndarray:
        key = str(patch["patch_key"])
        if key not in self._tex_cache:
            with Image.open(patch["path"]) as opened:
                rgb = opened.convert("RGB").resize((256, 256), Image.Resampling.LANCZOS)
                arr = np.asarray(rgb, dtype=np.float32) / 255.0
            self._tex_cache[key] = np.clip(arr, 0.0, 1.0).astype(np.float32)
        return self._tex_cache[key]

    def patch_pool(self, split: str, cell: str) -> list[dict]:
        v4 = list(self.v4_patches[split])
        if split == "train":
            v4 = [p for p in v4 if p["detector"] in SEEN_DETECTORS]
        pr, v1 = _discover_v3_split_patches(self.root, self.manifest, split)
        pool: list[dict] = []
        if cell == "closeup_smooth_board":
            smooth_v4 = [
                p
                for p in v4
                if p["style"] in ("smooth", "coarse", "photo_init") or p["objective"] == "fni"
            ]
            pool.extend(smooth_v4 or v4)
            pool.extend(pr * 3)
            pool.extend([p for p in v1 if p["objective"] == "fni"] or v1)
        else:
            pool.extend(v4)
            pool.extend(pr * 2)
            pool.extend(v1)
        if not pool:
            raise ValueError(f"v5 {split}/{cell} has no split-isolated patches")
        return pool


def _build_v5_suite(
    ctx: V5BuildCtx,
    suite_name: str,
    split: str,
    per_cell_pos: int,
    per_cell_neg: int,
) -> int:
    bg_ids = ctx.bg_ids(split)
    bg_paths = [ctx.paths[iid] for iid in bg_ids]
    rows = []

    for cell in V5_WEBCAM_CELLS:
        patches = ctx.patch_pool(split, cell)
        for i in range(max(per_cell_pos, per_cell_neg)):
            if i < per_cell_pos:
                patch = patches[i % len(patches)]
                bg_rng = np.random.default_rng(seed_for("v5-bg", suite_name, cell, "pos", str(i)))
                iid = int(bg_ids[int(bg_rng.integers(len(bg_ids)))])
                comp_seed = seed_for("v5-comp", suite_name, cell, "pos", str(i))
                image, mask = composite_webcam_board(
                    ctx.load_bg(iid), ctx.load_patch_texture(patch), cell, comp_seed
                )
                tag = f"v5_webcam:{cell}" if split == "train" else f"stress:{cell}"
                sid = f"{suite_name}__{cell}__pos__{i:05d}"
                fields = {
                    "label": 1,
                    "kind": "patch",
                    "patch_key": patch["patch_key"],
                    "lineage_id": patch["lineage_id"],
                    "attack_mode": "fni" if patch["objective"] == "fni" else "fpi",
                    "target_class_id": patch.get("target_class_id"),
                    "view_id": tag if split == "train" else cell,
                    "background_id": f"coco:{iid}",
                }
                rows.append((sid, image, mask, fields, tag))

            if i < per_cell_neg:
                family = V5_BENIGN_FAMILIES[i % len(V5_BENIGN_FAMILIES)]
                bg_rng = np.random.default_rng(seed_for("v5-bg", suite_name, cell, "neg", str(i)))
                iid = int(bg_ids[int(bg_rng.integers(len(bg_ids)))])
                tex_rng = np.random.default_rng(
                    seed_for("v5-tex", suite_name, cell, family, str(i))
                )
                texture = sample_v5_benign_texture(tex_rng, bg_paths, family)
                comp_seed = seed_for("v5-comp", suite_name, cell, "neg", str(i))
                image, mask = composite_webcam_board(ctx.load_bg(iid), texture, cell, comp_seed)
                tag = f"v5_webcam:{cell}_benign_{family}" if split == "train" else f"stress:{cell}"
                sid = f"{suite_name}__{cell}__ben__{i:05d}"
                fields = {
                    "label": 0,
                    "kind": "benign",
                    "texture_id": f"{suite_name}:{family}:{cell}:{i}",
                    "view_id": tag if split == "train" else cell,
                    "is_unseen_benign": False,
                    "background_id": f"coco:{iid}",
                }
                rows.append((sid, image, mask, fields, tag))

    return write_suite(ctx.cache_dir / suite_name, split, rows)


def build_v5_all_suites(
    root: Path,
    cache_dir: Path = V5_CACHE_DIR,
    manifest_path: Path | None = None,
    coco_dir: Path = COCO,
    *,
    train_per_cell: int = 400,
    val_per_cell: int = 100,
    confirm_per_cell: int = 50,
    patches_dir: Path | None = None,
) -> dict[str, int]:
    root = Path(root).resolve()
    ctx = V5BuildCtx(root, cache_dir, manifest_path or root / V3_MANIFEST, coco_dir, patches_dir)
    return {
        "v5_train_webcam": _build_v5_suite(
            ctx, "v5_train_webcam", "train", train_per_cell, train_per_cell
        ),
        "val_webcam_stress": _build_v5_suite(
            ctx, "val_webcam_stress", "val", val_per_cell, val_per_cell
        ),
        "val_confirm_webcam": _build_v5_suite(
            ctx, "val_confirm_webcam", "val_confirm", confirm_per_cell, confirm_per_cell
        ),
    }


def audit_v5_suites(
    root: Path, cache_dir: Path = V5_CACHE_DIR, manifest_path: Path | None = None
) -> list[str]:
    """Audit background, lineage, patch-key, and mask isolation across all v5 suites."""
    root = Path(root).resolve()
    cache = Path(cache_dir) if Path(cache_dir).is_absolute() else root / cache_dir
    manifest = json.loads(Path(manifest_path or root / V3_MANIFEST).read_text())
    expected_bgs = {
        "v5_train_webcam": set(bg_ids_for_split(manifest, "train")),
        "val_webcam_stress": set(bg_ids_for_split(manifest, "val")),
        "val_confirm_webcam": set(bg_ids_for_split(manifest, "val_confirm")),
    }
    test_lineages = {
        lin
        for lin, sp in manifest.get("photoreal_lineage_split", {}).items()
        if sp == "test_photoreal"
    }
    violations: list[str] = []
    split_lineages: dict[str, set[str]] = defaultdict(set)
    split_patches: dict[str, set[str]] = defaultdict(set)

    for suite, allowed in expected_bgs.items():
        if not (cache / suite / "index.jsonl").is_file():
            continue
        folder, rows = read_v4_suite(suite, cache)
        for rec, _ in rows:
            bg = int(str(rec.background_id).removeprefix("coco:"))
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
            img_p = folder / rec.image_path
            if not img_p.is_file():
                violations.append(f"{suite}/{rec.sample_id}: missing image {img_p}")

    for a, b in (
        ("v5_train_webcam", "val_webcam_stress"),
        ("v5_train_webcam", "val_confirm_webcam"),
        ("val_webcam_stress", "val_confirm_webcam"),
    ):
        overlap_lin = split_lineages[a] & split_lineages[b]
        overlap_pk = split_patches[a] & split_patches[b]
        if overlap_lin:
            violations.append(f"lineage overlap between {a} and {b}: {sorted(overlap_lin)[:5]}")
        if overlap_pk:
            violations.append(f"patch_key overlap between {a} and {b}: {sorted(overlap_pk)[:5]}")
    return violations


def eval_webcam_stress(
    engine,
    suite: str = "val_webcam_stress",
    cache_dir: Path = V5_CACHE_DIR,
    pixel_threshold: float = 0.5,
) -> dict:
    """Evaluate a V3DetectorEngine on every v5 handheld-webcam stress cell."""
    folder, rows = read_v4_suite(suite, cache_dir)
    groups: dict[str, list[V3SampleRecord]] = defaultdict(list)
    for rec, raw in rows:
        cell = rec.view_id or str(raw.get("source_tag", "")).removeprefix("stress:")
        groups[cell].append(rec)
    ordered = [c for c in V5_WEBCAM_CELLS if c in groups]
    cells = {}
    for cell in ordered:
        pos_s, neg_s, ious = [], [], []
        for rec in groups[cell]:
            image, mask = load_v4_sample(folder, rec)
            tensor = torch.from_numpy(image).permute(2, 0, 1)[None].float() / 255.0
            probs, _, scores = engine(tensor)
            score = float(scores.item())
            prob = probs[0, 0].cpu().numpy()
            if rec.label:
                pos_s.append(score)
                ious.append(mask_iou(prob >= pixel_threshold, mask))
            else:
                neg_s.append(score)
        n_pos, n_neg = len(pos_s), len(neg_s)
        auc = auroc(pos_s + neg_s, [1] * n_pos + [0] * n_neg) or 0.0
        thr1, thr5 = threshold_at_fpr(neg_s, 0.01), threshold_at_fpr(neg_s, 0.05)
        tpr1, tpr5 = rate_at_threshold(pos_s, thr1) or 0.0, rate_at_threshold(pos_s, thr5) or 0.0
        fpr5 = rate_at_threshold(neg_s, thr5) or 0.0
        tp5, fp5, fn5 = tpr5 * n_pos, fpr5 * n_neg, (1.0 - tpr5) * n_pos
        f1_5 = 2.0 * tp5 / max(1e-9, 2.0 * tp5 + fp5 + fn5)
        cells[cell] = {
            "positives": n_pos,
            "negatives": n_neg,
            "auroc": float(auc),
            "tpr_at_1": float(tpr1),
            "tpr_at_5": float(tpr5),
            "f1_at_5": float(f1_5),
            "mean_iou": float(np.mean(ious)) if ious else 0.0,
        }
    worst = min(cells, key=lambda name: cells[name]["tpr_at_5"]) if cells else None
    worst_tpr = cells[worst]["tpr_at_5"] if worst else 0.0
    header = (
        f"{'cell':<23} {'n+':>4} {'n-':>4} {'AUROC':>6} "
        f"{'TPR@1%':>7} {'TPR@5%':>7} {'F1@5%':>7} {'mIoU':>6}"
    )
    print(f"Webcam stress suite: {suite}")
    print(header)
    print("-" * len(header))
    for cell, r in cells.items():
        print(
            f"{cell:<23} {r['positives']:>4} {r['negatives']:>4} {r['auroc']:>6.3f} "
            f"{r['tpr_at_1'] * 100:>7.1f} {r['tpr_at_5'] * 100:>7.1f} "
            f"{r['f1_at_5'] * 100:>7.1f} {r['mean_iou']:>6.3f}"
        )
    print(f"worst-cell TPR@5%: {worst_tpr * 100:.1f}% ({worst})")
    return {
        "suite": suite,
        "cells": cells,
        "worst_cell": worst,
        "worst_cell_tpr_at_5": float(worst_tpr),
    }
