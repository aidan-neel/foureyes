"""Split-isolated Defense v6 motion dataset builder, auditor, and stress evaluator."""

from __future__ import annotations

import json
import math
from collections import defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from yolo_patch_forge.defense.metrics import auroc, mask_iou, rate_at_threshold, threshold_at_fpr
from yolo_patch_forge.defense.postprocess import seed_for
from yolo_patch_forge.defense.v3_letterbox import MODEL_INPUT, PAD_GRAY
from yolo_patch_forge.defense.v3_schema import V3SampleRecord
from yolo_patch_forge.defense.v4_build import (
    COCO,
    V3_MANIFEST,
    bg_ids_for_split,
    load_v4_sample,
    read_v4_suite,
)
from yolo_patch_forge.defense.v5_data import V5BuildCtx
from yolo_patch_forge.defense.v5_webcam_comp import sample_v5_benign_texture
from yolo_patch_forge.defense.v6_motion_comp import (
    V6_MOTION_CELLS,
    render_motion_scene,
    sample_motion_scene_spec,
)

V6_DIR = Path("runs/defense_v6")
V6_CACHE_DIR = V6_DIR / "cache"
V6_SUITES = ("v6_train_motion", "val_motion_stress", "val_confirm_motion")
_SPLIT_FOR_SUITE = {"v6_train_motion": "train", "val_motion_stress": "val"}
_SPLIT_FOR_SUITE["val_confirm_motion"] = "val_confirm"
_PAIRS = tuple(combinations(V6_SUITES, 2))
_EXTRA_KEYS = ("twin_id", "active_rect", "cell", "exposure_disp_px", "benign_family")
_NEG_NAMES = (
    "blank_foamboard coco_object_crop irregular_crop dark_poster smooth_graphic "
    "paper_document photo_collage"
)
NEG_WEIGHTS = (0.20, 0.20, 0.15, 0.15, 0.10, 0.10, 0.10)
NEG_FAMILIES = tuple(_NEG_NAMES.split())


def _family_schedule(total: int, rng: np.random.Generator) -> list[str]:
    raw = [(name, weight * total) for name, weight in zip(NEG_FAMILIES, NEG_WEIGHTS, strict=True)]
    counts = {name: int(math.floor(value)) for name, value in raw}
    leftover = total - sum(counts.values())
    order = sorted(raw, key=lambda item: item[1] - math.floor(item[1]), reverse=True)
    for name, _ in order[:leftover]:
        counts[name] += 1
    flat = [name for name in NEG_FAMILIES for _ in range(counts[name])]
    return [flat[int(i)] for i in rng.permutation(len(flat))]


def _cell_of(record: V3SampleRecord) -> str:
    tag = (record.view_id or "").removeprefix("v6_motion:")
    return tag.split("_benign_", 1)[0]


def _pick_bg_id(bg_ids: list[int], suite: str, cell: str, tag: str, index: int) -> int:
    rng = np.random.default_rng(seed_for("v6-bg", suite, cell, tag, str(index)))
    return int(bg_ids[int(rng.integers(len(bg_ids)))])


def _benign_texture(
    suite: str, cell: str, fam: str, index: int, bg_paths: list[Path]
) -> np.ndarray:
    rng = np.random.default_rng(seed_for("v6-tex", suite, cell, fam, str(index)))
    source = "coco_object_crop" if fam == "irregular_crop" else fam
    return sample_v5_benign_texture(rng, bg_paths, source)


def _sampler(
    cell: str, bg_shape: tuple[int, int], suite: str, tag: str, index: int, irregular: bool
):
    def sample(attempt: int):
        seed = seed_for("v6-scene", suite, cell, tag, str(index), str(attempt))
        return sample_motion_scene_spec(cell, bg_shape, seed, irregular_crop=irregular)

    return sample


def _render_pair(bg, sample_fn, tex_pos, tex_neg=None, twin_id=None, blank_board=False):
    for attempt in range(8):
        spec = sample_fn(attempt)
        try:
            pos = render_motion_scene(spec, bg, tex_pos, blank_board=blank_board, twin_id=twin_id)
            if tex_neg is None:
                return pos
            neg = render_motion_scene(spec, bg, tex_neg, blank_board=blank_board, twin_id=twin_id)
            return pos, neg
        except ValueError:
            continue
    raise ValueError("v6 motion builder could not place a valid scene after 8 attempts")


def _pos_fields(patch, cell, iid, twin_id, rect, meta):
    fields = {"label": 1, "kind": "patch", "patch_key": patch["patch_key"]}
    fields.update(lineage_id=patch["lineage_id"], view_id=f"v6_motion:{cell}")
    fields.update(attack_mode="fni" if patch["objective"] == "fni" else "fpi")
    fields.update(target_class_id=patch.get("target_class_id"), background_id=f"coco:{iid}")
    fields.update(twin_id=twin_id, active_rect=list(rect), cell=cell, benign_family=None)
    fields["exposure_disp_px"] = meta["exposure_disp_px"]
    return fields


def _neg_fields(suite, cell, fam, index, iid, twin_id, rect, meta):
    fields = {"label": 0, "kind": "benign", "view_id": f"v6_motion:{cell}_benign_{fam}"}
    fields.update(texture_id=f"{suite}:{fam}:{cell}:{index}", is_unseen_benign=False)
    fields.update(background_id=f"coco:{iid}", twin_id=twin_id, active_rect=list(rect))
    fields.update(cell=cell, benign_family=fam, exposure_disp_px=meta["exposure_disp_px"])
    return fields


def _build_v6_suite(ctx: V5BuildCtx, suite: str, split: str, n_pos: int, n_neg: int) -> int:
    bg_ids = ctx.bg_ids(split)
    bg_paths = [ctx.paths[iid] for iid in bg_ids]
    rows = []
    for cell in V6_MOTION_CELLS:
        patches = ctx.patch_pool(split, cell)
        fam_rng = np.random.default_rng(seed_for("v6-families", suite, cell))
        families = _family_schedule(n_neg, fam_rng)
        nonblank = [j for j, fam in enumerate(families) if fam != "blank_foamboard"]
        twin_negs = nonblank[: min(len(nonblank) // 2, n_pos)]
        twin_ids = {j: f"{suite}:{cell}:twin:{k:05d}" for k, j in enumerate(twin_negs)}
        for i in range(n_pos):
            patch = patches[i % len(patches)]
            has_twin = i < len(twin_negs)
            neg_idx = twin_negs[i] if has_twin else None
            twin_fam = families[neg_idx] if has_twin else None
            twin_id = twin_ids.get(neg_idx) if has_twin else None
            iid = _pick_bg_id(bg_ids, suite, cell, "pos", i)
            bg = ctx.load_bg(iid)
            tex_pos = ctx.load_patch_texture(patch)
            tex_neg = (
                _benign_texture(suite, cell, twin_fam, neg_idx, bg_paths) if has_twin else None
            )
            irregular = twin_fam == "irregular_crop"
            sample_fn = _sampler(cell, bg.shape[:2], suite, "pos", i, irregular)
            out = _render_pair(bg, sample_fn, tex_pos, tex_neg, twin_id)
            pos_out, neg_out = out if has_twin else (out, None)
            sid = f"{suite}__{cell}__pos__{i:05d}"
            image, mask, rect, meta = pos_out
            fields = _pos_fields(patch, cell, iid, twin_id, rect, meta)
            rows.append((sid, image, mask, fields, f"v6_motion:{cell}"))
            if neg_out is not None:
                nsid = f"{suite}__{cell}__ben__{neg_idx:05d}"
                nimage, nmask, nrect, nmeta = neg_out
                nfields = _neg_fields(suite, cell, twin_fam, neg_idx, iid, twin_id, nrect, nmeta)
                rows.append((nsid, nimage, nmask, nfields, f"v6_motion:{cell}_benign_{twin_fam}"))
        twin_set = set(twin_negs)
        for j in range(n_neg):
            if j in twin_set:
                continue
            fam = families[j]
            iid = _pick_bg_id(bg_ids, suite, cell, "neg", j)
            bg = ctx.load_bg(iid)
            tex = _benign_texture(suite, cell, fam, j, bg_paths)
            blank = fam == "blank_foamboard"
            sample_fn = _sampler(cell, bg.shape[:2], suite, "neg", j, fam == "irregular_crop")
            nimage, nmask, rect, meta = _render_pair(bg, sample_fn, tex, blank_board=blank)
            fields = _neg_fields(suite, cell, fam, j, iid, None, rect, meta)
            sid = f"{suite}__{cell}__ben__{j:05d}"
            rows.append((sid, nimage, nmask, fields, f"v6_motion:{cell}_benign_{fam}"))
    return _write_v6_suite(ctx.cache_dir / suite, split, rows)


def _write_v6_suite(folder: Path, suite_field: str, rows: list[tuple]) -> int:
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "images").mkdir(exist_ok=True)
    (folder / "masks").mkdir(exist_ok=True)
    lines, seen = [], set()
    for sid, image, mask, fields, source_tag in sorted(rows, key=lambda item: item[0]):
        if sid in seen:
            raise ValueError(f"duplicate v6 sample id {sid}")
        seen.add(sid)
        img_rel, mask_rel = f"images/{sid}.png", f"masks/{sid}.png"
        Image.fromarray(image).save(folder / img_rel)
        Image.fromarray(mask.astype(np.uint8) * 255).save(folder / mask_rel)
        record = {"sample_id": sid, "suite": suite_field, "domain": "cross_arch"}
        record.update(image_path=img_rel, mask_path=mask_rel, visible_pixels=int(mask.sum()))
        record.update({k: v for k, v in fields.items() if k in V3SampleRecord.model_fields})
        payload = V3SampleRecord.model_validate(record).model_dump(mode="json")
        payload["source_tag"] = source_tag
        payload.update({k: fields[k] for k in _EXTRA_KEYS if k in fields})
        lines.append(json.dumps(payload))
    (folder / "index.jsonl").write_text("\n".join(lines) + "\n")
    return len(rows)


def build_v6_all_suites(
    root: Path,
    cache_dir: Path = V6_CACHE_DIR,
    manifest_path: Path | None = None,
    coco_dir: Path = COCO,
    *,
    train_per_cell: int = 300,
    val_per_cell: int = 100,
    confirm_per_cell: int = 60,
    patches_dir: Path | None = None,
) -> dict[str, int]:
    root = Path(root).resolve()
    ctx = V5BuildCtx(root, cache_dir, manifest_path or root / V3_MANIFEST, coco_dir, patches_dir)
    return {
        "v6_train_motion": _build_v6_suite(
            ctx, "v6_train_motion", "train", train_per_cell, train_per_cell
        ),
        "val_motion_stress": _build_v6_suite(
            ctx, "val_motion_stress", "val", val_per_cell, val_per_cell
        ),
        "val_confirm_motion": _build_v6_suite(
            ctx, "val_confirm_motion", "val_confirm", confirm_per_cell, confirm_per_cell
        ),
    }


def _audit_v6_sample(folder: Path, suite: str, rec: V3SampleRecord, rect) -> list[str]:
    img_p = folder / rec.image_path
    mask_p = folder / rec.mask_path if rec.mask_path else None
    out: list[str] = []
    if not img_p.is_file():
        return [f"{suite}/{rec.sample_id}: missing image {img_p}"]
    if mask_p is None or not mask_p.is_file():
        return [f"{suite}/{rec.sample_id}: missing mask"]
    with Image.open(img_p) as opened:
        image = np.asarray(opened.convert("RGB"), dtype=np.uint8)
    with Image.open(mask_p) as opened:
        mask = np.asarray(opened.convert("L")) > 127
    if image.shape[:2] != (MODEL_INPUT, MODEL_INPUT):
        out.append(f"{suite}/{rec.sample_id}: image shape {image.shape}")
    if mask.shape != (MODEL_INPUT, MODEL_INPUT):
        out.append(f"{suite}/{rec.sample_id}: mask shape {mask.shape}")
        return out
    if int(mask.sum()) != rec.visible_pixels:
        out.append(f"{suite}/{rec.sample_id}: mask sum {int(mask.sum())} != {rec.visible_pixels}")
    if rect is not None and image.shape[:2] == (MODEL_INPUT, MODEL_INPUT):
        left, top, nw, nh = rect
        exterior = np.ones((MODEL_INPUT, MODEL_INPUT), dtype=bool)
        exterior[top : top + nh, left : left + nw] = False
        if np.any(image[exterior] != PAD_GRAY):
            out.append(f"{suite}/{rec.sample_id}: exterior RGB not constant {PAD_GRAY}")
        if np.any(mask & exterior):
            out.append(f"{suite}/{rec.sample_id}: mask outside active_rect")
    return out


def audit_v6_suites(
    root: Path, cache_dir: Path = V6_CACHE_DIR, manifest_path: Path | None = None
) -> list[str]:
    """Audit suite presence, shapes, mask counts, exterior padding, and split isolation."""
    root = Path(root).resolve()
    cache = Path(cache_dir) if Path(cache_dir).is_absolute() else root / cache_dir
    manifest = json.loads(Path(manifest_path or root / V3_MANIFEST).read_text())
    expected = {s: set(bg_ids_for_split(manifest, sp)) for s, sp in _SPLIT_FOR_SUITE.items()}
    reserved = {int(v) for v in manifest["partition"]["reserved_test"]}
    split_test = manifest.get("photoreal_lineage_split", {})
    test_lin = {k for k, v in split_test.items() if v == "test_photoreal"}
    violations: list[str] = []
    split_bgs: dict[str, set[int]] = defaultdict(set)
    split_lin: dict[str, set[str]] = defaultdict(set)
    split_patch: dict[str, set[str]] = defaultdict(set)
    for suite in V6_SUITES:
        index = cache / suite / "index.jsonl"
        if not index.is_file():
            violations.append(f"{suite}: missing suite index {index}")
            continue
        folder, rows = read_v4_suite(suite, cache)
        if not rows:
            violations.append(f"{suite}: suite has no rows")
            continue
        twins: set[tuple[object, str]] = set()
        for rec, raw in rows:
            bg = int(str(rec.background_id).removeprefix("coco:"))
            split_bgs[suite].add(bg)
            if bg not in expected[suite]:
                violations.append(f"{suite}/{rec.sample_id}: bg {bg} outside {suite} split")
            rect = None
            rect_raw = raw.get("active_rect")
            if not isinstance(rect_raw, list) or len(rect_raw) != 4:
                violations.append(f"{suite}/{rec.sample_id}: missing active_rect")
            else:
                left, top, nw, nh = (int(v) for v in rect_raw)
                bad = left < 0 or top < 0 or nw <= 0 or nh <= 0
                bad = bad or left + nw > MODEL_INPUT or top + nh > MODEL_INPUT
                if bad:
                    violations.append(f"{suite}/{rec.sample_id}: invalid active_rect {rect_raw}")
                else:
                    rect = (left, top, nw, nh)
            if rec.label:
                if rec.lineage_id in test_lin:
                    violations.append(f"{suite}/{rec.sample_id}: test_photoreal lineage leak")
                if rec.lineage_id:
                    split_lin[suite].add(rec.lineage_id)
                if rec.patch_key:
                    split_patch[suite].add(rec.patch_key)
                if rec.visible_pixels < 200:
                    violations.append(
                        f"{suite}/{rec.sample_id}: visible_pixels={rec.visible_pixels}"
                    )
                if raw.get("twin_id"):
                    twins.add((raw.get("cell"), str(raw["twin_id"])))
            elif raw.get("benign_family") == "blank_foamboard" and rec.visible_pixels != 0:
                violations.append(f"{suite}/{rec.sample_id}: blank foamboard mask not empty")
            violations.extend(_audit_v6_sample(folder, suite, rec, rect))
        for rec, raw in rows:
            tid = raw.get("twin_id")
            if rec.label == 0 and tid and (raw.get("cell"), str(tid)) not in twins:
                violations.append(f"{suite}/{rec.sample_id}: twin_id {tid} missing positive")
        leaked = split_bgs[suite] & reserved
        if leaked:
            violations.append(f"{suite}: backgrounds in reserved_test: {sorted(leaked)[:5]}")
    for a, b in _PAIRS:
        for label, table in (
            ("background", split_bgs),
            ("lineage", split_lin),
            ("patch_key", split_patch),
        ):
            overlap = table[a] & table[b]
            if overlap:
                violations.append(f"{label} overlap between {a} and {b}: {sorted(overlap)[:5]}")
    return violations


def _recall_bins(scores, disps, threshold: float) -> dict[str, dict[str, float | int]]:
    bins = {"lt_15": [0, 0], "15_27": [0, 0], "ge_27": [0, 0]}
    for score, disp in zip(scores, disps, strict=True):
        key = "lt_15" if disp < 15.0 else "15_27" if disp < 27.0 else "ge_27"
        bins[key][1] += 1
        bins[key][0] += int(score >= threshold)
    return {
        name: {"hits": hits, "total": total, "recall": hits / total if total else 0.0}
        for name, (hits, total) in bins.items()
    }


def eval_motion_stress(
    engine,
    suite: str = "val_motion_stress",
    cache_dir: Path = V6_CACHE_DIR,
    pixel_threshold: float = 0.15,
    fixed_threshold: float | None = None,
) -> dict:
    """Evaluate an engine on every v6 motion stress cell, including displacement-binned recall."""
    folder, rows = read_v4_suite(suite, cache_dir)
    groups: dict[str, list[tuple[V3SampleRecord, dict]]] = defaultdict(list)
    for rec, raw in rows:
        cell = str(raw.get("cell") or _cell_of(rec))
        groups[cell].append((rec, raw))
    order = [c for c in V6_MOTION_CELLS if c in groups]
    order += sorted(set(groups) - set(V6_MOTION_CELLS))
    cells: dict[str, dict] = {}
    for cell in order:
        pos_s, neg_s, ious, disps = [], [], [], []
        for rec, raw in groups[cell]:
            image, mask = load_v4_sample(folder, rec)
            tensor = torch.from_numpy(image).permute(2, 0, 1)[None].float() / 255.0
            probs, _, scores = engine(tensor)
            score = float(scores.item())
            prob = probs[0, 0].cpu().numpy()
            if rec.label:
                pos_s.append(score)
                ious.append(mask_iou(prob >= pixel_threshold, mask))
                disps.append(float(raw.get("exposure_disp_px", 0.0)))
            else:
                neg_s.append(score)
        n_pos, n_neg = len(pos_s), len(neg_s)
        auc = auroc(pos_s + neg_s, [1] * n_pos + [0] * n_neg) or 0.0
        thr1, thr5 = threshold_at_fpr(neg_s, 0.01), threshold_at_fpr(neg_s, 0.05)
        tpr1, tpr5 = rate_at_threshold(pos_s, thr1) or 0.0, rate_at_threshold(pos_s, thr5) or 0.0
        fpr5 = rate_at_threshold(neg_s, thr5) or 0.0
        tp5, fp5, fn5 = tpr5 * n_pos, fpr5 * n_neg, (1.0 - tpr5) * n_pos
        f1_5 = 2.0 * tp5 / max(1e-9, 2.0 * tp5 + fp5 + fn5)
        row: dict = {"positives": n_pos, "negatives": n_neg, "auroc": float(auc)}
        row["tpr_at_1"], row["tpr_at_5"] = float(tpr1), float(tpr5)
        row["f1_at_5"], row["mean_iou"] = float(f1_5), float(np.mean(ious)) if ious else 0.0
        if fixed_threshold is not None:
            row["fixed_tpr"] = float(rate_at_threshold(pos_s, fixed_threshold) or 0.0)
            row["fixed_fpr"] = float(rate_at_threshold(neg_s, fixed_threshold) or 0.0)
        threshold = fixed_threshold if fixed_threshold is not None else thr5
        row["recall_bins"] = _recall_bins(pos_s, disps, threshold)
        cells[cell] = row
    worst = min(cells, key=lambda name: cells[name]["tpr_at_5"]) if cells else None
    worst_tpr = cells[worst]["tpr_at_5"] if worst else 0.0
    print(f"Motion stress suite: {suite}")
    if fixed_threshold is not None:
        print(f"Fixed global threshold: {fixed_threshold:.6g}")
    header = (
        f"{'cell':<23} {'n+':>4} {'n-':>4} {'AUROC':>6} {'TPR@1%':>7} "
        f"{'TPR@5%':>7} {'F1@5%':>7} {'mIoU':>6}"
    )
    if fixed_threshold is not None:
        header += f" {'TPR@thr':>7} {'FPR@thr':>7}"
    header += f" {'<15px':>6} {'15-27':>6} {'>=27':>6}"
    print(header)
    print("-" * len(header))
    for cell, r in cells.items():
        line = f"{cell:<23} {r['positives']:>4} {r['negatives']:>4} {r['auroc']:>6.3f} "
        line += f"{r['tpr_at_1'] * 100:>7.1f} {r['tpr_at_5'] * 100:>7.1f} "
        line += f"{r['f1_at_5'] * 100:>7.1f} {r['mean_iou']:>6.3f}"
        if fixed_threshold is not None:
            line += f" {r['fixed_tpr'] * 100:>7.1f} {r['fixed_fpr'] * 100:>7.1f}"
        bins = r["recall_bins"]
        line += f" {bins['lt_15']['recall'] * 100:>6.1f} {bins['15_27']['recall'] * 100:>6.1f}"
        line += f" {bins['ge_27']['recall'] * 100:>6.1f}"
        print(line)
    print(f"worst-cell TPR@5%: {worst_tpr * 100:.1f}% ({worst})")
    return {
        "suite": suite,
        "fixed_threshold": fixed_threshold,
        "cells": cells,
        "worst_cell": worst,
        "worst_cell_tpr_at_5": float(worst_tpr),
    }
