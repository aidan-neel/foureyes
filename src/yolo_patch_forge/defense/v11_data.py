"""Split-isolated Defense v11 motion dataset & blur-sweep parallel streaming builder."""

from __future__ import annotations

import json
import math
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from yolo_patch_forge.defense.postprocess import seed_for
from yolo_patch_forge.defense.v3_schema import V3SampleRecord
from yolo_patch_forge.defense.v4_build import SEEN_DETECTORS
from yolo_patch_forge.defense.v5_data import (
    V5BuildCtx,
    _balanced_pool,
    _discover_v3_split_patches,
    _majority_pool,
)
from yolo_patch_forge.defense.v5_webcam_comp import sample_v5_benign_texture
from yolo_patch_forge.defense.v11_audit import V11_SUITES, audit_v11_suites  # noqa: F401
from yolo_patch_forge.defense.v11_motion_comp import (
    V11_MOTION_CELLS,
    render_v11_motion_scene,
    sample_v11_motion_spec,
)

V11_DIR = Path("runs/defense_v11")
V11_CACHE_DIR = V11_DIR / "cache"
V9_MANIFEST = Path("runs/defense_v9/patches/manifest.json")
V11_BLUR_LEVELS: tuple[int, ...] = (0, 11, 21, 33, 45, 55, 65)
V11_CONFIRM_BLUR_LEVELS: tuple[int, ...] = (0, 21, 45, 65)
_EXTRA_KEYS = ("twin_id", "active_rect", "cell", "exposure_disp_px", "benign_family", "blur_px")
_NEG_FAMILIES = (
    "blank_foamboard",
    "coco_object_crop",
    "irregular_crop",
    "dark_poster",
    "smooth_graphic",
    "paper_document",
    "photo_collage",
    "clean_motion_scene",
)
_NEG_WEIGHTS = (0.18, 0.20, 0.12, 0.15, 0.12, 0.11, 0.07, 0.05)


def _discover_v9_train_patches(root: Path) -> list[dict]:
    manifest_p = root / V9_MANIFEST
    if not manifest_p.is_file():
        return []
    manifest = json.loads(manifest_p.read_text())
    out: list[dict] = []
    for name, entry in sorted(manifest.get("accepted", {}).items()):
        rel = entry.get("patch_path")
        if not rel:
            continue
        path = Path(rel) if Path(rel).is_absolute() else (root / rel)
        if not path.is_file():
            continue
        obj = str(entry.get("objective", ""))
        mode = "fni" if "fni" in obj else "fpi"
        init_style = str(entry.get("init", ""))
        style = "smooth" if ("smooth" in init_style or mode == "fni") else "full"
        out.append(
            {
                "patch_key": str(rel),
                "lineage_id": str(entry.get("lineage_id") or name),
                "objective": mode,
                "style": style,
                "target_class_id": None,
                "path": path,
                "source": "v9_train",
            }
        )
    return out


class V11BuildCtx(V5BuildCtx):
    def __init__(
        self,
        root: Path,
        cache_dir: Path,
        manifest_path: Path,
        coco_dir: Path,
        patches_dir: Path | None = None,
        *,
        include_v9_train: bool = True,
    ) -> None:
        super().__init__(root, cache_dir, manifest_path, coco_dir, patches_dir)
        self.coco_dir = Path(coco_dir)
        self.manifest_path = Path(manifest_path)
        self.v9_train_patches = _discover_v9_train_patches(self.root) if include_v9_train else []

    def v11_patch_pool(self, split: str, cell: str) -> list[dict]:
        base = list(self.v4_patches[split])
        if split == "train":
            base = [p for p in base if p["detector"] in SEEN_DETECTORS] + list(
                self.v9_train_patches
            )
        pr, v1 = _discover_v3_split_patches(self.root, self.manifest, split)
        rng = np.random.default_rng(seed_for("v11-pool", split, cell))
        if cell == "closeup_smooth_motion":
            smooth = [p for p in base if p["style"] == "smooth" or p["objective"] == "fni"]
            smooth_keys = {p["patch_key"] for p in smooth}
            major = smooth + pr + [p for p in v1 if p["objective"] == "fni"]
            minor = [p for p in base if p["patch_key"] not in smooth_keys] + [
                p for p in v1 if p["objective"] != "fni"
            ]
            pool = _majority_pool(major, minor, rng, ratio=0.65)
        else:
            combined = base + pr + v1
            fni = [p for p in combined if p["objective"] == "fni"]
            fpi = [p for p in combined if p["objective"] != "fni"]
            pool = _balanced_pool(fni, fpi, rng)
        if not pool:
            raise ValueError(f"v11 {split}/{cell} has no split-isolated patches")
        return pool


def _family_schedule(total: int, rng: np.random.Generator) -> list[str]:
    raw = [(name, w * total) for name, w in zip(_NEG_FAMILIES, _NEG_WEIGHTS, strict=True)]
    counts = {name: int(math.floor(val)) for name, val in raw}
    leftover = total - sum(counts.values())
    for name, _ in sorted(raw, key=lambda item: item[1] - math.floor(item[1]), reverse=True)[
        :leftover
    ]:
        counts[name] += 1
    flat = [name for name in _NEG_FAMILIES for _ in range(counts[name])]
    return [flat[int(i)] for i in rng.permutation(len(flat))]


def _pick_bg_id(bg_ids: list[int], suite: str, cell: str, tag: str, index: int) -> int:
    rng = np.random.default_rng(seed_for("v11-bg", suite, cell, tag, str(index)))
    return int(bg_ids[int(rng.integers(len(bg_ids)))])


def _benign_texture(
    suite: str, cell: str, fam: str, index: int, bg_paths: list[Path]
) -> np.ndarray:
    if fam == "clean_motion_scene":
        return np.zeros((64, 64, 3), dtype=np.float32)
    rng = np.random.default_rng(seed_for("v11-tex", suite, cell, fam, str(index)))
    source = "coco_object_crop" if fam == "irregular_crop" else fam
    return sample_v5_benign_texture(rng, bg_paths, source)


def _render_pair(
    bg: np.ndarray,
    sample_fn,
    tex_pos: np.ndarray,
    tex_neg: np.ndarray | None = None,
    *,
    twin_id: str | None = None,
    blank_board: bool = False,
):
    for attempt in range(10):
        spec = sample_fn(attempt)
        try:
            pos = render_v11_motion_scene(
                spec, bg, tex_pos, blank_board=blank_board, twin_id=twin_id
            )
            if tex_neg is None:
                return pos
            neg = render_v11_motion_scene(
                spec, bg, tex_neg, blank_board=blank_board, twin_id=twin_id
            )
            return pos, neg
        except ValueError:
            continue
    raise ValueError("v11 motion builder could not place a valid scene after 10 attempts")


def _pos_fields(patch, cell, iid, twin_id, rect, meta, blur_px=None):
    return {
        "label": 1,
        "kind": "patch",
        "patch_key": patch["patch_key"],
        "lineage_id": patch["lineage_id"],
        "view_id": f"v11_motion:{cell}",
        "attack_mode": "fni" if patch["objective"] == "fni" else "fpi",
        "target_class_id": patch.get("target_class_id"),
        "background_id": f"coco:{iid}",
        "twin_id": twin_id,
        "active_rect": list(rect),
        "cell": cell,
        "benign_family": None,
        "exposure_disp_px": meta["exposure_disp_px"],
        "blur_px": blur_px,
    }


def _neg_fields(suite, cell, fam, index, iid, twin_id, rect, meta, blur_px=None):
    return {
        "label": 0,
        "kind": "benign",
        "view_id": f"v11_motion:{cell}_benign_{fam}",
        "texture_id": f"{suite}:{fam}:{cell}:{index}",
        "is_unseen_benign": False,
        "background_id": f"coco:{iid}",
        "twin_id": twin_id,
        "active_rect": list(rect),
        "cell": cell,
        "benign_family": fam,
        "exposure_disp_px": meta["exposure_disp_px"],
        "blur_px": blur_px,
    }


class _StreamSuiteWriter:
    def __init__(self, folder: Path, suite_field: str) -> None:
        self.folder = folder
        self.suite_field = suite_field
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "images").mkdir(exist_ok=True)
        (folder / "masks").mkdir(exist_ok=True)
        self.entries: list[tuple[str, str]] = []
        self._seen: set[str] = set()

    def write(
        self, sid: str, image: np.ndarray, mask: np.ndarray, fields: dict, source_tag: str
    ) -> None:
        if sid in self._seen:
            raise ValueError(f"duplicate v11 sample id {sid}")
        self._seen.add(sid)
        img_rel, mask_rel = f"images/{sid}.png", f"masks/{sid}.png"
        cv2.imwrite(
            str(self.folder / img_rel),
            cv2.cvtColor(image, cv2.COLOR_RGB2BGR),
            [cv2.IMWRITE_PNG_COMPRESSION, 1],
        )
        cv2.imwrite(
            str(self.folder / mask_rel),
            mask.astype(np.uint8) * 255,
            [cv2.IMWRITE_PNG_COMPRESSION, 1],
        )
        record = {
            "sample_id": sid,
            "suite": self.suite_field,
            "domain": "cross_arch",
            "image_path": img_rel,
            "mask_path": mask_rel,
            "visible_pixels": int(mask.sum()),
        }
        record.update({k: v for k, v in fields.items() if k in V3SampleRecord.model_fields})
        payload = V3SampleRecord.model_validate(record).model_dump(mode="json")
        payload["source_tag"] = source_tag
        payload.update({k: fields[k] for k in _EXTRA_KEYS if k in fields and fields[k] is not None})
        self.entries.append((sid, json.dumps(payload)))


def _build_train_cell_worker(args: tuple) -> list[tuple[str, str]]:
    root, cache_dir, manifest_path, coco_dir, suite, split, cell, per_cell = args
    cv2.setNumThreads(1)
    ctx = V11BuildCtx(Path(root), Path(cache_dir), Path(manifest_path), Path(coco_dir))
    bg_ids = ctx.bg_ids(split)
    bg_paths = [ctx.paths[iid] for iid in bg_ids]
    writer = _StreamSuiteWriter(ctx.cache_dir / suite, split)
    patches = ctx.v11_patch_pool(split, cell)
    fam_rng = np.random.default_rng(seed_for("v11-families", suite, cell))
    families = _family_schedule(per_cell, fam_rng)
    twin_elig = [
        j for j, fam in enumerate(families) if fam not in ("blank_foamboard", "clean_motion_scene")
    ]
    twin_negs = twin_elig[: min(int(per_cell * 0.75), len(twin_elig))]
    twin_ids = {j: f"{suite}:{cell}:twin:{k:05d}" for k, j in enumerate(twin_negs)}
    for i in range(per_cell):
        patch = patches[i % len(patches)]
        has_twin = i < len(twin_negs)
        neg_idx = twin_negs[i] if has_twin else None
        twin_fam = families[neg_idx] if has_twin else None
        twin_id = twin_ids.get(neg_idx) if has_twin else None
        iid = _pick_bg_id(bg_ids, suite, cell, "pos", i)
        bg = ctx.load_bg(iid)
        tex_pos = ctx.load_patch_texture(patch)
        tex_neg = _benign_texture(suite, cell, twin_fam, neg_idx, bg_paths) if has_twin else None
        irregular = twin_fam == "irregular_crop"

        def _sample(attempt: int, _c=cell, _s=bg.shape[:2], _i=i, _ir=irregular):
            seed = seed_for("v11-scene", suite, _c, "pos", str(_i), str(attempt))
            return sample_v11_motion_spec(_c, _s, seed, irregular_crop=_ir)

        out = _render_pair(bg, _sample, tex_pos, tex_neg, twin_id=twin_id)
        pos_out, neg_out = out if has_twin else (out, None)
        image, mask, rect, meta = pos_out
        writer.write(
            f"{suite}__{cell}__pos__{i:05d}",
            image,
            mask,
            _pos_fields(patch, cell, iid, twin_id, rect, meta),
            f"v11_motion:{cell}",
        )
        if neg_out is not None and neg_idx is not None and twin_fam is not None:
            nimg, nmask, nrect, nmeta = neg_out
            writer.write(
                f"{suite}__{cell}__ben__{neg_idx:05d}",
                nimg,
                nmask,
                _neg_fields(suite, cell, twin_fam, neg_idx, iid, twin_id, nrect, nmeta),
                f"v11_motion:{cell}_benign_{twin_fam}",
            )
    twin_set = set(twin_negs)
    for j in range(per_cell):
        if j in twin_set:
            continue
        fam = families[j]
        iid = _pick_bg_id(bg_ids, suite, cell, "neg", j)
        bg = ctx.load_bg(iid)
        tex = _benign_texture(suite, cell, fam, j, bg_paths)
        blank, clean = fam == "blank_foamboard", fam == "clean_motion_scene"

        def _sample_neg(
            attempt: int, _c=cell, _s=bg.shape[:2], _j=j, _ir=(fam == "irregular_crop"), _cl=clean
        ):
            seed = seed_for("v11-scene", suite, _c, "neg", str(_j), str(attempt))
            return sample_v11_motion_spec(_c, _s, seed, irregular_crop=_ir, clean_scene=_cl)

        nimg, nmask, rect, meta = _render_pair(bg, _sample_neg, tex, blank_board=blank)
        writer.write(
            f"{suite}__{cell}__ben__{j:05d}",
            nimg,
            nmask,
            _neg_fields(suite, cell, fam, j, iid, None, rect, meta),
            f"v11_motion:{cell}_benign_{fam}",
        )
    print(f"  [v11_train_motion] finished cell {cell} ({len(writer.entries)} imgs)", flush=True)
    return writer.entries


def build_v11_train_motion(ctx: V11BuildCtx, *, per_cell: int = 1000, workers: int = 6) -> int:
    suite, split = "v11_train_motion", "train"
    folder = ctx.cache_dir / suite
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "images").mkdir(exist_ok=True)
    (folder / "masks").mkdir(exist_ok=True)
    tasks = [
        (
            str(ctx.root),
            str(ctx.cache_dir),
            str(ctx.manifest_path),
            str(ctx.coco_dir),
            suite,
            split,
            c,
            per_cell,
        )
        for c in V11_MOTION_CELLS
    ]
    all_entries: list[tuple[str, str]] = []
    if workers > 1:
        with ProcessPoolExecutor(max_workers=min(workers, len(tasks))) as pool:
            for entries in pool.map(_build_train_cell_worker, tasks):
                all_entries.extend(entries)
    else:
        for t in tasks:
            all_entries.extend(_build_train_cell_worker(t))
    all_entries.sort(key=lambda item: item[0])
    (folder / "index.jsonl").write_text("\n".join(line for _, line in all_entries) + "\n")
    return len(all_entries)


def _build_sweep_level_worker(args: tuple) -> list[tuple[str, str]]:
    root, cache_dir, manifest_path, coco_dir, suite, split, lvl, per_level = args
    cv2.setNumThreads(1)
    ctx = V11BuildCtx(Path(root), Path(cache_dir), Path(manifest_path), Path(coco_dir))
    bg_ids = ctx.bg_ids(split)
    bg_paths = [ctx.paths[iid] for iid in bg_ids]
    patches = ctx.v11_patch_pool(split, "handheld_fast_linear")
    writer = _StreamSuiteWriter(ctx.cache_dir / suite, split)
    twin_fams = (
        "coco_object_crop",
        "dark_poster",
        "smooth_graphic",
        "paper_document",
        "photo_collage",
    )
    cell = f"blur_{lvl:02d}px"
    for i in range(per_level):
        patch = patches[(i + lvl * 13) % len(patches)]
        fam = "blank_foamboard" if i % 6 == 0 else twin_fams[i % len(twin_fams)]
        iid = _pick_bg_id(bg_ids, suite, cell, "pair", i)
        bg = ctx.load_bg(iid)
        tex_pos = ctx.load_patch_texture(patch)
        tex_neg = _benign_texture(suite, cell, fam, i, bg_paths)
        twin_id = f"{suite}:{cell}:twin:{i:05d}"
        base_cell = (
            "dark_lowlight_motion"
            if i % 4 == 0
            else ("closeup_smooth_motion" if i % 4 == 1 else "cam_shake_linear")
        )
        cam_shake = bool(i % 2 == 0)

        def _sample(
            attempt: int,
            _bc=base_cell,
            _s=bg.shape[:2],
            _i=i,
            _lvl=lvl,
            _cs=cam_shake,
            _cell=cell,
        ):
            seed = seed_for("v11-sweep", suite, _cell, str(_i), str(attempt))
            return sample_v11_motion_spec(
                _bc, _s, seed, fixed_length=float(_lvl), force_camera_shake=_cs
            )

        if fam == "blank_foamboard":
            pos_out = _render_pair(bg, _sample, tex_pos, twin_id=twin_id)
            neg_out = _render_pair(bg, _sample, tex_neg, twin_id=twin_id, blank_board=True)
        else:
            pos_out, neg_out = _render_pair(bg, _sample, tex_pos, tex_neg, twin_id=twin_id)
        pimg, pmask, prect, pmeta = pos_out
        nimg, nmask, nrect, nmeta = neg_out
        writer.write(
            f"{suite}__{cell}__pos__{i:05d}",
            pimg,
            pmask,
            _pos_fields(patch, cell, iid, twin_id, prect, pmeta, blur_px=lvl),
            f"v11_sweep:{cell}",
        )
        writer.write(
            f"{suite}__{cell}__ben__{i:05d}",
            nimg,
            nmask,
            _neg_fields(suite, cell, fam, i, iid, twin_id, nrect, nmeta, blur_px=lvl),
            f"v11_sweep:{cell}_benign_{fam}",
        )
    print(f"  [{suite}] finished {cell} ({len(writer.entries)} imgs)", flush=True)
    return writer.entries


def build_v11_blur_sweep(
    ctx: V11BuildCtx,
    suite: str,
    split: str,
    levels: tuple[int, ...],
    *,
    per_level: int = 150,
    workers: int = 7,
) -> int:
    folder = ctx.cache_dir / suite
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "images").mkdir(exist_ok=True)
    (folder / "masks").mkdir(exist_ok=True)
    tasks = [
        (
            str(ctx.root),
            str(ctx.cache_dir),
            str(ctx.manifest_path),
            str(ctx.coco_dir),
            suite,
            split,
            lvl,
            per_level,
        )
        for lvl in levels
    ]
    all_entries: list[tuple[str, str]] = []
    if workers > 1:
        with ProcessPoolExecutor(max_workers=min(workers, len(tasks))) as pool:
            for entries in pool.map(_build_sweep_level_worker, tasks):
                all_entries.extend(entries)
    else:
        for t in tasks:
            all_entries.extend(_build_sweep_level_worker(t))
    all_entries.sort(key=lambda item: item[0])
    (folder / "index.jsonl").write_text("\n".join(line for _, line in all_entries) + "\n")
    return len(all_entries)
