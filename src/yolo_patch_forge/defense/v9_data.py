"""Train-only Defense v9 matched positive/control physical compositor and split auditor."""

from __future__ import annotations

import json
import math
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from yolo_patch_forge.data.datasets import SceneDataset
from yolo_patch_forge.defense import v5_webcam_comp as v5c
from yolo_patch_forge.defense.v3_letterbox import MODEL_INPUT, PAD_GRAY
from yolo_patch_forge.defense.v3_schema import V3SampleRecord
from yolo_patch_forge.defense.v4_build import COCO, V3_MANIFEST
from yolo_patch_forge.defense.v4_textures import sample_v4_benign_texture
from yolo_patch_forge.defense.v6_motion_comp import (
    V6_MOTION_CELLS,
    render_motion_scene,
    sample_motion_scene_spec,
)
from yolo_patch_forge.defense.v9_patchgen import (
    RES,
    full_res_collage,
    full_res_crop,
    hash_u64,
    png_roundtrip,
    semantic_graphic,
)

V9_DIR = Path("runs/defense_v9")
SUITE = "v9_train"
SCENE_QUOTAS = {
    "ordinary_poster": 3,
    "backlit_board": 3,
    "closeup_crop_board": 2,
    "oblique_board": 2,
    "motion_board": 2,
}
SCENE_FAMILIES = tuple(SCENE_QUOTAS)
CONTROL_FAMILIES = (
    "step0_control",
    "unopt_train_photo",
    "unopt_train_collage",
    "semantic_graphic",
    "smooth_artwork",
    "blank_foamboard",
)
HELD_OUT_KEYS = (
    "val_dev_backgrounds",
    "val_confirm_backgrounds",
    "reserved_test",
    "test_texture_photos",
)
MIN_VISIBLE_PX = 8
MIN_ACTIVE_DIFF = 2.0 / 255.0
MAX_OUTSIDE_DIFF = 1.5 / 255.0
_BOARD_CELLS = {
    "backlit_board": ("backlit_indoor_window",),
    "closeup_crop_board": ("closeup_smooth_board", "edge_crop_board"),
    "oblique_board": ("steep_tilt_oblique",),
}
_EXTRA_KEYS = ("twin_id", "scene_family", "control_family", "active_rect", "detector")
_EXTRA_KEYS += ("objective", "print_pixels", "render_attempt", "pair_idx")
_PHOTO = ((0.6, 1.1), (0.8, 1.3), (0.75, 1.1))  # poster exposure, gamma, contrast


def pair_schedule(pairs_per_lineage: int = 12) -> list[str]:
    """Scene family per pair index: 3 poster, 3 backlit, 2 close-up, 2 oblique, 2 motion."""
    base = [fam for fam, n in SCENE_QUOTAS.items() for _ in range(n)]
    return [base[i % len(base)] for i in range(pairs_per_lineage)]


def control_family_for(lineage_id: str, pair_idx: int, seed: int = 9009) -> str:
    """Benign control family from an independent hash of `(lineage, pair, "control_family")`."""
    h = hash_u64(seed, lineage_id, pair_idx, "control_family")
    return CONTROL_FAMILIES[(h >> 11) * len(CONTROL_FAMILIES) >> 53]


def geo_seed(lineage_id: str, pair_idx: int, attempt: int, seed: int = 9009) -> int:
    """Shared positive/control scene seed from an independent `"geo_match"` hash."""
    return hash_u64(seed, lineage_id, pair_idx, "geo_match", attempt) & 0x7FFFFFFF


def background_index(lineage_id: str, pair_idx: int, attempt: int, n: int, seed: int = 9009):
    return hash_u64(seed, lineage_id, pair_idx, "background", attempt) % max(1, n)


def _u8(texture: np.ndarray) -> np.ndarray:
    if texture.dtype == np.uint8:
        return texture
    return np.clip(texture * 255.0 + 0.5, 0, 255).astype(np.uint8)


def _as_texture(pixels: np.ndarray) -> np.ndarray:
    """Every texture takes the identical 256^2 uint8 PNG path, then becomes `[0, 1]` float32."""
    arr = _u8(pixels)
    if arr.shape[:2] != (RES, RES):
        arr = np.asarray(Image.fromarray(arr).resize((RES, RES), Image.Resampling.LANCZOS))
    return png_roundtrip(arr).astype(np.float32) / 255.0


def load_texture(path: Path) -> np.ndarray:
    with Image.open(path) as opened:
        return _as_texture(np.asarray(opened.convert("RGB"), dtype=np.uint8))


def control_texture(family: str, step0_path: Path, rng, photo_paths: list[Path]) -> np.ndarray:
    """Benign control print rendered through the identical 256^2 PNG path."""
    if family == "step0_control":
        return load_texture(step0_path)
    if family == "unopt_train_photo":
        return _as_texture(full_res_crop(photo_paths[int(rng.integers(len(photo_paths)))], rng))
    if family == "unopt_train_collage":
        return _as_texture(full_res_collage(photo_paths, rng)[0])
    if family == "semantic_graphic":
        if rng.uniform() < 0.6:
            return _as_texture(semantic_graphic(rng))
        source = "paper_document" if rng.uniform() < 0.5 else "dark_poster"
        return _as_texture(sample_v4_benign_texture(rng, photo_paths, source))
    if family == "smooth_artwork":
        return _as_texture(sample_v4_benign_texture(rng, photo_paths, "smooth_graphic"))
    if family == "blank_foamboard":
        return _as_texture(v5c.sample_v5_benign_texture(rng, photo_paths, "blank_foamboard"))
    raise ValueError(f"unknown v9 control family {family!r}")


def _blank_print(seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return _as_texture(v5c.sample_v5_benign_texture(rng, [], "blank_foamboard"))


def _letterbox_active(active: np.ndarray, mask: np.ndarray):
    ah, aw = active.shape[:2]
    top, left = (MODEL_INPUT - ah) // 2, (MODEL_INPUT - aw) // 2
    canvas = np.full((MODEL_INPUT, MODEL_INPUT, 3), PAD_GRAY, dtype=np.uint8)
    canvas[top : top + ah, left : left + aw] = active
    full = np.zeros((MODEL_INPUT, MODEL_INPUT), dtype=bool)
    full[top : top + ah, left : left + aw] = mask
    return canvas, full, (left, top, aw, ah)


def render_poster(background: np.ndarray, texture: np.ndarray, seed: int):
    """Wall poster composited in the active viewport BEFORE the final letterbox."""
    rng = np.random.default_rng(seed)
    aw, ah = v5c._sample_active_viewport(rng)
    base = v5c._cover_background(background, rng, aw, ah)
    width = float(rng.uniform(80.0, 300.0))
    height = width * float(rng.uniform(0.75, 1.3))
    mx, my = min(aw * 0.4, width * 0.45), min(ah * 0.4, height * 0.45)
    cx, cy = float(rng.uniform(mx, aw - mx)), float(rng.uniform(my, ah - my))
    rot, jit = float(rng.uniform(-15.0, 15.0)), float(rng.uniform(0.01, 0.06))
    tx, ty = float(rng.uniform(-0.10, 0.10)), float(rng.uniform(-0.08, 0.08))
    pts = v5c._quad_corners(rng, cx, cy, width, height, rot, jit, tx, ty)
    saturation = float(rng.uniform(0.5, 1.2))
    print_blur = float(rng.uniform(0.0, 1.2)) if rng.uniform() < 0.3 else 0.0
    photometry = (saturation, print_blur, *(float(rng.uniform(lo, hi)) for lo, hi in _PHOTO))
    angle, amp = float(rng.uniform(0.0, 2.0 * math.pi)), float(rng.uniform(0.05, 0.25))
    blur = float(rng.uniform(0.4, 1.6)) if rng.uniform() < 0.5 else 0.0
    noise_sd, jpeg_q = float(rng.uniform(0.004, 0.02)), int(rng.integers(55, 93))
    noise = rng.normal(0.0, noise_sd, size=(ah, aw, 3)).astype(np.float32)
    use_jpeg = rng.uniform() < 0.7

    res = int(texture.shape[0])
    src = np.array([[0, 0], [res, 0], [res, res], [0, res]], dtype=np.float32)
    warp = cv2.getPerspectiveTransform(src, pts)
    lit = v5c._apply_print_photometry(texture, *photometry)
    warped = cv2.warpPerspective(lit, warp, (aw, ah), borderMode=cv2.BORDER_REPLICATE)
    alpha = cv2.warpPerspective(np.ones((res, res), np.float32), warp, (aw, ah))
    yy, xx = np.mgrid[0:ah, 0:aw].astype(np.float32)
    xx, yy = xx / max(1, aw - 1) - 0.5, yy / max(1, ah - 1) - 0.5
    ramp = xx * math.cos(angle) + yy * math.sin(angle)
    shaded = np.clip(warped * (1.0 + amp * ramp)[..., None], 0.0, 1.0)
    frame = base * (1.0 - alpha[..., None]) + shaded * alpha[..., None]
    if blur > 0.0:
        frame = cv2.GaussianBlur(frame, (0, 0), blur)
    active = np.clip((frame + noise) * 255.0 + 0.5, 0, 255).astype(np.uint8)
    if use_jpeg:
        ok, enc = cv2.imencode(".jpg", active[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, jpeg_q])
        if ok:
            active = cv2.imdecode(enc, cv2.IMREAD_COLOR)[..., ::-1].copy()
    return _letterbox_active(active, alpha > 0.5)


def active_rect(canvas: np.ndarray) -> tuple[int, int, int, int]:
    """`(left, top, w, h)` of the non-letterbox region of a 640 canvas."""
    bar = np.all(canvas == PAD_GRAY, axis=2)
    rows, cols = np.flatnonzero(~bar.all(axis=1)), np.flatnonzero(~bar.all(axis=0))
    if rows.size == 0 or cols.size == 0:
        return (0, 0, 0, 0)
    return int(cols[0]), int(rows[0]), int(cols[-1] - cols[0] + 1), int(rows[-1] - rows[0] + 1)


def render_scene(family: str, background, texture, seed: int, *, blank: bool = False):
    """Render one scene; identical `seed` gives identical geometry, lighting, and optics."""
    if family == "ordinary_poster":
        tex = _blank_print(seed) if blank else texture
        return render_poster(background, tex, seed)
    if family == "motion_board":
        cell = V6_MOTION_CELLS[(seed >> 3) % len(V6_MOTION_CELLS)]
        spec = sample_motion_scene_spec(cell, background.shape[:2], seed)
        canvas, mask, rect, _ = render_motion_scene(spec, background, texture, blank_board=blank)
        return canvas, mask, tuple(int(v) for v in rect)
    cells = _BOARD_CELLS[family]
    cell = cells[(seed >> 5) % len(cells)]
    canvas, mask = v5c.composite_webcam_board(background, texture, cell, seed, blank_board=blank)
    return canvas, mask, active_rect(canvas)


def _print_diff(a: np.ndarray, b: np.ndarray, mask: np.ndarray) -> float:
    """Mean abs diff over the visible print: ~0 when the print is invisible after optics."""
    if not mask.any():
        return 0.0
    diff = np.abs(a.astype(np.float32) - b.astype(np.float32)).mean(axis=2)
    return float(diff[mask].mean() / 255.0)


def _outside_diff(a: np.ndarray, b: np.ndarray, mask: np.ndarray, rect) -> float:
    """Mean abs diff away from the print: ~0 only when both renders share one geometry."""
    left, top, w, h = rect
    grown = cv2.dilate(mask.astype(np.uint8), np.ones((51, 51), np.uint8)) > 0
    region = np.zeros_like(mask)
    region[top : top + h, left : left + w] = True
    region &= ~grown
    if not region.any():
        return 0.0
    diff = np.abs(a.astype(np.float32) - b.astype(np.float32)).mean(axis=2)
    return float(diff[region].mean() / 255.0)


def render_pair(family, background, patch_tex, control_tex, seed: int) -> dict | None:
    """Render a matched positive/control twin, or `None` when invisible or geometry-mismatched."""
    try:
        pos, mask, rect = render_scene(family, background, patch_tex, seed)
        mask = np.asarray(mask, dtype=bool)
        blank, _, blank_rect = render_scene(family, background, patch_tex, seed, blank=True)
        ctrl, ctrl_mask, ctrl_rect = blank, np.zeros_like(mask), blank_rect
        if control_tex is not None:
            ctrl, ctrl_mask, ctrl_rect = render_scene(family, background, control_tex, seed)
    except ValueError:
        return None
    if tuple(ctrl_rect) != tuple(rect) or tuple(blank_rect) != tuple(rect):
        return None
    if int(mask.sum()) < MIN_VISIBLE_PX or _print_diff(pos, blank, mask) < MIN_ACTIVE_DIFF:
        return None
    # Motion twins share one frozen scene spec; static board twins are checked off-print.
    if family != "motion_board":
        outside = max(_outside_diff(pos, ctrl, mask, rect), _outside_diff(pos, blank, mask, rect))
        if outside > MAX_OUTSIDE_DIFF:
            return None
    ctrl_px = int(np.asarray(ctrl_mask, dtype=bool).sum())
    return {"pos": pos, "mask": mask, "ctrl": ctrl, "rect": rect, "print_px": ctrl_px}


def _find_key(obj: object, key: str) -> list:
    """Every value stored under `key` anywhere in a nested manifest."""
    found: list = []
    if isinstance(obj, dict):
        for name, value in obj.items():
            if name == key:
                found.append(value)
            found.extend(_find_key(value, key))
    elif isinstance(obj, list):
        for value in obj:
            found.extend(_find_key(value, key))
    return found


def _ids_from(values: object) -> set[int]:
    """COCO ids from ints, `coco:<id>` strings, or image paths, nested arbitrarily."""
    if isinstance(values, dict):
        return _ids_from(list(values.values()))
    if isinstance(values, list | tuple | set):
        return set().union(*(_ids_from(v) for v in values)) if values else set()
    if isinstance(values, bool) or values is None:
        return set()
    if isinstance(values, int):
        return {values}
    stem = Path(str(values)).stem.removeprefix("coco:")
    return {int(stem)} if stem.isdigit() else set()


def train_ids(manifest: dict) -> list[int]:
    return sorted(int(v) for v in manifest["partition"]["train_backgrounds"])


def held_out_ids(manifest: dict) -> dict[str, set[int]]:
    return {key: _ids_from(_find_key(manifest, key)) for key in HELD_OUT_KEYS}


def audit_ids(named: dict[str, set[int]], train: set[int], held: dict[str, set[int]]):
    """Violations for every id outside `train` or inside any held-out key (must be empty)."""
    violations: list[str] = []
    for name, ids in sorted(named.items()):
        outside = sorted(ids - train)
        if outside:
            violations.append(f"{name}: {len(outside)} ids outside train_backgrounds {outside[:5]}")
        for key, bad in held.items():
            leaked = sorted(ids & bad)
            if leaked:
                violations.append(f"{name}: {len(leaked)} ids in held-out {key} {leaked[:5]}")
    return violations


def _resolve(root: Path, path: object) -> Path:
    path = Path(str(path))
    return path if path.is_absolute() else root / path


def _read_index(folder: Path) -> list[dict]:
    index = folder / "index.jsonl"
    if not index.is_file():
        return []
    return [json.loads(line) for line in index.read_text().splitlines() if line.strip()]


def audit_v9_splits(root: Path, out_dir: Path = V9_DIR, manifest_path: Path | None = None):
    """Zero-leakage audit of rendered backgrounds, patch opt/eval/init ids, and pseudo-GT ids."""
    root = Path(root).resolve()
    out = _resolve(root, out_dir)
    manifest = json.loads(Path(manifest_path or root / V3_MANIFEST).read_text())
    train, held = set(train_ids(manifest)), held_out_ids(manifest)
    rows = _read_index(out / "cache" / SUITE)
    named = {"rendered_backgrounds": _ids_from([r["background_id"] for r in rows])}
    patch_manifest = out / "patches" / "manifest.json"
    if patch_manifest.is_file():
        patches = json.loads(patch_manifest.read_text())
        for key in ("opt_background_ids", "eval_background_ids", "init_source_ids"):
            named[key] = _ids_from(_find_key(patches, key))
    for pgt in sorted((out / "patches" / "pseudo_gt").glob("*.json")):
        named[f"pseudo_gt:{pgt.stem}"] = _ids_from(list(json.loads(pgt.read_text())))
    violations = audit_ids(named, train, held)
    for key, ids in held.items():
        if ids & train:
            violations.append(f"manifest: train_backgrounds overlaps held-out {key}")
    report = {
        "suite": SUITE,
        "train_backgrounds": len(train),
        "held_out_sizes": {k: len(v) for k, v in held.items()},
        "checked": {k: len(v) for k, v in named.items()},
        "rows": len(rows),
        "scene_family_counts": dict(Counter(r.get("scene_family") for r in rows)),
        "control_family_counts": dict(
            Counter(r.get("control_family") for r in rows if not r["label"])
        ),
        "violations": violations,
        "ok": not violations,
    }
    folder = out / "cache" / SUITE
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "split_audit.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def accepted_lineages(patch_manifest: dict) -> list[dict]:
    return sorted(patch_manifest.get("accepted", {}).values(), key=lambda m: int(m["index"]))


def _write_sample(folder: Path, sid, image, mask, fields, source_tag) -> str:
    img_rel, mask_rel = f"images/{sid}.png", f"masks/{sid}.png"
    Image.fromarray(image).save(folder / img_rel)
    Image.fromarray(mask.astype(np.uint8) * 255).save(folder / mask_rel)
    record = {"sample_id": sid, "suite": "train", "domain": "cross_arch"}
    record.update(image_path=img_rel, mask_path=mask_rel, visible_pixels=int(mask.sum()))
    record.update({k: v for k, v in fields.items() if k in V3SampleRecord.model_fields})
    payload = V3SampleRecord.model_validate(record).model_dump(mode="json")
    payload["source_tag"] = source_tag
    payload.update({k: fields[k] for k in _EXTRA_KEYS if k in fields})
    return json.dumps(payload)


def pair_rows(meta: dict, family: str, pair: int, attempt: int, iid: int, out: dict, control):
    """Positive and matched control `(sid, image, mask, fields, source_tag)` rows for one twin."""
    lineage, tag = meta["lineage_id"], f"p{pair:02d}"
    view = f"v9_train:{family}:{lineage}:{tag}"
    shared = {"view_id": view, "background_id": f"coco:{iid}"}
    shared["twin_id"] = f"{SUITE}:{lineage}:{tag}"
    shared.update(scene_family=family, control_family=control, active_rect=list(out["rect"]))
    shared.update(detector=meta["detector"], objective=meta["objective"], pair_idx=pair)
    shared["render_attempt"] = attempt
    targets = list(meta.get("target_class_ids", {}).values())
    pos = {**shared, "label": 1, "kind": "patch", "lineage_id": lineage}
    pos.update(patch_key=str(meta["patch_path"]), print_pixels=int(out["mask"].sum()))
    pos.update(attack_mode="fni" if meta["objective"] == "grounded_fni" else "fpi")
    pos["target_class_id"] = int(targets[0]) if targets else None
    neg = {**shared, "label": 0, "kind": "benign", "print_pixels": out["print_px"]}
    neg["texture_id"] = f"{SUITE}:{control}:{lineage}:{tag}"
    base = f"{SUITE}__{family}__{lineage}__{tag}"
    empty = np.zeros_like(out["mask"])
    return [
        (f"{base}__pos", out["pos"], out["mask"], pos, f"v9_train:{family}:patch"),
        (f"{base}__neg", out["ctrl"], empty, neg, f"v9_train:{family}:{control}"),
    ]


def build_v9_train(
    root: Path,
    out_dir: Path = V9_DIR,
    manifest_path: Path | None = None,
    coco_dir: Path = COCO,
    *,
    pairs_per_lineage: int = 12,
    seed: int = 9009,
    max_render_attempts: int = 8,
) -> dict:
    """Render matched twins for every accepted lineage from TRAIN backgrounds only."""
    root = Path(root).resolve()
    out = _resolve(root, out_dir)
    manifest = json.loads(Path(manifest_path or root / V3_MANIFEST).read_text())
    ids, held = train_ids(manifest), held_out_ids(manifest)
    if any(set(ids) & bad for bad in held.values()):
        raise RuntimeError("train_backgrounds overlaps a held-out split; refusing to render")
    paths = SceneDataset(Path(coco_dir)).image_paths()
    ids = [i for i in ids if i in paths]
    photo_paths = [paths[i] for i in ids]
    lineages = accepted_lineages(json.loads((out / "patches" / "manifest.json").read_text()))
    if not lineages:
        raise ValueError("no accepted v9 lineages; run gen-patches first")
    folder = out / "cache" / SUITE
    (folder / "images").mkdir(parents=True, exist_ok=True)
    (folder / "masks").mkdir(parents=True, exist_ok=True)
    lines: dict[str, str] = {}
    schedule = pair_schedule(pairs_per_lineage)
    for meta in lineages:
        lineage = meta["lineage_id"]
        patch_tex = load_texture(_resolve(root, meta["patch_path"]))
        step0 = _resolve(root, meta["step0_path"])
        for pair, family in enumerate(schedule):
            control = control_family_for(lineage, pair, seed)
            for attempt in range(max_render_attempts):
                iid = ids[background_index(lineage, pair, attempt, len(ids), seed)]
                tex_rng = np.random.default_rng(hash_u64(seed, lineage, pair, "ctrl", attempt))
                ctrl_tex = control_texture(control, step0, tex_rng, photo_paths)
                with Image.open(paths[iid]) as opened:
                    bg = np.asarray(opened.convert("RGB"), dtype=np.uint8).copy()
                scene_seed = geo_seed(lineage, pair, attempt, seed)
                rendered = render_pair(family, bg, patch_tex, ctrl_tex, scene_seed)
                if rendered is not None:
                    break
            else:
                raise RuntimeError(f"{lineage} p{pair:02d}: no visible matched twin")
            for row in pair_rows(meta, family, pair, attempt, iid, rendered, control):
                if row[0] in lines:
                    raise ValueError(f"duplicate v9 sample id {row[0]}")
                lines[row[0]] = _write_sample(folder, *row)
    (folder / "index.jsonl").write_text("\n".join(lines[k] for k in sorted(lines)) + "\n")
    report = audit_v9_splits(root, out, manifest_path)
    if not report["ok"]:
        raise RuntimeError(f"v9 split audit failed: {report['violations'][:3]}")
    sheet = contact_sheet(out)
    return {"rows": len(lines), "lineages": len(lineages), "contact_sheet": str(sheet)}


def _tile(path: Path, mask_path: Path | None, size: int, label: str) -> np.ndarray:
    with Image.open(path) as opened:
        image = np.asarray(opened.convert("RGB").resize((size, size)), dtype=np.uint8).copy()
    if mask_path is not None:
        with Image.open(mask_path) as opened:
            mask = np.asarray(opened.convert("L").resize((size, size), Image.Resampling.NEAREST))
        binary = (mask > 127).astype(np.uint8)
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(image, contours, -1, (255, 0, 0), 2)
    cv2.putText(image, label[:28], (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 0), 1)
    return image


def contact_sheet(out_dir: Path = V9_DIR, per_family: int = 4, size: int = 200) -> Path:
    """`visuals/v9_twins_sanity.png`: `per_family` twins (positive | control) per scene family."""
    out = Path(out_dir)
    folder = out / "cache" / SUITE
    rows = _read_index(folder)
    by_twin: dict[str, dict] = {}
    for row in rows:
        by_twin.setdefault(row["twin_id"], {})["pos" if row["label"] else "neg"] = row
    strips = []
    for family in SCENE_FAMILIES:
        twins = [t for _, t in sorted(by_twin.items()) if t["pos"]["scene_family"] == family]
        twins = twins[:: max(1, len(twins) // per_family)][:per_family]
        tiles = []
        for twin in twins:
            pos, neg = twin["pos"], twin["neg"]
            p_mask, p_label = folder / pos["mask_path"], f"{family} {pos['detector']}"
            tiles.append(_tile(folder / pos["image_path"], p_mask, size, p_label))
            tiles.append(_tile(folder / neg["image_path"], None, size, neg["control_family"]))
        tiles += [np.full((size, size, 3), 40, np.uint8)] * (2 * per_family - len(tiles))
        strips.append(np.concatenate(tiles, axis=1))
    path = out / "visuals" / "v9_twins_sanity.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.concatenate(strips, axis=0)).save(path)
    return path
