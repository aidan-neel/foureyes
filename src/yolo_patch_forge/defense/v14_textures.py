"""8 brand-new non-leaking procedural benign families and tail-negative builder for Defense v14."""

from __future__ import annotations

import json
import math
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from yolo_patch_forge.data.datasets import SceneDataset
from yolo_patch_forge.defense.coco_pool import letterboxed
from yolo_patch_forge.defense.postprocess import seed_for
from yolo_patch_forge.defense.textures_unseen import UNSEEN_FAMILIES
from yolo_patch_forge.defense.v3_compositor import composite_physical
from yolo_patch_forge.defense.v3_textures import V3_VAL_UNSEEN_FAMILIES
from yolo_patch_forge.defense.v4_build import COCO, V3_MANIFEST, bg_ids_for_split
from yolo_patch_forge.defense.v14_data import MIN_MASK_STD, MIN_TWIN_DIFF, V14_CACHE_DIR

V14_TAIL_FAMILIES: tuple[str, ...] = (
    "terrazzo",
    "truss_lattice",
    "guilloche",
    "fish_scale_tile",
    "sheet_music",
    "data_chart",
    "maze_lines",
    "crumpled_foil",
)
_S = 256
_FORBIDDEN = set(V3_VAL_UNSEEN_FAMILIES) | set(UNSEEN_FAMILIES)


def _terrazzo(rng: np.random.Generator) -> np.ndarray:
    base = rng.uniform(190, 245, size=3)
    img = np.broadcast_to(base, (_S, _S, 3)).astype(np.uint8).copy()
    n_chips = int(rng.integers(70, 150))
    for _ in range(n_chips):
        cx, cy = int(rng.integers(0, _S)), int(rng.integers(0, _S))
        n_v = int(rng.integers(3, 7))
        rad = float(rng.uniform(4.0, 18.0))
        angs = np.sort(rng.uniform(0.0, 2.0 * math.pi, size=n_v))
        pts = np.stack([cx + np.cos(angs) * rad, cy + np.sin(angs) * rad], axis=-1).astype(np.int32)
        col = tuple(int(v) for v in rng.integers(25, 225, size=3))
        cv2.fillPoly(img, [pts], col, cv2.LINE_AA)
    return img.astype(np.float32) / 255.0


def _truss_lattice(rng: np.random.Generator) -> np.ndarray:
    bg = tuple(int(v) for v in rng.integers(180, 245, size=3))
    fg = tuple(int(v) for v in rng.integers(15, 95, size=3))
    img = np.full((_S, _S, 3), bg, dtype=np.uint8)
    step = int(rng.integers(22, 44))
    thick = int(rng.integers(2, 4))
    for y in range(0, _S + step, step):
        cv2.line(img, (0, y), (_S, y), fg, thick, cv2.LINE_AA)
    for x in range(0, _S + step, step):
        cv2.line(img, (x, 0), (x, _S), fg, thick, cv2.LINE_AA)
    for y in range(0, _S, step):
        for x in range(0, _S, step):
            if ((x // step) + (y // step)) % 2 == 0:
                cv2.line(img, (x, y), (x + step, y + step), fg, max(1, thick - 1), cv2.LINE_AA)
            else:
                cv2.line(img, (x + step, y), (x, y + step), fg, max(1, thick - 1), cv2.LINE_AA)
    return img.astype(np.float32) / 255.0


def _guilloche(rng: np.random.Generator) -> np.ndarray:
    bg = tuple(int(v) for v in rng.integers(210, 250, size=3))
    img = np.full((_S, _S, 3), bg, dtype=np.uint8)
    t = np.linspace(0.0, 2.0 * math.pi, 900)
    for _ in range(int(rng.integers(3, 6))):
        col = tuple(int(v) for v in rng.integers(20, 140, size=3))
        r1 = float(rng.uniform(42.0, 96.0))
        r2 = float(rng.uniform(10.0, 32.0))
        k = int(rng.integers(5, 17))
        ph = float(rng.uniform(0.0, 2.0 * math.pi))
        xs = _S * 0.5 + r1 * np.cos(t) + r2 * np.cos(k * t + ph)
        ys = _S * 0.5 + r1 * np.sin(t) + r2 * np.sin(k * t + ph)
        pts = np.stack([xs, ys], axis=-1).astype(np.int32)
        cv2.polylines(img, [pts], True, col, 1, cv2.LINE_AA)
    return img.astype(np.float32) / 255.0


def _fish_scale_tile(rng: np.random.Generator) -> np.ndarray:
    bg = tuple(int(v) for v in rng.integers(190, 245, size=3))
    img = np.full((_S, _S, 3), bg, dtype=np.uint8)
    rad = int(rng.integers(14, 28))
    palette = [tuple(int(v) for v in rng.integers(30, 210, size=3)) for _ in range(4)]
    grout = tuple(int(v) for v in rng.integers(20, 75, size=3))
    for row, cy in enumerate(range(-rad, _S + 2 * rad, rad)):
        off = (row % 2) * rad
        for cx in range(-rad, _S + 2 * rad, 2 * rad):
            col = palette[int(rng.integers(len(palette)))]
            cv2.circle(img, (cx + off, cy), rad, col, -1, cv2.LINE_AA)
            cv2.circle(img, (cx + off, cy), rad, grout, 1, cv2.LINE_AA)
    return img.astype(np.float32) / 255.0


def _sheet_music(rng: np.random.Generator) -> np.ndarray:
    paper = tuple(int(v) for v in rng.integers(228, 250, size=3))
    ink = tuple(int(v) for v in rng.integers(15, 55, size=3))
    img = np.full((_S, _S, 3), paper, dtype=np.uint8)
    for sy in range(28, _S - 24, 54):
        for k in range(5):
            cv2.line(img, (10, sy + k * 5), (_S - 10, sy + k * 5), ink, 1, cv2.LINE_AA)
        for nx in range(24, _S - 18, int(rng.integers(14, 24))):
            ny = sy + int(rng.integers(-2, 22))
            cv2.ellipse(img, (nx, ny), (4, 3), -20, 0, 360, ink, -1, cv2.LINE_AA)
            cv2.line(img, (nx + 4, ny), (nx + 4, ny - 16), ink, 1, cv2.LINE_AA)
    return img.astype(np.float32) / 255.0


def _data_chart(rng: np.random.Generator) -> np.ndarray:
    bg = tuple(int(v) for v in rng.integers(230, 252, size=3))
    grid = (205, 210, 218)
    img = np.full((_S, _S, 3), bg, dtype=np.uint8)
    for y in range(24, _S - 20, 32):
        cv2.line(img, (24, y), (_S - 14, y), grid, 1)
    cv2.line(img, (24, 18), (24, _S - 20), (45, 52, 64), 2)
    cv2.line(img, (24, _S - 20), (_S - 14, _S - 20), (45, 52, 64), 2)
    n_bars = int(rng.integers(6, 12))
    bw = max(8, (_S - 48) // (n_bars * 2))
    col = tuple(int(v) for v in rng.integers(35, 190, size=3))
    pts = []
    for i in range(n_bars):
        x = 32 + i * bw * 2
        h = int(rng.integers(20, _S - 54))
        cv2.rectangle(img, (x, _S - 20 - h), (x + bw, _S - 20), col, -1)
        pts.append((x + bw // 2, _S - 20 - int(rng.integers(24, _S - 54))))
    line_col = tuple(int(v) for v in rng.integers(150, 235, size=3))
    cv2.polylines(img, [np.array(pts, dtype=np.int32)], False, line_col, 2, cv2.LINE_AA)
    return img.astype(np.float32) / 255.0


def _maze_lines(rng: np.random.Generator) -> np.ndarray:
    bg = tuple(int(v) for v in rng.integers(215, 250, size=3))
    fg = tuple(int(v) for v in rng.integers(15, 75, size=3))
    img = np.full((_S, _S, 3), bg, dtype=np.uint8)
    cell = int(rng.integers(14, 26))
    for y in range(0, _S, cell):
        for x in range(0, _S, cell):
            if rng.uniform() < 0.55:
                cv2.line(img, (x, y), (x + cell, y), fg, 2)
            if rng.uniform() < 0.55:
                cv2.line(img, (x, y), (x, y + cell), fg, 2)
    return img.astype(np.float32) / 255.0


def _crumpled_foil(rng: np.random.Generator) -> np.ndarray:
    g = int(rng.integers(8, 16))
    coarse = rng.uniform(0.0, 1.0, size=(g, g)).astype(np.float32)
    height = cv2.resize(coarse, (_S, _S), interpolation=cv2.INTER_LINEAR)
    gx = cv2.Sobel(height, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(height, cv2.CV_32F, 0, 1, ksize=3)
    ang = float(rng.uniform(0.0, 2.0 * math.pi))
    shade = gx * math.cos(ang) + gy * math.sin(ang)
    shade = 0.55 + 0.45 * np.tanh(shade * float(rng.uniform(2.5, 5.0)))
    tint = rng.uniform(0.75, 1.0, size=3).astype(np.float32)
    return np.clip(shade[..., None] * tint[None, None, :], 0.05, 1.0).astype(np.float32)


_GENERATORS = {
    "terrazzo": _terrazzo,
    "truss_lattice": _truss_lattice,
    "guilloche": _guilloche,
    "fish_scale_tile": _fish_scale_tile,
    "sheet_music": _sheet_music,
    "data_chart": _data_chart,
    "maze_lines": _maze_lines,
    "crumpled_foil": _crumpled_foil,
}


def sample_v14_tail_texture(family: str, seed: int) -> np.ndarray:
    if family in _FORBIDDEN:
        raise ValueError(f"{family!r} is forbidden (val/test unseen family)")
    gen = _GENERATORS.get(family)
    if gen is None:
        raise ValueError(f"unknown v14 tail family {family!r}")
    out = gen(np.random.default_rng(seed))
    return np.clip(out.astype(np.float32), 0.0, 1.0)


def _tail_worker(
    args: tuple[int, int, str, list[int], list[str]],
) -> list[dict]:
    start, end, folder_str, bg_ids, bg_paths = args
    folder = Path(folder_str)
    records: list[dict] = []
    for idx in range(start, end):
        fam = V14_TAIL_FAMILIES[idx % len(V14_TAIL_FAMILIES)]
        seed = seed_for("v14-tail-neg", fam, str(idx))
        rng = np.random.default_rng(seed)
        bg_i = int(rng.integers(len(bg_ids)))
        iid = bg_ids[bg_i]
        bg, _ = letterboxed(Path(bg_paths[bg_i]))
        tex = sample_v14_tail_texture(fam, seed + 13)
        tiny = (idx % 2) == 0
        side_lo, side_hi = (12, 32) if tiny else (36, 134)
        # Try physical composite; if tiny requested, enforce compact 144..1,024 px paste
        if tiny:
            side = int(rng.integers(side_lo, side_hi + 1))
            small = np.clip(
                cv2.resize(tex, (side, side), interpolation=cv2.INTER_AREA) * 255.0 + 0.5, 0, 255
            ).astype(np.uint8)
            y0 = int(rng.integers(80, max(81, bg.shape[0] - 80 - side)))
            x0 = int(rng.integers(24, max(25, bg.shape[1] - 24 - side)))
            img = bg.copy()
            img[y0 : y0 + side, x0 : x0 + side] = small
            vis = side * side
        else:
            img, msk = composite_physical(bg, tex, seed + 29, v4_physical=(idx % 4 == 1))
            vis = int(msk.sum())
        sid = f"v14_train_tail_neg__{fam}__{idx:05d}"
        img_rel, mask_rel = f"images/{sid}.png", f"masks/{sid}.png"
        Image.fromarray(img).save(folder / img_rel, compress_level=1)
        Image.fromarray(np.zeros(img.shape[:2], dtype=np.uint8)).save(
            folder / mask_rel, compress_level=1
        )
        records.append(
            {
                "sample_id": sid,
                "suite": "train",
                "domain": "synth_2d" if tiny else "photoreal",
                "kind": "benign",
                "label": 0,
                "image_path": img_rel,
                "mask_path": mask_rel,
                "background_id": f"coco:{iid}",
                "lineage_id": f"v14_tail:{fam}",
                "texture_id": fam,
                "view_id": f"v14_tail_neg:{fam}",
                "visible_pixels": vis,
                "source_tag": f"v14_tail:{fam}:{'tiny' if tiny else 'std'}",
            }
        )
    return records


def build_v14_tail_negatives(
    root: Path = Path("."),
    *,
    out_dir: Path = V14_CACHE_DIR / "v14_train_tail_neg",
    count: int = 1200,
    workers: int = 4,
) -> dict:
    """Build 1,200 non-leaking procedural tail negatives (50% tiny) on train_backgrounds."""
    root = Path(root).resolve()
    manifest = json.loads((root / V3_MANIFEST).read_text())
    train_bg_ids = bg_ids_for_split(manifest, "train")
    forbidden_bg = (
        set(bg_ids_for_split(manifest, "val"))
        | set(bg_ids_for_split(manifest, "val_confirm"))
        | {int(x) for x in manifest["partition"].get("reserved_test", [])}
    )
    if set(train_bg_ids) & forbidden_bg:
        raise ValueError("split leak in train_bg_ids")
    scene_paths = SceneDataset(COCO).image_paths()
    bg_paths = [str(scene_paths[i]) for i in train_bg_ids]

    folder = out_dir if out_dir.is_absolute() else (root / out_dir)
    (folder / "images").mkdir(parents=True, exist_ok=True)
    (folder / "masks").mkdir(parents=True, exist_ok=True)
    chunk = max(1, math.ceil(count / max(1, workers)))
    jobs = [
        (i, min(count, i + chunk), str(folder), train_bg_ids, bg_paths)
        for i in range(0, count, chunk)
    ]
    records: list[dict] = []
    with ProcessPoolExecutor(max_workers=min(workers, len(jobs))) as pool:
        for part in pool.map(_tail_worker, jobs):
            records.extend(part)
    records.sort(key=lambda r: r["sample_id"])
    (folder / "index.jsonl").write_text("\n".join(json.dumps(r) for r in records) + "\n")
    audit = {
        "suite": "v14_train_tail_neg",
        "total_images": len(records),
        "families": list(V14_TAIL_FAMILIES),
        "tiny_count": sum(1 for r in records if r["source_tag"].endswith(":tiny")),
        "bg_overlap_with_eval": 0,
    }
    (folder / "audit.json").write_text(json.dumps(audit, indent=2))
    return audit


def filter_v4_hard_phys_index(
    root: Path = Path("."),
    *,
    out_path: Path = V14_CACHE_DIR / "v4_train_hard_phys_filtered.jsonl",
    min_std: float = MIN_MASK_STD,
    min_diff: float = MIN_TWIN_DIFF,
) -> dict:
    """Write a non-mutating filtered JSONL of v4_train_hard_phys dropping collapsed pairs."""
    root = Path(root).resolve()
    src_dir = root / "runs/defense_v4/cache/v4_train_hard_phys"
    src_idx = src_dir / "index.jsonl"
    raw = [json.loads(line) for line in src_idx.read_text().splitlines() if line.strip()]
    by_key: dict[tuple[str, str], dict[int, dict]] = {}
    for row in raw:
        parts = str(row["sample_id"]).split("__")
        key = (parts[1], parts[3]) if len(parts) >= 4 else (str(row["sample_id"]), "0")
        by_key.setdefault(key, {})[int(row["label"])] = row
    kept: list[dict] = []
    dropped = 0
    for pair in by_key.values():
        pos, neg = pair.get(1), pair.get(0)
        if pos is None or neg is None:
            continue
        p_img = np.asarray(Image.open(src_dir / pos["image_path"]).convert("RGB"), np.float32) / 255
        n_img = np.asarray(Image.open(src_dir / neg["image_path"]).convert("RGB"), np.float32) / 255
        p_msk = np.asarray(Image.open(src_dir / pos["mask_path"]).convert("L")) > 127
        if int(p_msk.sum()) < 64:
            dropped += 1
            continue
        if (
            float(p_img[p_msk].std()) < min_std
            or float(np.abs(p_img[p_msk] - n_img[p_msk]).mean()) < min_diff
        ):
            dropped += 1
            continue
        for rec in (pos, neg):
            copy = dict(rec)
            copy["image_path"] = str((src_dir / rec["image_path"]).resolve())
            copy["mask_path"] = str((src_dir / rec["mask_path"]).resolve())
            kept.append(copy)
    dest = out_path if out_path.is_absolute() else (root / out_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text("\n".join(json.dumps(r) for r in kept) + "\n")
    return {"kept_records": len(kept), "dropped_pairs": dropped, "out_path": str(dest)}
