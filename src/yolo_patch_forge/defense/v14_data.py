"""Split-isolated, SNR-guarded de-collapsed physical twin dataset builder for Defense v14."""

from __future__ import annotations

import json
import math
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from yolo_patch_forge.data.datasets import SceneDataset
from yolo_patch_forge.defense.postprocess import seed_for
from yolo_patch_forge.defense.v3_letterbox import MODEL_INPUT, PAD_GRAY
from yolo_patch_forge.defense.v3_textures import V3_TRAIN_FAMILIES, v3_benign_texture
from yolo_patch_forge.defense.v4_build import (
    COCO,
    SEEN_DETECTORS,
    V3_MANIFEST,
    bg_ids_for_split,
    discover_v4_patches,
)
from yolo_patch_forge.defense.v4_textures import HARD_BENIGN_FAMILIES
from yolo_patch_forge.defense.v5_data import _discover_v3_split_patches
from yolo_patch_forge.defense.v5_webcam_comp import (
    _add_hand_grip,
    _board_geometry,
    sample_v5_benign_texture,
)
from yolo_patch_forge.defense.v6_motion_comp import subpixel_motion_kernel
from yolo_patch_forge.defense.v11_motion_comp import _lin_to_srgb, _srgb_to_lin

V14_DIR = Path("runs/defense_v14")
V14_CACHE_DIR = V14_DIR / "cache"
V14_CELL_COUNTS: dict[str, int] = {
    "matted_board_dark": 700,
    "backlit_halo_snr_guarded": 600,
    "edge_crop_photo": 300,
    "bimodal_blur_twins": 200,
}
V14_CELLS: tuple[str, ...] = tuple(V14_CELL_COUNTS.keys())

# Empirically weighted dark-cell benign mix (ZERO val-unseen or held-out unseen families).
_WEIGHTED_FAMILIES: tuple[tuple[str, float], ...] = (
    ("blur_photo", 0.20),
    ("smooth_graphic", 0.18),
    ("dark_poster", 0.18),
    ("coco_object_crop", 0.18),
    ("photo_collage", 0.10),
    ("paper_document", 0.06),
    ("typography_poster", 0.02),
    ("product_packaging", 0.02),
    ("geometric_mosaic", 0.02),
    ("circuit_board", 0.02),
    ("qr_like", 0.01),
    ("color_noise_art", 0.01),
)
_EDGE_PHOTO_FAMILIES: tuple[str, ...] = (
    "coco_object_crop",
    "coco_object_crop",
    "blur_photo",
    "blur_photo",
    "dark_poster",
    "photo_collage",
)
MIN_MASK_STD = 4.0 / 255.0
MIN_TWIN_DIFF = 4.0 / 255.0


def _pick_benign_family(rng: np.random.Generator, cell: str) -> str:
    if cell == "edge_crop_photo":
        return str(_EDGE_PHOTO_FAMILIES[int(rng.integers(len(_EDGE_PHOTO_FAMILIES)))])
    names = [n for n, _ in _WEIGHTED_FAMILIES]
    probs = np.array([w for _, w in _WEIGHTED_FAMILIES], dtype=np.float64)
    probs /= probs.sum()
    return str(names[int(rng.choice(len(names), p=probs))])


def _sample_v14_benign(
    rng: np.random.Generator, bg_paths: list[Path], family: str, seed: int
) -> np.ndarray:
    if family in HARD_BENIGN_FAMILIES or family == "coco_object_crop":
        return sample_v5_benign_texture(rng, bg_paths, family, res=256)
    if family in V3_TRAIN_FAMILIES or family == "qr_like":
        return v3_benign_texture(family, seed, bg_paths)
    raise ValueError(f"disallowed or unknown v14 benign family {family!r}")


def _load_rgb_fit(path: Path, target_w: int, target_h: int) -> np.ndarray:
    with Image.open(path) as opened:
        rgb = np.asarray(opened.convert("RGB"), dtype=np.uint8)
    h, w = rgb.shape[:2]
    scale = max(target_w / max(1, w), target_h / max(1, h))
    nw, nh = max(target_w, int(round(w * scale))), max(target_h, int(round(h * scale)))
    resized = cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_AREA)
    y0, x0 = (nh - target_h) // 2, (nw - target_w) // 2
    return resized[y0 : y0 + target_h, x0 : x0 + target_w]


def _jpeg_u8(rgb: np.ndarray, quality: int) -> np.ndarray:
    ok, enc = cv2.imencode(
        ".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, int(quality)]
    )
    dec = cv2.imdecode(enc, cv2.IMREAD_COLOR) if ok else None
    return cv2.cvtColor(dec, cv2.COLOR_BGR2RGB) if dec is not None else rgb


def _active_dims(rng: np.random.Generator) -> tuple[int, int]:
    return (MODEL_INPUT, int(rng.choice((360, 360, 480, 426, MODEL_INPUT))))


def _small_matted_geometry(
    rng: np.random.Generator, aw: int, ah: int, res: int = 256
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Generate a compact 1,024..6,000 px inner print mounted on a visible foamboard margin."""
    area = float(rng.uniform(1024.0, 6000.0))
    pw = math.sqrt(area * float(rng.uniform(0.70, 1.35)))
    ph = area / max(1.0, pw)
    pad = float(rng.uniform(0.10, 0.24)) * max(pw, ph)
    bw, bh = pw + 2 * pad, ph + 2 * pad
    cx = float(rng.uniform(max(24.0, bw * 0.5), aw - max(24.0, bw * 0.5)))
    cy = float(rng.uniform(max(24.0, bh * 0.5), ah - max(24.0, bh * 0.5)))
    ang = math.radians(float(rng.uniform(-28.0, 28.0)))
    rot = np.array([[math.cos(ang), -math.sin(ang)], [math.sin(ang), math.cos(ang)]])

    def _pts(w_: float, h_: float) -> np.ndarray:
        p = np.array([[-w_, -h_], [w_, -h_], [w_, h_], [-w_, h_]], dtype=np.float64) * 0.5
        p += rng.uniform(-0.06, 0.06, size=(4, 2)) * min(w_, h_)
        return (p @ rot.T + np.array([cx, cy])).astype(np.float32)

    board_pts, patch_pts = _pts(bw, bh), _pts(pw, ph)
    src = np.array([[0, 0], [res, 0], [res, res], [0, res]], dtype=np.float32)
    warp = cv2.getPerspectiveTransform(src, patch_pts)
    b_warp = cv2.getPerspectiveTransform(src, board_pts)
    ones = np.ones((res, res), dtype=np.float32)
    alpha_p = np.clip(cv2.warpPerspective(ones, warp, (aw, ah), flags=cv2.INTER_LINEAR), 0.0, 1.0)
    alpha_b = np.clip(cv2.warpPerspective(ones, b_warp, (aw, ah), flags=cv2.INTER_LINEAR), 0.0, 1.0)
    return warp, alpha_p, alpha_b, patch_pts


def _render_twin_active(
    bg_u8: np.ndarray,
    pos_tex: np.ndarray,
    neg_tex: np.ndarray,
    cell: str,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, float]:
    """Render matched (pos, neg) active viewports sharing identical geometry, optics & noise."""
    rng = np.random.default_rng(seed)
    ah, aw = bg_u8.shape[:2]
    bg_f = bg_u8.astype(np.float32) / 255.0

    if cell == "matted_board_dark":
        if rng.uniform() < 0.60:
            warp, alpha_p, alpha_b, patch_pts = _small_matted_geometry(rng, aw, ah, 256)
        else:
            geo_cell = "edge_crop_board" if rng.uniform() < 0.42 else "webcam_full_chaos"
            warp, alpha_p, alpha_b, patch_pts = _board_geometry(
                rng, geo_cell, aw, ah, 256, force_board=True
            )
    elif cell == "edge_crop_photo":
        warp, alpha_p, alpha_b, patch_pts = _board_geometry(
            rng, "edge_crop_board", aw, ah, 256, force_board=True
        )
    elif cell == "backlit_halo_snr_guarded":
        geo_cell = str(
            rng.choice(("backlit_indoor_window", "closeup_smooth_board", "steep_tilt_oblique"))
        )
        warp, alpha_p, alpha_b, patch_pts = _board_geometry(rng, geo_cell, aw, ah, 256)
    else:
        geo_cell = "steep_tilt_oblique" if rng.uniform() < 0.50 else "backlit_indoor_window"
        warp, alpha_p, alpha_b, patch_pts = _board_geometry(rng, geo_cell, aw, ah, 256)

    yy, xx = np.mgrid[0:ah, 0:aw].astype(np.float32)
    ang = float(rng.uniform(0.0, 2.0 * math.pi))
    ramp = (xx / max(1, aw) - 0.5) * math.cos(ang) + (yy / max(1, ah) - 0.5) * math.sin(ang)
    illum = np.clip(1.0 + float(rng.uniform(0.08, 0.30)) * ramp, 0.65, 1.30)[..., None]

    if cell == "matted_board_dark":
        fg_exp = float(rng.uniform(0.10, 0.44))
        board_col = rng.uniform(0.78, 0.95, size=3).astype(np.float32) * float(
            rng.uniform(0.62, 0.95)
        )
    elif cell == "backlit_halo_snr_guarded":
        fg_exp = float(rng.uniform(0.10, 0.44))
        board_col = rng.uniform(0.74, 0.92, size=3).astype(np.float32) * float(
            rng.uniform(0.45, 0.85)
        )
        bg_gain = float(rng.uniform(1.22, 1.72))
        bg_bias = float(rng.uniform(15.0, 45.0)) / 255.0
        bg_f = np.clip(bg_f * bg_gain + bg_bias, 0.0, 1.0)
    elif cell == "edge_crop_photo":
        fg_exp = float(rng.uniform(0.55, 1.05))
        board_col = rng.uniform(0.78, 0.95, size=3).astype(np.float32)
    else:
        fg_exp = float(rng.uniform(0.45, 1.05))
        board_col = rng.uniform(0.76, 0.95, size=3).astype(np.float32)

    board_layer = np.clip(board_col[None, None, :] * illum, 0.0, 1.0)

    def _warp_print(tex: np.ndarray) -> np.ndarray:
        t = np.clip(tex.astype(np.float32) * fg_exp, 0.0, 1.0)
        warped = cv2.warpPerspective(t, warp, (aw, ah), flags=cv2.INTER_LINEAR)
        return np.clip(warped * illum, 0.0, 1.0)

    pos_w, neg_w = _warp_print(pos_tex), _warp_print(neg_tex)
    fg_alpha = np.maximum(alpha_b, alpha_p)
    pos_fg = board_layer * (1.0 - alpha_p[..., None]) + pos_w * alpha_p[..., None]
    neg_fg = board_layer * (1.0 - alpha_p[..., None]) + neg_w * alpha_p[..., None]
    pos_img = bg_f * (1.0 - fg_alpha[..., None]) + pos_fg * fg_alpha[..., None]
    neg_img = bg_f * (1.0 - fg_alpha[..., None]) + neg_fg * fg_alpha[..., None]
    mask = alpha_p >= 0.45

    if cell in ("matted_board_dark", "edge_crop_photo") and rng.uniform() < 0.35:
        grip_seed = int(rng.integers(1, 2**31 - 1))
        pos_img, mask_g = _add_hand_grip(np.random.default_rng(grip_seed), pos_img, mask, patch_pts)
        neg_img, _ = _add_hand_grip(np.random.default_rng(grip_seed), neg_img, mask, patch_pts)
        mask = mask_g

    if cell == "backlit_halo_snr_guarded":
        halo_gain = float(rng.uniform(1.18, 1.65))
        feather = cv2.GaussianBlur((~mask).astype(np.float32), (0, 0), 4.0)[..., None]
        scale_map = 1.0 + (halo_gain - 1.0) * feather
        pos_img = np.clip(pos_img * scale_map, 0.0, 1.0)
        neg_img = np.clip(neg_img * scale_map, 0.0, 1.0)
    elif cell == "bimodal_blur_twins":
        length = float(rng.uniform(7.0, 16.0) if rng.uniform() < 0.50 else rng.uniform(48.0, 72.0))
        k_blur = subpixel_motion_kernel(length, float(rng.uniform(0.0, math.pi)))
        bg_lin = _srgb_to_lin(bg_f)
        a_sm = np.clip(cv2.filter2D(fg_alpha, -1, k_blur, borderType=cv2.BORDER_CONSTANT), 0.0, 1.0)
        p_sm = np.clip(cv2.filter2D(alpha_p, -1, k_blur, borderType=cv2.BORDER_CONSTANT), 0.0, a_sm)
        pos_lin = cv2.filter2D(
            _srgb_to_lin(pos_fg) * fg_alpha[..., None], -1, k_blur, borderType=cv2.BORDER_CONSTANT
        )
        neg_lin = cv2.filter2D(
            _srgb_to_lin(neg_fg) * fg_alpha[..., None], -1, k_blur, borderType=cv2.BORDER_CONSTANT
        )
        if rng.uniform() < 0.35:
            bg_lin = cv2.filter2D(bg_lin, -1, k_blur, borderType=cv2.BORDER_REFLECT)
        pos_img = _lin_to_srgb(np.clip(bg_lin * (1.0 - a_sm[..., None]) + pos_lin, 0.0, 1.0))
        neg_img = _lin_to_srgb(np.clip(bg_lin * (1.0 - a_sm[..., None]) + neg_lin, 0.0, 1.0))
        mask = p_sm >= 0.30

    wb = np.array(
        [rng.uniform(0.86, 1.14), rng.uniform(0.92, 1.08), rng.uniform(0.86, 1.14)],
        dtype=np.float32,
    )[None, None, :]
    pos_img = np.clip(pos_img * wb, 0.0, 1.0)
    neg_img = np.clip(neg_img * wb, 0.0, 1.0)
    if cell != "bimodal_blur_twins" and rng.uniform() < 0.55:
        sig = float(rng.uniform(0.6, 1.6))
        pos_img = cv2.GaussianBlur(pos_img, (0, 0), sig)
        neg_img = cv2.GaussianBlur(neg_img, (0, 0), sig)

    noise = rng.normal(0.0, float(rng.uniform(0.004, 0.018)), size=pos_img.shape).astype(np.float32)
    pos_u8 = np.clip((pos_img + noise) * 255.0 + 0.5, 0, 255).astype(np.uint8)
    neg_u8 = np.clip((neg_img + noise) * 255.0 + 0.5, 0, 255).astype(np.uint8)
    jpeg_q = int(rng.integers(48, 86))
    pos_u8, neg_u8 = _jpeg_u8(pos_u8, jpeg_q), _jpeg_u8(neg_u8, jpeg_q)

    if int(mask.sum()) < 160:
        return pos_u8, neg_u8, mask, 0.0, 0.0
    pos_in = pos_u8[mask].astype(np.float32) / 255.0
    neg_in = neg_u8[mask].astype(np.float32) / 255.0
    return pos_u8, neg_u8, mask, float(pos_in.std()), float(np.abs(pos_in - neg_in).mean())


def _letterbox_pair(
    pos_active: np.ndarray,
    neg_active: np.ndarray,
    mask_active: np.ndarray,
    *,
    corrupt_bars: bool,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    ah, aw = pos_active.shape[:2]
    top, left = (MODEL_INPUT - ah) // 2, (MODEL_INPUT - aw) // 2
    bar_val = np.full(3, PAD_GRAY, dtype=np.float32)
    if corrupt_bars and (top > 0 or left > 0):
        gain = float(rng.uniform(1.15, 1.60))
        bias = float(rng.uniform(10.0, 42.0))
        wb = rng.uniform(0.88, 1.12, size=3).astype(np.float32)
        bar_val = np.clip((bar_val * gain + bias) * wb, 20.0, 240.0)
    bar_u8 = np.rint(bar_val).astype(np.uint8)
    pos_c = np.broadcast_to(bar_u8, (MODEL_INPUT, MODEL_INPUT, 3)).copy()
    neg_c = pos_c.copy()
    pos_c[top : top + ah, left : left + aw] = pos_active
    neg_c[top : top + ah, left : left + aw] = neg_active
    is_bar = np.ones((MODEL_INPUT, MODEL_INPUT), dtype=bool)
    is_bar[top : top + ah, left : left + aw] = False
    if corrupt_bars and (top > 0 or left > 0):
        bn = rng.normal(0.0, 3.0, size=pos_c.shape).astype(np.float32)
        for arr in (pos_c, neg_c):
            arr[is_bar] = np.clip(arr[is_bar].astype(np.float32) + bn[is_bar], 0, 255).astype(
                np.uint8
            )
    full_m = np.zeros((MODEL_INPUT, MODEL_INPUT), dtype=bool)
    full_m[top : top + ah, left : left + aw] = mask_active
    return pos_c, neg_c, full_m


def _save_pair_pngs(folder: Path, sid: str, image: np.ndarray, mask: np.ndarray) -> tuple[str, str]:
    img_rel, mask_rel = f"images/{sid}.png", f"masks/{sid}.png"
    Image.fromarray(image).save(folder / img_rel, compress_level=1)
    Image.fromarray(mask.astype(np.uint8) * 255).save(folder / mask_rel, compress_level=1)
    return img_rel, mask_rel


def _make_twin_records(
    cell: str,
    idx: int,
    iid: int,
    fam: str,
    patch: dict,
    p_paths: tuple[str, str],
    n_paths: tuple[str, str],
    vis_px: int,
) -> list[dict]:
    twin_id = f"v14_{cell}_{idx:05d}"
    atk = str(patch.get("objective", "fpi"))
    atk = atk if atk in ("fni", "fpi", "misclassify") else "fpi"
    base = {
        "suite": "train",
        "domain": "photoreal",
        "background_id": f"coco:{iid}",
        "view_id": f"v14_hard_phys:{cell}",
        "reference_id": twin_id,
    }
    return [
        {
            **base,
            "sample_id": f"v14_train_phys_twins__{cell}__pos__{idx:05d}",
            "kind": "patch",
            "label": 1,
            "image_path": p_paths[0],
            "mask_path": p_paths[1],
            "patch_key": str(patch["patch_key"]),
            "lineage_id": str(patch["lineage_id"]),
            "attack_mode": atk,
            "target_class_id": patch.get("target_class_id"),
            "visible_pixels": vis_px,
            "source_tag": f"v14:{cell}:pos",
        },
        {
            **base,
            "sample_id": f"v14_train_phys_twins__{cell}__ben__{idx:05d}",
            "kind": "benign",
            "label": 0,
            "image_path": n_paths[0],
            "mask_path": n_paths[1],
            "lineage_id": f"v14_benign:{fam}",
            "texture_id": fam,
            "visible_pixels": 0,
            "source_tag": f"v14:{cell}:ben:{fam}",
        },
    ]


def _build_cell_worker(
    args: tuple[str, int, str, list[int], list[str], list[dict]],
) -> tuple[list[dict], dict]:
    cell, n_pairs, folder_str, bg_ids, bg_path_strs, patches = args
    folder, bg_paths = Path(folder_str), [Path(p) for p in bg_path_strs]
    tex_cache: dict[str, np.ndarray] = {}

    def _get_patch(patch: dict) -> np.ndarray:
        k = str(patch["patch_key"])
        if k not in tex_cache:
            with Image.open(patch["path"]) as opened:
                rgb = opened.convert("RGB").resize((256, 256), Image.Resampling.LANCZOS)
                tex_cache[k] = np.clip(np.asarray(rgb, dtype=np.float32) / 255.0, 0.0, 1.0)
        return tex_cache[k]

    cell_offset = seed_for("v14-cell-off", cell) % max(1, len(patches))
    records, min_std, min_diff, retries = [], 1.0, 1.0, 0
    for idx in range(n_pairs):
        patch = patches[(idx + cell_offset) % len(patches)]
        pos_tex = _get_patch(patch)
        accepted = False
        for attempt in range(16):
            seed = seed_for("v14-twin", cell, str(idx), str(attempt))
            rng = np.random.default_rng(seed)
            bg_i = int(rng.integers(len(bg_ids)))
            bg_u8 = _load_rgb_fit(bg_paths[bg_i], *_active_dims(rng))
            fam = _pick_benign_family(rng, cell)
            neg_tex = _sample_v14_benign(rng, bg_paths, fam, seed + 17)
            pos_a, neg_a, m_a, p_std, t_diff = _render_twin_active(
                bg_u8, pos_tex, neg_tex, cell, seed + 31
            )
            if int(m_a.sum()) >= 200 and p_std >= MIN_MASK_STD and t_diff >= MIN_TWIN_DIFF:
                corrupt = cell == "backlit_halo_snr_guarded" and (rng.uniform() < 0.35)
                pos_c, neg_c, full_m = _letterbox_pair(
                    pos_a, neg_a, m_a, corrupt_bars=corrupt, rng=rng
                )
                p_paths = _save_pair_pngs(
                    folder, f"v14_train_phys_twins__{cell}__pos__{idx:05d}", pos_c, full_m
                )
                n_paths = _save_pair_pngs(
                    folder,
                    f"v14_train_phys_twins__{cell}__ben__{idx:05d}",
                    neg_c,
                    np.zeros_like(full_m),
                )
                records.extend(
                    _make_twin_records(
                        cell, idx, bg_ids[bg_i], fam, patch, p_paths, n_paths, int(full_m.sum())
                    )
                )
                min_std, min_diff, retries, accepted = (
                    min(min_std, p_std),
                    min(min_diff, t_diff),
                    retries + attempt,
                    True,
                )
                break
        if not accepted:
            raise RuntimeError(f"v14 twin {cell}#{idx} failed SNR guard after 16 attempts")
        if (idx + 1) % 200 == 0 or (idx + 1) == n_pairs:
            print(f"[v14_twins] {cell}: {idx + 1}/{n_pairs} pairs", flush=True)
    return records, {
        "cell": cell,
        "pairs": n_pairs,
        "min_pos_std": round(min_std, 5),
        "min_twin_diff": round(min_diff, 5),
        "retries": retries,
    }


def build_v14_phys_twins(
    root: Path = Path("."),
    *,
    out_dir: Path = V14_CACHE_DIR / "v14_train_phys_twins",
    cell_counts: dict[str, int] | None = None,
    workers: int = 4,
) -> dict:
    """Build split-isolated, SNR-guarded v14 physical twin training suite."""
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
    train_bg_paths = [str(scene_paths[i]) for i in train_bg_ids]
    v4_all = discover_v4_patches(root)
    patches = [p for p in v4_all["train"] if p["detector"] in SEEN_DETECTORS]
    pr_train, v1_train = _discover_v3_split_patches(root, manifest, "train")
    patches.extend(pr_train + v1_train)
    forbidden_lin = {p["lineage_id"] for p in v4_all["val"] + v4_all["val_confirm"]}
    forbidden_lin |= {
        k for k, v in manifest.get("photoreal_lineage_split", {}).items() if v != "train"
    }
    if {p["lineage_id"] for p in patches} & forbidden_lin:
        raise ValueError("split leak in train patches")

    folder = out_dir if out_dir.is_absolute() else (root / out_dir)
    (folder / "images").mkdir(parents=True, exist_ok=True)
    (folder / "masks").mkdir(parents=True, exist_ok=True)
    counts = cell_counts or V14_CELL_COUNTS
    jobs = [
        (cell, int(counts[cell]), str(folder), train_bg_ids, train_bg_paths, patches)
        for cell in V14_CELLS
        if int(counts.get(cell, 0)) > 0
    ]
    all_records: list[dict] = []
    cell_stats: list[dict] = []
    with ProcessPoolExecutor(max_workers=min(workers, max(1, len(jobs)))) as pool:
        for recs, st in pool.map(_build_cell_worker, jobs):
            all_records.extend(recs)
            cell_stats.append(st)

    all_records.sort(key=lambda r: r["sample_id"])
    (folder / "index.jsonl").write_text("\n".join(json.dumps(r) for r in all_records) + "\n")
    used_bg = {int(r["background_id"].removeprefix("coco:")) for r in all_records}
    used_lin = {r["lineage_id"] for r in all_records}
    audit = {
        "suite": "v14_train_phys_twins",
        "total_images": len(all_records),
        "train_backgrounds": len(train_bg_ids),
        "train_patches": len(patches),
        "bg_overlap_with_eval": len(used_bg & forbidden_bg),
        "lineage_overlap_with_eval": len(used_lin & forbidden_lin),
        "min_mask_std_guard": MIN_MASK_STD,
        "min_twin_diff_guard": MIN_TWIN_DIFF,
        "cells": cell_stats,
    }
    (folder / "audit.json").write_text(json.dumps(audit, indent=2))
    return audit
