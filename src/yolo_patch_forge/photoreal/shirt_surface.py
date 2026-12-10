"""Intrinsic shirt decomposition, SFS+depth arc-length UV surface, and optical MTF estimation."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from yolo_patch_forge.photoreal.photo_analysis import srgb_np_to_linear

_LUMA = np.array((0.2126, 0.7152, 0.0722), dtype=np.float32)
_SURF_GRID_N = 128


@dataclass(frozen=True)
class ShirtIntrinsic:
    """Linear-light intrinsic garment layers extracted from one real photo."""

    albedo_rgb: np.ndarray  # (H, W, 3) float32 linear RGB
    shading_lin: np.ndarray  # (H, W) float32 in [0.08, 2.4]
    specular_rgb: np.ndarray  # (H, W, 3) float32 linear RGB >= 0
    weave_hp: np.ndarray  # (H, W) float32 in [0.82, 1.18]
    shirt_albedo_luma: float
    wrinkle_score: float


@dataclass(frozen=True)
class TorsoSurface:
    """3D torso height field, arc-length parameterised UV grid, and crease visibility."""

    height_field: np.ndarray  # (H, W) float32
    surface_uv_grid: np.ndarray  # (H, W, 2) float32 in [-1, 1]
    crease_visibility: np.ndarray  # (H, W) float32 in [0.25, 1.0]
    inside_quad: np.ndarray  # (H, W) bool


def _luma_np(rgb: np.ndarray) -> np.ndarray:
    return (_LUMA[0] * rgb[..., 0] + _LUMA[1] * rgb[..., 1] + _LUMA[2] * rgb[..., 2]).astype(
        np.float32
    )


def _inpaint_small_logos(rgb_u8: np.ndarray, rgb_lin: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Inpaint only compact high-chroma/sharp logo blobs inside `valid`, leaving folds intact."""
    valid_area = float(valid.sum())
    if valid_area < 32.0:
        return rgb_lin

    lab = cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2LAB).astype(np.float32)
    med_ab = np.median(lab[valid, 1:], axis=0)
    med_l = float(np.median(lab[valid, 0]))
    chroma_dist = np.linalg.norm(lab[..., 1:] - med_ab[None, None, :], axis=-1)
    l_dev = np.abs(lab[..., 0] - med_l)

    luma_raw = _luma_np(rgb_lin)
    grad = np.hypot(
        cv2.Sobel(luma_raw, cv2.CV_32F, 1, 0, ksize=3),
        cv2.Sobel(luma_raw, cv2.CV_32F, 0, 1, ksize=3),
    )
    cand = valid & ((chroma_dist > 24.0) | ((l_dev > 48.0) & (grad > 0.14)))
    if not cand.any():
        return rgb_lin

    num_cc, labels, stats, _ = cv2.connectedComponentsWithStats(
        cand.astype(np.uint8), connectivity=8
    )
    keep = np.zeros(num_cc, dtype=bool)
    max_blob = 0.22 * valid_area
    for cid in range(1, num_cc):
        area = float(stats[cid, cv2.CC_STAT_AREA])
        if 6.0 <= area <= max_blob:
            keep[cid] = True

    logo_mask = keep[labels] & valid
    logo_frac = float(logo_mask.sum()) / valid_area
    if not (0.002 < logo_frac < 0.35):
        return rgb_lin

    logo_u8 = cv2.dilate(logo_mask.astype(np.uint8) * 255, np.ones((5, 5), np.uint8))
    inpainted_u8 = cv2.inpaint(rgb_u8, logo_u8, 5, cv2.INPAINT_TELEA)
    inpainted_lin = srgb_np_to_linear(inpainted_u8.astype(np.float32) / 255.0)
    out = rgb_lin.copy()
    rep = logo_u8 > 0
    out[rep] = inpainted_lin[rep]
    return out


def decompose_shirt_intrinsic(
    rgb_u8: np.ndarray,
    garment_mask: np.ndarray,
    *,
    remove_logo: bool = True,
) -> ShirtIntrinsic:
    """Decompose a shirt region in linear light into albedo, shading, specular, and real weave."""
    h, w = rgb_u8.shape[:2]
    rgb_lin = srgb_np_to_linear(rgb_u8.astype(np.float32) / 255.0)
    mask_f = np.clip(np.asarray(garment_mask, dtype=np.float32), 0.0, 1.0)
    valid = mask_f > 0.35

    if int(valid.sum()) < 16:
        return ShirtIntrinsic(
            albedo_rgb=np.full((h, w, 3), 0.45, dtype=np.float32),
            shading_lin=np.ones((h, w), dtype=np.float32),
            specular_rgb=np.zeros((h, w, 3), dtype=np.float32),
            weave_hp=np.ones((h, w), dtype=np.float32),
            shirt_albedo_luma=0.45,
            wrinkle_score=0.0,
        )

    rgb_clean = _inpaint_small_logos(rgb_u8, rgb_lin, valid) if remove_logo else rgb_lin
    _, xs = np.nonzero(valid)
    torso_w = max(float(xs.max() - xs.min() + 1), 16.0)
    sig_alb = max(0.45 * torso_w, 36.0)

    w_valid = valid.astype(np.float32)
    med_rgb = np.median(rgb_clean[valid], axis=0).astype(np.float32)
    num = cv2.GaussianBlur(
        rgb_clean * w_valid[..., None], (0, 0), sig_alb, borderType=cv2.BORDER_REPLICATE
    )
    den = cv2.GaussianBlur(w_valid, (0, 0), sig_alb, borderType=cv2.BORDER_REPLICATE)
    albedo_local = num / np.maximum(den[..., None], 1e-4)
    blend_w = (0.28 * np.clip(den / 0.12, 0.0, 1.0))[..., None]
    albedo_rgb = np.clip(
        blend_w * albedo_local + (1.0 - blend_w) * med_rgb[None, None, :],
        0.005,
        0.98,
    ).astype(np.float32)

    luma_clean = _luma_np(rgb_clean)
    albedo_luma = _luma_np(albedo_rgb)
    med_luma = max(float(np.median(albedo_luma[valid])), 0.008)
    denom_luma = np.maximum(albedo_luma, 0.35 * med_luma)
    shading_raw = np.clip(luma_clean / denom_luma, 0.08, 2.4).astype(np.float32)
    sh_med = max(float(np.median(shading_raw[valid])), 0.15)
    shading_raw = np.clip(shading_raw / sh_med, 0.08, 2.4).astype(np.float32)
    shading_lin = (1.0 * (1.0 - mask_f) + shading_raw * mask_f).astype(np.float32)

    p90 = float(np.percentile(shading_raw[valid], 90))
    shading_diffuse = np.minimum(shading_raw, max(p90, 0.12))
    spec_raw = np.maximum(rgb_clean - albedo_rgb * shading_diffuse[..., None], 0.0)
    specular_rgb = np.clip(spec_raw * mask_f[..., None], 0.0, 0.5).astype(np.float32)

    luma_blur = cv2.GaussianBlur(luma_clean, (0, 0), 2.0, borderType=cv2.BORDER_REPLICATE)
    weave_raw = np.clip(luma_clean / np.maximum(luma_blur, 1e-4), 0.82, 1.18)
    weave_hp = (1.0 * (1.0 - mask_f) + weave_raw * mask_f).astype(np.float32)

    shirt_albedo_luma = float(np.median(albedo_luma[valid]))
    wrinkle_score = float(np.std(np.log(np.clip(shading_raw[valid], 0.08, 2.4))))
    return ShirtIntrinsic(
        albedo_rgb=albedo_rgb,
        shading_lin=shading_lin,
        specular_rgb=specular_rgb,
        weave_hp=weave_hp,
        shirt_albedo_luma=shirt_albedo_luma,
        wrinkle_score=wrinkle_score,
    )


def _poisson_sfs_height(band: np.ndarray, light_dir_uv: tuple[float, float]) -> np.ndarray:
    """Integrate directional band-pass log-shading gradients in UV space via FFT Poisson solver."""
    n = band.shape[0]
    lu, lv = light_dir_uv
    p_dir = -band * lu
    q_dir = -band * lv

    freq_u = 2.0 * math.pi * np.fft.fftfreq(n, d=1.0 / n)
    freq_v = 2.0 * math.pi * np.fft.fftfreq(n, d=1.0 / n)
    ky, kx = np.meshgrid(freq_v, freq_u, indexing="ij")
    denom = kx * kx + ky * ky
    denom[0, 0] = 1.0

    z_hat = (-1j * kx * np.fft.fft2(p_dir) - 1j * ky * np.fft.fft2(q_dir)) / denom
    z_hat[0, 0] = 0.0
    return (np.real(np.fft.ifft2(z_hat)) * 0.25).astype(np.float32)


def _quad_uv_maps(
    quad_xy: np.ndarray, img_h: int, img_w: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute planar pixel-to-UV maps and perspective matrices for `quad_xy`."""
    src_01 = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]], dtype=np.float32)
    quad_f = np.asarray(quad_xy, dtype=np.float32).reshape(4, 2)
    h_uv2px = cv2.getPerspectiveTransform(src_01, quad_f)
    h_px2uv = cv2.getPerspectiveTransform(quad_f, src_01)

    ys, xs = np.meshgrid(
        np.arange(img_h, dtype=np.float32) + 0.5,
        np.arange(img_w, dtype=np.float32) + 0.5,
        indexing="ij",
    )
    warped = np.stack((xs, ys, np.ones_like(xs)), axis=-1) @ h_px2uv.T
    denom = np.where(np.abs(warped[..., 2:3]) > 1e-6, warped[..., 2:3], 1e-6)
    uv_px = warped[..., :2] / denom
    u_px, v_px = uv_px[..., 0], uv_px[..., 1]
    inside = (u_px >= 0.0) & (u_px <= 1.0) & (v_px >= 0.0) & (v_px <= 1.0)
    return u_px, v_px, inside, h_uv2px, h_px2uv


def build_torso_height_and_uv(
    quad_xy: np.ndarray,
    img_h: int,
    img_w: int,
    garment_mask: np.ndarray,
    shading_lin: np.ndarray,
    light_dir_xy: tuple[float, float],
    depth_m: np.ndarray | None,
    *,
    arc_length_strength: float = 1.0,
    crease_occlusion_strength: float = 0.75,
) -> TorsoSurface:
    """Build torso 3D height field from depth+SFS and arc-length surface UV with crease skip."""
    n = _SURF_GRID_N
    u_px, v_px, inside, h_uv2px, h_px2uv = _quad_uv_maps(quad_xy, img_h, img_w)

    g_lin = (np.arange(n, dtype=np.float32) + 0.5) / n
    vg, ug = np.meshgrid(g_lin, g_lin, indexing="ij")
    pts_uv = np.stack((ug, vg, np.ones_like(ug)), axis=-1) @ h_uv2px.T
    denom_px = np.where(np.abs(pts_uv[..., 2:3]) > 1e-6, pts_uv[..., 2:3], 1e-6)
    px_xy = pts_uv[..., :2] / denom_px
    map_x = (px_xy[..., 0] - 0.5).astype(np.float32)
    map_y = (px_xy[..., 1] - 0.5).astype(np.float32)

    m_uv = np.clip(
        cv2.remap(
            np.asarray(garment_mask, dtype=np.float32),
            map_x,
            map_y,
            cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0.0,
        ),
        0.0,
        1.0,
    )
    sh_uv = np.clip(
        cv2.remap(
            np.asarray(shading_lin, dtype=np.float32),
            map_x,
            map_y,
            cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        ),
        0.08,
        2.4,
    )

    valid_uv = m_uv > 0.35
    sh_med = float(np.median(sh_uv[valid_uv])) if valid_uv.any() else 1.0
    sh_clean = np.where(valid_uv, sh_uv, sh_med)

    z_depth = np.zeros((n, n), dtype=np.float32)
    if depth_m is not None and depth_m.shape == (img_h, img_w) and valid_uv.sum() >= 16:
        d_uv = cv2.remap(
            np.asarray(depth_m, dtype=np.float32),
            map_x,
            map_y,
            cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )
        h_raw = -d_uv
        h_centered = np.clip(h_raw - float(np.median(h_raw[valid_uv])), -0.18, 0.18)
        z_depth = np.clip((h_centered / 0.40) * m_uv, -0.45, 0.45)
        z_depth = cv2.GaussianBlur(z_depth, (0, 0), 2.0, borderType=cv2.BORDER_REPLICATE)

    log_sh = np.log(np.clip(sh_clean, 0.08, 2.4))
    band = (
        cv2.GaussianBlur(log_sh, (0, 0), 0.8, borderType=cv2.BORDER_REPLICATE)
        - cv2.GaussianBlur(log_sh, (0, 0), 10.0, borderType=cv2.BORDER_REPLICATE)
    ) * m_uv

    l_vec = h_px2uv[:2, :2].astype(np.float32) @ np.array(
        [float(light_dir_xy[0]), float(light_dir_xy[1])], dtype=np.float32
    )
    l_norm = float(np.hypot(l_vec[0], l_vec[1]))
    l_uv = (float(l_vec[0]) / l_norm, float(l_vec[1]) / l_norm) if l_norm > 1e-4 else (-0.25, -0.75)
    z_sfs = (_poisson_sfs_height(band, l_uv) + 0.035 * band) * m_uv
    z_uv = np.clip(z_depth + z_sfs, -1.0, 1.0).astype(np.float32)

    du = dv = 1.0 / float(n)
    dz_du = np.gradient(z_uv, du, axis=1).astype(np.float32)
    dz_dv = np.gradient(z_uv, dv, axis=0).astype(np.float32)
    grad_mag = np.hypot(dz_du, dz_dv)
    lap_cell = cv2.Laplacian(z_uv, cv2.CV_32F, ksize=3)

    shadow_depth = np.clip((0.72 * sh_med - sh_uv) / max(0.45 * sh_med, 0.08), 0.0, 1.0)
    concave = np.clip(lap_cell / 0.0035, 0.0, 1.0)
    steep = np.clip(grad_mag / 0.85, 0.0, 1.0)
    crease_strength = np.clip(
        shadow_depth * np.maximum(concave, 0.65 * steep) * m_uv * crease_occlusion_strength,
        0.0,
        1.0,
    )
    crease_vis_uv = np.clip(1.0 - 0.75 * crease_strength, 0.25, 1.0).astype(np.float32)

    dz_du_c = np.clip(dz_du, -2.5, 2.5)
    dz_dv_c = np.clip(dz_dv, -2.5, 2.5)
    k_z = 0.70 * arc_length_strength
    accel = 1.0 + 1.4 * crease_strength
    ds_u = du * np.sqrt(1.0 + (k_z * dz_du_c) ** 2) * accel
    ds_v = dv * np.sqrt(1.0 + (k_z * dz_dv_c) ** 2) * accel

    s_u = np.cumsum(ds_u, axis=1)
    u_arc = (s_u - 0.5 * ds_u) / np.maximum(s_u[:, -1:], 1e-6)
    s_v = np.cumsum(ds_v, axis=0)
    v_arc = (s_v - 0.5 * ds_v) / np.maximum(s_v[-1:, :], 1e-6)

    beta = 0.015 * arc_length_strength
    u_arc = (u_arc - beta * dz_du_c * m_uv).astype(np.float32)
    v_arc = (v_arc - beta * dz_dv_c * m_uv).astype(np.float32)

    q_mx = (u_px * float(n) - 0.5).astype(np.float32)
    q_my = (v_px * float(n) - 0.5).astype(np.float32)
    u_warp = cv2.remap(u_arc, q_mx, q_my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    v_warp = cv2.remap(v_arc, q_mx, q_my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    crease_px = cv2.remap(
        crease_vis_uv, q_mx, q_my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
    )
    height_px = cv2.remap(
        z_uv, q_mx, q_my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0
    )

    u_out = np.where(inside, u_warp, u_px)
    v_out = np.where(inside, v_warp, v_px)
    surface_uv_grid = (np.clip(np.stack((u_out, v_out), axis=-1), -0.05, 1.05) * 2.0 - 1.0).astype(
        np.float32
    )
    crease_visibility = np.where(inside, np.clip(crease_px, 0.25, 1.0), 1.0).astype(np.float32)
    height_field = np.where(inside, height_px, 0.0).astype(np.float32)

    return TorsoSurface(
        height_field=height_field,
        surface_uv_grid=surface_uv_grid,
        crease_visibility=crease_visibility,
        inside_quad=inside,
    )


def estimate_shirt_mtf_sigma(
    rgb_u8: np.ndarray,
    garment_mask: np.ndarray,
    torso_box: tuple[float, float, float, float],
) -> float:
    """Measure optical edge-spread blur sigma in `[0.0, 0.90]` from sharp garment edges."""
    h, w = rgb_u8.shape[:2]
    x1, y1, x2, y2 = torso_box
    bw, bh = max(x2 - x1, 4.0), max(y2 - y1, 4.0)
    rx1 = max(0, int(math.floor(x1 - 0.10 * bw)))
    ry1 = max(0, int(math.floor(y1 - 0.10 * bh)))
    rx2 = min(w, int(math.ceil(x2 + 0.10 * bw)))
    ry2 = min(h, int(math.ceil(y2 + 0.10 * bh)))
    if rx2 - rx1 < 8 or ry2 - ry1 < 8:
        return 0.25

    gray = cv2.cvtColor(rgb_u8[ry1:ry2, rx1:rx2], cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    dx = np.zeros_like(gray)
    dy = np.zeros_like(gray)
    dx[:, :-1] = gray[:, 1:] - gray[:, :-1]
    dy[:-1, :] = gray[1:, :] - gray[:-1, :]
    grad_mag = np.hypot(dx, dy)

    roi_mask = (
        cv2.dilate(
            (garment_mask[ry1:ry2, rx1:rx2] > 0.25).astype(np.uint8),
            np.ones((5, 5), np.uint8),
        )
        > 0
    )
    if int(roi_mask.sum()) < 32:
        roi_mask = np.ones_like(gray, dtype=bool)
    roi_mask[:3, :] = roi_mask[-3:, :] = roi_mask[:, :3] = roi_mask[:, -3:] = False

    cand_vals = grad_mag[roi_mask]
    if cand_vals.size < 16:
        return 0.25
    thresh = max(float(np.percentile(cand_vals, 90)), 0.04)
    ey, ex = np.nonzero(roi_mask & (grad_mag >= thresh))
    if len(ex) < 8:
        return 0.25
    if len(ex) > 8192:
        step = len(ex) // 8192
        ey, ex = ey[::step], ex[::step]

    g_sel = grad_mag[ey, ex]
    nx = (dx[ey, ex] / g_sel).astype(np.float32)
    ny = (dy[ey, ex] / g_sel).astype(np.float32)
    ts = np.arange(-3, 4, dtype=np.float32)[None, :]
    sx = (ex[:, None].astype(np.float32) + nx[:, None] * ts).astype(np.float32)
    sy = (ey[:, None].astype(np.float32) + ny[:, None] * ts).astype(np.float32)
    prof = cv2.remap(gray, sx, sy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

    amp = prof.max(axis=1) - prof.min(axis=1)
    max_step = np.abs(np.diff(prof, axis=1)).max(axis=1)
    good = (amp > 0.06) & (max_step > 1e-4)
    if not good.any():
        return 0.25

    edge_widths = amp[good] / (max_step[good] * math.sqrt(2.0 * math.pi))
    return float(np.clip(np.percentile(edge_widths, 25), 0.0, 0.90))


def synthetic_torso_depth(quad_xy: np.ndarray, img_h: int, img_w: int) -> np.ndarray:
    """Smooth cylindrical torso fallback depth in meters when cached depth `.npy` is absent."""
    u_px, _, inside, _, _ = _quad_uv_maps(quad_xy, img_h, img_w)
    bulge = 0.08 * np.sin(np.pi * np.clip(u_px, 0.0, 1.0))
    return np.where(inside, 2.0 - bulge, 2.0).astype(np.float32)


def score_shirt_wrinkles(
    rgb_u8: np.ndarray,
    quad_xy: np.ndarray,
    person_mask: np.ndarray | None = None,
) -> float:
    """Score genuine 3D garment fold relief while down-weighting busy color patterns."""
    h, w = rgb_u8.shape[:2]
    mask = np.zeros((h, w), dtype=np.float32)
    cv2.fillPoly(mask, [np.round(np.asarray(quad_xy, dtype=np.float32)).astype(np.int32)], 1.0)
    if person_mask is not None:
        mask = mask * np.clip(person_mask, 0.0, 1.0)
    valid = mask > 0.35
    if int(valid.sum()) < 64:
        return 0.0

    intrinsic = decompose_shirt_intrinsic(rgb_u8, mask, remove_logo=True)
    log_sh = np.log(np.clip(intrinsic.shading_lin, 0.08, 2.4))
    band = cv2.GaussianBlur(log_sh, (0, 0), 2.0) - cv2.GaussianBlur(log_sh, (0, 0), 20.0)
    fold_energy = float(np.std(band[valid]))

    lab = cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2LAB).astype(np.float32) / 255.0
    chroma_std = float(np.std(lab[valid, 1]) + np.std(lab[valid, 2]))
    return max(0.0, fold_energy - 0.65 * chroma_std)


def load_garment_mask(
    image_id: int,
    orig_h: int,
    orig_w: int,
    person_m: np.ndarray,
    limb_m: np.ndarray,
    parsing_cache_dir: Path,
) -> np.ndarray:
    """Load cached human-parsing upper-clothes mask or fall back to eroded person-minus-limb."""
    mask_path = parsing_cache_dir / f"coco_{image_id}.png"
    if mask_path.is_file():
        raw = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
        if raw is not None:
            if raw.shape != (orig_h, orig_w):
                raw = cv2.resize(raw, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)
            return (raw.astype(np.float32) / 255.0).clip(0.0, 1.0)
    fallback = (np.clip(person_m * (1.0 - limb_m), 0.0, 1.0) > 0.5).astype(np.uint8)
    return cv2.erode(fallback, np.ones((3, 3), np.uint8), iterations=1).astype(np.float32)


def load_fni_depth(
    image_id: int, quad: np.ndarray, orig_h: int, orig_w: int, depth_cache_dir: Path
) -> np.ndarray:
    """Load cached metric depth `.npy` or synthesize smooth cylindrical torso depth."""
    depth_path = depth_cache_dir / f"coco_{image_id}.npy"
    if depth_path.is_file():
        depth_m = np.load(depth_path).astype(np.float32)
        if depth_m.shape == (orig_h, orig_w):
            return depth_m
        return cv2.resize(depth_m, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)
    return synthetic_torso_depth(quad, orig_h, orig_w)
