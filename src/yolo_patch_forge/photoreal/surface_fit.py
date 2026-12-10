"""High-fidelity per-photo SH lighting, differentiable SFS cloth surface, and sha256 cache."""

from __future__ import annotations

import hashlib
import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from yolo_patch_forge.photoreal import depth_model as dm
from yolo_patch_forge.photoreal import photo_analysis as pa
from yolo_patch_forge.photoreal import shirt_surface as ss
from yolo_patch_forge.sim3d.meshes import compute_vertex_normals

if TYPE_CHECKING:
    from yolo_patch_forge.photoreal.coco_photos import FniPhotoRecord

DEFAULT_SURFACE_CACHE_DIR = Path("runs/photoreal/surface_cache")
DEFAULT_PARSING_CACHE_DIR = Path("runs/photoreal/parsing_cache/masks")
_CACHE_VERSION = "v5_sfs_sh_v1"
_SFS_GRID_N = 160
_LUMA = np.array((0.2126, 0.7152, 0.0722), dtype=np.float32)
_SH_REG = np.array((1e-4, 0.015, 0.015, 0.015, 0.06, 0.06, 0.06, 0.06, 0.06), dtype=np.float64)
_KEYS_A = (
    "surface_uv_grid",
    "crease_visibility",
    "shading_rgb",
    "albedo_rgb",
    "specular_rgb",
    "weave_hp",
)
_KEYS_B = ("sh_coeffs",)
_S_KEYS = ("shirt_albedo_luma", "shirt_mtf_sigma", "wrinkle_score")


@dataclass(frozen=True)
class FittedShirtSurface:
    """Cached physical shirt geometry, Order-2 RGB SH lighting, and intrinsic layers."""

    surface_uv_grid: np.ndarray  # (H, W, 2) float32 in [-1, 1]
    crease_visibility: np.ndarray  # (H, W) float32 in [0.20, 1.0]
    shading_rgb: np.ndarray  # (H, W, 3) float32 linear irradiance
    albedo_rgb: np.ndarray  # (H, W, 3) float32 in [0.005, 0.98]
    specular_rgb: np.ndarray  # (H, W, 3) float32 in [0.0, 0.5]
    weave_hp: np.ndarray  # (H, W) float32 in [0.82, 1.18]
    sh_coeffs: np.ndarray  # (9, 3) float32
    shirt_albedo_luma: float
    shirt_mtf_sigma: float
    wrinkle_score: float
    used_mitsuba: bool


def compute_image_sha256(rgb_u8: np.ndarray, image_path: Path | None = None) -> str:
    """Compute SHA-256 hex digest of source photo bytes or raw RGB array bytes."""
    if image_path is not None and image_path.is_file():
        return hashlib.sha256(image_path.read_bytes()).hexdigest()
    return hashlib.sha256(np.ascontiguousarray(rgb_u8).tobytes()).hexdigest()


def surface_cache_path(
    image_sha256: str, quad_xy: np.ndarray, cache_dir: Path = DEFAULT_SURFACE_CACHE_DIR
) -> Path:
    """Return cache `.pt` file path keyed by image sha256 prefix and torso quad hash."""
    q_b = np.round(np.asarray(quad_xy, np.float32).reshape(4, 2), 2).tobytes()
    return Path(cache_dir) / f"{image_sha256[:24]}_{hashlib.sha256(q_b).hexdigest()[:8]}.pt"


def _sh_basis_np(normals_hw3: np.ndarray) -> np.ndarray:
    arr = np.asarray(normals_hw3, dtype=np.float32)
    n_len = np.maximum(np.linalg.norm(arr, axis=-1, keepdims=True), 1e-6)
    n = np.where(n_len > 1e-5, arr / n_len, np.array([0.0, 0.0, 1.0], dtype=np.float32))
    x, y, z = n[..., 0], n[..., 1], n[..., 2]
    b0, c1, c2, c3, c4 = np.full_like(x, 0.282095), 0.488603, 1.092548, 0.315392, 0.546274
    out = np.empty((*x.shape, 9), dtype=np.float32)
    out[..., 0], out[..., 1], out[..., 2], out[..., 3] = b0, c1 * y, c1 * z, c1 * x
    out[..., 4], out[..., 5], out[..., 6] = c2 * x * y, c2 * y * z, c3 * (3.0 * z * z - 1.0)
    out[..., 7], out[..., 8] = c2 * x * z, c4 * (x * x - y * y)
    return out


def fit_sh_lighting_rgb(
    normals_hw3: np.ndarray,
    rgb_lin_hw3: np.ndarray,
    mask_hw: np.ndarray,
    skin_mask_hw: np.ndarray | None = None,
) -> np.ndarray:
    """Fit Tikhonov-regularized Order-2 RGB Spherical Harmonics `(9, 3)` irradiance coeffs."""
    w_g = np.clip(np.asarray(mask_hw, dtype=np.float32), 0.0, 1.0)
    if skin_mask_hw is not None:
        w_s = np.clip(np.asarray(skin_mask_hw, dtype=np.float32), 0.0, 1.0) * (1.0 - w_g)
        weights = np.maximum(w_g, 0.20 * w_s)
    else:
        weights = w_g

    valid = weights > 0.05
    if int(valid.sum()) < 16:
        out = np.zeros((9, 3), dtype=np.float32)
        out[0] = 1.7724539
        return out

    w_sqrt = np.sqrt(weights[valid])[:, None]
    yw = (_sh_basis_np(normals_hw3)[valid] * w_sqrt).astype(np.float64)
    ew = (np.asarray(rgb_lin_hw3, dtype=np.float32)[valid] * w_sqrt).astype(np.float64)
    gram = yw.T @ yw + np.diag(_SH_REG * max(float(weights[valid].sum()), 1.0))
    try:
        return np.linalg.solve(gram, yw.T @ ew).astype(np.float32)
    except np.linalg.LinAlgError:
        return np.linalg.lstsq(gram, yw.T @ ew, rcond=None)[0].astype(np.float32)


def eval_sh_rgb(normals_hw3: np.ndarray, sh_coeffs: np.ndarray) -> np.ndarray:
    """Evaluate Order-2 RGB Spherical Harmonics irradiance clamped `>= 0.02`."""
    c = np.asarray(sh_coeffs, dtype=np.float32).reshape(9, 3)
    return np.maximum(_sh_basis_np(normals_hw3) @ c, 0.02).astype(np.float32)


def _normals_h(z_uv: np.ndarray) -> np.ndarray:
    d = 1.0 / float(max(z_uv.shape[0], 1))
    dz_du, dz_dv = np.gradient(z_uv, d, axis=1), np.gradient(z_uv, d, axis=0)
    raw = np.stack((-dz_du, -dz_dv, np.ones_like(dz_du)), axis=-1).astype(np.float32)
    return (raw / np.maximum(np.linalg.norm(raw, axis=-1, keepdims=True), 1e-6)).astype(np.float32)


def _to_luma(arr: np.ndarray) -> np.ndarray:
    if arr.ndim != 3:
        return arr.astype(np.float32)
    return (_LUMA[0] * arr[..., 0] + _LUMA[1] * arr[..., 1] + _LUMA[2] * arr[..., 2]).astype(
        np.float32
    )


def _remap(
    arr: np.ndarray, mx: np.ndarray, my: np.ndarray, const: float | None = None
) -> np.ndarray:
    mode = cv2.BORDER_CONSTANT if const is not None else cv2.BORDER_REPLICATE
    return cv2.remap(arr, mx, my, cv2.INTER_LINEAR, borderMode=mode, borderValue=const or 0.0)


def fit_cloth_height_field_sfs(
    z_init_uv: np.ndarray,
    sh_obs_uv: np.ndarray,
    mask_uv: np.ndarray,
    sh_coeffs: np.ndarray,
    *,
    steps: int = 100,
    lr: float = 0.012,
    device: str = "cuda",
) -> tuple[np.ndarray, np.ndarray]:
    """Optimize a cloth height field `Z` via differentiable SH Shape-from-Shading."""
    z0 = np.asarray(z_init_uv, dtype=np.float32)
    obs_luma = _to_luma(np.asarray(sh_obs_uv, dtype=np.float32))
    mask_np = np.clip(np.asarray(mask_uv, dtype=np.float32), 0.0, 1.0)
    if int((mask_np > 0.25).sum()) < 16 or steps <= 0:
        return z0.copy(), np.ones_like(z0, dtype=np.float32)

    use_gpu = str(device).startswith("cuda") and torch.cuda.is_available()
    dev = torch.device("cuda" if use_gpu else "cpu")
    z_init_t = torch.from_numpy(z0).to(dev)
    z = z_init_t.clone().detach().requires_grad_(True)
    mask_t = torch.from_numpy(mask_np).to(dev)
    w_sum = mask_t.sum().clamp_min(1.0)
    obs_t = torch.from_numpy(obs_luma).to(dev)
    obs_norm = obs_t / ((obs_t * mask_t).sum() / w_sum).clamp_min(1e-4)
    sh_t = torch.from_numpy(np.asarray(sh_coeffs, dtype=np.float32).reshape(9, 3)).to(dev)
    du, dv = 1.0 / float(max(z0.shape[1], 1)), 1.0 / float(max(z0.shape[0], 1))
    lap_k = torch.tensor([[[[0.0, 1.0, 0.0], [1.0, -4.0, 1.0], [0.0, 1.0, 0.0]]]], device=dev)
    opt = torch.optim.Adam([z], lr=lr)

    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        zp = F.pad(z.unsqueeze(0).unsqueeze(0), (1, 1, 1, 1), mode="replicate")
        dz_du = (zp[0, 0, 1:-1, 2:] - zp[0, 0, 1:-1, :-2]) / (2.0 * du)
        dz_dv = (zp[0, 0, 2:, 1:-1] - zp[0, 0, :-2, 1:-1]) / (2.0 * dv)
        n_raw = torch.stack((-dz_du, -dz_dv, torch.ones_like(dz_du)), dim=-1)
        n = n_raw / torch.linalg.norm(n_raw, dim=-1, keepdim=True).clamp_min(1e-6)
        nx, ny, nz = n[..., 0], n[..., 1], n[..., 2]
        b = torch.empty((*nx.shape, 9), device=dev, dtype=torch.float32)
        b[..., 0], b[..., 1], b[..., 2] = 0.282095, 0.488603 * ny, 0.488603 * nz
        b[..., 3], b[..., 4], b[..., 5] = 0.488603 * nx, 1.092548 * nx * ny, 1.092548 * ny * nz
        b[..., 6], b[..., 7] = 0.315392 * (3.0 * nz * nz - 1.0), 1.092548 * nx * nz
        b[..., 8] = 0.546274 * (nx * nx - ny * ny)
        lap = F.conv2d(zp, lap_k)[0, 0]
        cao = (1.0 - 75.0 * F.relu(lap)).clamp(0.25, 1.0)
        e_rgb = torch.clamp(b @ sh_t, min=0.02)
        e_pred = (0.2126 * e_rgb[..., 0] + 0.7152 * e_rgb[..., 1] + 0.0722 * e_rgb[..., 2]) * cao
        e_norm = e_pred / ((e_pred * mask_t).sum() / w_sum).clamp_min(1e-4)
        l_photo = ((e_norm - obs_norm).pow(2) * mask_t).sum() / w_sum
        l_depth = 0.35 * ((z - z_init_t).pow(2) * mask_t).sum() / w_sum
        (l_photo + l_depth + 0.06 * (lap * 20.0).pow(2).mean()).backward()
        opt.step()
        with torch.no_grad():
            z.clamp_(-1.0, 1.0)

    with torch.no_grad():
        zp = F.pad(z.unsqueeze(0).unsqueeze(0), (1, 1, 1, 1), mode="replicate")
        cao = (1.0 - 75.0 * F.relu(F.conv2d(zp, lap_k)[0, 0])).clamp(0.25, 1.0)
    z_np, c_np = z.detach().cpu().numpy(), cao.detach().cpu().numpy()
    return z_np.astype(np.float32), c_np.astype(np.float32)


def compute_geodesic_uv_and_creases(
    z_uv: np.ndarray,
    sh_obs_uv: np.ndarray,
    mask_uv: np.ndarray,
    quad_xy: np.ndarray,
    img_h: int,
    img_w: int,
    *,
    arc_length_strength: float = 1.0,
    crease_occlusion_strength: float = 0.75,
) -> tuple[np.ndarray, np.ndarray]:
    """Integrate arc-length geodesic UVs with crease skip and tangential relaxation."""
    n = z_uv.shape[0]
    d = 1.0 / float(max(n, 1))
    sh_luma = _to_luma(np.asarray(sh_obs_uv, dtype=np.float32))
    m_uv = np.clip(np.asarray(mask_uv, dtype=np.float32), 0.0, 1.0)
    valid = m_uv > 0.35
    sh_med = float(np.median(sh_luma[valid])) if valid.any() else 1.0

    dz_du = np.clip(np.gradient(z_uv, d, axis=1), -2.5, 2.5).astype(np.float32)
    dz_dv = np.clip(np.gradient(z_uv, d, axis=0), -2.5, 2.5).astype(np.float32)
    lap = cv2.Laplacian(z_uv.astype(np.float32), cv2.CV_32F, ksize=3)

    shadow = np.clip((0.74 * sh_med - sh_luma) / max(0.45 * sh_med, 0.08), 0.0, 1.0)
    steep = 0.65 * np.clip(np.hypot(dz_du, dz_dv) / 0.85, 0.0, 1.0)
    c_raw = shadow * np.maximum(np.clip(lap / 0.0032, 0.0, 1.0), steep)
    c_str = np.clip(c_raw * m_uv * crease_occlusion_strength, 0.0, 1.0)
    c_vis_uv = np.clip(1.0 - 0.78 * c_str, 0.22, 1.0).astype(np.float32)

    k_z, accel = 0.72 * arc_length_strength, 1.0 + 1.5 * c_str
    ds_u = d * np.sqrt(1.0 + (k_z * dz_du) ** 2) * accel
    ds_v = d * np.sqrt(1.0 + (k_z * dz_dv) ** 2) * accel
    s_u, s_v = np.cumsum(ds_u, axis=1), np.cumsum(ds_v, axis=0)
    u_arc = ((s_u - 0.5 * ds_u) / np.maximum(s_u[:, -1:], 1e-6)).astype(np.float32)
    v_arc = ((s_v - 0.5 * ds_v) / np.maximum(s_v[-1:, :], 1e-6)).astype(np.float32)
    for _ in range(2):
        up, vp = np.pad(u_arc, ((1, 1), (0, 0)), "edge"), np.pad(v_arc, ((0, 0), (1, 1)), "edge")
        u_arc = (0.22 * up[:-2] + 0.56 * up[1:-1] + 0.22 * up[2:]).astype(np.float32)
        v_arc = (0.22 * vp[:, :-2] + 0.56 * vp[:, 1:-1] + 0.22 * vp[:, 2:]).astype(np.float32)

    beta = 0.015 * arc_length_strength
    u_arc = (u_arc - beta * dz_du * m_uv).astype(np.float32)
    v_arc = (v_arc - beta * dz_dv * m_uv).astype(np.float32)
    u_px, v_px, inside, _, _ = ss._quad_uv_maps(quad_xy, img_h, img_w)
    mx, my = (u_px * n - 0.5).astype(np.float32), (v_px * n - 0.5).astype(np.float32)
    u_w, v_w, c_w = _remap(u_arc, mx, my), _remap(v_arc, mx, my), _remap(c_vis_uv, mx, my)
    uv_x = np.where(inside, u_w, u_px)
    uv_y = np.where(inside, v_w, v_px)
    uv_grid = np.clip(np.stack((uv_x, uv_y), axis=-1) * 2.0 - 1.0, -1.0, 1.0).astype(np.float32)
    return uv_grid, np.where(inside, np.clip(c_w, 0.20, 1.0), 1.0).astype(np.float32)


def render_fitted_cloth_mitsuba(
    z_uv: np.ndarray, sh_coeffs: np.ndarray, *, spp: int = 256
) -> np.ndarray | None:
    """Path-trace white-albedo cloth interreflection under SH envmap via Mitsuba 3."""
    try:
        import mitsuba as mi
    except ImportError:
        return None
    vs = set(mi.variants())
    has_gpu = "cuda_ad_rgb" in vs and torch.cuda.is_available()
    variant = "cuda_ad_rgb" if has_gpu else ("llvm_ad_rgb" if "llvm_ad_rgb" in vs else None)
    if variant is None:
        return None
    mi.set_variant(variant)

    n = z_uv.shape[0]
    lin = np.linspace(0.0, 1.0, n, dtype=np.float32)
    us, vs_g = np.meshgrid(lin, lin)
    verts = np.stack((us - 0.5, 0.5 - vs_g, z_uv.astype(np.float32)), axis=-1).reshape(-1, 3)
    j, i = np.meshgrid(np.arange(n - 1), np.arange(n - 1), indexing="ij")
    tl, bl = (j * n + i).ravel(), (j * n + i).ravel() + n
    tris = (np.stack((tl, bl, tl + 1), 1), np.stack((tl + 1, bl, bl + 1), 1))
    faces = np.concatenate(tris, axis=0).astype(np.uint32)
    normals = compute_vertex_normals(verts, faces)

    ua = (np.arange(128, dtype=np.float32) + 0.5) / 128.0
    va = (np.arange(64, dtype=np.float32) + 0.5) / 64.0
    phi, theta = np.meshgrid(2.0 * math.pi * ua, math.pi * va)
    s_th = np.sin(theta)
    dirs = np.stack((s_th * np.sin(phi), -np.cos(theta), -s_th * np.cos(phi)), axis=-1)
    rad_s = np.array([1.0, 1.5, 1.5, 1.5, 4.0, 4.0, 4.0, 4.0, 4.0], dtype=np.float32)[:, None]
    rad = np.asarray(sh_coeffs, dtype=np.float32).reshape(9, 3) * rad_s
    env_bmp = np.maximum(_sh_basis_np(dirs.astype(np.float32)) @ rad, 0.0).astype(np.float32)

    props = mi.Properties()
    w_d = {"type": "diffuse", "reflectance": {"type": "rgb", "value": [1.0, 1.0, 1.0]}}
    props["bsdf"] = mi.load_dict({"type": "twosided", "bsdf": w_d})
    mesh = mi.Mesh("cloth", len(verts), len(faces), props, has_vertex_normals=True)
    mp = mi.traverse(mesh)
    mp["faces"], mp["vertex_positions"], mp["vertex_normals"] = (
        mi.UInt32(faces.ravel()),
        mi.Float(verts.ravel()),
        mi.Float(normals.ravel()),
    )
    mp.update()

    to_w = mi.ScalarTransform4f.look_at([0, 0, 2], [0, 0, 0], [0, 1, 0])
    to_w = to_w @ mi.ScalarTransform4f.scale([0.5, 0.5, 1.0])
    integ = {"type": "aov", "aovs": "albedo:albedo, normals:sh_normal"}
    integ["integrator"] = {"type": "path", "max_depth": 4}
    film = {"type": "hdrfilm", "width": n, "height": n, "pixel_format": "rgb"}
    sensor = {"type": "orthographic", "to_world": to_w, "film": film}
    env = {"type": "envmap", "bitmap": mi.Bitmap(env_bmp)}
    s_dict = {"type": "scene", "integrator": integ, "sensor": sensor, "cloth": mesh, "env": env}
    scene = mi.load_dict(s_dict, optimize=False)
    mi.render(scene, spp=spp, seed=mi.UInt32(77))
    bmp = scene.sensors()[0].film().bitmap()
    if variant.startswith("cuda") and hasattr(mi, "OptixDenoiser"):
        dm_n = mi.OptixDenoiser(mi.ScalarVector2u(n, n), albedo=True, normals=True, temporal=False)
        to_s = scene.sensors()[0].world_transform().inverse()
        raw = np.asarray(dm_n(bmp, albedo_ch="albedo", normals_ch="normals", to_sensor=to_s))
        del dm_n
    else:
        raw = np.asarray(dict(bmp.split())["<root>"])
    del scene, mesh
    return np.clip(raw.astype(np.float32)[:, :, :3].copy(), 0.0, None)


def _resize_map(arr: np.ndarray, h: int, w: int) -> np.ndarray:
    if arr.shape[0] == h and arr.shape[1] == w:
        return arr
    interp = cv2.INTER_AREA if arr.shape[0] > h else cv2.INTER_LINEAR
    return cv2.resize(arr, (w, h), interpolation=interp).astype(np.float32)


def _save_cache(cache_path: Path, surface: FittedShirtSurface) -> None:
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = cache_path.with_suffix(".pt.tmp")
    payload: dict[str, object] = {"version": _CACHE_VERSION, "used_mitsuba": surface.used_mitsuba}
    for k in _KEYS_A + _KEYS_B:
        payload[k] = torch.from_numpy(getattr(surface, k)).to(torch.float16)
    for k in _S_KEYS:
        payload[k] = float(getattr(surface, k))
    torch.save(payload, tmp)
    tmp.replace(cache_path)


def _load_cache(cache_path: Path, img_h: int, img_w: int) -> FittedShirtSurface | None:
    try:
        raw = torch.load(cache_path, map_location="cpu", weights_only=True)
    except (OSError, RuntimeError, ValueError):
        return None
    if not isinstance(raw, dict) or raw.get("version") != _CACHE_VERSION:
        return None
    uv = raw.get("surface_uv_grid")
    if not isinstance(uv, torch.Tensor) or uv.ndim != 3 or uv.shape[2] != 2:
        return None
    arrs = [_resize_map(raw[k].float().numpy(), img_h, img_w) for k in _KEYS_A] + [
        raw[k].float().numpy() for k in _KEYS_B
    ]
    scalars = [float(raw[k]) for k in _S_KEYS]
    return FittedShirtSurface(*arrs, *scalars, bool(raw["used_mitsuba"]))


def fit_or_load_shirt_surface(
    rgb_u8: np.ndarray,
    garment_mask: np.ndarray,
    quad_xy: np.ndarray,
    lighting: pa.PhotoLightingStats,
    depth_m: np.ndarray | None,
    *,
    image_sha256: str | None = None,
    cache_dir: Path = DEFAULT_SURFACE_CACHE_DIR,
    device: str = "cpu",
    sfs_steps: int = 80,
    use_mitsuba: bool = False,
    force: bool = False,
) -> FittedShirtSurface:
    """Load cached fitted shirt surface or run Order-2 SH + SFS precompute and save to disk."""
    img_h, img_w = rgb_u8.shape[:2]
    sha = image_sha256 or compute_image_sha256(rgb_u8)
    c_path = surface_cache_path(sha, quad_xy, cache_dir)
    if not force and c_path.is_file():
        cached = _load_cache(c_path, img_h, img_w)
        if cached is not None:
            return cached

    sc = min(1.0, 1024.0 / max(img_h, img_w))
    wh, ww = max(1, round(img_h * sc)), max(1, round(img_w * sc))
    w_rgb = cv2.resize(rgb_u8, (ww, wh), interpolation=cv2.INTER_AREA) if sc < 1.0 else rgb_u8
    w_gm = _resize_map(np.asarray(garment_mask, np.float32), wh, ww)
    w_dep = _resize_map(np.asarray(depth_m, np.float32), wh, ww) if depth_m is not None else None
    qf = np.asarray(quad_xy, dtype=np.float32).reshape(4, 2) * sc
    intr = ss.decompose_shirt_intrinsic(w_rgb, w_gm, remove_logo=True)
    q0, q1 = qf.min(axis=0), qf.max(axis=0)
    tbox = (float(q0[0]), float(q0[1]), float(q1[0]), float(q1[1]))
    mtf_sig = ss.estimate_shirt_mtf_sigma(w_rgb, w_gm, tbox)

    n = _SFS_GRID_N
    u_px, v_px, inside, h_uv2px, h_px2uv = ss._quad_uv_maps(qf, wh, ww)
    g = (np.arange(n, dtype=np.float32) + 0.5) / n
    vg, ug = np.meshgrid(g, g, indexing="ij")
    pts = np.stack((ug, vg, np.ones_like(ug)), axis=-1) @ h_uv2px.T
    px = pts[..., :2] / np.where(np.abs(pts[..., 2:3]) > 1e-6, pts[..., 2:3], 1e-6)
    mx, my = (px[..., 0] - 0.5).astype(np.float32), (px[..., 1] - 0.5).astype(np.float32)

    m_uv = np.clip(_remap(w_gm, mx, my, const=0.0), 0.0, 1.0)
    sh_uv = np.clip(_remap(intr.shading_lin, mx, my), 0.08, 2.4)
    rgb_lin = pa.srgb_np_to_linear(w_rgb.astype(np.float32) / 255.0)
    diff = np.maximum(rgb_lin - intr.specular_rgb, 0.0)
    irrad = np.clip(diff / np.maximum(intr.albedo_rgb, 0.05), 0.04, 2.5)
    l_rgb = np.array(lighting.light_rgb, dtype=np.float32).reshape(1, 1, 3)
    photo_sh = (intr.shading_lin[..., None] * l_rgb * lighting.exposure_scale).astype(np.float32)
    obs_uv = _remap(irrad, mx, my)

    rep, valid_uv, blur = cv2.BORDER_REPLICATE, m_uv > 0.35, cv2.GaussianBlur
    sh_c0 = np.where(valid_uv, sh_uv, float(np.median(sh_uv[valid_uv])) if valid_uv.any() else 1.0)
    z_d = np.zeros((n, n), dtype=np.float32)
    if w_dep is not None and w_dep.shape == (wh, ww) and valid_uv.sum() >= 16:
        d_uv = _remap(w_dep, mx, my)
        h_c = np.clip(-d_uv - float(np.median(-d_uv[valid_uv])), -0.18, 0.18)
        z_d = blur(np.clip((h_c / 0.40) * m_uv, -0.45, 0.45), (0, 0), 2.0, borderType=rep)
    lsh = np.log(np.clip(sh_c0, 0.08, 2.4))
    band = (blur(lsh, (0, 0), 0.8, borderType=rep) - blur(lsh, (0, 0), 10.0, borderType=rep)) * m_uv
    lv = h_px2uv[:2, :2].astype(np.float32) @ np.array(lighting.light_dir_xy, dtype=np.float32)
    ln = float(np.hypot(lv[0], lv[1]))
    l_uv = (float(lv[0]) / ln, float(lv[1]) / ln) if ln > 1e-4 else (-0.25, -0.75)
    z_init = np.clip(z_d + (ss._poisson_sfs_height(band, l_uv) + 0.035 * band) * m_uv, -1.0, 1.0)

    sh_c = fit_sh_lighting_rgb(_normals_h(z_init), obs_uv, m_uv)
    z_fit, cav_ao = fit_cloth_height_field_sfs(
        z_init, sh_uv, m_uv, sh_c, steps=sfs_steps, device=device
    )
    sh_c = fit_sh_lighting_rgb(_normals_h(z_fit), obs_uv, m_uv)
    uv_grid, crease_vis = compute_geodesic_uv_and_creases(z_fit, sh_uv, m_uv, qf, wh, ww)

    sh_eval = eval_sh_rgb(_normals_h(z_fit), sh_c) * cav_ao[..., None]
    mi_uv = render_fitted_cloth_mitsuba(z_fit, sh_c, spp=256) if use_mitsuba else None
    if mi_uv is not None:
        sh_eval = (0.55 * mi_uv + 0.45 * sh_eval).astype(np.float32)
    valid_px = w_gm > 0.35
    alb_m = np.median(intr.albedo_rgb[valid_px], axis=0) if valid_px.any() else np.full(3, 0.45)
    sh_eval = sh_eval + 0.06 * (1.0 - cav_ao[..., None]) * np.maximum(alb_m, 0.15).reshape(1, 1, 3)

    q_mx, q_my = (u_px * n - 0.5).astype(np.float32), (v_px * n - 0.5).astype(np.float32)
    sh_fit = _remap(sh_eval, q_mx, q_my)
    in_v = inside & valid_px
    if in_v.any():
        sh_fit *= float(np.median(photo_sh[in_v])) / max(float(np.median(sh_fit[in_v])), 1e-4)
    sh_mix = np.clip(0.60 * photo_sh + 0.40 * sh_fit, 0.02, 2.4)
    shading_rgb = np.where(inside[..., None], sh_mix, photo_sh).astype(np.float32)

    s_args = (uv_grid, crease_vis, shading_rgb, intr.albedo_rgb, intr.specular_rgb, intr.weave_hp)
    meta = (sh_c, intr.shirt_albedo_luma, mtf_sig, intr.wrinkle_score, mi_uv is not None)
    surface = FittedShirtSurface(*s_args, *meta)
    _save_cache(c_path, surface)
    if sc < 1.0:
        return FittedShirtSurface(*(_resize_map(a, img_h, img_w) for a in s_args), *meta)
    return surface


def precompute_surface_cache_batch(
    records: Sequence[FniPhotoRecord],
    photo_root: Path,
    cache_dir: Path = DEFAULT_SURFACE_CACHE_DIR,
    *,
    device: str = "cuda",
    sfs_steps: int = 100,
    use_mitsuba: bool = False,
    depth_cache_dir: Path = dm.DEFAULT_DEPTH_CACHE_DIR,
    parsing_cache_dir: Path = DEFAULT_PARSING_CACHE_DIR,
) -> dict[int, Path]:
    """Batch-precompute and sha256-cache fitted shirt surfaces for FNI photo records."""
    outputs: dict[int, Path] = {}
    img_dir = photo_root / "images" if (photo_root / "images").is_dir() else photo_root
    for rec in records:
        img_path = img_dir / rec.file_name
        with Image.open(img_path) as pil_img:
            rgb_u8 = np.asarray(pil_img.convert("RGB"), dtype=np.uint8)
        oh, ow = rgb_u8.shape[:2]
        sha = compute_image_sha256(rgb_u8, img_path)
        quad = np.asarray(rec.torso_quad, dtype=np.float32).reshape(4, 2)
        pm = pa.rasterize_coco_polygons(rec.segmentation, oh, ow)
        kp = np.asarray(rec.keypoints, np.float32).reshape(17, 3)
        lm = pa.build_limb_occlusion_mask(kp, oh, ow, quad)
        q0, q1 = quad.min(axis=0), quad.max(axis=0)
        tbox = (float(q0[0]), float(q0[1]), float(q1[0]), float(q1[1]))
        lighting = pa.estimate_photo_lighting(rgb_u8, tbox, subject_mask=pm)
        gm = ss.load_garment_mask(rec.image_id, oh, ow, pm, lm, parsing_cache_dir)
        dm_arr = ss.load_fni_depth(rec.image_id, quad, oh, ow, depth_cache_dir)
        fit_or_load_shirt_surface(
            rgb_u8, gm, quad, lighting, dm_arr, image_sha256=sha, cache_dir=cache_dir,
            device=device, sfs_steps=sfs_steps, use_mitsuba=use_mitsuba,
        )  # fmt: skip
        outputs[rec.image_id] = surface_cache_path(sha, quad, cache_dir)
    return outputs
