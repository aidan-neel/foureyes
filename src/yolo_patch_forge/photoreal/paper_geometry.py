"""Shared differentiable paper-poster geometry, relighting, and warping."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np
import torch
import torch.nn.functional as F

from yolo_patch_forge.photoreal import compositor_fx as fx
from yolo_patch_forge.photoreal import photo_analysis as pa
from yolo_patch_forge.photoreal.config import DEFAULT_POSTER_SIDE_CM, CompositeConfig
from yolo_patch_forge.photoreal.homography_grid import compute_homography_grid_torch
from yolo_patch_forge.sim3d.isp import luminance

if TYPE_CHECKING:
    from yolo_patch_forge.photoreal.coco_photos import PreparedFniPhoto

BoxXYXY = tuple[float, float, float, float]
PosterGeometry = tuple[float, float, float, float, float]

_WALL_KEYSTONE_DAMPING = 0.78
_WALL_YAW_CLAMP_DEG = 30.0
_WALL_PITCH_CLAMP_DEG = 12.0
_SMALL_BOARD_SIDE_CM = 65.0
_TORSO_ROLL_DAMPING = 0.65
_TORSO_ROLL_CLAMP_DEG = 24.0
_DET_YAW_CLAMP_DEG = 35.0
_DET_PITCH_CLAMP_DEG = 25.0
_DET_ROLL_CLAMP_DEG = 25.0


def _uniform(lo: float, hi: float, rng: torch.Generator | None) -> float:
    return fx.sample_uniform_scalar(lo, hi, rng)


def draw_board_side_cm(
    side_cm_range: tuple[float, float] | None,
    fixed_side_cm: float,
    rng: torch.Generator | None,
) -> float:
    """Draw one printed board side log-uniformly in `side_cm_range`, else keep the fixed side."""
    if side_cm_range is None:
        return fixed_side_cm
    lo, hi = side_cm_range
    unit = _uniform(0.0, 1.0, rng)

    return float(math.exp(math.log(lo) + unit * math.log(hi / lo)))


def wall_plane_yaw_pitch_deg(
    plane_abc: tuple[float, float, float],
    wall_depth_m: float,
    img_h: int,
    img_w: int,
    focal_px: float,
) -> tuple[float, float]:
    """Yaw and pitch in degrees of a fitted wall plane, as poster keystone angles.

    `depth_surface` fits `z(x_n, y_n) = a * x_n + b * y_n + c` over normalized image
    coordinates, so `a / img_w` is depth per pixel. Scaling it by `focal / depth` makes it
    the dimensionless camera-space slope the poster quad has to follow. A wall that recedes
    toward larger image x (`a > 0`) needs a negative yaw: `_rotation_matrix` then pushes the
    right-hand corners to larger camera `z`, so they project slightly smaller and farther.

    Monocular depth on a flat textured wall (painted arches, a headboard) reads tens of degrees
    of false tilt, so both angles are damped and clamped before they reach the quad. Real angled
    walls still keystone; noisy flat walls no longer over-warp.
    """
    a, b, _ = plane_abc
    depth = max(float(wall_depth_m), 0.5)
    scale = float(focal_px) / depth
    dz_dx = (float(a) / max(img_w, 1)) * scale
    dz_dy = (float(b) / max(img_h, 1)) * scale
    yaw_deg = float(np.clip(-math.degrees(dz_dx), -_WALL_YAW_CLAMP_DEG, _WALL_YAW_CLAMP_DEG))
    pitch_deg = float(np.clip(math.degrees(dz_dy), -_WALL_PITCH_CLAMP_DEG, _WALL_PITCH_CLAMP_DEG))

    return _WALL_KEYSTONE_DAMPING * yaw_deg, _WALL_KEYSTONE_DAMPING * pitch_deg


def _rotation_matrix(yaw_deg: float, pitch_deg: float, roll_deg: float) -> np.ndarray:
    cy, sy = math.cos(math.radians(yaw_deg)), math.sin(math.radians(yaw_deg))
    cp, sp = math.cos(math.radians(pitch_deg)), math.sin(math.radians(pitch_deg))
    cr, sr = math.cos(math.radians(roll_deg)), math.sin(math.radians(roll_deg))
    ry = np.array(((cy, 0.0, sy), (0.0, 1.0, 0.0), (-sy, 0.0, cy)), np.float32)
    rx = np.array(((1.0, 0.0, 0.0), (0.0, cp, -sp), (0.0, sp, cp)), np.float32)
    rz = np.array(((cr, -sr, 0.0), (sr, cr, 0.0), (0.0, 0.0, 1.0)), np.float32)

    return (rz @ rx @ ry).astype(np.float32)


def _project_poster_quad(
    center_x: float,
    center_y: float,
    side_px: float,
    img_hw: tuple[int, int],
    focal_px: float,
    yaw_pitch_roll: tuple[float, float, float],
) -> tuple[np.ndarray, np.ndarray]:
    img_h, img_w = img_hw
    rot = _rotation_matrix(*yaw_pitch_roll)
    half = 0.5 * side_px
    corners = np.array(
        ((-half, -half, 0.0), (half, -half, 0.0), (half, half, 0.0), (-half, half, 0.0)),
        dtype=np.float32,
    )
    camera = corners @ rot.T + np.array(
        (center_x - 0.5 * img_w, center_y - 0.5 * img_h, focal_px), np.float32
    )
    z = np.maximum(camera[:, 2:3], 8.0)
    quad = np.concatenate(
        (
            focal_px * camera[:, 0:1] / z + 0.5 * img_w,
            focal_px * camera[:, 1:2] / z + 0.5 * img_h,
        ),
        axis=1,
    )

    return quad.astype(np.float32), rot


def _keypoints(photo: PreparedFniPhoto) -> np.ndarray | None:
    if photo.keypoints_lb is None:
        return None

    return np.asarray(photo.keypoints_lb, dtype=np.float32).reshape(17, 3)


def _shoulder_and_head(photo: PreparedFniPhoto) -> tuple[float, float, float, float]:
    x1, y1, x2, y2 = photo.gt_person_box
    box_w, box_h = max(x2 - x1, 8.0), max(y2 - y1, 8.0)
    kp = _keypoints(photo)
    ls_i, rs_i = pa.KP_LEFT_SHOULDER, pa.KP_RIGHT_SHOULDER
    if kp is not None and min(kp[ls_i, 2], kp[rs_i, 2]) > 0.0:
        ls, rs = kp[ls_i, :2], kp[rs_i, :2]
        span = max(float(np.hypot(ls[0] - rs[0], ls[1] - rs[1])), 4.0)
        center_x = 0.5 * float(ls[0] + rs[0])
        shoulder_y = 0.5 * float(ls[1] + rs[1])
    else:
        span = max(0.48 * box_w, 0.16 * box_h, 4.0)
        center_x = 0.5 * (x1 + x2)
        shoulder_y = y1 + 0.19 * box_h

    head_indices = (0, 1, 2, 3, 4)
    head_y = y1 + 0.09 * box_h
    if kp is not None:
        visible = [float(kp[i, 1]) for i in head_indices if kp[i, 2] > 0.0]
        if visible:
            head_y = min(visible)

    return span, center_x, shoulder_y, head_y


def _torso_roll_deg(photo: PreparedFniPhoto) -> float:
    """Damped tilt of the shoulder line, so a leaning person tilts the board with them."""
    kp = _keypoints(photo)
    if kp is None:
        return 0.0
    ls, rs = kp[pa.KP_LEFT_SHOULDER], kp[pa.KP_RIGHT_SHOULDER]
    if min(ls[2], rs[2]) <= 0.0:
        return 0.0
    angle = math.degrees(math.atan2(float(rs[1] - ls[1]), float(rs[0] - ls[0])))
    angle = (angle + 90.0) % 180.0 - 90.0

    return float(
        np.clip(_TORSO_ROLL_DAMPING * angle, -_TORSO_ROLL_CLAMP_DEG, _TORSO_ROLL_CLAMP_DEG)
    )


def _torso_height_px(photo: PreparedFniPhoto, span: float) -> float:
    """Shoulder-to-hip length in pixels, with a shoulder-span fallback for hidden hips."""
    kp = _keypoints(photo)
    torso_kp = (pa.KP_LEFT_SHOULDER, pa.KP_RIGHT_SHOULDER, pa.KP_LEFT_HIP, pa.KP_RIGHT_HIP)
    if kp is not None and min(kp[i, 2] for i in torso_kp) > 0.0:
        sh_y = float(kp[pa.KP_LEFT_SHOULDER, 1] + kp[pa.KP_RIGHT_SHOULDER, 1]) * 0.5
        hip_y = float(kp[pa.KP_LEFT_HIP, 1] + kp[pa.KP_RIGHT_HIP, 1]) * 0.5
        if hip_y > sh_y + 4.0:
            return hip_y - sh_y

    return 1.2 * span


def _body_placement_spread(side_cm: float) -> float:
    """0 for a full 101.6 cm board, 1 for a small board free to sit anywhere on the torso."""
    full_span = DEFAULT_POSTER_SIDE_CM - _SMALL_BOARD_SIDE_CM

    return float(np.clip((DEFAULT_POSTER_SIDE_CM - side_cm) / full_span, 0.0, 1.0))


def compute_handheld_poster_quad(
    photo: PreparedFniPhoto,
    img_h: int,
    img_w: int,
    *,
    side_cm: float = DEFAULT_POSTER_SIDE_CM,
    bow_cm: float = 1.8,
    tilt_deg: float = 8.0,
    cfg: CompositeConfig | None = None,
    rng: torch.Generator | None = None,
) -> tuple[np.ndarray, dict[str, float]]:
    """Compute a physically scaled poster quad starting just below the person's chin."""
    if cfg is not None and not cfg.deterministic:
        side_cm = draw_board_side_cm(cfg.fni_board_side_cm_range, side_cm, rng)
    span, center_x, shoulder_y, head_y = _shoulder_and_head(photo)
    top_y = float(np.clip(max(shoulder_y + 0.04 * span, head_y + 0.42 * span), 0.0, img_h - 8.0))
    focal_px = 0.85 * float(max(img_h, img_w))
    depth_side_px = focal_px * (side_cm / 100.0) / max(float(photo.torso_depth_m), 0.65)
    shoulder_side_px = span * (side_cm / 42.0)
    side_px = 0.58 * depth_side_px + 0.42 * shoulder_side_px
    lo_px = max(12.0, 0.04 * min(img_h, img_w))
    hi_px = 0.96 * img_w
    clamp = "min" if side_px <= lo_px else ("max" if side_px >= hi_px else "none")
    side_px_projected = side_px
    side_px = float(np.clip(side_px, lo_px, hi_px))
    torso_h = _torso_height_px(photo, span)
    if cfg is None or cfg.deterministic:
        local = np.random.default_rng((int(photo.image_id) * 2654435761) & 0xFFFFFFFF)
        pose_scale = max(tilt_deg, 0.0) / 8.0
        yaw = float(
            np.clip(
                local.uniform(-2.5, 2.5) * pose_scale,
                -_DET_YAW_CLAMP_DEG,
                _DET_YAW_CLAMP_DEG,
            )
        )
        pitch = float(
            np.clip(
                local.uniform(-1.8, 1.8) * pose_scale,
                -_DET_PITCH_CLAMP_DEG,
                _DET_PITCH_CLAMP_DEG,
            )
        )
        roll = float(
            np.clip(
                local.uniform(-1.3, 1.3) * pose_scale,
                -_DET_ROLL_CLAMP_DEG,
                _DET_ROLL_CLAMP_DEG,
            )
        )
        bow_x, bow_y, dx, dy = bow_cm, 0.34 * bow_cm, 0.0, 0.0
    else:
        side_px = side_px * _uniform(0.86, 1.14, rng)
        lo_px, hi_px = max(12.0, 0.04 * min(img_h, img_w)), 0.98 * img_w
        if clamp == "none":
            clamp = "min" if side_px <= lo_px else ("max" if side_px >= hi_px else "none")
        side_px = float(np.clip(side_px, lo_px, hi_px))
        yaw = _uniform(-tilt_deg, tilt_deg, rng)
        pitch = _uniform(-0.75 * tilt_deg, 0.75 * tilt_deg, rng)
        roll = _uniform(-0.60 * tilt_deg, 0.60 * tilt_deg, rng)
        bow_x = _uniform(0.45, 2.50, rng) if bow_cm > 0.0 else 0.0
        bow_y = _uniform(0.15, 0.90, rng) if bow_cm > 0.0 else 0.0
        spread = _body_placement_spread(side_cm)
        dx_amp = side_px * (0.04 + (0.22 * span / side_px - 0.04) * spread)
        dy_amp = side_px * (0.04 + (0.38 * torso_h / side_px - 0.04) * spread)
        dx = _uniform(-dx_amp, dx_amp, rng)
        dy = _uniform(-0.30 * dy_amp * spread, dy_amp, rng)
    roll = roll + _torso_roll_deg(photo)

    center_x, center_y = center_x + dx, top_y + 0.5 * side_px + dy
    if cfg is not None and not cfg.deterministic:
        half_side = 0.5 * side_px
        center_x = float(np.clip(center_x, half_side, max(img_w - half_side, half_side)))
        center_y = min(center_y, max(top_y + half_side, shoulder_y + 0.92 * torso_h))
    quad, _ = _project_poster_quad(
        center_x,
        center_y,
        side_px,
        (img_h, img_w),
        focal_px,
        (yaw, pitch, roll),
    )
    top_lift = top_y - float(min(quad[0, 1], quad[1, 1]))
    if top_lift > 0.0:
        quad[:, 1] += top_lift
    meta = {
        "side_cm": side_cm,
        "side_px": side_px,
        "side_px_projected": float(side_px_projected),
        "side_px_clamped_min": float(clamp == "min"),
        "side_px_clamped_max": float(clamp == "max"),
        "top_y": top_y,
        "top_lift_px": float(max(top_lift, 0.0)),
        "yaw": yaw,
        "pitch": pitch,
        "roll": roll,
        "bow_x": bow_x,
        "bow_y": bow_y,
    }

    return quad, meta


def _paper_height_and_normals(
    u: torch.Tensor, v: torch.Tensor, geom: PosterGeometry, rot: np.ndarray
) -> tuple[torch.Tensor, torch.Tensor]:
    side_cm, bow_x_cm, bow_y_cm, curl_cm, phase = geom
    inv_side = 1.0 / max(side_cm, 10.0)
    mu, mv = 2.0 * u - 1.0, 2.0 * v - 1.0
    bx, by, curl = bow_x_cm * inv_side, bow_y_cm * inv_side, curl_cm * inv_side
    wave_amp = 0.28 * inv_side
    a_u = 2.4 * math.pi * u + phase
    a_v = 1.6 * math.pi * v + 0.7 * phase
    a_cross = 1.4 * math.pi * u - 1.9 * math.pi * v + 1.3 * phase
    edge_x, edge_y = mu * mu, mv * mv
    z = bx * (1.0 - edge_x) + by * (1.0 - edge_y)
    z = z + wave_amp * (0.62 * torch.sin(a_u) * torch.cos(a_v) + 0.38 * torch.sin(a_cross))
    z = z + curl * (0.60 * (1.0 - edge_x) * mv**4 + 0.40 * (1.0 - edge_y) * mu**4)
    dz_du = -4.0 * bx * mu
    dz_du += wave_amp * (
        1.488 * math.pi * torch.cos(a_u) * torch.cos(a_v) + 0.532 * math.pi * torch.cos(a_cross)
    )
    dz_du += curl * (-2.4 * mu * mv**4 + 3.2 * (1.0 - edge_y) * mu**3)
    dz_dv = -4.0 * by * mv
    dz_dv += wave_amp * (
        -0.992 * math.pi * torch.sin(a_u) * torch.sin(a_v) - 0.722 * math.pi * torch.cos(a_cross)
    )
    dz_dv += curl * (4.8 * (1.0 - edge_x) * mv**3 - 1.6 * mv * mu**4)
    normal = torch.stack((-dz_du, -dz_dv, torch.ones_like(dz_du)), dim=-1)
    normal = normal / torch.linalg.norm(normal, dim=-1, keepdim=True).clamp_min(1e-6)
    rotated = torch.matmul(normal, torch.from_numpy(rot).to(normal.device, normal.dtype).T)
    rotated = rotated / torch.linalg.norm(rotated, dim=-1, keepdim=True).clamp_min(1e-6)

    return z, rotated.permute(0, 3, 1, 2)


def _eval_sh_irradiance(normals: torch.Tensor, sh_coeffs: torch.Tensor) -> torch.Tensor:
    x, y, z = normals.permute(0, 2, 3, 1).unbind(-1)
    basis = torch.stack(
        (
            torch.full_like(x, 0.282095),
            0.488603 * y,
            0.488603 * z,
            0.488603 * x,
            1.092548 * x * y,
            1.092548 * y * z,
            0.315392 * (3.0 * z * z - 1.0),
            1.092548 * x * z,
            0.546274 * (x * x - y * y),
        ),
        dim=-1,
    )

    return torch.clamp(basis @ sh_coeffs.to(normals.device, normals.dtype), min=0.02).permute(
        0, 3, 1, 2
    )


def _poster_irradiance(
    normals: torch.Tensor,
    lighting: pa.PhotoLightingStats,
    light_rgb: torch.Tensor,
    exposure: float,
    sh_coeffs: torch.Tensor | None,
) -> torch.Tensor:
    if sh_coeffs is not None:
        front = normals.new_tensor((0.0, 0.0, 1.0)).view(1, 3, 1, 1)
        reference = _eval_sh_irradiance(front, sh_coeffs)
        relative = _eval_sh_irradiance(normals, sh_coeffs) / luminance(reference).clamp_min(0.05)
        return ((0.72 * relative + 0.28 * luminance(relative)) * light_rgb * exposure).clamp(
            0.04, 2.2
        )

    lx, ly = lighting.light_dir_xy
    norm = math.sqrt(lx * lx + ly * ly + 0.72 * 0.72)
    light_vec = normals.new_tensor((lx / norm, ly / norm, 0.72 / norm)).view(1, 3, 1, 1)
    ndotl = ((normals * light_vec).sum(dim=1, keepdim=True) / (0.72 / norm)).clamp(0.42, 1.32)

    return (ndotl * light_rgb * exposure).clamp(0.04, 2.2)


def _analytic_poster_alpha(grid: torch.Tensor) -> torch.Tensor:
    """Sub-pixel anti-aliased poster coverage from the homography UV grid's local Jacobian.

    The homography maps every pixel centre to poster UV, so `|grad u|` is UV per pixel and
    `u / |grad u|` is the distance to the `u = 0` edge in pixels. Ramping that signed
    distance over one pixel gives a crisp edge with no translucent halo to smear background.
    """
    u_raw = grid[..., 0] * 0.5 + 0.5
    v_raw = grid[..., 1] * 0.5 + 0.5
    du_dy, du_dx = torch.gradient(u_raw, dim=(1, 2))
    dv_dy, dv_dx = torch.gradient(v_raw, dim=(1, 2))
    grad_u = torch.sqrt(du_dx.square() + du_dy.square()).clamp_min(1e-6)
    grad_v = torch.sqrt(dv_dx.square() + dv_dy.square()).clamp_min(1e-6)
    dist_u = torch.minimum(u_raw, 1.0 - u_raw) / grad_u
    dist_v = torch.minimum(v_raw, 1.0 - v_raw) / grad_v
    coverage = (torch.minimum(dist_u, dist_v) + 0.5).clamp(0.0, 1.0)
    clipped = (
        (u_raw <= -0.024) | (u_raw >= 1.024) | (v_raw <= -0.024) | (v_raw >= 1.024)
    ).unsqueeze(1)

    return coverage.unsqueeze(1) * (~clipped).to(coverage.dtype)


def rgb_spatial_modulation(
    image_lin: torch.Tensor,
    region: torch.Tensor,
    *,
    lo: float,
    hi: float,
    blend: float,
    sigma_px: float,
) -> torch.Tensor:
    """Low-frequency *coloured* irradiance ratio of the real scene, per RGB channel.

    A warm lamp washing one edge of a wall and cool skylight falling on the other produce a
    smooth three-channel ratio rather than a scalar brightness ramp. Dividing the smoothed
    scene by its regional median keeps that coloured falloff, so it crosses the print exactly
    as it crosses the wall instead of tinting the whole sheet with one white balance.
    """
    stride = max(1, min(image_lin.shape[2], image_lin.shape[3]) // 64)
    small = F.avg_pool2d(image_lin, stride) if stride > 1 else image_lin
    blurred = pa.tensor_gaussian_blur(small, max(float(sigma_px) / stride, 0.8))
    smooth = (
        F.interpolate(blurred, size=image_lin.shape[2:], mode="bilinear", align_corners=False)
        if stride > 1
        else blurred
    )
    weight = region.clamp(0.0, 1.0)
    mean = (smooth * weight).sum(dim=(2, 3), keepdim=True) / weight.sum().clamp_min(1.0)
    field = (smooth / mean.clamp_min(1e-4)).clamp(lo, hi)

    return (1.0 + weight * blend * (field - 1.0)).clamp(0.55, 1.70)


def contact_ao_band(alpha: torch.Tensor, sigma_px: float) -> torch.Tensor:
    """Tight ambient-occlusion band hugging the outside of a composited edge."""
    outside = pa.tensor_gaussian_blur(alpha, max(float(sigma_px), 0.5)) * (1.0 - alpha)

    return outside.clamp(0.0, 1.0)


def paper_edge_rim(alpha: torch.Tensor, light_xy: tuple[float, float]) -> torch.Tensor:
    """Sub-pixel paper thickness catching light on the edge that faces the key light."""
    lx, ly = light_xy
    dx, dy = int(round(lx)), int(round(ly))
    if dx == 0 and dy == 0:
        dx = 1
    lit_neighbour = fx.shift_2d(alpha, dx, dy)

    return (alpha * (1.0 - lit_neighbour)).clamp(0.0, 1.0)


def _render_poster(
    reflectance: torch.Tensor,
    quad: np.ndarray,
    img_hw: tuple[int, int],
    geom: PosterGeometry,
    rot: np.ndarray,
    lighting: pa.PhotoLightingStats,
    light_rgb: torch.Tensor,
    exposure: float,
    sh_coeffs: torch.Tensor | None,
    spatial_mod: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    img_h, img_w = img_hw
    device = reflectance.device
    grid_hw, inside = compute_homography_grid_torch(quad, img_h, img_w, device)
    grid = grid_hw.unsqueeze(0)
    alpha = _analytic_poster_alpha(grid)
    u, v = (grid * 0.5 + 0.5).clamp(0.0, 1.0).unbind(-1)
    height, normals = _paper_height_and_normals(u, v, geom, rot)
    rho = fx.sample_reflectance_sharp(reflectance, grid.clamp(-1.0, 1.0), inside)
    tooth = 1.0 + 0.010 * (
        torch.sin(2.0 * math.pi * (37.0 * u + 19.0 * v))
        * torch.cos(2.0 * math.pi * (23.0 * u - 41.0 * v))
    ).unsqueeze(1)
    irradiance = _poster_irradiance(normals, lighting, light_rgb, exposure, sh_coeffs)
    if spatial_mod is not None:
        irradiance = (irradiance * spatial_mod).clamp(0.02, 2.6)
    sheen = 0.045 * (1.0 - normals[:, 2:3].clamp(0.0, 1.0)).pow(1.5) * luminance(irradiance)
    floor = float(lighting.black_floor)
    shadow_tint = normals.new_tensor(lighting.shadow_rgb).view(1, 3, 1, 1)
    rendered = (rho * tooth * irradiance + sheen) * (1.0 - floor) + floor * shadow_tint

    return rendered.clamp(0.0, 1.0), alpha, (height * geom[0]).clamp_min(0.0).unsqueeze(1)


def _real_arm_overlay(photo: PreparedFniPhoto, device: torch.device) -> torch.Tensor:
    arm = photo.arm_mask if photo.arm_mask is not None else photo.limb_mask

    return arm.to(device=device, dtype=torch.float32).unsqueeze(0).clamp(0.0, 1.0)


def _fg_occluder_overlay(photo: PreparedFniPhoto, device: torch.device) -> torch.Tensor | None:
    """Foreground people and props nearer to the camera than the held board, if any."""
    if photo.fg_occluder_mask is None:
        return None

    mask = photo.fg_occluder_mask.to(device=device, dtype=torch.float32).unsqueeze(0)

    return mask.clamp(0.0, 1.0)
