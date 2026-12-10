"""Vectorized PyTorch PBD cloth physics solver for realistic draped & wrinkled fabric meshes."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch

from yolo_patch_forge.photoreal.config import ClothSimConfig, DrapeKind
from yolo_patch_forge.sim3d.meshes import compute_vertex_normals


@dataclass(frozen=True)
class SimulatedCloth:
    """Result of cloth physics simulation ready for Mitsuba rendering and invariant checks."""

    vertices: np.ndarray  # (V, 3) float32
    faces: np.ndarray  # (F, 3) uint32
    uvs: np.ndarray  # (V, 2) float32 in [0, 1]
    normals: np.ndarray  # (V, 3) float32
    grid_size: int
    rest_dx: float
    rest_dy: float
    pinned_mask: np.ndarray  # (grid_size, grid_size) bool
    kind: DrapeKind


def _build_grid_faces(n: int) -> np.ndarray:
    rows, cols = np.meshgrid(np.arange(n - 1), np.arange(n - 1), indexing="ij")
    tl = (rows * n + cols).ravel()
    bl = tl + n
    tr = tl + 1
    br = bl + 1
    t1 = np.stack((tl, bl, tr), axis=1)
    t2 = np.stack((tr, bl, br), axis=1)

    return np.concatenate((t1, t2), axis=0).astype(np.uint32)


def _solve_pair_block(
    pos: torch.Tensor,
    inv_mass: torch.Tensor,
    sl_a: tuple[slice, slice],
    sl_b: tuple[slice, slice],
    rest_len: float,
    stiffness: float,
) -> None:
    if stiffness <= 0.0:
        return
    pa, pb = pos[sl_a], pos[sl_b]
    wa, wb = inv_mass[sl_a], inv_mass[sl_b]
    w_sum = wa + wb
    diff = pb - pa
    dist = torch.linalg.norm(diff, dim=-1, keepdim=True).clamp_min(1e-7)
    corr = stiffness * ((dist - rest_len) / dist) * diff
    valid, safe_w = w_sum > 0.0, w_sum.clamp_min(1e-7)
    zero = torch.zeros_like(corr)
    pos[sl_a] = pa + torch.where(valid, corr * (wa / safe_w), zero)
    pos[sl_b] = pb + torch.where(valid, -corr * (wb / safe_w), zero)


def _project_constraints(
    pos: torch.Tensor, inv_mass: torch.Tensor, dx: float, dy: float, cfg: ClothSimConfig
) -> None:
    n = pos.shape[0]
    diag = math.hypot(dx, dy)
    sl_all, sl_lo, sl_hi = slice(None), slice(0, n - 1), slice(1, n)
    for p in (0, 1):
        if p < n - 1:
            sa, sb = slice(p, n - 1, 2), slice(p + 1, n, 2)
            _solve_pair_block(pos, inv_mass, (sl_all, sa), (sl_all, sb), dx, cfg.stretch_stiffness)
            _solve_pair_block(pos, inv_mass, (sa, sl_all), (sb, sl_all), dy, cfg.stretch_stiffness)
            _solve_pair_block(pos, inv_mass, (sa, sl_lo), (sb, sl_hi), diag, cfg.shear_stiffness)
            _solve_pair_block(pos, inv_mass, (sa, sl_hi), (sb, sl_lo), diag, cfg.shear_stiffness)
        if cfg.bend_stiffness > 0.0 and p < n - 2:
            ba, bb = slice(p, n - 2, 2), slice(p + 2, n, 2)
            _solve_pair_block(
                pos, inv_mass, (sl_all, ba), (sl_all, bb), 2.0 * dx, cfg.bend_stiffness
            )
            _solve_pair_block(
                pos, inv_mass, (ba, sl_all), (bb, sl_all), 2.0 * dy, cfg.bend_stiffness
            )


def _rand01(rng: torch.Generator) -> float:
    return float(torch.rand((), generator=rng).item())


def _apply_friction(
    prev_pos: torch.Tensor,
    pos: torch.Tensor,
    mask: torch.Tensor,
    axes: tuple[int, ...],
    keep: float,
) -> None:
    for ax in axes:
        prev_pos[..., ax] = torch.where(
            mask, keep * prev_pos[..., ax] + (1.0 - keep) * pos[..., ax], prev_pos[..., ax]
        )


def _torso_surface(
    x: torch.Tensor, y: torch.Tensor, width_m: float, height_m: float
) -> torch.Tensor:
    """Smooth anatomical chest/torso heightfield in meters."""
    rx, rz = width_m * 0.72, width_m * 0.24
    xn = (x / (0.5 * width_m)).clamp(-1.2, 1.2)
    yn = (y / (0.5 * height_m)).clamp(-1.2, 1.2)
    cyl = rz * (torch.sqrt((1.0 - (x / rx).clamp(-0.90, 0.90) ** 2).clamp_min(0.08)) - 1.0)
    chest = 0.0055 * torch.exp(-(((yn - 0.28) / 0.65) ** 2)) * (1.0 - 0.25 * xn * xn)
    pec = 0.0020 * torch.exp(-(((yn - 0.32) / 0.40) ** 2)) * (1.0 - torch.exp(-((xn / 0.30) ** 2)))
    return cyl + chest + pec - 0.005 * (-yn).clamp_min(0.0) ** 1.4


def _table_params(cfg: ClothSimConfig) -> tuple[float, float, float]:
    """Deterministic tabletop orientation and narrower box extents for `table_edge`."""
    sign = 1.0 if (cfg.seed % 2 == 0) else -1.0
    yaw = sign * (0.12 + 0.04 * abs(math.sin(float(cfg.seed) * 0.73)))
    return yaw, 0.36 * cfg.width_m, 0.020 * cfg.width_m * math.sin(float(cfg.seed) * 1.17)


def _init_geometry(
    cfg: ClothSimConfig, device: torch.device, rng: torch.Generator
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Initialize `(pos, pin_mask, pin_targets, uvs)` for the requested drape geometry."""
    n = cfg.grid_size
    u_1d = torch.linspace(0.0, 1.0, n, device=device, dtype=torch.float32)
    v_grid, u_grid = torch.meshgrid(u_1d, u_1d, indexing="ij")
    uvs = torch.stack((u_grid, v_grid), dim=-1)

    x = (u_grid - 0.5) * cfg.width_m
    y = (0.5 - v_grid) * cfg.height_m
    z = torch.zeros_like(x)
    pin_mask = torch.zeros((n, n), device=device, dtype=torch.bool)
    pin_targets = torch.zeros((n, n, 3), device=device, dtype=torch.float32)

    if cfg.kind == "torso":
        shear_x = (_rand01(rng) * 2.0 - 1.0) * 0.014 * cfg.width_m
        tx = x * (1.0 - 0.030 * v_grid) * (1.0 - cfg.slack_frac * 0.12) + shear_x * (0.5 - v_grid)
        ty = y * (1.0 - cfg.slack_frac * 0.16)
        tz = _torso_surface(tx, ty, cfg.width_m, cfg.height_m) + 0.0045

        p1, p2, p3, p4 = (_rand01(rng) * 2.0 * math.pi for _ in range(4))
        sign = 1.0 if _rand01(rng) > 0.5 else -1.0
        ang = 0.40 + _rand01(rng) * 0.55
        f1, fw = 2.0 + _rand01(rng) * 0.9, 2.5 + _rand01(rng) * 1.0
        wl, wr = 0.4 + _rand01(rng) * 0.6, 0.4 + _rand01(rng) * 0.6

        c1 = (
            sign * (u_grid - 0.5) * math.cos(ang)
            + (v_grid - 0.5) * math.sin(ang)
            + 0.14 * torch.sin(math.pi * u_grid) * (v_grid - 0.5)
        )
        r1 = 0.5 + 0.5 * torch.sin(f1 * math.pi * c1 + p1)
        al = torch.exp(-((u_grid / 0.58) ** 2 + ((v_grid - 0.36) / 0.42) ** 2)) * (
            0.5 + 0.5 * torch.sin(2.8 * math.pi * (u_grid * 0.8 + (v_grid - 0.2) * 0.7) + p2)
        )
        ar = torch.exp(-(((1.0 - u_grid) / 0.58) ** 2 + ((v_grid - 0.36) / 0.42) ** 2)) * (
            0.5
            + 0.5 * torch.sin(2.8 * math.pi * ((1.0 - u_grid) * 0.8 + (v_grid - 0.2) * 0.7) + p3)
        )
        wf = torch.exp(-(((v_grid - 0.56) / 0.32) ** 2)) * (
            0.5
            + 0.5
            * torch.sin(fw * math.pi * (v_grid + 0.12 * torch.cos(math.pi * (u_grid - 0.5))) + p4)
        )

        env = (torch.sin(math.pi * u_grid) * torch.sin(math.pi * v_grid)).clamp_min(0.0)
        amp = (0.0065 + 0.015 * cfg.slack_frac) * (cfg.width_m / 0.34)
        x, y, z = tx, ty, tz + amp * env * (0.55 * r1 + 0.30 * (wl * al + wr * ar) + 0.35 * wf)
        pin_mask[0, :] = pin_mask[n - 1, :] = pin_mask[:, 0] = pin_mask[:, n - 1] = True
        pin_targets[..., 0], pin_targets[..., 1], pin_targets[..., 2] = tx, ty, tz

    elif cfg.kind in ("hanging_pins_2", "hanging_pins_3"):
        gather = 1.0 - 0.60 * cfg.slack_frac
        tilt = (_rand01(rng) * 2.0 - 1.0) * 0.008 * cfg.height_m
        p1, p2 = _rand01(rng) * 2.0 * math.pi, _rand01(rng) * 2.0 * math.pi
        z_wave = 0.6 * torch.sin(3.0 * math.pi * u_grid + p1) + 0.4 * torch.sin(
            5.0 * math.pi * u_grid + 0.6 * math.pi * v_grid + p2
        )
        z = (0.004 + 0.014 * ((v_grid - 0.04) / 0.96).clamp(0.0, 1.0)) * cfg.width_m * z_wave
        sag_shape = (
            torch.sin(math.pi * u_grid[0])
            if cfg.kind == "hanging_pins_2"
            else torch.abs(torch.sin(2.0 * math.pi * u_grid[0]))
        )
        max_sag = min(0.015 * cfg.height_m, 0.22 * cfg.slack_frac * cfg.height_m)
        pin_mask[0, :] = True
        pin_targets[0, :, 0] = x[0, :] * gather
        pin_targets[0, :, 1] = y[0, :] + tilt * (u_grid[0] - 0.5) - max_sag * sag_shape
        pin_targets[0, :, 2] = 0.004 * cfg.width_m * z_wave[0]

    elif cfg.kind == "rail_drape":
        rail_y, rail_r, wrap_frac = 0.24 * cfg.height_m, 0.078 * cfg.height_m, 0.20
        rail_z = -rail_r
        p1, p2 = _rand01(rng) * 2.0 * math.pi, _rand01(rng) * 2.0 * math.pi
        u_s = u_grid + (_rand01(rng) - 0.5) * 0.12 * (v_grid - wrap_frac)
        pleat = 0.65 * torch.sin(3.3 * math.pi * u_s + p1) + 0.35 * torch.sin(
            5.0 * math.pi * u_s + p2
        )
        ft = ((v_grid - wrap_frac) / (1.0 - wrap_frac)).clamp_min(0.0)
        x = x * (max(1.0 - 1.15 * cfg.slack_frac, 0.80) + 0.04 * ft)

        r_cur = rail_r + 0.014 * cfg.width_m * (0.55 + 0.45 * pleat)
        arc = ((wrap_frac - v_grid).clamp_min(0.0) * cfg.height_m / max(rail_r, 1e-4)).clamp_max(
            math.pi
        )
        y_w, z_w = rail_y + r_cur * torch.sin(arc), rail_z + r_cur * torch.cos(arc)
        y_f = (
            rail_y
            - (v_grid - wrap_frac).clamp_min(0.0) * cfg.height_m
            - 0.018 * cfg.height_m * (u_grid - 0.5) * ft
        )
        curl = (((2.0 * u_grid - 1.0).abs() - 0.78).clamp_min(0.0) / 0.22) ** 2
        z_f = (
            (rail_z + rail_r)
            + (0.014 + 0.025 * ft) * cfg.width_m * (0.55 + 0.45 * pleat)
            - 0.018 * cfg.width_m * curl * ft
        )

        is_back = v_grid < wrap_frac
        y, z = torch.where(is_back, y_w, y_f), torch.where(is_back, z_w, z_f)
        pin_mask[0, :] = True
        pin_targets[0, :, 0], pin_targets[0, :, 1], pin_targets[0, :, 2] = x[0, :], y[0, :], z[0, :]

    elif cfg.kind == "table_edge":
        top_frac, table_y = 0.30, 0.23 * cfg.height_m
        yaw, box_hx, shift_x = _table_params(cfg)
        p1, p2 = _rand01(rng) * 2.0 * math.pi, _rand01(rng) * 2.0 * math.pi
        xl0 = (u_grid - 0.5) * cfg.width_m * (1.0 - 0.45 * cfg.slack_frac) + shift_x
        zl0 = (v_grid - top_frac) * cfg.height_m
        ox, oz = (xl0.abs() - box_hx).clamp_min(0.0), zl0.clamp_min(0.0)
        d_drop = torch.sqrt(ox * ox + oz * oz)

        k_out = 0.36
        xl = torch.sign(xl0) * (xl0.abs().clamp_max(box_hx) + k_out * ox)
        zl = zl0.clamp_max(0.0) + k_out * oz
        y = table_y + 0.004 - math.sqrt(1.0 - k_out * k_out) * d_drop
        front_dir = oz / d_drop.clamp_min(1e-5)
        wave = 0.65 * torch.sin(
            3.2 * math.pi * u_grid + 1.2 * math.pi * v_grid + p1
        ) + 0.35 * torch.sin(5.0 * math.pi * u_grid - p2)
        p_disp = (
            0.018
            * cfg.width_m
            * (d_drop / (0.35 * cfg.height_m)).clamp(0.0, 1.0)
            * (0.25 + 0.75 * front_dir)
            * (0.50 + 0.50 * wave)
        )
        xl = xl + (ox * torch.sign(xl0) / d_drop.clamp_min(1e-5)) * p_disp
        zl = zl + front_dir * p_disp

        c, s = math.cos(yaw), math.sin(yaw)
        x, z = c * xl - s * zl, s * xl + c * zl
        on_top = xl0[0].abs() <= box_hx * 0.85
        if int(on_top.sum().item()) < 2:
            on_top[n // 4 : max(n // 4 + 2, (3 * n) // 4)] = True
        pin_mask[0, on_top] = True
        pin_targets[0, :, 0], pin_targets[0, :, 1], pin_targets[0, :, 2] = x[0, :], y[0, :], z[0, :]

    return torch.stack((x, y, z), dim=-1), pin_mask, pin_targets, uvs


def _push_rounded_slab(
    xl: torch.Tensor,
    y: torch.Tensor,
    zl: torch.Tensor,
    hx: float,
    y_min: float | None,
    y_max: float,
    z_max: float,
    chamfer: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    cx = xl.clamp(-(hx - chamfer), hx - chamfer)
    cy = (
        y.clamp_max(y_max - chamfer) if y_min is None else y.clamp(y_min + chamfer, y_max - chamfer)
    )
    cz = zl.clamp_max(z_max - chamfer)
    dx, dy, dz = xl - cx, y - cy, zl - cz
    dist = torch.sqrt(dx * dx + dy * dy + dz * dz)
    hit = dist < chamfer
    if hit.any():
        safe = dist.clamp_min(1e-6)
        push = (chamfer * 1.01) / safe
        xl = torch.where(hit, cx + dx * push, xl)
        y = torch.where(hit, torch.where(dist < 1e-6, torch.full_like(y, y_max), cy + dy * push), y)
        zl = torch.where(hit, cz + dz * push, zl)
    return xl, y, zl, hit


def _apply_collider(pos: torch.Tensor, prev_pos: torch.Tensor, cfg: ClothSimConfig) -> None:
    """Enforce non-penetration and contact friction against the drape's collider."""
    x, y, z = pos[..., 0], pos[..., 1], pos[..., 2]

    if cfg.kind == "torso":
        z_surf = _torso_surface(x, y, cfg.width_m, cfg.height_m) + 0.0008
        inside = z < z_surf
        if inside.any():
            pos[..., 2] = torch.where(inside, z_surf, z)
            _apply_friction(prev_pos, pos, inside, (0, 1), 0.75)

    elif cfg.kind in ("hanging_pins_2", "hanging_pins_3"):
        wall_z = -0.055 * cfg.height_m
        penetrated = z < wall_z
        if penetrated.any():
            pos[..., 2] = torch.where(penetrated, torch.full_like(z, wall_z), z)

    elif cfg.kind == "rail_drape":
        rail_y = 0.24 * cfg.height_m
        rail_r = 0.078 * cfg.height_m
        rail_z = -rail_r
        dy, dz = y - rail_y, z - rail_z
        dist = torch.sqrt(dy * dy + dz * dz).clamp_min(1e-6)
        inside = dist < rail_r
        if inside.any():
            push = (rail_r * 1.01) / dist
            pos[..., 1] = torch.where(inside, rail_y + dy * push, y)
            pos[..., 2] = torch.where(inside, rail_z + dz * push, z)
            _apply_friction(prev_pos, pos, inside, (0, 1), 0.82)

    elif cfg.kind == "table_edge":
        table_y = 0.23 * cfg.height_m
        chamfer = 0.024 * cfg.height_m
        yaw, box_hx, _ = _table_params(cfg)
        c, s = math.cos(yaw), math.sin(yaw)
        xl, zl = c * x + s * z, -s * x + c * z

        xl, y, zl, hit_slab = _push_rounded_slab(xl, y, zl, box_hx, None, table_y, 0.0, chamfer)
        pos[..., 0], pos[..., 1], pos[..., 2] = c * xl - s * zl, y, s * xl + c * zl
        on_top = hit_slab & (y >= table_y - 0.004)
        if on_top.any():
            _apply_friction(prev_pos, pos, on_top, (0, 2), 0.65)


def simulate_cloth(
    cfg: ClothSimConfig,
    device: str | torch.device = "cpu",
) -> SimulatedCloth:
    """Run PBD cloth simulation in torch and return a triangle mesh with smooth normals."""
    dev = torch.device(device)
    rng = torch.Generator(device="cpu").manual_seed(cfg.seed)

    pos, pin_mask, pin_targets, uvs = _init_geometry(cfg, dev, rng)
    init_pin_pos = pos.clone()
    prev_pos = pos.clone()
    inv_mass = torch.where(
        pin_mask.unsqueeze(-1), torch.zeros_like(pos[..., :1]), torch.ones_like(pos[..., :1])
    )

    dx = cfg.width_m / float(cfg.grid_size - 1)
    dy = cfg.height_m / float(cfg.grid_size - 1)
    dt2 = cfg.dt * cfg.dt

    # Deterministic gentle breeze / directional perturbation for natural asymmetric folds
    wind_dir = float(torch.rand((), generator=rng).item()) * 2.0 * math.pi
    wind_freq = 2.0 + float(torch.rand((), generator=rng).item()) * 2.5
    u_g = uvs[..., 0]
    v_g = uvs[..., 1]
    spatial_gust = torch.sin(wind_freq * math.pi * u_g + 1.3 * math.pi * v_g + wind_dir)

    if cfg.kind == "torso":
        gravity_vec = torch.tensor(
            [0.0, -0.03 * cfg.gravity, -0.04 * cfg.gravity], device=dev, dtype=torch.float32
        )
        wind_scale = 0.25
    else:
        gravity_vec = torch.tensor([0.0, -cfg.gravity, 0.0], device=dev, dtype=torch.float32)
        wind_scale = 1.0

    for step in range(cfg.steps):
        # Ease pins gently from initial positions to gathered targets over first 30% of steps
        ramp = min(1.0, float(step + 1) / float(max(int(cfg.steps * 0.30), 1)))
        cur_targets = init_pin_pos * (1.0 - ramp) + pin_targets * ramp

        # Taper wind down in the last 35% of steps so fabric settles cleanly into resting wrinkles
        settle = max(0.0, 1.0 - float(step) / float(max(int(cfg.steps * 0.65), 1)))
        gust_amp = cfg.wind_strength * wind_scale * settle * math.sin(0.18 * step + wind_dir)

        vel = (pos - prev_pos) * cfg.damping
        prev_pos = pos.clone()

        accel = gravity_vec.view(1, 1, 3).expand_as(pos).clone()
        if gust_amp != 0.0:
            accel[..., 2] = accel[..., 2] + gust_amp * (0.6 + 0.4 * spatial_gust)
            accel[..., 0] = accel[..., 0] + 0.35 * gust_amp * math.cos(wind_dir)

        pos = pos + vel + accel * dt2
        pos = torch.where(pin_mask.unsqueeze(-1), cur_targets, pos)

        for _ in range(cfg.substeps):
            _project_constraints(pos, inv_mass, dx, dy, cfg)
            pos = torch.where(pin_mask.unsqueeze(-1), cur_targets, pos)
            _apply_collider(pos, prev_pos, cfg)
            pos = torch.where(pin_mask.unsqueeze(-1), cur_targets, pos)

    verts_np = pos.detach().cpu().numpy().reshape(-1, 3).astype(np.float32)
    uvs_np = uvs.detach().cpu().numpy().reshape(-1, 2).astype(np.float32)
    faces_np = _build_grid_faces(cfg.grid_size)
    normals_np = compute_vertex_normals(verts_np, faces_np)

    # Center bounding box around origin on X/Y while preserving relative Z depth
    center_xy = 0.5 * (verts_np[:, :2].min(axis=0) + verts_np[:, :2].max(axis=0))
    verts_np[:, :2] -= center_xy
    verts_np[:, 2] -= float(verts_np[:, 2].mean())

    return SimulatedCloth(
        vertices=verts_np,
        faces=faces_np,
        uvs=uvs_np,
        normals=normals_np,
        grid_size=cfg.grid_size,
        rest_dx=dx,
        rest_dy=dy,
        pinned_mask=pin_mask.detach().cpu().numpy(),
        kind=cfg.kind,
    )


def cloth_edge_strain_stats(cloth: SimulatedCloth) -> tuple[float, float]:
    """Return `(mean_rel_strain, max_rel_strain)` across structural horizontal/vertical edges."""
    grid = cloth.vertices.reshape(cloth.grid_size, cloth.grid_size, 3)
    h_len = np.linalg.norm(grid[:, 1:] - grid[:, :-1], axis=-1)
    v_len = np.linalg.norm(grid[1:, :] - grid[:-1, :], axis=-1)
    h_strain = np.abs(h_len - cloth.rest_dx) / max(cloth.rest_dx, 1e-8)
    v_strain = np.abs(v_len - cloth.rest_dy) / max(cloth.rest_dy, 1e-8)
    all_strain = np.concatenate((h_strain.ravel(), v_strain.ravel()))

    return float(all_strain.mean()), float(all_strain.max())
