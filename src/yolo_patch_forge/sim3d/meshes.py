"""Procedural patch meshes (boards, cloth, curved panels) plus camera and world geometry."""

from __future__ import annotations

import math
from typing import NamedTuple

import numpy as np

from yolo_patch_forge.config import MaterialConfig, SurfaceType


class MeshGeometry(NamedTuple):
    """Triangle mesh with per-vertex texture coordinates and shading normals."""

    vertices: np.ndarray
    faces: np.ndarray
    uvs: np.ndarray
    normals: np.ndarray


def compute_vertex_normals(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Area-weighted vertex normals; vertices without valid faces fall back to +Z."""
    v0 = vertices[faces[:, 0]]
    v1 = vertices[faces[:, 1]]
    v2 = vertices[faces[:, 2]]
    face_normals = np.cross(v1 - v0, v2 - v0)

    normals = np.zeros_like(vertices, dtype=np.float64)
    for corner in range(3):
        np.add.at(normals, faces[:, corner], face_normals)

    lengths = np.linalg.norm(normals, axis=1, keepdims=True)
    fallback = np.broadcast_to(np.array([0.0, 0.0, 1.0]), normals.shape)
    safe = np.where(lengths > 1e-12, normals / np.maximum(lengths, 1e-12), fallback)

    return safe.astype(np.float32)


def _grid(resolution: int, width_m: float, height_m: float) -> tuple[np.ndarray, ...]:
    steps = np.linspace(0.0, 1.0, resolution + 1)
    u, v = np.meshgrid(steps, steps)
    x = (u - 0.5) * width_m
    y = (0.5 - v) * height_m

    return u, v, x, y


def _grid_faces(resolution: int) -> np.ndarray:
    row = resolution + 1
    j, i = np.meshgrid(np.arange(resolution), np.arange(resolution), indexing="ij")
    top_left = (j * row + i).ravel()
    bottom_left = top_left + row
    top_right = top_left + 1
    bottom_right = bottom_left + 1
    first = np.stack([top_left, bottom_left, top_right], axis=1)
    second = np.stack([top_right, bottom_left, bottom_right], axis=1)

    return np.concatenate([first, second], axis=0).astype(np.uint32)


def _cloth_displacement(
    xn: np.ndarray,
    yn: np.ndarray,
    cfg: MaterialConfig,
    rng: np.random.Generator,
    amplitude_m: float,
) -> np.ndarray:
    field = np.zeros_like(xn)
    for _ in range(3):
        freq = rng.uniform(*cfg.fold_freq_range)
        angle = rng.uniform(0.0, np.pi)
        phase = rng.uniform(0.0, 2.0 * np.pi)
        along = np.cos(angle) * xn + np.sin(angle) * yn
        field += np.sin(freq * along + phase) / freq

    crease_angle = rng.uniform(0.0, np.pi)
    crease_offset = rng.uniform(-0.6, 0.6)
    crease_width = rng.uniform(0.05, 0.14)
    crease_sign = rng.choice([-1.0, 1.0])
    distance = np.cos(crease_angle) * xn + np.sin(crease_angle) * yn - crease_offset
    crease = np.exp(-(distance**2) / (2.0 * crease_width**2))
    field += crease_sign * 0.6 * np.max(np.abs(field)) * crease

    sag = -(1.0 - xn**2) * (1.0 - yn) / 2.0
    field += 0.25 * np.max(np.abs(field)) * sag

    peak = float(np.max(np.abs(field)))
    if peak < 1e-12:
        return np.zeros_like(xn)

    return field / peak * amplitude_m * rng.uniform(0.6, 1.0)


def _curved_panel(
    x: np.ndarray,
    y: np.ndarray,
    cfg: MaterialConfig,
    rng: np.random.Generator,
    deform_strength: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    radius = cfg.curvature_radius_m * rng.uniform(0.8, 1.25)
    curvature = max(deform_strength, 0.0) / radius
    if curvature < 1e-6:
        return x, y, np.zeros_like(x)

    sign = rng.choice([-1.0, 1.0])
    theta = x * curvature
    bent_x = np.sin(theta) / curvature
    bent_z = sign * (np.cos(theta) - 1.0) / curvature

    camber_curvature = curvature / 3.0
    camber_sign = rng.choice([-1.0, 1.0])
    bent_z = bent_z - camber_sign * camber_curvature * y**2 / 2.0

    return bent_x, y, bent_z


def build_patch_mesh(
    surface_type: SurfaceType,
    width_m: float,
    height_m: float,
    cfg: MaterialConfig,
    rng: np.random.Generator,
    deform_strength: float = 1.0,
) -> MeshGeometry:
    """Build a patch mesh centered at the origin, facing +Z, with UV (0,0) at the top-left."""
    resolution = cfg.mesh_resolution
    u, v, x, y = _grid(resolution, width_m, height_m)
    z = np.zeros_like(x)

    if surface_type == "cloth_fold":
        xn = x / (width_m / 2.0)
        yn = y / (height_m / 2.0)
        amplitude = cfg.fold_amplitude_m * max(deform_strength, 0.0)
        z = _cloth_displacement(xn, yn, cfg, rng, amplitude)
    elif surface_type == "curved_panel":
        x, y, z = _curved_panel(x, y, cfg, rng, deform_strength)

    vertices = np.stack([x, y, z], axis=-1).reshape(-1, 3).astype(np.float32)
    uvs = np.stack([u, v], axis=-1).reshape(-1, 2).astype(np.float32)
    faces = _grid_faces(resolution)
    normals = compute_vertex_normals(vertices, faces)

    return MeshGeometry(vertices=vertices, faces=faces, uvs=uvs, normals=normals)


def spherical_direction(azimuth_deg: float, elevation_deg: float) -> np.ndarray:
    """Unit vector for an azimuth around +Y (0 deg = +Z) and an elevation above the XZ plane."""
    az, el = math.radians(azimuth_deg), math.radians(elevation_deg)

    return np.array([math.cos(el) * math.sin(az), math.sin(el), math.cos(el) * math.cos(az)])


def look_at_matrix(origin: np.ndarray, target: np.ndarray, up: np.ndarray) -> np.ndarray:
    """Mitsuba-convention camera-to-world matrix: columns are left, up, forward, origin."""
    forward = (target - origin) / np.linalg.norm(target - origin)
    if abs(float(np.dot(forward, up))) > 0.99 * float(np.linalg.norm(up)):
        up = np.array([1.0, 0.0, 0.0])

    left = np.cross(up, forward)
    left /= np.linalg.norm(left)
    matrix = np.eye(4)
    matrix[:3, 0] = left
    matrix[:3, 1] = np.cross(forward, left)
    matrix[:3, 2] = forward
    matrix[:3, 3] = origin

    return matrix


def rolled_up_vector(forward: np.ndarray, roll_deg: float) -> np.ndarray:
    """World +Y rotated by ``roll_deg`` around the viewing direction."""
    axis = forward / np.linalg.norm(forward)
    up = np.array([0.0, 1.0, 0.0])
    roll = math.radians(roll_deg)
    along = axis * float(np.dot(axis, up)) * (1.0 - math.cos(roll))

    return up * math.cos(roll) + np.cross(axis, up) * math.sin(roll) + along


def project_points(
    points: np.ndarray, to_world: np.ndarray, fov_deg: float, size: int
) -> np.ndarray:
    """Project world points through a square perspective camera to ``(x_px, y_px, depth)``."""
    homogeneous = np.concatenate([points, np.ones((len(points), 1))], axis=1)
    camera = (np.linalg.inv(to_world) @ homogeneous.T).T
    depth = np.maximum(camera[:, 2], 1e-6)
    tan_half = math.tan(math.radians(fov_deg) / 2.0)
    px = size / 2.0 * (1.0 - camera[:, 0] / (depth * tan_half))
    py = size / 2.0 * (1.0 - camera[:, 1] / (depth * tan_half))

    return np.stack([px, py, camera[:, 2]], axis=1)


def shadow_occluder_frame(
    sun: np.ndarray, view: np.ndarray, distance_m: float, half_size_m: float, seed: int
) -> np.ndarray | None:
    """Frame for a square occluder that shades part of the patch from behind the camera.

    Returns ``None`` when the sun is too far from the camera side for such a placement.
    """
    facing = float(np.dot(sun, view))
    if facing < 0.15 or sun[2] <= 0.05:
        return None

    rng = np.random.default_rng(seed + 7)
    lateral = np.cross(sun, np.array([0.0, 1.0, 0.0]) if abs(sun[1]) < 0.99 else view)
    lateral /= np.linalg.norm(lateral)
    spin = rng.uniform(0.0, 2.0 * math.pi)
    lateral = lateral * math.cos(spin) + np.cross(sun, lateral) * math.sin(spin)
    offset = lateral * half_size_m * (1.0 + rng.uniform(-0.3, 0.3))
    reach = float(np.linalg.norm(offset)) + 1.5 * half_size_m
    center = (distance_m + 0.05 + reach) / facing * sun + offset
    frame = look_at_matrix(center, center + sun, np.array([0.0, 1.0, 0.0]))

    return frame @ np.diag([half_size_m, half_size_m, 1.0, 1.0])


def pole_occluder_box(
    sun: np.ndarray, patch_center: np.ndarray, camera_origin: np.ndarray, reach_m: float
) -> tuple[np.ndarray, float] | None:
    """Center and half-height of a ground pole whose shadow crosses the patch.

    Returns ``None`` when the sun is too low or the pole would stand in the camera's line of sight.
    """
    foot = patch_center + reach_m * sun
    top = float(foot[1]) + 0.4
    if sun[1] <= 0.05 or top >= 12.0:
        return None

    start = patch_center[[0, 2]]
    segment = camera_origin[[0, 2]] - start
    along = np.clip(np.dot(foot[[0, 2]] - start, segment) / np.dot(segment, segment), 0.0, 1.0)
    gap = float(np.linalg.norm(foot[[0, 2]] - (start + along * segment)))
    if gap <= 0.35:
        return None

    return np.array([foot[0], top / 2.0, foot[2]]), top / 2.0


def orbit_camera(
    center: np.ndarray,
    aim: np.ndarray,
    azimuth_deg: float,
    elevation_deg: float,
    distance_m: float,
    roll_deg: float,
    min_height_m: float = -math.inf,
) -> np.ndarray:
    """Camera-to-world matrix orbiting ``center`` at ``distance_m``, aimed at ``aim`` with roll."""
    origin = center + spherical_direction(azimuth_deg, elevation_deg) * distance_m
    origin[1] = max(float(origin[1]), min_height_m)

    return look_at_matrix(origin, aim, rolled_up_vector(aim - origin, roll_deg))


_WORLD_ALBEDOS: dict[str, tuple[tuple[float, float, float], ...]] = {
    "outdoor_street": ((0.09, 0.09, 0.10), (0.42, 0.36, 0.30), (0.30, 0.30, 0.32)),
    "indoor_office": ((0.38, 0.30, 0.22), (0.72, 0.71, 0.68), (0.55, 0.57, 0.60)),
    "courtyard": ((0.30, 0.29, 0.27), (0.55, 0.45, 0.36), (0.40, 0.42, 0.36)),
}
_WALL_DISTANCE_M: dict[str, tuple[float, float]] = {
    "outdoor_street": (2.5, 5.0),
    "indoor_office": (1.2, 2.8),
    "courtyard": (3.0, 6.0),
}


class WorldLayout(NamedTuple):
    """Albedos (ground, back wall, side wall) and placements of the world around the patch."""

    albedos: np.ndarray
    back_wall: np.ndarray
    side_wall: np.ndarray
    overhang_center: np.ndarray
    overhang_half: np.ndarray
    pole: tuple[np.ndarray, float] | None


def world_layout(
    world_scene: str,
    sun: np.ndarray,
    patch_center: np.ndarray,
    camera_origin: np.ndarray,
    seed: int,
) -> WorldLayout:
    """Randomized but seeded architecture for a full-world scene type."""
    rng = np.random.default_rng(seed + 13)
    key = world_scene if world_scene in _WORLD_ALBEDOS else "outdoor_street"
    albedos = np.array(_WORLD_ALBEDOS[key]) * rng.uniform(0.8, 1.2, size=(3, 3))

    up = np.array([0.0, 1.0, 0.0])
    wall_scale = np.diag([20.0, 6.0, 1.0, 1.0])
    wall_z = -rng.uniform(*_WALL_DISTANCE_M[key])
    back = look_at_matrix(np.array([0.0, 6.0, wall_z]), np.array([0.0, 6.0, 0.0]), up)
    # Place the side wall opposite the camera's X side so it frames the scene without blocking view.
    side_sign = -1.0 if camera_origin[0] >= 0.0 else 1.0
    side_x = side_sign * rng.uniform(2.2, 5.0)
    side = look_at_matrix(np.array([side_x, 6.0, 0.0]), np.array([0.0, 6.0, 0.0]), up)

    depth = rng.uniform(0.6, 2.0)
    overhang_center = np.array([0.0, rng.uniform(2.4, 3.2), wall_z + depth / 2.0])
    pole = pole_occluder_box(sun, patch_center, camera_origin, rng.uniform(1.0, 2.5))

    return WorldLayout(
        albedos=albedos,
        back_wall=back @ wall_scale,
        side_wall=side @ wall_scale,
        overhang_center=overhang_center,
        overhang_half=np.array([4.0, 0.08, depth / 2.0]),
        pole=pole,
    )
