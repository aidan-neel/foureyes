"""Pure math, PBR material specs, and conforming torso-patch mesh helpers for GLB loading."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from yolo_patch_forge.config import Dust2CharacterType, MaterialConfig, SurfaceType
from yolo_patch_forge.sim3d.meshes import MeshGeometry, compute_vertex_normals


@dataclass(frozen=True)
class MaterialSpec:
    """Decoded full-PBR maps (linear albedo, roughness, metallic, tangent normal)."""

    material_key: str
    base_color_rgb: tuple[float, float, float] | None = None
    texture_linear: np.ndarray | None = None
    roughness: float = 0.82
    roughness_map: np.ndarray | None = None
    metallic: float = 0.0
    metallic_map: np.ndarray | None = None
    normal_map: np.ndarray | None = None
    sheen: float = 0.0
    clearcoat: float = 0.0


@dataclass(frozen=True)
class GLBMeshPart:
    """One posed triangle mesh primitive with UVs, normals, and full PBR material."""

    name: str
    vertices: np.ndarray
    faces: np.ndarray
    uvs: np.ndarray | None
    normals: np.ndarray
    material: MaterialSpec


@dataclass(frozen=True)
class LoadedCharacter:
    """Normalized Y-up CS2 agent facing +Z (feet at y=0) with Clean and Patched torso meshes."""

    character_id: Dust2CharacterType
    parts: tuple[GLBMeshPart, ...]
    clean_torso_parts: tuple[GLBMeshPart, ...]
    patched_torso: GLBMeshPart
    torso_vertices: np.ndarray
    height_m: float


def quat_to_matrix(quat: np.ndarray) -> np.ndarray:
    """Convert a glTF `(x, y, z, w)` unit quaternion into a 4x4 homogeneous rotation matrix."""
    norm = float(np.linalg.norm(quat))
    x, y, z, w = (quat / norm) if norm > 1e-12 else (0.0, 0.0, 0.0, 1.0)

    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w), 0.0],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w), 0.0],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y), 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )


def axis_angle_quat(axis: tuple[float, float, float], deg: float) -> np.ndarray:
    """Unit `(x, y, z, w)` quaternion for a rotation of `deg` degrees about `axis`."""
    half = np.radians(deg) * 0.5
    vec = np.asarray(axis, dtype=np.float64)
    vec = vec / max(float(np.linalg.norm(vec)), 1e-12)

    return np.array([*(vec * np.sin(half)), np.cos(half)], dtype=np.float64)


def quat_multiply(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    """Hamilton product of two `(x, y, z, w)` quaternions."""
    x1, y1, z1, w1 = q1
    x2, y2, z2, w2 = q2

    return np.array(
        [
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        ],
        dtype=np.float64,
    )


def trs_matrix(t: np.ndarray, r: np.ndarray, s: np.ndarray) -> np.ndarray:
    """Compose translation, `(x, y, z, w)` rotation, and scale into a 4x4 transform."""
    matrix = quat_to_matrix(r)
    matrix[:3, 0] *= s[0]
    matrix[:3, 1] *= s[1]
    matrix[:3, 2] *= s[2]
    matrix[:3, 3] = t

    return matrix


def build_chest_square_patch(
    all_vertices: np.ndarray,
    character_id: str,
    *,
    side_m: float = 0.34,
    chest_center_y: float = 1.24,
    resolution: int = 24,
    standoff_m: float = 0.024,
) -> GLBMeshPart:
    """Conform a true IRL-printable square chest patch (`side_m x side_m`) onto an agent's torso.

    Aligns the square's horizontal axis to the chest's natural yaw so the patch drapes flush over
    the original T-shirt/vest without clipping or wrapping onto sleeves, head, or legs.
    """
    head = all_vertices[all_vertices[:, 1] > 1.56]
    waist = all_vertices[(all_vertices[:, 1] >= 0.92) & (all_vertices[:, 1] <= 1.06)]
    cx = (
        float(0.5 * (np.median(head[:, 0]) + np.median(waist[:, 0])))
        if len(head) and len(waist)
        else 0.0
    )
    cz = (
        float(0.5 * (np.median(head[:, 2]) + np.median(waist[:, 2])))
        if len(head) and len(waist)
        else 0.0
    )

    chest = all_vertices[
        (np.abs(all_vertices[:, 0] - cx) <= 0.16)
        & (all_vertices[:, 1] >= chest_center_y - 0.17)
        & (all_vertices[:, 1] <= chest_center_y + 0.17)
        & (all_vertices[:, 2] > cz - 0.04)
        & (all_vertices[:, 2] < cz + 0.24)
    ]
    if len(chest) < 20:
        chest = all_vertices

    # Estimate chest horizontal slope dz/dx across frontmost chest points (capped to +-30 deg).
    front_pts = chest[chest[:, 2] >= np.percentile(chest[:, 2], 55)]
    if len(front_pts) >= 10:
        dx = front_pts[:, 0] - float(front_pts[:, 0].mean())
        dz = front_pts[:, 2] - float(front_pts[:, 2].mean())
        slope = float(np.dot(dx, dz) / max(float(np.dot(dx, dx)), 1e-6))
        yaw_rad = float(np.clip(np.arctan(slope), np.radians(-28.0), np.radians(28.0)))
    else:
        yaw_rad = 0.0

    # Local orthonormal tangent basis on the chest: `right` along shirt width, `normal` outward +Z.
    right = np.array([np.cos(yaw_rad), 0.0, np.sin(yaw_rad)], dtype=np.float64)
    normal = np.array([-np.sin(yaw_rad), 0.0, np.cos(yaw_rad)], dtype=np.float64)
    if normal[2] < 0.0:
        normal = -normal
        right = -right
    up = np.array([0.0, 1.0, 0.0], dtype=np.float64)

    origin = np.array([cx + 0.015, chest_center_y, cz], dtype=np.float64)
    rel = chest - origin
    c_u = rel @ right
    c_v = rel @ up
    c_n = rel @ normal

    steps = np.linspace(0.0, 1.0, resolution + 1)
    u_grid, v_grid = np.meshgrid(steps, steps)
    local_x = (u_grid - 0.5) * side_m
    local_y = (0.5 - v_grid) * side_m

    # Smoothly drape each grid point onto the outermost front chest surface (with gentle stiffness).
    qx = local_x.ravel()
    qy = local_y.ravel()
    d2 = (qx[:, None] - c_u[None, :]) ** 2 + (qy[:, None] - c_v[None, :]) ** 2
    k = min(14, len(chest))
    nearest = np.argpartition(d2, k - 1, axis=1)[:, :k]
    depth = np.percentile(c_n[nearest], 94, axis=1).reshape(resolution + 1, resolution + 1)

    # Light 3x3 box smoothing so the printed square lies like crisp matte paper / T-shirt transfer.
    for _ in range(3):
        padded = np.pad(depth, 1, mode="edge")
        depth = (
            padded[:-2, :-2]
            + padded[:-2, 1:-1]
            + padded[:-2, 2:]
            + padded[1:-1, :-2]
            + padded[1:-1, 1:-1]
            + padded[1:-1, 2:]
            + padded[2:, :-2]
            + padded[2:, 1:-1]
            + padded[2:, 2:]
        ) / 9.0

    # Keep the center slightly proud and never let corners dip behind the underlying shirt mesh.
    depth = np.maximum(depth, float(np.percentile(depth, 70)) - 0.012) + standoff_m

    pts = (
        origin[None, None, :]
        + local_x[:, :, None] * right[None, None, :]
        + local_y[:, :, None] * up[None, None, :]
        + depth[:, :, None] * normal[None, None, :]
    )
    vertices = pts.reshape(-1, 3).astype(np.float32)
    uvs = np.stack([u_grid, v_grid], axis=-1).reshape(-1, 2).astype(np.float32)

    row = resolution + 1
    jj, ii = np.meshgrid(np.arange(resolution), np.arange(resolution), indexing="ij")
    tl = (jj * row + ii).ravel()
    first = np.stack([tl, tl + row, tl + 1], axis=1)
    second = np.stack([tl + 1, tl + row, tl + row + 1], axis=1)
    faces = np.concatenate([first, second], axis=0).astype(np.uint32)

    spec = MaterialSpec(
        material_key=f"{character_id}_chest_square_patch",
        base_color_rgb=(0.5, 0.5, 0.5),
        roughness=0.88,
        sheen=0.25,
    )

    return GLBMeshPart("patch", vertices, faces, uvs, compute_vertex_normals(vertices, faces), spec)


def fit_torso_patch_mesh(
    torso_vertices: np.ndarray,
    width_m: float,
    height_m: float,
    chest_center_y: float,
    surface_type: SurfaceType,
    material_cfg: MaterialConfig,
    rng: np.random.Generator,
    deform_strength: float = 0.4,
    standoff_m: float = 0.009,
) -> MeshGeometry:
    """Conform a chest-patch cloth mesh directly to a character's front torso surface."""
    front = torso_vertices[
        (torso_vertices[:, 2] > 0.0)
        & (np.abs(torso_vertices[:, 0]) < width_m * 0.85)
        & (torso_vertices[:, 1] > chest_center_y - height_m * 0.75)
        & (torso_vertices[:, 1] < chest_center_y + height_m * 0.75)
    ]
    if len(front) < 12:
        front = torso_vertices

    res = material_cfg.mesh_resolution
    steps = np.linspace(0.0, 1.0, res + 1)
    u, v = np.meshgrid(steps, steps)
    px = (u - 0.5) * width_m
    py = (chest_center_y + 0.5 * height_m) - v * height_m

    query = np.stack([px.ravel(), py.ravel()], axis=1)
    diff = query[:, None, :] - front[None, :, :2]
    d2 = np.sum(diff * diff, axis=2)
    k = min(12, len(front))
    nearest = np.argpartition(d2, k - 1, axis=1)[:, :k]
    pz = np.percentile(front[nearest, 2], 82, axis=1).reshape(res + 1, res + 1) + standoff_m

    if surface_type == "cloth_fold" and deform_strength > 0.0:
        xn, yn = (u - 0.5) * 2.0, (0.5 - v) * 2.0
        freq = rng.uniform(3.0, 7.0)
        angle = rng.uniform(0.0, np.pi)
        phase = rng.uniform(0.0, 2.0 * np.pi)
        ripple = np.sin(freq * (np.cos(angle) * xn + np.sin(angle) * yn) + phase)
        pz = pz + (0.005 * deform_strength) * (ripple * 0.5 + 0.5)

    vertices = np.stack([px, py, pz], axis=-1).reshape(-1, 3).astype(np.float32)
    uvs = np.stack([u, v], axis=-1).reshape(-1, 2).astype(np.float32)
    row = res + 1
    jj, ii = np.meshgrid(np.arange(res), np.arange(res), indexing="ij")
    tl = (jj * row + ii).ravel()
    first = np.stack([tl, tl + row, tl + 1], axis=1)
    second = np.stack([tl + 1, tl + row, tl + row + 1], axis=1)
    faces = np.concatenate([first, second], axis=0).astype(np.uint32)

    return MeshGeometry(
        vertices=vertices,
        faces=faces,
        uvs=uvs,
        normals=compute_vertex_normals(vertices, faces),
    )
