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
