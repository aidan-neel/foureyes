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
    patched_surround_parts: tuple[GLBMeshPart, ...]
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


def _split_poly_by_plane(
    poly: list[np.ndarray], vals: list[float]
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Split a convex polygon with per-vertex attributes `(pos3, norm3, uv2, su, sv)` at `val=0`."""
    pos_out: list[np.ndarray] = []
    neg_out: list[np.ndarray] = []
    n = len(poly)
    for i in range(n):
        a, va = poly[i], vals[i]
        b, vb = poly[(i + 1) % n], vals[(i + 1) % n]
        if va >= 0.0:
            pos_out.append(a)
        if va <= 0.0:
            neg_out.append(a)
        if (va > 0.0 and vb < 0.0) or (va < 0.0 and vb > 0.0):
            t = va / (va - vb)
            mid = a + t * (b - a)
            pos_out.append(mid)
            neg_out.append(mid)

    return pos_out, neg_out


def _append_fan(
    poly: list[np.ndarray],
    verts: list[np.ndarray],
    norms: list[np.ndarray],
    uvs: list[np.ndarray],
    faces: list[tuple[int, int, int]],
    *,
    use_patch_uv: bool,
    side_m: float,
) -> None:
    if len(poly) < 3:
        return
    base = len(verts)
    for attr in poly:
        verts.append(attr[:3])
        nvec = attr[3:6]
        nlen = float(np.linalg.norm(nvec))
        norms.append(nvec / nlen if nlen > 1e-8 else np.array([0.0, 0.0, 1.0]))
        if use_patch_uv:
            uvs.append(np.array([attr[8] / side_m + 0.5, attr[9] / side_m + 0.5]))
        else:
            uvs.append(attr[6:8])
    for k in range(1, len(poly) - 1):
        faces.append((base, base + k, base + k + 1))


def wrap_square_on_shirt_meshes(
    torso_parts: list[GLBMeshPart],
    all_vertices: np.ndarray,
    character_id: str,
    *,
    side_m: float = 0.34,
    chest_center_y: float = 1.25,
) -> tuple[tuple[GLBMeshPart, ...], GLBMeshPart]:
    """Clip a `side_m x side_m` printed square directly into the real 3D CS2 shirt fabric meshes.

    Every triangle inside the front-chest cylindrical arc-length square becomes part of `patch`
    with exact 1:1 `[0, 1]^2` UVs and the real folded garment normals (0 mm floating); every
    triangle outside stays in `surround_parts` with its original CS2 shirt texture and PBR maps.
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

    torso_all = np.concatenate([p.vertices for p in torso_parts], axis=0)
    band = torso_all[
        (np.abs(torso_all[:, 0] - cx) <= 0.18)
        & (torso_all[:, 1] >= chest_center_y - 0.16)
        & (torso_all[:, 1] <= chest_center_y + 0.16)
        & (torso_all[:, 2] > cz - 0.02)
        & (torso_all[:, 2] < cz + 0.25)
    ]
    front_band = band[band[:, 2] >= np.percentile(band[:, 2], 50)] if len(band) >= 10 else band
    if len(front_band) >= 10:
        dx_f = front_band[:, 0] - cx
        dz_f = front_band[:, 2] - cz
        r_eff = float(np.clip(np.median(np.hypot(dx_f, dz_f)), 0.14, 0.22))
        slope = float(
            np.dot(dx_f - dx_f.mean(), dz_f - dz_f.mean())
            / max(float(np.dot(dx_f - dx_f.mean(), dx_f - dx_f.mean())), 1e-6)
        )
        yaw_rad = float(np.clip(-np.arctan(slope), np.radians(-28.0), np.radians(28.0)))
    else:
        r_eff, yaw_rad = 0.17, 0.0

    half = side_m * 0.5
    p_verts: list[np.ndarray] = []
    p_norms: list[np.ndarray] = []
    p_uvs: list[np.ndarray] = []
    p_faces: list[tuple[int, int, int]] = []
    surround_parts: list[GLBMeshPart] = []

    for part in torso_parts:
        v = part.vertices.astype(np.float64)
        nrm = part.normals.astype(np.float64)
        orig_uv = (
            part.uvs.astype(np.float64)
            if part.uvs is not None and len(part.uvs) == len(v)
            else np.zeros((len(v), 2), dtype=np.float64)
        )
        dx = v[:, 0] - cx
        dz = v[:, 2] - cz
        rad = np.hypot(dx, dz)
        theta = np.arctan2(dx, dz)
        d_theta = (theta - yaw_rad + np.pi) % (2.0 * np.pi) - np.pi
        su = r_eff * d_theta
        sv = chest_center_y - v[:, 1]
        attrs = np.concatenate([v, nrm, orig_uv, su[:, None], sv[:, None]], axis=1)

        s_verts: list[np.ndarray] = []
        s_norms: list[np.ndarray] = []
        s_uvs: list[np.ndarray] = []
        s_faces: list[tuple[int, int, int]] = []

        fwd_x, fwd_z = float(np.sin(yaw_rad)), float(np.cos(yaw_rad))
        for f in part.faces:
            i0, i1, i2 = int(f[0]), int(f[1]), int(f[2])
            tri = [attrs[i0], attrs[i1], attrs[i2]]
            tri_r = max(float(rad[i0]), float(rad[i1]), float(rad[i2]))
            tri_th = max(abs(float(d_theta[i0])), abs(float(d_theta[i1])), abs(float(d_theta[i2])))
            tri_n = (nrm[i0] + nrm[i1] + nrm[i2]) / 3.0
            faces_front = float(tri_n[0] * fwd_x + tri_n[2] * fwd_z) > -0.15
            in_bounds = (
                faces_front
                and tri_r < 0.255
                and tri_th < 1.25
                and max(float(su[i0]), float(su[i1]), float(su[i2])) > -half
                and min(float(su[i0]), float(su[i1]), float(su[i2])) < half
                and max(float(sv[i0]), float(sv[i1]), float(sv[i2])) > -half
                and min(float(sv[i0]), float(sv[i1]), float(sv[i2])) < half
            )
            if not in_bounds:
                _append_fan(
                    tri, s_verts, s_norms, s_uvs, s_faces, use_patch_uv=False, side_m=side_m
                )
                continue

            inside: list[np.ndarray] = tri
            for axis, bound, sign in (
                (8, -half, 1.0),
                (8, half, -1.0),
                (9, -half, 1.0),
                (9, half, -1.0),
            ):
                if len(inside) < 3:
                    break
                vals = [sign * (float(pt[axis]) - bound) for pt in inside]
                inside, rejected = _split_poly_by_plane(inside, vals)
                if len(rejected) >= 3:
                    _append_fan(
                        rejected,
                        s_verts,
                        s_norms,
                        s_uvs,
                        s_faces,
                        use_patch_uv=False,
                        side_m=side_m,
                    )
            if len(inside) >= 3:
                _append_fan(
                    inside, p_verts, p_norms, p_uvs, p_faces, use_patch_uv=True, side_m=side_m
                )

        if s_faces:
            surround_parts.append(
                GLBMeshPart(
                    f"{part.name}_surr",
                    np.asarray(s_verts, dtype=np.float32),
                    np.asarray(s_faces, dtype=np.uint32),
                    np.asarray(s_uvs, dtype=np.float32),
                    np.asarray(s_norms, dtype=np.float32),
                    part.material,
                )
            )

    if not p_faces:
        raise ValueError(
            f"No front-chest shirt triangles found for {character_id} within {side_m}m"
        )

    spec = MaterialSpec(
        material_key=f"{character_id}_shirt_wrapped_square",
        base_color_rgb=(0.5, 0.5, 0.5),
        roughness=0.86,
        sheen=0.35,
    )
    patch_part = GLBMeshPart(
        "patch",
        np.asarray(p_verts, dtype=np.float32),
        np.asarray(p_faces, dtype=np.uint32),
        np.clip(np.asarray(p_uvs, dtype=np.float32), 0.0, 1.0),
        np.asarray(p_norms, dtype=np.float32),
        spec,
    )

    return tuple(surround_parts), patch_part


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
