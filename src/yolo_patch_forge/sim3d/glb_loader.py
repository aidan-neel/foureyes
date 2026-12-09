"""GLB 2.0 mesh and skinned character loader with conforming torso-patch geometry."""

from __future__ import annotations

import io
import json
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from yolo_patch_forge.config import Dust2CharacterType, MaterialConfig, SurfaceType
from yolo_patch_forge.sim3d.meshes import MeshGeometry, compute_vertex_normals

_COMPONENT_DTYPES: dict[int, type[np.generic]] = {
    5120: np.int8,
    5121: np.uint8,
    5122: np.int16,
    5123: np.uint16,
    5125: np.uint32,
    5126: np.float32,
}
_TYPE_COUNTS: dict[str, int] = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}


@dataclass(frozen=True)
class MaterialSpec:
    """Decoded linear PBR base color or texture for one mesh primitive."""

    base_color_rgb: tuple[float, float, float] | None = None
    texture_linear: np.ndarray | None = None
    roughness: float = 0.82
    sheen: float = 0.0
    clearcoat: float = 0.0


@dataclass(frozen=True)
class GLBMeshPart:
    """One posed triangle mesh primitive with optional UVs and material."""

    name: str
    vertices: np.ndarray
    faces: np.ndarray
    uvs: np.ndarray | None
    normals: np.ndarray
    material: MaterialSpec


@dataclass(frozen=True)
class LoadedCharacter:
    """Normalized Y-up standing character facing +Z (feet at y=0) plus torso/shirt geometry."""

    character_id: Dust2CharacterType
    parts: tuple[GLBMeshPart, ...]
    torso_vertices: np.ndarray
    height_m: float
    shirt_part: GLBMeshPart | None = None


def parse_glb(path: Path) -> tuple[dict[str, Any], bytes]:
    """Read the JSON header and binary buffer chunk of a binary glTF 2.0 (`.glb`) file."""
    raw = path.read_bytes()
    if len(raw) < 20 or raw[:4] != b"glTF":
        raise ValueError(f"{path} is not a valid glTF 2.0 binary (.glb) file")

    json_len, _ = struct.unpack("<II", raw[12:20])
    gltf = json.loads(raw[20 : 20 + json_len].decode("utf-8"))
    bin_offset = 20 + json_len
    if bin_offset + 8 > len(raw):
        return gltf, b""

    bin_len, _ = struct.unpack("<II", raw[bin_offset : bin_offset + 8])

    return gltf, raw[bin_offset + 8 : bin_offset + 8 + bin_len]


def read_accessor(gltf: dict[str, Any], blob: bytes, accessor_idx: int) -> np.ndarray:
    """Decode one glTF accessor, honoring interleaved `byteStride` and column-major matrices."""
    acc = gltf["accessors"][accessor_idx]
    bv = gltf["bufferViews"][acc["bufferView"]]
    offset = bv.get("byteOffset", 0) + acc.get("byteOffset", 0)
    dtype = _COMPONENT_DTYPES[acc["componentType"]]
    ncomp = _TYPE_COUNTS[acc["type"]]
    count = int(acc["count"])
    stride = int(bv.get("byteStride", 0))
    itemsize = np.dtype(dtype).itemsize * ncomp

    if stride and stride != itemsize:
        out = np.empty((count, ncomp), dtype=dtype)
        for index in range(count):
            pos = offset + index * stride
            out[index] = np.frombuffer(blob, dtype=dtype, count=ncomp, offset=pos)
    else:
        raw = np.frombuffer(blob, dtype=dtype, count=count * ncomp, offset=offset)
        out = raw.reshape(count, ncomp).copy()

    if ncomp == 1:
        return out[:, 0]
    if acc["type"] == "MAT4":
        return out.reshape(count, 4, 4).transpose(0, 2, 1)

    return out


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


def _texture_image_index(gltf: dict[str, Any], tex_idx: int) -> int | None:
    tex = gltf["textures"][tex_idx]
    if "source" in tex:
        return int(tex["source"])

    webp = tex.get("extensions", {}).get("EXT_texture_webp", {})

    return int(webp["source"]) if "source" in webp else None


def _decode_linear_image(gltf: dict[str, Any], blob: bytes, img_idx: int) -> np.ndarray:
    img_def = gltf["images"][img_idx]
    bv = gltf["bufferViews"][img_def["bufferView"]]
    offset = int(bv.get("byteOffset", 0))
    raw = blob[offset : offset + int(bv["byteLength"])]
    rgb = np.asarray(Image.open(io.BytesIO(raw)).convert("RGB"), dtype=np.float32) / 255.0

    return np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4).astype(np.float32)


def _node_world_matrices(
    gltf: dict[str, Any],
    local_t: list[np.ndarray],
    local_r: list[np.ndarray],
    local_s: list[np.ndarray],
) -> list[np.ndarray]:
    nodes = gltf["nodes"]
    parents = {child: idx for idx, node in enumerate(nodes) for child in node.get("children", [])}
    cache: dict[int, np.ndarray] = {}

    def compute(idx: int) -> np.ndarray:
        if idx in cache:
            return cache[idx]

        node = nodes[idx]
        if "matrix" in node:
            mat = np.asarray(node["matrix"], dtype=np.float64).reshape(4, 4).T
        else:
            mat = trs_matrix(local_t[idx], local_r[idx], local_s[idx])

        if idx in parents:
            mat = compute(parents[idx]) @ mat
        cache[idx] = mat

        return mat

    return [compute(idx) for idx in range(len(nodes))]


def load_glb_static_meshes(path: Path) -> list[GLBMeshPart]:
    """Load all static triangle meshes and decoded linear textures from a `.glb` environment."""
    gltf, blob = parse_glb(path)
    nodes = gltf.get("nodes", [])
    local_t = [np.asarray(n.get("translation", [0, 0, 0]), dtype=np.float64) for n in nodes]
    local_r = [np.asarray(n.get("rotation", [0, 0, 0, 1]), dtype=np.float64) for n in nodes]
    local_s = [np.asarray(n.get("scale", [1, 1, 1]), dtype=np.float64) for n in nodes]
    worlds = _node_world_matrices(gltf, local_t, local_r, local_s)

    tex_cache: dict[int, np.ndarray] = {}
    parts: list[GLBMeshPart] = []

    for node_idx, node in enumerate(nodes):
        if "mesh" not in node:
            continue

        mat_w = worlds[node_idx]
        rot_w = mat_w[:3, :3]
        for prim_idx, prim in enumerate(gltf["meshes"][node["mesh"]]["primitives"]):
            if prim.get("mode", 4) != 4:
                continue

            pos = read_accessor(gltf, blob, prim["attributes"]["POSITION"]).astype(np.float64)
            verts = ((pos @ rot_w.T) + mat_w[:3, 3]).astype(np.float32)
            faces = (
                read_accessor(gltf, blob, prim["indices"]).reshape(-1, 3).astype(np.uint32)
                if "indices" in prim
                else np.arange(len(pos), dtype=np.uint32).reshape(-1, 3)
            )
            uvs = (
                read_accessor(gltf, blob, prim["attributes"]["TEXCOORD_0"]).astype(np.float32)
                if "TEXCOORD_0" in prim["attributes"]
                else None
            )
            material = _static_material(gltf, blob, prim.get("material"), tex_cache)
            normals = compute_vertex_normals(verts, faces)
            parts.append(
                GLBMeshPart(f"env_{node_idx}_{prim_idx}", verts, faces, uvs, normals, material)
            )

    return parts


def _static_material(
    gltf: dict[str, Any],
    blob: bytes,
    mat_idx: int | None,
    tex_cache: dict[int, np.ndarray],
) -> MaterialSpec:
    if mat_idx is None:
        return MaterialSpec(base_color_rgb=(0.5, 0.5, 0.5))

    pbr = gltf["materials"][mat_idx].get("pbrMetallicRoughness", {})
    roughness = float(pbr.get("roughnessFactor", 0.85))
    bct = pbr.get("baseColorTexture")
    if bct is not None:
        img_idx = _texture_image_index(gltf, int(bct["index"]))
        if img_idx is not None:
            if img_idx not in tex_cache:
                tex_cache[img_idx] = _decode_linear_image(gltf, blob, img_idx)
            return MaterialSpec(texture_linear=tex_cache[img_idx], roughness=roughness)

    factor = pbr.get("baseColorFactor", [0.6, 0.55, 0.45, 1.0])

    return MaterialSpec(
        base_color_rgb=(float(factor[0]), float(factor[1]), float(factor[2])),
        roughness=roughness,
    )


def _apply_animation_pose(
    gltf: dict[str, Any],
    blob: bytes,
    local_t: list[np.ndarray],
    local_r: list[np.ndarray],
    local_s: list[np.ndarray],
    anim_name: str,
) -> None:
    anims = gltf.get("animations", [])
    if not anims:
        return

    anim = next((a for a in anims if anim_name.lower() in a.get("name", "").lower()), anims[0])
    for channel in anim["channels"]:
        target = channel["target"]
        node_idx, path = int(target["node"]), target["path"]
        sampler = anim["samplers"][int(channel["sampler"])]
        values = read_accessor(gltf, blob, int(sampler["output"]))
        sample = values[1] if sampler.get("interpolation") == "CUBICSPLINE" else values[0]
        if path == "translation":
            local_t[node_idx] = sample.astype(np.float64)
        elif path == "rotation":
            local_r[node_idx] = sample.astype(np.float64)
        elif path == "scale":
            local_s[node_idx] = sample.astype(np.float64)


def _character_material(
    character_id: Dust2CharacterType,
    gltf: dict[str, Any],
    blob: bytes,
    mat_idx: int | None,
    tex_cache: dict[int, np.ndarray],
) -> tuple[MaterialSpec, bool]:
    """Return `(MaterialSpec, is_torso_surface)` with CS2 tactical styling per character."""
    mat_name = gltf["materials"][mat_idx].get("name", "") if mat_idx is not None else ""
    if character_id == "cs2_agent":
        if mat_name == "Wolf3D_Outfit_Top":
            return MaterialSpec(base_color_rgb=(0.07, 0.08, 0.09), roughness=0.88, sheen=0.35), True
        if mat_name == "Wolf3D_Outfit_Bottom":
            return MaterialSpec(base_color_rgb=(0.16, 0.15, 0.12), roughness=0.88), False
        if mat_name == "Wolf3D_Headwear":
            return MaterialSpec(base_color_rgb=(0.08, 0.09, 0.07), roughness=0.85), False
        if mat_name == "Wolf3D_Outfit_Footwear":
            return MaterialSpec(base_color_rgb=(0.05, 0.04, 0.03), roughness=0.65), False

    base = _static_material(gltf, blob, mat_idx, tex_cache)
    if character_id == "ct_vanguard" and "Visor" in mat_name:
        return MaterialSpec(base_color_rgb=(0.02, 0.03, 0.05), roughness=0.15, clearcoat=0.8), False
    if character_id == "ct_vanguard" and base.texture_linear is not None:
        tint = np.array([0.15, 0.23, 0.37], dtype=np.float32)
        return MaterialSpec(
            texture_linear=np.clip(base.texture_linear * tint, 0.0, 1.0), roughness=0.72
        ), True

    return base, (character_id == "t_operative")


def load_glb_character(
    path: Path,
    character_id: Dust2CharacterType,
    target_height_m: float = 1.78,
) -> LoadedCharacter:
    """Load, pose, and normalize a rigged `.glb` character standing at `y=0` facing `+Z`."""
    gltf, blob = parse_glb(path)
    nodes = gltf["nodes"]
    local_t = [np.asarray(n.get("translation", [0, 0, 0]), dtype=np.float64) for n in nodes]
    local_r = [np.asarray(n.get("rotation", [0, 0, 0, 1]), dtype=np.float64) for n in nodes]
    local_s = [np.asarray(n.get("scale", [1, 1, 1]), dtype=np.float64) for n in nodes]

    if character_id == "cs2_agent":
        overrides = {
            "LeftArm": ((1.0, 0.0, 0.0), 22.0),
            "RightArm": ((1.0, 0.0, 0.0), 22.0),
            "LeftForeArm": ((0.0, 0.0, 1.0), -8.0),
            "RightForeArm": ((0.0, 0.0, 1.0), 8.0),
        }
        for idx, node in enumerate(nodes):
            if (delta := overrides.get(node.get("name", ""))) is not None:
                local_r[idx] = quat_multiply(local_r[idx], axis_angle_quat(*delta))
    else:
        _apply_animation_pose(gltf, blob, local_t, local_r, local_s, "Idle")

    worlds = _node_world_matrices(gltf, local_t, local_r, local_s)
    tex_cache: dict[int, np.ndarray] = {}
    raw_parts: list[tuple[str, np.ndarray, np.ndarray, np.ndarray | None, MaterialSpec, bool]] = []

    for node_idx, node in enumerate(nodes):
        if "mesh" not in node:
            continue

        joint_mats: np.ndarray | None = None
        if "skin" in node:
            skin = gltf["skins"][int(node["skin"])]
            inv_bind = read_accessor(gltf, blob, int(skin["inverseBindMatrices"]))
            joint_mats = np.stack(
                [worlds[int(j)] @ inv_bind[k] for k, j in enumerate(skin["joints"])], axis=0
            )
        node_mat = worlds[node_idx]
        for prim_idx, prim in enumerate(gltf["meshes"][node["mesh"]]["primitives"]):
            if prim.get("mode", 4) != 4:
                continue

            pos = read_accessor(gltf, blob, prim["attributes"]["POSITION"]).astype(np.float64)
            if joint_mats is not None and "JOINTS_0" in prim["attributes"]:
                jidx = read_accessor(gltf, blob, prim["attributes"]["JOINTS_0"])
                jwgt = read_accessor(gltf, blob, prim["attributes"]["WEIGHTS_0"]).astype(np.float64)
                jwgt /= np.maximum(jwgt.sum(axis=1, keepdims=True), 1e-8)
                pos_h = np.concatenate([pos, np.ones((len(pos), 1))], axis=1)
                verts = np.zeros((len(pos), 3), dtype=np.float64)
                for slot in range(4):
                    blended = np.einsum("vij,vj->vi", joint_mats[jidx[:, slot]], pos_h)[:, :3]
                    verts += jwgt[:, slot : slot + 1] * blended
            else:
                verts = (pos @ node_mat[:3, :3].T) + node_mat[:3, 3]

            faces = read_accessor(gltf, blob, prim["indices"]).reshape(-1, 3).astype(np.uint32)
            uvs = (
                read_accessor(gltf, blob, prim["attributes"]["TEXCOORD_0"]).astype(np.float32)
                if "TEXCOORD_0" in prim["attributes"]
                else None
            )
            mat_spec, is_torso = _character_material(
                character_id, gltf, blob, prim.get("material"), tex_cache
            )
            raw_parts.append(
                (f"{character_id}_{node_idx}_{prim_idx}", verts, faces, uvs, mat_spec, is_torso)
            )

    all_verts = np.concatenate([p[1] for p in raw_parts], axis=0)
    lo, hi = all_verts.min(axis=0), all_verts.max(axis=0)
    scale = target_height_m / max(float(hi[1] - lo[1]), 1e-4)
    center = np.array([(lo[0] + hi[0]) * 0.5, lo[1], (lo[2] + hi[2]) * 0.5], dtype=np.float64)
    flip_xz = character_id != "cs2_agent"

    parts: list[GLBMeshPart] = []
    torso_chunks: list[np.ndarray] = []
    shirt_part: GLBMeshPart | None = None
    for name, verts, faces, uvs, mat_spec, is_torso in raw_parts:
        norm_v = (verts - center) * scale
        if flip_xz:
            norm_v[:, 0] = -norm_v[:, 0]
            norm_v[:, 2] = -norm_v[:, 2]
        v32 = norm_v.astype(np.float32)
        normals = compute_vertex_normals(v32, faces)
        if character_id == "cs2_agent" and is_torso:
            # Map the adversarial texture directly onto the 3D shirt garment (collar to waist).
            su = np.clip(0.5 + v32[:, 0] / 0.56, 0.0, 1.0)
            sv = np.clip((1.54 - v32[:, 1]) / 0.72, 0.0, 1.0)
            shirt_uvs = np.stack([su, sv], axis=1).astype(np.float32)
            shirt_part = GLBMeshPart(name, v32, faces, shirt_uvs, normals, mat_spec)
            torso_chunks.append(v32)
            continue

        parts.append(GLBMeshPart(name, v32, faces, uvs, normals, mat_spec))
        if is_torso:
            torso_chunks.append(v32)

    torso = np.concatenate(torso_chunks, axis=0) if torso_chunks else parts[0].vertices

    return LoadedCharacter(character_id, tuple(parts), torso, target_height_m, shirt_part)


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
    """Conform a chest-patch cloth mesh directly to the posed character's front torso surface."""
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
    z_samples = front[nearest, 2]
    pz = np.percentile(z_samples, 82, axis=1).reshape(res + 1, res + 1) + standoff_m

    if surface_type == "cloth_fold" and deform_strength > 0.0:
        xn = (u - 0.5) * 2.0
        yn = (0.5 - v) * 2.0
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
    faces = np.concatenate(
        [
            np.stack([tl, tl + row, tl + 1], axis=1),
            np.stack([tl + 1, tl + row, tl + row + 1], axis=1),
        ],
        axis=0,
    ).astype(np.uint32)
    normals = compute_vertex_normals(vertices, faces)

    return MeshGeometry(vertices=vertices, faces=faces, uvs=uvs, normals=normals)
