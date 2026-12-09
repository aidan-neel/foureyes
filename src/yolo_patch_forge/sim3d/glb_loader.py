"""GLB 2.0 full-PBR environment and CS2 skinned character loader."""

from __future__ import annotations

import io
import json
import struct
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from yolo_patch_forge.config import Dust2CharacterType
from yolo_patch_forge.sim3d.glb_math import (
    GLBMeshPart,
    LoadedCharacter,
    MaterialSpec,
    axis_angle_quat,
    fit_torso_patch_mesh,
    quat_multiply,
    quat_to_matrix,
    trs_matrix,
)
from yolo_patch_forge.sim3d.meshes import compute_vertex_normals

__all__ = [
    "GLBMeshPart",
    "LoadedCharacter",
    "MaterialSpec",
    "axis_angle_quat",
    "fit_torso_patch_mesh",
    "load_glb_character",
    "load_glb_static_meshes",
    "parse_glb",
    "quat_multiply",
    "quat_to_matrix",
    "read_accessor",
    "trs_matrix",
]

_COMPONENT_DTYPES: dict[int, type[np.generic]] = {
    5120: np.int8,
    5121: np.uint8,
    5122: np.int16,
    5123: np.uint16,
    5125: np.uint32,
    5126: np.float32,
}
_TYPE_COUNTS: dict[str, int] = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}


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


def _texture_image_index(gltf: dict[str, Any], tex_idx: int) -> int | None:
    tex = gltf["textures"][tex_idx]
    if "source" in tex:
        return int(tex["source"])

    webp = tex.get("extensions", {}).get("EXT_texture_webp", {})

    return int(webp["source"]) if "source" in webp else None


def _decode_image(
    gltf: dict[str, Any], blob: bytes, img_idx: int, *, srgb: bool, max_dim: int
) -> np.ndarray:
    bv = gltf["bufferViews"][gltf["images"][img_idx]["bufferView"]]
    offset = int(bv.get("byteOffset", 0))
    im = Image.open(io.BytesIO(blob[offset : offset + int(bv["byteLength"])])).convert("RGB")
    if max(im.size) > max_dim:
        im.thumbnail((max_dim, max_dim), Image.Resampling.LANCZOS)

    arr = np.asarray(im, dtype=np.float32) / 255.0
    if not srgb:
        return arr

    return np.where(arr <= 0.04045, arr / 12.92, ((arr + 0.055) / 1.055) ** 2.4).astype(np.float32)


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


def _decode_pbr_materials(
    prefix: str, gltf: dict[str, Any], blob: bytes, max_dim: int = 1024
) -> dict[int, MaterialSpec]:
    img_cache: dict[tuple[int, bool], np.ndarray] = {}
    specs: dict[int, MaterialSpec] = {}

    def get_img(tex_idx: int, srgb: bool) -> np.ndarray | None:
        img_idx = _texture_image_index(gltf, tex_idx)
        if img_idx is None:
            return None
        key = (img_idx, srgb)
        if key not in img_cache:
            img_cache[key] = _decode_image(gltf, blob, img_idx, srgb=srgb, max_dim=max_dim)
        return img_cache[key]

    for mat_idx, mat in enumerate(gltf.get("materials", [])):
        pbr = mat.get("pbrMetallicRoughness", {})
        albedo_tex = (
            get_img(int(pbr["baseColorTexture"]["index"]), True)
            if "baseColorTexture" in pbr
            else None
        )
        bcf = pbr.get("baseColorFactor", [0.6, 0.55, 0.45, 1.0])
        base_rgb = None if albedo_tex is not None else (float(bcf[0]), float(bcf[1]), float(bcf[2]))

        rough_factor = float(pbr.get("roughnessFactor", 0.82))
        metal_factor = float(pbr.get("metallicFactor", 0.0))
        rough_map: np.ndarray | None = None
        metal_map: np.ndarray | None = None
        if "metallicRoughnessTexture" in pbr:
            mr = get_img(int(pbr["metallicRoughnessTexture"]["index"]), False)
            if mr is not None:
                rough_map = np.clip(mr[:, :, 1] * rough_factor, 0.08, 0.98).astype(np.float32)
                mm = np.clip(mr[:, :, 2] * metal_factor, 0.0, 1.0).astype(np.float32)
                if float(mm.max()) > 0.05:
                    metal_map = mm

        normal_map = (
            get_img(int(mat["normalTexture"]["index"]), False) if "normalTexture" in mat else None
        )
        specs[mat_idx] = MaterialSpec(
            material_key=f"{prefix}_mat_{mat_idx}",
            base_color_rgb=base_rgb,
            texture_linear=albedo_tex,
            roughness=rough_factor,
            roughness_map=rough_map,
            metallic=metal_factor,
            metallic_map=metal_map,
            normal_map=normal_map,
        )

    return specs


def load_glb_static_meshes(path: Path, max_tex_dim: int = 1024) -> list[GLBMeshPart]:
    """Load all static triangle meshes with deduplicated full-PBR material specs."""
    gltf, blob = parse_glb(path)
    nodes = gltf.get("nodes", [])
    local_t = [np.asarray(n.get("translation", [0, 0, 0]), dtype=np.float64) for n in nodes]
    local_r = [np.asarray(n.get("rotation", [0, 0, 0, 1]), dtype=np.float64) for n in nodes]
    local_s = [np.asarray(n.get("scale", [1, 1, 1]), dtype=np.float64) for n in nodes]
    worlds = _node_world_matrices(gltf, local_t, local_r, local_s)
    materials = _decode_pbr_materials(path.stem, gltf, blob, max_dim=max_tex_dim)
    fallback = MaterialSpec(material_key=f"{path.stem}_fallback", base_color_rgb=(0.5, 0.5, 0.5))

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
            spec = materials.get(prim.get("material", -1), fallback)
            normals = compute_vertex_normals(verts, faces)
            parts.append(
                GLBMeshPart(f"env_{node_idx}_{prim_idx}", verts, faces, uvs, normals, spec)
            )

    return parts


def _retarget_cs2_pose(
    anim_path: Path,
    anim_name: str,
    target_nodes: list[dict[str, Any]],
    local_t: list[np.ndarray],
    local_r: list[np.ndarray],
) -> None:
    agltf, ablob = parse_glb(anim_path)
    anims = agltf.get("animations", [])
    if not anims:
        return

    anim = next((a for a in anims if a.get("name") == anim_name), anims[0])
    anodes = agltf["nodes"]
    dst_by_name = {n.get("name"): i for i, n in enumerate(target_nodes) if n.get("name")}
    for channel in anim["channels"]:
        src_name = anodes[int(channel["target"]["node"])].get("name")
        if src_name not in dst_by_name:
            continue

        dst_idx = dst_by_name[src_name]
        sampler = anim["samplers"][int(channel["sampler"])]
        values = read_accessor(agltf, ablob, int(sampler["output"]))
        sample = values[1] if sampler.get("interpolation") == "CUBICSPLINE" else values[0]
        if channel["target"]["path"] == "rotation":
            local_r[dst_idx] = sample.astype(np.float64)
        elif channel["target"]["path"] == "translation" and src_name == "pelvis":
            local_t[dst_idx] = sample.astype(np.float64)


def _is_cs2_upper_body(mat_name: str) -> bool:
    low = mat_name.lower()
    return "body" in low and "legs" not in low and "lowerbody" not in low


def _merge_torso_for_patch(torso_parts: list[GLBMeshPart], character_id: str) -> GLBMeshPart:
    """Merge upper-body garment primitives with clean chest-centered planar-cloth UVs."""
    vert_chunks, face_chunks = [], []
    offset = 0
    for part in torso_parts:
        vert_chunks.append(part.vertices)
        face_chunks.append(part.faces + offset)
        offset += len(part.vertices)

    verts = np.concatenate(vert_chunks, axis=0).astype(np.float32)
    faces = np.concatenate(face_chunks, axis=0).astype(np.uint32)
    su = np.clip(0.5 + verts[:, 0] / 0.56, 0.0, 1.0)
    sv = np.clip((1.52 - verts[:, 1]) / 0.62, 0.0, 1.0)
    uvs = np.stack([su, sv], axis=1).astype(np.float32)
    normals = compute_vertex_normals(verts, faces)
    spec = MaterialSpec(
        material_key=f"{character_id}_patched_shirt",
        base_color_rgb=(0.5, 0.5, 0.5),
        roughness=0.84,
        sheen=0.35,
    )

    return GLBMeshPart("patch", verts, faces, uvs, normals, spec)


def load_glb_character(
    path: Path,
    character_id: Dust2CharacterType,
    animations_path: Path | None = None,
    anim_name: str = "knife/idle",
    target_height_m: float = 1.80,
    max_tex_dim: int = 1024,
) -> LoadedCharacter:
    """Load, pose, and normalize a real CS2 `.glb` agent standing at `y=0` facing `+Z`."""
    gltf, blob = parse_glb(path)
    nodes = gltf["nodes"]
    local_t = [np.asarray(n.get("translation", [0, 0, 0]), dtype=np.float64) for n in nodes]
    local_r = [np.asarray(n.get("rotation", [0, 0, 0, 1]), dtype=np.float64) for n in nodes]
    local_s = [np.asarray(n.get("scale", [1, 1, 1]), dtype=np.float64) for n in nodes]

    if animations_path is not None and animations_path.is_file():
        _retarget_cs2_pose(animations_path, anim_name, nodes, local_t, local_r)

    worlds = _node_world_matrices(gltf, local_t, local_r, local_s)
    materials = _decode_pbr_materials(character_id, gltf, blob, max_dim=max_tex_dim)
    fallback = MaterialSpec(material_key=f"{character_id}_fb", base_color_rgb=(0.3, 0.3, 0.3))
    mat_names = {i: m.get("name", "") for i, m in enumerate(gltf.get("materials", []))}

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
            mat_idx = prim.get("material", -1)
            is_upper = _is_cs2_upper_body(mat_names.get(mat_idx, ""))
            spec = materials.get(mat_idx, fallback)
            raw_parts.append(
                (f"{character_id}_{node_idx}_{prim_idx}", verts, faces, uvs, spec, is_upper)
            )

    all_verts = np.concatenate([p[1] for p in raw_parts], axis=0)
    lo, hi = all_verts.min(axis=0), all_verts.max(axis=0)
    scale = target_height_m / max(float(hi[1] - lo[1]), 1e-4)
    center = np.array([(lo[0] + hi[0]) * 0.5, lo[1], (lo[2] + hi[2]) * 0.5], dtype=np.float64)

    body_parts: list[GLBMeshPart] = []
    clean_torso: list[GLBMeshPart] = []
    for name, verts, faces, uvs, spec, is_upper in raw_parts:
        v32 = ((verts - center) * scale).astype(np.float32)
        normals = compute_vertex_normals(v32, faces)
        part = GLBMeshPart(name, v32, faces, uvs, normals, spec)
        if is_upper:
            clean_torso.append(part)
        else:
            body_parts.append(part)

    if not clean_torso:
        clean_torso = [body_parts.pop(0)]

    patched_torso = _merge_torso_for_patch(clean_torso, character_id)
    torso_verts = np.concatenate([p.vertices for p in clean_torso], axis=0)

    return LoadedCharacter(
        character_id=character_id,
        parts=tuple(body_parts),
        clean_torso_parts=tuple(clean_torso),
        patched_torso=patched_torso,
        torso_vertices=torso_verts,
        height_m=target_height_m,
    )
