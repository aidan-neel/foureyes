"""Studio catalog, Y-up meter-space geometry and Three.js camera calibration."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import numpy as np

from yolo_patch_forge.config import Dust2WorldSceneType
from yolo_patch_forge.sim3d.dust2_callouts import DUST2_CALLOUTS
from yolo_patch_forge.sim3d.dust2_poster import _box_mesh
from yolo_patch_forge.sim3d.dust2_world import _yaw_matrix
from yolo_patch_forge.sim3d.glb_math import GLBMeshPart, MaterialSpec
from yolo_patch_forge.sim3d.meshes import (
    _grid,
    _grid_faces,
    compute_vertex_normals,
    look_at_matrix,
    spherical_direction,
)

WorldId = Dust2WorldSceneType | Literal["urban_plaza", "gallery_hallway", "tactical_warehouse"]
MountId = Literal["easel_board", "wall_poster", "transit_lightbox", "hanging_banner"]
LightingId = Literal[
    "golden_hour",
    "high_noon",
    "overcast",
    "dusk_streetlamp",
    "gallery_spot",
    "night_alley",
    "dark_room",
    "flashlight_dark",
]
Vec3 = tuple[float, float, float]


@dataclass(frozen=True)
class Mount:
    id: MountId
    label: str
    default_bow_cm: float
    default_tilt_deg: float


@dataclass(frozen=True)
class Lighting:
    id: LightingId
    label: str
    sun_elevation_deg: float
    sun_azimuth_deg: float
    sun_intensity: float
    ambient_intensity: float
    kelvin: float
    exposure: float


@dataclass(frozen=True)
class World:
    id: WorldId
    label: str
    description: str
    poster_position: Vec3
    poster_facing_yaw_deg: float
    default_mount: MountId
    default_lighting: LightingId
    distance: float
    elevation: float

    def camera(self) -> dict:
        offset = spherical_direction(self.poster_facing_yaw_deg, self.elevation) * self.distance
        return {
            "position": (np.asarray(self.poster_position) + offset).tolist(),
            "target": self.poster_position,
            "vfov_deg": 36.0,
            "focus_distance": self.distance,
        }


MOUNTS = (
    Mount("easel_board", "Easel board", 1.6, 4),
    Mount("wall_poster", "Wall poster", 1.2, 0),
    Mount("transit_lightbox", "Transit lightbox", 0, 0),
    Mount("hanging_banner", "Hanging banner", 3.5, 0),
)
LIGHTING = {
    p.id: p
    for p in (
        Lighting("golden_hour", "Golden hour", 18, 42, 3.4, 0.9, 3900, 1.05),
        Lighting("high_noon", "High noon", 70, -28, 5.4, 1.7, 5600, 1),
        Lighting("overcast", "Overcast", 48, 20, 0.35, 2.4, 7300, 1),
        Lighting("dusk_streetlamp", "Dusk streetlamp", 12, -40, 1.8, 0.22, 2900, 0.8),
        Lighting("gallery_spot", "Gallery spot", 48, 18, 2.8, 0.6, 4200, 1),
        Lighting("night_alley", "Night alley", 26, -32, 0.24, 0.055, 7600, 0.45),
        Lighting("dark_room", "Dark room", 40, 22, 0.14, 0.028, 4200, 0.32),
        Lighting("flashlight_dark", "Flashlight", 8, 12, 1.35, 0.015, 5800, 0.48),
    )
}
WORLDS: dict[WorldId, World] = {
    spot.scene_id: World(
        spot.scene_id,
        spot.label,
        f"Open sightline at {spot.label.split(' · ')[-1]}.",
        (spot.position[0], spot.position[1] + 1.25, spot.position[2]),
        spot.facing_yaw_deg,
        "easel_board",
        "golden_hour",
        spot.default_distance_m,
        spot.default_elevation_deg,
    )
    for spot in DUST2_CALLOUTS.values()
}
WORLDS.update(
    {
        "urban_plaza": World(
            "urban_plaza",
            "Urban plaza",
            "Brick arcade and concrete paving.",
            (0, 1.35, 0),
            0,
            "transit_lightbox",
            "golden_hour",
            3.3,
            5,
        ),
        "gallery_hallway": World(
            "gallery_hallway",
            "Gallery hallway",
            "Oak fins and polished terrazzo.",
            (0, 1.4, 0),
            0,
            "wall_poster",
            "gallery_spot",
            3.1,
            3,
        ),
        "tactical_warehouse": World(
            "tactical_warehouse",
            "Tactical warehouse",
            "Ribbed steel loading bay with stacked freight.",
            (0, 1.55, 0),
            0,
            "hanging_banner",
            "overcast",
            3.8,
            2,
        ),
    }
)


def threejs_camera_to_mitsuba(
    position: Vec3, target: Vec3, up: Vec3, vfov_deg: float, width: int, height: int
) -> tuple[np.ndarray, float]:
    eye, aim, vertical = np.array([position, target, up], dtype=float)
    forward = aim - eye
    length = np.linalg.norm(forward)
    if length < 1e-9 or not np.isfinite(length):
        raise ValueError("Camera position and target must differ")
    forward /= length
    # Remove the parallel component first so near-vertical views retain Three.js roll.
    vertical -= forward * (vertical @ forward)
    if np.linalg.norm(vertical) < 1e-9 or not np.isfinite(vertical).all():
        raise ValueError("Camera up must be independent of the viewing direction")
    x_fov = 2 * math.atan(math.tan(math.radians(vfov_deg) / 2) * width / height)
    return look_at_matrix(eye, aim, vertical), math.degrees(x_fov)


def project_points_aspect(
    points: np.ndarray, to_world: np.ndarray, x_fov_deg: float, width: int, height: int
) -> np.ndarray:
    """Return pixel x, y and signed forward depth. Sensor +X points left."""
    local = (np.asarray(points) - to_world[:3, 3]) @ to_world[:3, :3]
    focal = width / (2 * math.tan(math.radians(x_fov_deg) / 2))
    xy = np.array([width, height]) / 2 - local[:, :2] * focal / local[:, 2:3].clip(1e-8)
    return np.column_stack((xy, local[:, 2]))


# Linear base reflectance, perceptual roughness, metallic fraction.
_FINISHES = {
    "concrete": ((0.36, 0.34, 0.31), 0.74, 0),
    "pavers": ((0.43, 0.41, 0.38), 0.66, 0),
    "brick": ((0.36, 0.115, 0.056), 0.82, 0),
    "oak": ((0.48, 0.245, 0.095), 0.43, 0),
    "aluminum": ((0.74, 0.76, 0.8), 0.29, 0.95),
    "steel": ((0.22, 0.28, 0.33), 0.48, 0.67),
    "terrazzo": ((0.52, 0.49, 0.43), 0.24, 0),
    "plaster": ((0.82, 0.8, 0.76), 0.8, 0),
    "anodized": ((0.06, 0.07, 0.08), 0.35, 0.75),
    "tape": ((0.84, 0.73, 0.46), 0.55, 0),
    "safety": ((0.85, 0.37, 0.025), 0.42, 0.1),
}


def studio_material(key: str) -> MaterialSpec:
    """Deterministic two-meter tiles with correlated color and microsurface variation."""
    base, rough, metal = _FINISHES[key]
    rng = np.random.default_rng(51)
    y, x = np.indices((512, 512))
    grain = rng.normal(size=x.shape)
    cloud = sum(
        np.repeat(np.repeat(rng.normal(size=(512 // s,) * 2), s, 0), s, 1) / 3
        for s in (2, 4, 8, 16)
    )
    tone = 1 + 0.06 * grain + 0.07 * cloud
    color = np.array(base) * tone[..., None]
    if key in ("brick", "pavers"):
        brick = key == "brick"
        w, h = (64, 24) if brick else (128, 128)
        row = y // h
        col = x + (row % 2) * (w // 2 if brick else 0)
        mortar = (col % w < 2) | (y % h < 2)
        variation = rng.uniform(0.68, 1.18, (24, 8))[row, col // w % 8]
        color *= variation[..., None]
        color[mortar] = (0.39 if brick else 0.12) * tone[mortar, None]
        tone[mortar] *= 0.4
    elif key == "oak":
        rings = np.sin(x * 0.8 + 3 * np.sin(y * 0.025 + x * 0.04) + cloud)
        color *= (1 + 0.14 * rings + rng.normal(0, 0.07, 512))[..., None]
    elif metal:
        brushed = rng.normal(0, 0.13, (512, 1))
        tone += brushed
        color *= 1 + brushed[..., None]
    elif key == "terrazzo":
        i, j = rng.integers(0, 512, (2, 1600))
        for dx, dy in ((0, 0), (1, 0), (0, 1), (1, 1), (-1, 0)):
            color[(i + dy) % 512, (j + dx) % 512] = (
                np.array(base) * (0.35 + 1.35 * (i % 7) / 6)[:, None]
            )
    return MaterialSpec(
        key,
        texture_linear=color.clip(0.01, 0.99).astype("f"),
        roughness_map=(rough + 0.45 * (1 - tone)).clip(0.08, 0.99).astype("f"),
        metallic=metal,
    )


class _Boxes:
    """Batch hard-edged boxes by finish with UV density independent of object scale."""

    def __init__(self) -> None:
        self.groups: dict[str, list[tuple[np.ndarray, np.ndarray]]] = {}

    def add(self, key: str, center: Vec3, size: Vec3, angle: float = 0) -> None:
        vertices, faces = _box_mesh(np.zeros(3), np.asarray(size) / 2)
        quads = faces.reshape(-1, 6)[:, [0, 1, 2, 5]]
        xyz = vertices[quads]
        lengths = np.linalg.norm(xyz[:, [1, 3]] - xyz[:, :1], axis=2)
        uv = np.array([[0, 0], [1, 0], [1, 1], [0, 1]]) * lengths[:, None, :] / 2
        # Align vertical wood grain and masonry on all upright faces.
        swap = abs(xyz[:, 1, 1] - xyz[:, 0, 1]) > 0
        uv[swap] = uv[swap, :, ::-1]
        if angle:
            c, s = math.cos(angle), math.sin(angle)
            xyz = xyz @ np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]])
        self.groups.setdefault(key, []).append((xyz + center, uv))

    def strut(self, key: str, start: np.ndarray, end: np.ndarray, thickness: float) -> None:
        delta = end - start
        length = np.linalg.norm(delta)
        self.add(key, (0, 0, 0), (thickness, length, thickness))
        xyz, uv = self.groups[key][-1]
        axis = delta / length
        right = np.cross(axis, [0, 0, 1])
        right /= np.linalg.norm(right)
        frame = np.array([right, axis, np.cross(right, axis)])
        xyz = xyz @ frame + (start + end) / 2
        if end[1] < start[1]:
            xyz[xyz[:, :, 1] < end[1] + thickness, 1] = end[1]
        self.groups[key][-1] = (xyz, uv)

    def parts(self, prefix: str, rotation=None, center=None) -> list[GLBMeshPart]:
        parts = []
        for key, group in self.groups.items():
            vertices, coords = zip(*group, strict=True)
            xyz = np.concatenate(vertices).reshape(-1, 3)
            if rotation is not None:
                xyz = xyz @ rotation.T + center
            xyz = xyz.astype("f")
            indices = np.arange(len(xyz), dtype=np.uint32).reshape(-1, 4)
            faces = indices[:, [0, 1, 2, 0, 2, 3]].reshape(-1, 3)
            uv = np.concatenate(coords).reshape(-1, 2).astype("f")
            parts.append(
                GLBMeshPart(
                    prefix + key,
                    xyz,
                    faces,
                    uv,
                    compute_vertex_normals(xyz, faces),
                    studio_material(key),
                )
            )
        return parts


def build_mount(
    world_id: WorldId, mount_id: MountId, physical_side_cm: float, bow_cm: float, tilt_deg: float
) -> list[GLBMeshPart]:
    world = WORLDS[world_id]
    center = np.array(world.poster_position)
    c, s = math.cos(math.radians(tilt_deg)), math.sin(math.radians(tilt_deg))
    yaw = _yaw_matrix(world.poster_facing_yaw_deg)
    tilt = np.array([[1, 0, 0], [0, c, s], [0, -s, c]])
    rotation = yaw @ tilt
    floor = DUST2_CALLOUTS[world_id].position[1] if world_id in DUST2_CALLOUTS else 0
    bottom = floor - center[1]
    side, bow = physical_side_cm / 100, bow_cm / 100
    r = side / 2
    u, v, x, y = _grid(40, side, side)
    z = bow * (1 - (x / r) ** 2)
    z += 0.0015 * np.sin(5.1 * x / r + 1.3 * y / r + 0.7)
    hardware, supports = _Boxes(), _Boxes()
    add = hardware.add
    if mount_id == "easel_board":
        add("plaster", (0, 0, -0.012), (side + 0.04, side + 0.04, 0.02))
        for sign in (-1, 1):
            start = tilt @ [sign * 0.3 * side, 0, -0.038]
            foot = np.array([sign * 0.41 * side, bottom, r * s + 0.025])
            supports.strut("oak", start, foot, 0.038)
        supports.strut(
            "oak", tilt @ [0, side * 0.28, -0.04], np.array([0, bottom, -0.36 - side * 0.22]), 0.042
        )
        add("anodized", (0, -r - 0.02, 0), (side + 0.1, 0.025, 0.08))
    elif mount_id == "wall_poster":
        z *= 1 - (y / r) ** 2
        add("plaster", (0, 0, -0.033), (side + 0.24, side + 0.24, 0.058))
        corner = r - min(0.022, side * 0.09)
        tape_z = bow * (1 - (corner / r) ** 2) ** 2 + 0.002
        for i in (-1, 1):
            for j in (-1, 1):
                add(
                    "tape",
                    (i * corner, j * corner, tape_z),
                    (min(side * 0.54, 0.116), 0.021, 0.001),
                    -i * j * 0.74,
                )
    elif mount_id == "transit_lightbox":
        add("anodized", (0, 0, -0.024), (side + 0.085, side + 0.085, 0.045))
        for sign in (-1, 1):
            x_leg = sign * 0.34 * side
            supports.strut(
                "aluminum", tilt @ [x_leg, 0, -0.06], np.array([x_leg, bottom, -0.08]), 0.056
            )
            add("aluminum", (sign * (r + 0.02), 0, bow / 2), (0.04, side + 0.08, bow + 0.065))
            add("aluminum", (0, sign * (r + 0.02), bow / 2), (side, 0.04, bow + 0.065))
    elif mount_id == "hanging_banner":
        z *= np.sin(v * np.pi) * (0.72 + 0.28 * np.cos(u * 6 * np.pi))
        y -= bow * (np.cosh(1) - np.cosh(x / r)) * np.sin(v * np.pi)
        for sign in (-1, 1):
            add("anodized", (0, sign * r, 0), (side + 0.07, 0.028, 0.034))
            cable = sign * 0.39 * side
            supports.strut("steel", tilt @ [cable, r, 0], np.array([cable, 3.5, 0]), 0.005)
    else:
        raise ValueError("Unknown studio mount")
    xyz = (np.stack([x, y, z], axis=-1).reshape(-1, 3) @ rotation.T + center).astype("f")
    faces = _grid_faces(40)
    uv = np.column_stack((u.ravel(), v.ravel())).astype("f")
    sheet = GLBMeshPart(
        "patch",
        xyz,
        faces,
        uv,
        compute_vertex_normals(xyz, faces),
        MaterialSpec("paper", roughness=0.9),
    )
    parts = [
        sheet,
        *hardware.parts("mount_", rotation, center),
        *supports.parts("support_", yaw, center),
    ]
    if mount_id == "transit_lightbox":
        glass = np.array(
            [[-r, r, bow + 0.018], [r, r, bow + 0.018], [-r, -r, bow + 0.018], [r, -r, bow + 0.018]]
        )
        pane = (glass @ rotation.T + center).astype("f")
        parts.append(
            GLBMeshPart(
                "glass",
                pane,
                _grid_faces(1),
                None,
                compute_vertex_normals(pane, _grid_faces(1)),
                MaterialSpec("thindielectric"),
            )
        )
    return parts


def build_architecture(world_id: WorldId) -> list[GLBMeshPart]:
    boxes = _Boxes()
    add = boxes.add
    if world_id == "urban_plaza":
        add("pavers", (0, -0.1, 2), (28, 0.2, 28))
        add("brick", (0, 3.5, -2.8), (18, 7, 0.28))
        for i in range(-3, 4):
            x = 2.4 * i
            add("concrete", (x, 1.7, -2.4), (0.32, 3.4, 0.62))
            for y in (1.7, 5.1):
                add("anodized", (x + 1.2, y, -2.62), (1.64, 2.15, 0.12))
                add("steel", (x + 1.2, y, -2.54), (1.48, 1.99, 0.08))
                add("aluminum", (x + 1.2, y, -2.49), (0.04, 2.0, 0.04))
                add("anodized", (x + 1.2, y + 0.47, -2.49), (1.5, 0.06, 0.04))
                add("concrete", (x + 1.2, y - 1.08, -2.51), (1.78, 0.09, 0.33))
            add("anodized", (x, 3.24, -0.53), (0.085, 0.135, 3.38))
        add("anodized", (0, 3.25, 1.16), (17, 0.16, 0.11))
        add("anodized", (1.27, 1.35, -0.35), (0.075, 2.7, 0.075))
        add("anodized", (1.27, 3.08, -0.35), (0.42, 0.105, 0.42))
        add("concrete", (0, 3.45, -1.9), (18, 0.24, 1.9))
        for x in (-2.1, 2.1):
            add("concrete", (x, 0.2, -0.9), (1.72, 0.4, 0.5))
            for z in np.arange(-1.12, -0.65, 0.09):
                add("oak", (x, 0.43, z), (1.9, 0.06, 0.076))
    elif world_id == "gallery_hallway":
        add("terrazzo", (0, -0.1, 3), (7, 0.2, 16))
        add("plaster", (0, 1.9, -0.68), (7, 3.8, 0.2))
        add("plaster", (0, 3.85, 4), (7, 0.15, 11))
        for sign in (-1, 1):
            add("plaster", (sign * 3, 1.9, 4), (0.2, 3.8, 10))
            add("anodized", (sign * 2, 1.9, -0.54), (2, 3.8, 0.06))
            for i in range(19):
                add("oak", (sign * (1.05 + i * 0.1), 1.9, -0.46), (0.066, 3.8, 0.12))
            add("aluminum", (sign * 2.88, 0.075, 4), (0.08, 0.15, 10))
        add("anodized", (0, 3.73, 4), (0.12, 0.08, 9))
        for z in (1.5, 4.6, 7.7):
            add("aluminum", (0, 3.7, z), (1.76, 0.07, 0.39))
    elif world_id == "tactical_warehouse":
        add("concrete", (0, -0.1, 3), (22, 0.2, 25))
        add("steel", (0, 3, -4.1), (20, 6, 0.2))
        for i in range(-60, 61):
            add("steel", (i * 0.16, 3, -3.97), (0.06, 6, 0.08))
        for x in (-6, -3, 0, 3, 6):
            add("anodized", (x, 3, -3.8), (0.22, 6, 0.24))
            add("anodized", (x, 5.88, 3), (0.22, 0.24, 14))
        add("steel", (0, 6.1, 3), (20, 0.2, 16))
        for z in (1.5, 4.6, 7.7):
            add("anodized", (0, 5.7, z), (20, 0.12, 0.14))
            add("aluminum", (0, 5.6, z), (3.36, 0.09, 0.39))
        for sign in (-1, 1):
            add("steel", (sign * 9.8, 3, 3), (0.2, 6, 14))
            add("safety", (sign * 1.15, 0.003, 3), (0.07, 0.006, 7.8))
        for x, n in ((-2.7, 2), (-1.5, 1), (1.65, 2), (2.9, 3)):
            for i in range(n):
                y = i * 1.04 + 0.52
                add("oak", (x, y, -1.8), (1.1, 1, 1.1))
                for j in range(-3, 4):
                    add("oak", (x + j * 0.15, y, -1.241), (0.143, 0.79, 0.02))
                add("oak", (x, y, -1.18), (1.21, 0.094, 0.042), 0.62)
                for sign in (-1, 1):
                    add("steel", (x + sign * 0.39, y, -1.8), (0.055, 1.04, 1.14))
                    add("oak", (x, y + sign * 0.43, -1.21), (1.1, 0.1, 0.08))
            add("safety", (x, 0.003, -0.95), (1.15, 0.006, 0.075))
    else:
        raise ValueError("Expected an architectural world")
    return boxes.parts("env_")
