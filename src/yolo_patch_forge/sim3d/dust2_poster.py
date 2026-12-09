"""Agent-free Dust II poster world: a printed FPI patch on a free-standing easel board.

No CS2 character is loaded into these scenes, so every `person` detection a YOLO model makes is a
hallucination. The poster is a matte paper sheet mounted on a foam-core backing with two legs,
placed at the verified-unobstructed callout stand points and lit by the Dust II sun and sky.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import mitsuba as mi
import numpy as np
import torch

from yolo_patch_forge.config import Dust2WorldSceneType, Sim3DConfig
from yolo_patch_forge.sim3d.dust2_callouts import DUST2_CALLOUTS
from yolo_patch_forge.sim3d.dust2_world import (
    Dust2WorldSimulator,
    _load_pbr_bsdf,
    _mi_mesh,
    _project_bbox,
    _to_mi_tensor,
    _yaw_matrix,
    cinema_aces_srgb,
)
from yolo_patch_forge.sim3d.eot2d import BoxXYXY
from yolo_patch_forge.sim3d.glb_math import GLBMeshPart, MaterialSpec
from yolo_patch_forge.sim3d.isp import apply_printer_model, kelvin_to_rgb_gains
from yolo_patch_forge.sim3d.meshes import (
    compute_vertex_normals,
    look_at_matrix,
    orbit_camera,
    spherical_direction,
)
from yolo_patch_forge.sim3d.mitsuba_world import SceneSample, _transform

_PATCH_BSDF = "patch.bsdf.brdf_0"
_AWB_RESIDUAL = 0.30
_GRID_RES = 40
POSTER_SIDE_M = 0.61
POSTER_BOTTOM_M = 0.42


@dataclass(frozen=True)
class PosterMount:
    """How the printed sheet sits on its board: paper bow, lean-back tilt, and yaw offset."""

    name: str
    bow_m: float
    ripple_m: float
    tilt_back_deg: float
    yaw_offset_deg: float


# Frozen evaluation mounts; training mounts use different parameter values.
FROZEN_POSTER_MOUNTS: tuple[PosterMount, ...] = (
    PosterMount("easel_flat", 0.004, 0.0015, 4.0, 0.0),
    PosterMount("easel_bowed", 0.030, 0.0030, 9.0, -6.0),
    PosterMount("wall_lean", 0.012, 0.0020, 15.0, 9.0),
)
TRAIN_POSTER_MOUNTS: tuple[PosterMount, ...] = (
    PosterMount("train_flat", 0.008, 0.0020, 2.0, 4.0),
    PosterMount("train_bowed", 0.022, 0.0040, 7.0, -10.0),
    PosterMount("train_lean", 0.016, 0.0025, 12.0, 12.0),
)


def _sheet_vertices(
    side_m: float, mount: PosterMount, res: int = _GRID_RES
) -> tuple[np.ndarray, ...]:
    steps = np.linspace(0.0, 1.0, res + 1)
    u, v = np.meshgrid(steps, steps)
    x = (u - 0.5) * side_m
    y = (0.5 - v) * side_m
    xn = 2.0 * x / side_m
    yn = 2.0 * y / side_m
    z = mount.bow_m * (1.0 - xn**2) + mount.ripple_m * np.sin(5.1 * xn + 1.3 * yn + 0.7)
    vertices = np.stack([x, y, z], axis=-1).reshape(-1, 3).astype(np.float32)
    uvs = np.stack([u, v], axis=-1).reshape(-1, 2).astype(np.float32)

    return vertices, uvs


def _grid_faces(res: int) -> np.ndarray:
    row = res + 1
    j, i = np.meshgrid(np.arange(res), np.arange(res), indexing="ij")
    tl = (j * row + i).ravel()
    bl = tl + row
    first = np.stack([tl, bl, tl + 1], axis=1)
    second = np.stack([tl + 1, bl, bl + 1], axis=1)

    return np.concatenate([first, second], axis=0).astype(np.uint32)


def _box_mesh(center: np.ndarray, half: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    signs = np.array(
        [[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)], dtype=np.float32
    )
    vertices = (center + signs * half).astype(np.float32)
    quads = ((0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3))
    faces = [tri for a, b, c, d in quads for tri in ((a, b, c), (a, c, d))]

    return vertices, np.asarray(faces, dtype=np.uint32)


def _mount_transform(callout: Dust2WorldSceneType, mount: PosterMount) -> tuple[np.ndarray, ...]:
    """Return `(rotation, center)` placing a +Z-facing poster at the callout stand point."""
    spot = DUST2_CALLOUTS[callout]
    tilt = math.radians(mount.tilt_back_deg)
    c, s = math.cos(tilt), math.sin(tilt)
    tilt_x = np.array([[1.0, 0.0, 0.0], [0.0, c, s], [0.0, -s, c]], dtype=np.float32)
    rot = _yaw_matrix(spot.facing_yaw_deg + mount.yaw_offset_deg) @ tilt_x
    center = np.asarray(spot.position, dtype=np.float32) + np.array(
        [0.0, POSTER_BOTTOM_M + 0.5 * POSTER_SIDE_M, 0.0], dtype=np.float32
    )

    return rot, center


def build_poster_parts(
    callout: Dust2WorldSceneType, mount: PosterMount, side_m: float = POSTER_SIDE_M
) -> tuple[GLBMeshPart, GLBMeshPart]:
    """Build world-space `(paper_sheet, easel_frame)` meshes for one callout and mount."""
    rot, center = _mount_transform(callout, mount)
    local, uvs = _sheet_vertices(side_m, mount)
    faces = _grid_faces(_GRID_RES)
    world = local @ rot.T + center
    sheet = GLBMeshPart(
        name="patch",
        vertices=world.astype(np.float32),
        faces=faces,
        uvs=uvs,
        normals=compute_vertex_normals(world, faces),
        material=MaterialSpec(material_key="poster_paper", roughness=0.9),
    )

    pieces: list[tuple[np.ndarray, np.ndarray]] = [
        _box_mesh(np.array([0.0, 0.0, -0.012]), np.array([0.5 * side_m + 0.02] * 2 + [0.006])),
    ]
    leg_half = np.array([0.018, 0.5 * (POSTER_BOTTOM_M + 0.5 * side_m), 0.012])
    for lx in (-0.32 * side_m, 0.32 * side_m):
        leg_center = np.array([lx, -0.5 * (POSTER_BOTTOM_M + 0.5 * side_m) + 0.02, -0.03])
        pieces.append(_box_mesh(leg_center, leg_half))

    verts, tris, offset = [], [], 0
    for v_local, f_local in pieces:
        verts.append(v_local @ rot.T + center)
        tris.append(f_local + offset)
        offset += len(v_local)
    frame_v = np.concatenate(verts).astype(np.float32)
    frame_f = np.concatenate(tris).astype(np.uint32)
    frame = GLBMeshPart(
        name="poster_frame",
        vertices=frame_v,
        faces=frame_f,
        uvs=None,
        normals=compute_vertex_normals(frame_v, frame_f),
        material=MaterialSpec(
            material_key="poster_frame", base_color_rgb=(0.16, 0.15, 0.14), roughness=0.7
        ),
    )

    return sheet, frame


class Dust2PosterSimulator(Dust2WorldSimulator):
    """Dust II world with an empty map and one printed poster; no CS2 agents ever load."""

    def __init__(self, cfg: Sim3DConfig, device: str = "cuda") -> None:
        super().__init__(cfg, device=device)
        self._poster_scenes: dict[tuple[int, str, str], tuple[Any, Any]] = {}

    def _poster_scene(
        self, img_size: int, callout: Dust2WorldSceneType, mount: PosterMount
    ) -> tuple[Any, Any, GLBMeshPart]:
        sheet, frame = build_poster_parts(callout, mount)
        key = (img_size, callout, mount.name)
        if key in self._poster_scenes:
            scene, params = self._poster_scenes[key]
            return scene, params, sheet

        if mi.variant() != self.variant:
            mi.set_variant(self.variant)
        self._poster_scenes.clear()
        bsdf_cache: dict[str, Any] = {}
        env_exr = self.assets_dir / "goegap_2k.exr"
        paper = mi.load_dict(
            {
                "type": "twosided",
                "bsdf": {
                    "type": "principled",
                    "base_color": {
                        "type": "bitmap",
                        "bitmap": mi.Bitmap(np.full((4, 4, 3), 0.5, dtype=np.float32)),
                        "raw": True,
                    },
                    "roughness": 0.9,
                },
            }
        )
        scene_dict: dict[str, Any] = {
            "type": "scene",
            "integrator": {
                "type": "aov",
                "aovs": "albedo:albedo, normals:sh_normal",
                "integrator": {"type": "path", "max_depth": 4},
            },
            "sensor": {
                "type": "thinlens",
                "fov": 44.0,
                "aperture_radius": 0.011,
                "focus_distance": 3.6,
                "to_world": _transform(np.eye(4)),
                "film": {
                    "type": "hdrfilm",
                    "width": img_size,
                    "height": img_size,
                    "pixel_format": "rgb",
                },
                "sampler": {"type": "independent", "sample_count": 32},
            },
            "sun": {
                "type": "directional",
                "direction": [-0.48, -0.68, -0.55],
                "irradiance": {"type": "rgb", "value": [3.4, 2.95, 2.35]},
            },
            "sky": (
                {"type": "envmap", "filename": str(env_exr), "scale": 1.9}
                if env_exr.is_file()
                else {"type": "constant", "radiance": {"type": "rgb", "value": [0.75, 0.88, 1.05]}}
            ),
            "patch": _mi_mesh(sheet, paper),
            "poster_frame": _mi_mesh(frame, _load_pbr_bsdf(frame.material, bsdf_cache)),
        }
        for part in self._env_meshes():
            scene_dict[part.name] = _mi_mesh(part, _load_pbr_bsdf(part.material, bsdf_cache))

        scene = mi.load_dict(scene_dict, optimize=False)
        params = mi.traverse(scene)
        self._poster_scenes[key] = (scene, params)

        return scene, params, sheet

    def _configure_poster(
        self, sample: SceneSample, mount: PosterMount, img_size: int
    ) -> tuple[Any, Any, BoxXYXY]:
        callout: Dust2WorldSceneType = (
            sample.world_scene if sample.world_scene in DUST2_CALLOUTS else "dust2_a_site"
        )
        spot = DUST2_CALLOUTS[callout]
        scene, params, sheet = self._poster_scene(img_size, callout, mount)
        _, center = _mount_transform(callout, mount)
        distance = float(np.clip(sample.distance_m, 1.5, 9.0))
        to_world = orbit_camera(
            center,
            center,
            spot.facing_yaw_deg + sample.azimuth_deg,
            float(np.clip(sample.elevation_deg, -4.0, 24.0)),
            distance,
            sample.roll_deg,
            min_height_m=float(spot.position[1]) + 1.35,
        )
        sun_tint = [g**_AWB_RESIDUAL for g in kelvin_to_rgb_gains(sample.color_temp_kelvin)]
        sun_scale = max(float(sample.sun_irradiance), 0.45) * 1.25
        sun_dir = spherical_direction(sample.sun_azimuth_deg, max(sample.sun_elevation_deg, 25.0))
        sun_travel = -0.65 * np.asarray(spot.sun_direction) + 0.35 * sun_dir
        sun_travel /= max(float(np.linalg.norm(sun_travel)), 1e-6)
        sun_frame = look_at_matrix(np.zeros(3), -sun_travel, np.array([0.0, 1.0, 0.0]))

        params["sensor.to_world"] = _transform(to_world)
        params["sensor.x_fov"] = 44.0
        if "sensor.focus_distance" in params:
            params["sensor.focus_distance"] = distance
        params["sun.to_world"] = _transform(sun_frame)
        params["sun.irradiance.value"] = mi.Color3f(*(sun_scale * t for t in sun_tint))
        poster_box = _project_bbox(sheet.vertices, to_world, 44.0, img_size)

        return scene, params, poster_box

    def render_poster_gbuffer_passes(
        self,
        uv_ramp_hwc: torch.Tensor,
        sample: SceneSample,
        mount: PosterMount,
        *,
        img_size: int = 640,
        spp: int = 16,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, BoxXYXY]:
        """Render `(l_black, l_white, uv_albedo, poster_box)` for one poster viewpoint."""
        scene, params, poster_box = self._configure_poster(sample, mount, img_size)
        black = torch.zeros((4, 4, 3))
        l_black = self._run_cinema_pass(scene, params, black, img_size, spp, sample.seed)
        white = torch.ones((4, 4, 3))
        l_white = self._run_cinema_pass(scene, params, white, img_size, spp, sample.seed)
        params[f"{_PATCH_BSDF}.base_color.data"] = _to_mi_tensor(uv_ramp_hwc, self.variant)
        params.update()
        mi.render(scene, params, spp=8, seed=mi.UInt32(sample.seed))
        channels = dict(scene.sensors()[0].film().bitmap().split())
        alb = np.asarray(channels["albedo"], dtype=np.float32)[:, :, :2].copy()

        return l_black, l_white, torch.from_numpy(alb).clamp(0.0, 1.0), poster_box

    def render_poster_world(
        self,
        patch_srgb: torch.Tensor | None,
        sample: SceneSample,
        mount: PosterMount,
        *,
        img_size: int = 640,
        spp: int = 32,
    ) -> tuple[torch.Tensor, BoxXYXY]:
        """Render the OptiX-denoised poster scene; `None` prints a mid-gray control sheet."""
        scene, params, poster_box = self._configure_poster(sample, mount, img_size)
        device = torch.device("cuda" if self.variant.startswith("cuda") else "cpu")
        if patch_srgb is None:
            reflectance = torch.full((1, 3, 4, 4), 0.5, device=device)
        else:
            reflectance = apply_printer_model(
                patch_srgb.to(device), self.cfg.printer, None, deterministic=True
            )
        rad = self._run_cinema_pass(
            scene, params, reflectance[0].permute(1, 2, 0), img_size, spp, sample.seed
        )

        return cinema_aces_srgb(rad.unsqueeze(0).to(device)), poster_box
