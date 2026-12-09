"""Differentiable Mitsuba 3 Dust II 3D world with CS2 characters wearing shirt/vest patches."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import mitsuba as mi
import numpy as np
import torch

from yolo_patch_forge.config import (
    CameraCalibrationProfile,
    Dust2CharacterType,
    Dust2WorldSceneType,
    Sim3DConfig,
    WorldSceneType,
)
from yolo_patch_forge.sim3d.eot2d import BoxXYXY
from yolo_patch_forge.sim3d.glb_loader import (
    GLBMeshPart,
    LoadedCharacter,
    MaterialSpec,
    fit_torso_patch_mesh,
    load_glb_character,
    load_glb_static_meshes,
)
from yolo_patch_forge.sim3d.isp import (
    apply_camera_isp,
    apply_printer_model,
    kelvin_to_rgb_gains,
    luminance,
)
from yolo_patch_forge.sim3d.meshes import (
    compute_vertex_normals,
    look_at_matrix,
    orbit_camera,
    project_points,
    spherical_direction,
)
from yolo_patch_forge.sim3d.mitsuba_world import (
    SceneSample,
    _MitsubaRender,
    _RenderCall,
    _select_variant,
    _transform,
)

DEFAULT_ASSETS_DIR = Path("assets/dust2")
DUST2_WORLD_SCENES: tuple[Dust2WorldSceneType, ...] = (
    "dust2_a_site",
    "dust2_a_long",
    "dust2_catwalk",
    "dust2_ramp",
    "dust2_goose",
)
DUST2_CHARACTERS: tuple[Dust2CharacterType, ...] = ("cs2_agent", "ct_vanguard", "t_operative")

_PATCH_BSDF = "patch.bsdf.brdf_0"
_AWB_RESIDUAL = 0.35
_PARKED_OFFSET = np.array([0.0, -40.0, 0.0], dtype=np.float32)

_CHARACTER_FILES: dict[Dust2CharacterType, str] = {
    "cs2_agent": "rpm_character.glb",
    "ct_vanguard": "soldier.glb",
    "t_operative": "bot_wrap_goggles.glb",
}
_TORSO_FIT: dict[Dust2CharacterType, tuple[float, float, float, float]] = {
    # (width_m, height_m, chest_center_y_m, standoff_m) — full-front t-shirt / chest-rig print
    "cs2_agent": (0.37, 0.48, 1.21, 0.011),
    "ct_vanguard": (0.40, 0.44, 1.24, 0.017),
    "t_operative": (0.38, 0.46, 1.21, 0.015),
}


@dataclass(frozen=True)
class Dust2Callout:
    """Verified unobstructed Dust II character stand point and default sightline orientation."""

    scene_id: Dust2WorldSceneType
    label: str
    position: tuple[float, float, float]
    facing_yaw_deg: float
    default_distance_m: float
    default_elevation_deg: float
    sun_direction: tuple[float, float, float]


DUST2_CALLOUTS: dict[Dust2WorldSceneType, Dust2Callout] = {
    "dust2_a_site": Dust2Callout(
        scene_id="dust2_a_site",
        label="Dust II · A-Site",
        position=(0.0, 0.0, 0.5),
        facing_yaw_deg=0.0,
        default_distance_m=3.9,
        default_elevation_deg=5.0,
        sun_direction=(-0.45, -0.75, -0.48),
    ),
    "dust2_a_long": Dust2Callout(
        scene_id="dust2_a_long",
        label="Dust II · A-Long",
        position=(-34.0, 0.0, -9.5),
        facing_yaw_deg=-90.0,
        default_distance_m=4.1,
        default_elevation_deg=5.0,
        sun_direction=(-0.38, -0.78, -0.50),
    ),
    "dust2_catwalk": Dust2Callout(
        scene_id="dust2_catwalk",
        label="Dust II · Catwalk",
        position=(-10.5, 2.5, 8.5),
        facing_yaw_deg=90.0,
        default_distance_m=4.0,
        default_elevation_deg=4.0,
        sun_direction=(-0.45, -0.75, -0.48),
    ),
    "dust2_ramp": Dust2Callout(
        scene_id="dust2_ramp",
        label="Dust II · A-Ramp",
        position=(12.5, 0.0, 13.6),
        facing_yaw_deg=0.0,
        default_distance_m=4.1,
        default_elevation_deg=5.0,
        sun_direction=(-0.42, -0.74, -0.52),
    ),
    "dust2_goose": Dust2Callout(
        scene_id="dust2_goose",
        label="Dust II · Goose",
        position=(11.5, 0.0, -8.5),
        facing_yaw_deg=-45.0,
        default_distance_m=4.1,
        default_elevation_deg=5.0,
        sun_direction=(-0.48, -0.72, -0.50),
    ),
}


def is_dust2_world(world_scene: WorldSceneType | str) -> bool:
    """Return True when `world_scene` names one of the Dust II callout scenes."""
    return world_scene in DUST2_CALLOUTS


def _material_dict(spec: MaterialSpec, *, principled: bool) -> dict[str, Any]:
    if principled:
        base: dict[str, Any] = (
            {"type": "bitmap", "bitmap": mi.Bitmap(spec.texture_linear), "raw": True}
            if spec.texture_linear is not None
            else {"type": "rgb", "value": list(spec.base_color_rgb or (0.3, 0.3, 0.3))}
        )
        inner: dict[str, Any] = {
            "type": "principled",
            "base_color": base,
            "roughness": spec.roughness,
        }
        if spec.sheen > 0.0:
            inner["sheen"] = spec.sheen
        if spec.clearcoat > 0.0:
            inner["clearcoat"] = spec.clearcoat

        return {"type": "twosided", "bsdf": inner}

    reflectance: dict[str, Any] = (
        {"type": "bitmap", "bitmap": mi.Bitmap(spec.texture_linear), "raw": True}
        if spec.texture_linear is not None
        else {"type": "rgb", "value": list(spec.base_color_rgb or (0.55, 0.50, 0.42))}
    )

    return {"type": "twosided", "bsdf": {"type": "diffuse", "reflectance": reflectance}}


def _mi_mesh(part: GLBMeshPart, *, principled: bool) -> Any:
    props = mi.Properties()
    props["bsdf"] = mi.load_dict(_material_dict(part.material, principled=principled))
    has_uv = part.uvs is not None and len(part.uvs) == len(part.vertices)
    mesh = mi.Mesh(
        part.name,
        len(part.vertices),
        len(part.faces),
        props,
        has_vertex_normals=True,
        has_vertex_texcoords=has_uv,
    )
    params = mi.traverse(mesh)
    params["faces"] = mi.UInt32(part.faces.ravel())
    params["vertex_positions"] = mi.Float(part.vertices.ravel())
    params["vertex_normals"] = mi.Float(part.normals.ravel())
    if has_uv and part.uvs is not None:
        params["vertex_texcoords"] = mi.Float(part.uvs.ravel())
    params.update()

    return mesh


def _yaw_matrix(yaw_deg: float) -> np.ndarray:
    rad = math.radians(yaw_deg)
    c, s = math.cos(rad), math.sin(rad)

    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float32)


def _project_bbox(points: np.ndarray, to_world: np.ndarray, fov_deg: float, size: int) -> BoxXYXY:
    projected = project_points(points, to_world, fov_deg, size)
    visible = projected[projected[:, 2] > 0.0]
    if len(visible) == 0:
        return (0.0, 0.0, float(size), float(size))

    xs = np.clip(visible[:, 0], 0.0, float(size))
    ys = np.clip(visible[:, 1], 0.0, float(size))

    return (float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max()))


class Dust2WorldSimulator:
    """Cached Mitsuba 3 Dust II renderer with differentiable character shirt patches."""

    def __init__(
        self,
        cfg: Sim3DConfig,
        device: str = "cuda",
        assets_dir: Path = DEFAULT_ASSETS_DIR,
    ) -> None:
        self.cfg = cfg
        self.assets_dir = Path(assets_dir)
        self.variant = _select_variant(cfg, device)
        mi.set_variant(self.variant)
        self._env_parts: list[GLBMeshPart] | None = None
        self._characters: dict[Dust2CharacterType, LoadedCharacter] = {}
        self._scenes: dict[tuple[int, Dust2CharacterType], tuple[Any, Any]] = {}

    def _require_asset(self, filename: str) -> Path:
        path = self.assets_dir / filename
        if not path.is_file():
            raise FileNotFoundError(
                f"Dust II asset missing at {path}; run asset setup to populate {self.assets_dir}"
            )

        return path

    def _env_meshes(self) -> list[GLBMeshPart]:
        if self._env_parts is None:
            self._env_parts = load_glb_static_meshes(self._require_asset("dust2_a.webp.glb"))

        return self._env_parts

    def _character(self, character_id: Dust2CharacterType) -> LoadedCharacter:
        if character_id not in self._characters:
            path = self._require_asset(_CHARACTER_FILES[character_id])
            self._characters[character_id] = load_glb_character(path, character_id)

        return self._characters[character_id]

    def _patch_shape(self, character: LoadedCharacter) -> Any:
        if character.shirt_part is not None:
            verts = character.shirt_part.vertices
            faces = character.shirt_part.faces
            uvs = character.shirt_part.uvs
            normals = character.shirt_part.normals
        else:
            width, height, center_y, standoff = _TORSO_FIT[character.character_id]
            geom = fit_torso_patch_mesh(
                character.torso_vertices,
                width,
                height,
                center_y,
                "rigid_board",
                self.cfg.material,
                np.random.default_rng(0),
                deform_strength=0.0,
                standoff_m=standoff,
            )
            verts, faces, uvs, normals = geom.vertices, geom.faces, geom.uvs, geom.normals
        texture = mi.Bitmap(np.full((4, 4, 3), 0.5, dtype=np.float32))
        principled = {
            "type": "principled",
            "base_color": {"type": "bitmap", "bitmap": texture, "raw": True},
            "roughness": 0.85,
            "sheen": 0.35,
        }
        props = mi.Properties()
        props["bsdf"] = mi.load_dict({"type": "twosided", "bsdf": principled})
        mesh = mi.Mesh(
            "patch",
            len(verts),
            len(faces),
            props,
            has_vertex_normals=True,
            has_vertex_texcoords=True,
        )
        params = mi.traverse(mesh)
        params["faces"] = mi.UInt32(faces.ravel())
        params["vertex_positions"] = mi.Float(verts.ravel())
        params["vertex_normals"] = mi.Float(normals.ravel())
        assert uvs is not None
        params["vertex_texcoords"] = mi.Float(uvs.ravel())
        params.update()

        return mesh

    def _scene_for(self, img_size: int, character_id: Dust2CharacterType) -> tuple[Any, Any]:
        key = (img_size, character_id)
        if key in self._scenes:
            return self._scenes[key]

        if mi.variant() != self.variant:
            mi.set_variant(self.variant)

        character = self._character(character_id)
        env_exr = self.assets_dir / "goegap_2k.exr"
        eye = look_at_matrix(
            np.array([0.0, 1.4, 4.0]), np.array([0.0, 1.0, 0.0]), np.array([0, 1, 0])
        )
        scene_dict: dict[str, Any] = {
            "type": "scene",
            "integrator": {"type": "prb", "max_depth": max(self.cfg.max_depth, 3)},
            "sensor": {
                "type": "perspective",
                "fov": 52.0,
                "to_world": _transform(eye),
                "film": {
                    "type": "hdrfilm",
                    "width": img_size,
                    "height": img_size,
                    "pixel_format": "rgb",
                },
                "sampler": {"type": "independent", "sample_count": self.cfg.spp_train},
            },
            "sun": {
                "type": "directional",
                "direction": [-0.45, -0.75, -0.48],
                "irradiance": {"type": "rgb", "value": [2.4, 2.2, 1.85]},
            },
            "sky": (
                {"type": "envmap", "filename": str(env_exr), "scale": 2.2}
                if env_exr.is_file()
                else {"type": "constant", "radiance": {"type": "rgb", "value": [0.75, 0.88, 1.05]}}
            ),
            "patch": self._patch_shape(character),
        }
        for part in self._env_meshes():
            scene_dict[part.name] = _mi_mesh(part, principled=False)
        for part in character.parts:
            scene_dict[part.name] = _mi_mesh(part, principled=True)

        scene = mi.load_dict(scene_dict, optimize=False)
        params = mi.traverse(scene)
        self._scenes[key] = (scene, params)

        return self._scenes[key]

    def render_character_world(
        self,
        patch_srgb: torch.Tensor | None,
        sample: SceneSample,
        *,
        character_id: Dust2CharacterType = "cs2_agent",
        img_size: int = 640,
        calibration: CameraCalibrationProfile | None = None,
        rng: torch.Generator | None = None,
        spp: int | None = None,
        deterministic_isp: bool = False,
        device: str | torch.device | None = None,
    ) -> tuple[torch.Tensor, BoxXYXY, BoxXYXY]:
        """Render the CS2 character in Dust II with or without the differentiable shirt patch.

        Returns `(frame_srgb, character_box_xyxy, patch_box_xyxy)`.
        """
        callout_key: Dust2WorldSceneType = (
            sample.world_scene if sample.world_scene in DUST2_CALLOUTS else "dust2_a_site"
        )
        callout = DUST2_CALLOUTS[callout_key]
        character = self._character(character_id)
        scene, params = self._scene_for(img_size, character_id)

        char_pos = np.asarray(callout.position, dtype=np.float32)
        rot_char = _yaw_matrix(callout.facing_yaw_deg)

        if character.shirt_part is not None:
            patch_world_verts = (character.shirt_part.vertices @ rot_char.T) + char_pos
            patch_world_norms = character.shirt_part.normals @ rot_char.T
        else:
            width, height, center_y, standoff = _TORSO_FIT[character_id]
            patch_geom = fit_torso_patch_mesh(
                character.torso_vertices,
                width,
                height,
                center_y,
                sample.surface_type,
                self.cfg.material,
                np.random.default_rng(sample.seed),
                deform_strength=sample.deform_strength,
                standoff_m=standoff,
            )
            patch_world_verts = (patch_geom.vertices @ rot_char.T) + char_pos
            patch_world_norms = compute_vertex_normals(patch_world_verts, patch_geom.faces)

        placed_parts: list[tuple[str, np.ndarray, np.ndarray]] = []
        all_char_verts: list[np.ndarray] = [patch_world_verts]
        for part in character.parts:
            vw = (part.vertices @ rot_char.T) + char_pos
            nw = part.normals @ rot_char.T
            placed_parts.append((part.name, vw, nw))
            all_char_verts.append(vw)

        chest_world = char_pos + np.array([0.0, 1.05, 0.0], dtype=np.float32)
        distance = float(np.clip(sample.distance_m, 2.2, 8.5))
        world_azimuth = callout.facing_yaw_deg + sample.azimuth_deg
        elevation = float(np.clip(sample.elevation_deg, -6.0, 22.0))
        to_world = orbit_camera(
            chest_world,
            chest_world,
            world_azimuth,
            elevation,
            distance,
            sample.roll_deg,
            min_height_m=float(char_pos[1]) + 0.55,
        )
        fov = float(np.clip(sample.fov_deg, 42.0, 62.0))

        sun_tint = [g**_AWB_RESIDUAL for g in kelvin_to_rgb_gains(sample.color_temp_kelvin)]
        sun_scale = max(float(sample.sun_irradiance), 0.35)
        sun_dir = spherical_direction(sample.sun_azimuth_deg, max(sample.sun_elevation_deg, 25.0))
        sun_travel = -0.6 * np.asarray(callout.sun_direction) + 0.4 * sun_dir
        sun_travel /= max(float(np.linalg.norm(sun_travel)), 1e-6)
        sun_frame = look_at_matrix(np.zeros(3), -sun_travel, np.array([0.0, 1.0, 0.0]))

        parked_verts = patch_world_verts + _PARKED_OFFSET
        is_full_shirt = character.shirt_part is not None
        active_patch_verts = (
            patch_world_verts if (is_full_shirt or patch_srgb is not None) else parked_verts
        )

        def configure() -> None:
            for name, vw, nw in placed_parts:
                params[f"{name}.vertex_positions"] = mi.Float(vw.astype(np.float32).ravel())
                params[f"{name}.vertex_normals"] = mi.Float(nw.astype(np.float32).ravel())
            params["patch.vertex_positions"] = mi.Float(
                active_patch_verts.astype(np.float32).ravel()
            )
            params["patch.vertex_normals"] = mi.Float(patch_world_norms.astype(np.float32).ravel())
            params[f"{_PATCH_BSDF}.roughness.value"] = max(sample.roughness, 0.72)
            params[f"{_PATCH_BSDF}.sheen.value"] = max(sample.sheen, 0.25)
            params["sensor.to_world"] = _transform(to_world)
            params["sensor.x_fov"] = fov
            params["sun.to_world"] = _transform(sun_frame)
            params["sun.irradiance.value"] = mi.Color3f(*(sun_scale * t for t in sun_tint))

        if patch_srgb is None:
            out_dev = device or ("cuda" if self.variant.startswith("cuda") else "cpu")
            # Clean full-shirt renders as charcoal tactical fabric; clean chest-rig is parked.
            clean_rgb = torch.tensor([0.07, 0.08, 0.09], device=out_dev).view(1, 3, 1, 1)
            reflectance = clean_rgb.expand(1, 3, 4, 4).contiguous()
        else:
            if patch_srgb.shape[0] != 1:
                raise ValueError("render_character_world expects batch size 1 for patch_srgb")
            reflectance = apply_printer_model(patch_srgb, self.cfg.printer, rng, deterministic_isp)

        call = _RenderCall(
            self.variant, scene, params, configure, spp or self.cfg.spp_train, sample.seed
        )
        texture_hwc = reflectance[0].permute(1, 2, 0).float()
        image = _MitsubaRender.apply(texture_hwc, call)
        radiance = image.permute(2, 0, 1).unsqueeze(0)

        exposure = (0.24 / luminance(radiance).mean().clamp_min(1e-4)).clamp(0.05, 12.0).detach()
        frame = apply_camera_isp(
            radiance * exposure,
            self.cfg.isp,
            calibration,
            rng,
            deterministic=deterministic_isp,
        )

        char_box = _project_bbox(np.concatenate(all_char_verts, axis=0), to_world, fov, img_size)
        patch_box = _project_bbox(patch_world_verts, to_world, fov, img_size)

        return frame, char_box, patch_box
