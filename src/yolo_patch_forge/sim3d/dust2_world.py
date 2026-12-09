"""Full-PBR OptiX-denoised & differentiable Mitsuba 3 Dust II world with real CS2 agents."""

from __future__ import annotations

import math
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
)
from yolo_patch_forge.sim3d.dust2_callouts import (
    CS2_ASSETS_DIR,
    DEFAULT_ASSETS_DIR,
    DUST2_CALLOUTS,
    DUST2_CHARACTERS,
    DUST2_WORLD_SCENES,
    Dust2Callout,
    is_dust2_world,
)
from yolo_patch_forge.sim3d.eot2d import BoxXYXY
from yolo_patch_forge.sim3d.glb_loader import (
    GLBMeshPart,
    LoadedCharacter,
    MaterialSpec,
    load_glb_character,
    load_glb_static_meshes,
)
from yolo_patch_forge.sim3d.isp import (
    apply_camera_isp,
    apply_printer_model,
    kelvin_to_rgb_gains,
    linear_to_srgb,
    luminance,
)
from yolo_patch_forge.sim3d.meshes import (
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

_PATCH_BSDF = "patch.bsdf.brdf_0"
_AWB_RESIDUAL = 0.30
_PARKED_OFFSET = np.array([0.0, -40.0, 0.0], dtype=np.float32)

_CHARACTER_FILES: dict[Dust2CharacterType, str] = {
    "t_phoenix": "t-phoenix.glb",
    "ct_sas": "ct-sas.glb",
    "t_number_k": "t-number-k.glb",
    "t_enforcer": "t-enforcer.glb",
}

__all__ = [
    "CS2_ASSETS_DIR",
    "DEFAULT_ASSETS_DIR",
    "DUST2_CALLOUTS",
    "DUST2_CHARACTERS",
    "DUST2_WORLD_SCENES",
    "Dust2Callout",
    "Dust2WorldSimulator",
    "cinema_aces_srgb",
    "is_dust2_world",
]


def _to_mi_tensor(tex: torch.Tensor, variant: str) -> Any:
    src: Any = tex.detach().float().contiguous().to("cuda" if variant.startswith("cuda") else "cpu")
    return mi.TensorXf(src)


def _bitmap(array: np.ndarray) -> dict[str, Any]:
    return {"type": "bitmap", "bitmap": mi.Bitmap(array), "raw": True}


def _load_pbr_bsdf(spec: MaterialSpec, cache: dict[str, Any]) -> Any:
    if spec.material_key in cache:
        return cache[spec.material_key]

    base: dict[str, Any] = (
        _bitmap(spec.texture_linear)
        if spec.texture_linear is not None
        else {"type": "rgb", "value": list(spec.base_color_rgb or (0.5, 0.5, 0.5))}
    )
    principled: dict[str, Any] = {
        "type": "principled",
        "base_color": base,
        "roughness": _bitmap(spec.roughness_map)
        if spec.roughness_map is not None
        else spec.roughness,
    }
    if spec.metallic_map is not None:
        principled["metallic"] = _bitmap(spec.metallic_map)
    elif spec.metallic > 0.05:
        principled["metallic"] = spec.metallic
    if spec.sheen > 0.0:
        principled["sheen"] = spec.sheen
    if spec.clearcoat > 0.0:
        principled["clearcoat"] = spec.clearcoat

    bsdf_dict: dict[str, Any] = {"type": "twosided", "bsdf": principled}
    if spec.normal_map is not None:
        bsdf_dict = {"type": "normalmap", "normalmap": _bitmap(spec.normal_map), "bsdf": bsdf_dict}

    loaded = mi.load_dict(bsdf_dict)
    cache[spec.material_key] = loaded

    return loaded


def _mi_mesh(part: GLBMeshPart, bsdf_obj: Any) -> Any:
    props = mi.Properties()
    props["bsdf"] = bsdf_obj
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


def _place_parts(
    parts: tuple[GLBMeshPart, ...], rot_char: np.ndarray, char_pos: np.ndarray
) -> list[tuple[str, np.ndarray, np.ndarray]]:
    return [(p.name, (p.vertices @ rot_char.T) + char_pos, p.normals @ rot_char.T) for p in parts]


def _set_parts(
    params: Any,
    placed: list[tuple[str, np.ndarray, np.ndarray]],
    offset: np.ndarray | None = None,
) -> None:
    for name, vw, nw in placed:
        pos = vw if offset is None else (vw + offset)
        params[f"{name}.vertex_positions"] = mi.Float(pos.astype(np.float32).ravel())
        params[f"{name}.vertex_normals"] = mi.Float(nw.astype(np.float32).ravel())


def _project_bbox(points: np.ndarray, to_world: np.ndarray, fov_deg: float, size: int) -> BoxXYXY:
    projected = project_points(points, to_world, fov_deg, size)
    visible = projected[projected[:, 2] > 0.0]
    if len(visible) == 0:
        return (0.0, 0.0, float(size), float(size))

    xs = np.clip(visible[:, 0], 0.0, float(size))
    ys = np.clip(visible[:, 1], 0.0, float(size))

    return (float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max()))


def cinema_aces_srgb(radiance: torch.Tensor) -> torch.Tensor:
    """Rich filmic ACES exposure & sRGB grade for noise-free studio renders (supports batched B)."""
    mean_luma = luminance(radiance).mean(dim=(1, 2, 3), keepdim=True).clamp_min(1e-4)
    exposed = (radiance * (0.22 / mean_luma).clamp(0.05, 8.0)).clamp_min(0.0)
    aces = (exposed * (2.51 * exposed + 0.03)) / (exposed * (2.43 * exposed + 0.59) + 0.14)

    return linear_to_srgb(aces.clamp(0.0, 1.0))


class Dust2WorldSimulator:
    """Cached Mitsuba 3 full-PBR Dust II simulator with OptiX denoising and CS2 agents."""

    def __init__(
        self,
        cfg: Sim3DConfig,
        device: str = "cuda",
        assets_dir: Path = DEFAULT_ASSETS_DIR,
        cs2_dir: Path = CS2_ASSETS_DIR,
    ) -> None:
        self.cfg = cfg
        self.assets_dir = Path(assets_dir)
        self.cs2_dir = Path(cs2_dir)
        self.variant = _select_variant(cfg, device)
        mi.set_variant(self.variant)
        self._env_parts: list[GLBMeshPart] | None = None
        self._characters: dict[Dust2CharacterType, LoadedCharacter] = {}
        self._scenes: dict[tuple[int, Dust2CharacterType, bool], tuple[Any, Any]] = {}
        self._denoisers: dict[int, Any] = {}

    def _require(self, path: Path) -> Path:
        if not path.is_file():
            raise FileNotFoundError(f"Required Dust II / CS2 asset missing at {path}")
        return path

    def _env_meshes(self) -> list[GLBMeshPart]:
        if self._env_parts is None:
            self._env_parts = load_glb_static_meshes(
                self._require(self.assets_dir / "dust2_a.webp.glb"), max_tex_dim=1024
            )
        return self._env_parts

    def _character(self, character_id: Dust2CharacterType) -> LoadedCharacter:
        if character_id not in self._characters:
            agent_path = self._require(self.cs2_dir / _CHARACTER_FILES[character_id])
            anim_path = self.cs2_dir / "animations.glb"
            self._characters[character_id] = load_glb_character(
                agent_path,
                character_id,
                animations_path=anim_path if anim_path.is_file() else None,
                anim_name="knife/idle",
                max_tex_dim=1024,
            )
        return self._characters[character_id]

    def _patch_shape(self, character: LoadedCharacter) -> Any:
        part = character.patched_torso
        texture = mi.Bitmap(np.full((4, 4, 3), 0.5, dtype=np.float32))
        principled = {
            "type": "principled",
            "base_color": {"type": "bitmap", "bitmap": texture, "raw": True},
            "roughness": 0.84,
            "sheen": 0.35,
        }
        bsdf = mi.load_dict({"type": "twosided", "bsdf": principled})

        return _mi_mesh(part, bsdf)

    def _scene_for(
        self, img_size: int, character_id: Dust2CharacterType, cinema: bool
    ) -> tuple[Any, Any]:
        key = (img_size, character_id, cinema)
        if key in self._scenes:
            return self._scenes[key]

        if mi.variant() != self.variant:
            mi.set_variant(self.variant)

        # Keep VRAM compact by holding only the active character's GPU scene at a time.
        self._scenes.clear()
        character = self._character(character_id)
        bsdf_cache: dict[str, Any] = {}
        env_exr = self.assets_dir / "goegap_2k.exr"
        eye = look_at_matrix(
            np.array([0.0, 1.35, 4.0]), np.array([0.0, 1.0, 0.0]), np.array([0.0, 1.0, 0.0])
        )
        integrator: dict[str, Any] = (
            {
                "type": "aov",
                "aovs": "albedo:albedo, normals:sh_normal",
                "integrator": {"type": "path", "max_depth": 4},
            }
            if cinema
            else {"type": "prb", "max_depth": max(self.cfg.max_depth, 3)}
        )
        sensor: dict[str, Any] = {
            "type": "thinlens" if cinema else "perspective",
            "fov": 44.0 if cinema else 50.0,
            "to_world": _transform(eye),
            "film": {
                "type": "hdrfilm",
                "width": img_size,
                "height": img_size,
                "pixel_format": "rgb",
            },
            "sampler": {
                "type": "independent",
                "sample_count": 32 if cinema else self.cfg.spp_train,
            },
        }
        if cinema:
            sensor["aperture_radius"] = 0.011
            sensor["focus_distance"] = 3.6

        scene_dict: dict[str, Any] = {
            "type": "scene",
            "integrator": integrator,
            "sensor": sensor,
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
            "patch": self._patch_shape(character),
        }
        for part in self._env_meshes():
            scene_dict[part.name] = _mi_mesh(part, _load_pbr_bsdf(part.material, bsdf_cache))
        for part in (
            *character.parts,
            *character.clean_torso_parts,
            *character.patched_surround_parts,
        ):
            scene_dict[part.name] = _mi_mesh(part, _load_pbr_bsdf(part.material, bsdf_cache))

        scene = mi.load_dict(scene_dict, optimize=False)
        params = mi.traverse(scene)
        self._scenes[key] = (scene, params)

        return self._scenes[key]

    def _denoiser_for(self, img_size: int) -> Any | None:
        if not self.variant.startswith("cuda") or not hasattr(mi, "OptixDenoiser"):
            return None
        if img_size not in self._denoisers:
            self._denoisers[img_size] = mi.OptixDenoiser(
                mi.ScalarVector2u(img_size, img_size), albedo=True, normals=True, temporal=False
            )
        return self._denoisers[img_size]

    def _prepare_frame(
        self,
        sample: SceneSample,
        character_id: Dust2CharacterType,
        img_size: int,
        use_cinema: bool,
        show_patch: bool,
    ) -> tuple[Any, Any, Any, BoxXYXY, BoxXYXY]:
        callout_key: Dust2WorldSceneType = (
            sample.world_scene if sample.world_scene in DUST2_CALLOUTS else "dust2_a_site"
        )
        callout = DUST2_CALLOUTS[callout_key]
        character = self._character(character_id)
        scene, params = self._scene_for(img_size, character_id, use_cinema)
        char_pos = np.asarray(callout.position, dtype=np.float32)
        rot_char = _yaw_matrix(callout.facing_yaw_deg)

        placed_body = _place_parts(character.parts, rot_char, char_pos)
        placed_clean = _place_parts(character.clean_torso_parts, rot_char, char_pos)
        placed_surr = _place_parts(character.patched_surround_parts, rot_char, char_pos)
        patch_verts = (character.patched_torso.vertices @ rot_char.T) + char_pos
        patch_norms = character.patched_torso.normals @ rot_char.T

        chest_world = char_pos + np.array([0.0, 1.05, 0.0], dtype=np.float32)
        distance = float(np.clip(sample.distance_m, 2.0, 8.5))
        to_world = orbit_camera(
            chest_world,
            chest_world,
            callout.facing_yaw_deg + sample.azimuth_deg,
            float(np.clip(sample.elevation_deg, -6.0, 22.0)),
            distance,
            sample.roll_deg,
            min_height_m=float(char_pos[1]) + 0.55,
        )
        fov = 44.0 if use_cinema else float(np.clip(sample.fov_deg, 40.0, 58.0))
        sun_tint = [g**_AWB_RESIDUAL for g in kelvin_to_rgb_gains(sample.color_temp_kelvin)]
        sun_scale = max(float(sample.sun_irradiance), 0.45) * (1.25 if use_cinema else 1.0)
        sun_dir = spherical_direction(sample.sun_azimuth_deg, max(sample.sun_elevation_deg, 25.0))
        sun_travel = -0.65 * np.asarray(callout.sun_direction) + 0.35 * sun_dir
        sun_travel /= max(float(np.linalg.norm(sun_travel)), 1e-6)
        sun_frame = look_at_matrix(np.zeros(3), -sun_travel, np.array([0.0, 1.0, 0.0]))

        def configure() -> None:
            _set_parts(params, placed_body)
            _set_parts(params, placed_clean, _PARKED_OFFSET if show_patch else None)
            _set_parts(params, placed_surr, None if show_patch else _PARKED_OFFSET)
            active_patch = patch_verts if show_patch else (patch_verts + _PARKED_OFFSET)
            params["patch.vertex_positions"] = mi.Float(active_patch.astype(np.float32).ravel())
            params["patch.vertex_normals"] = mi.Float(patch_norms.astype(np.float32).ravel())
            params[f"{_PATCH_BSDF}.roughness.value"] = max(sample.roughness, 0.78)
            params[f"{_PATCH_BSDF}.sheen.value"] = max(sample.sheen, 0.30)
            params["sensor.to_world"] = _transform(to_world)
            params["sensor.x_fov"] = fov
            if use_cinema and "sensor.focus_distance" in params:
                params["sensor.focus_distance"] = distance
            params["sun.to_world"] = _transform(sun_frame)
            params["sun.irradiance.value"] = mi.Color3f(*(sun_scale * t for t in sun_tint))

        all_verts = np.concatenate([vw for _, vw, _ in (*placed_body, *placed_clean)], axis=0)
        char_box = _project_bbox(all_verts, to_world, fov, img_size)
        patch_box = _project_bbox(patch_verts, to_world, fov, img_size)

        return scene, params, configure, char_box, patch_box

    def _run_cinema_pass(
        self, scene: Any, params: Any, tex_hwc: torch.Tensor, img_size: int, spp: int, seed: int
    ) -> torch.Tensor:
        params[f"{_PATCH_BSDF}.base_color.data"] = _to_mi_tensor(tex_hwc, self.variant)
        params.update()
        mi.render(scene, params, spp=max(spp, 16), seed=mi.UInt32(seed))
        bmp = scene.sensors()[0].film().bitmap()
        denoiser = self._denoiser_for(img_size)
        if denoiser is not None:
            to_sensor = scene.sensors()[0].world_transform().inverse()
            bmp = denoiser(bmp, albedo_ch="albedo", normals_ch="normals", to_sensor=to_sensor)
        arr = np.asarray(bmp, dtype=np.float32)[:, :, :3].copy()

        return torch.from_numpy(arr).permute(2, 0, 1).clamp_min(0.0)

    def render_cinema_gbuffer_passes(
        self,
        uv_ramp_hwc: torch.Tensor,
        sample: SceneSample,
        *,
        character_id: Dust2CharacterType = "t_phoenix",
        img_size: int = 640,
        spp: int = 16,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, BoxXYXY, BoxXYXY]:
        """Render `(l_black, l_white, uv_albedo)` in one configured OptiX cinema scene."""
        scene, params, configure, char_box, patch_box = self._prepare_frame(
            sample, character_id, img_size, use_cinema=True, show_patch=True
        )
        configure()
        l_black = self._run_cinema_pass(
            scene, params, torch.zeros((4, 4, 3)), img_size, spp, sample.seed
        )
        l_white = self._run_cinema_pass(
            scene, params, torch.ones((4, 4, 3)), img_size, spp, sample.seed
        )
        params[f"{_PATCH_BSDF}.base_color.data"] = _to_mi_tensor(uv_ramp_hwc, self.variant)
        params.update()
        mi.render(scene, params, spp=8, seed=mi.UInt32(sample.seed))
        channels = dict(scene.sensors()[0].film().bitmap().split())
        alb = np.asarray(channels["albedo"], dtype=np.float32)[:, :, :2].copy()
        uv_albedo = torch.from_numpy(alb).clamp(0.0, 1.0)

        return l_black, l_white, uv_albedo, char_box, patch_box

    def render_character_world(
        self,
        patch_srgb: torch.Tensor | None,
        sample: SceneSample,
        *,
        character_id: Dust2CharacterType = "t_phoenix",
        img_size: int = 640,
        calibration: CameraCalibrationProfile | None = None,
        rng: torch.Generator | None = None,
        spp: int | None = None,
        deterministic_isp: bool = False,
        cinema: bool = False,
        device: str | torch.device | None = None,
    ) -> tuple[torch.Tensor, BoxXYXY, BoxXYXY]:
        """Render the real CS2 agent in Dust II (either OptiX cinema or differentiable PRB)."""
        use_cinema = cinema and (patch_srgb is None or not patch_srgb.requires_grad)
        scene, params, configure, char_box, patch_box = self._prepare_frame(
            sample, character_id, img_size, use_cinema, show_patch=patch_srgb is not None
        )
        out_dev = (
            patch_srgb.device
            if patch_srgb is not None
            else torch.device(device or ("cuda" if self.variant.startswith("cuda") else "cpu"))
        )
        if patch_srgb is None:
            reflectance = torch.full((1, 3, 4, 4), 0.5, device=out_dev)
        else:
            if patch_srgb.shape[0] != 1:
                raise ValueError("render_character_world expects batch size 1 for patch_srgb")
            reflectance = apply_printer_model(patch_srgb, self.cfg.printer, rng, deterministic_isp)

        if use_cinema:
            configure()
            rad = self._run_cinema_pass(
                scene, params, reflectance[0].permute(1, 2, 0), img_size, spp or 32, sample.seed
            )
            frame = cinema_aces_srgb(rad.unsqueeze(0).to(out_dev))
        else:
            call = _RenderCall(
                self.variant, scene, params, configure, spp or self.cfg.spp_train, sample.seed
            )
            image = _MitsubaRender.apply(reflectance[0].permute(1, 2, 0).float(), call)
            radiance = image.permute(2, 0, 1).unsqueeze(0)
            exposure = (
                (0.22 / luminance(radiance).mean().clamp_min(1e-4)).clamp(0.05, 10.0).detach()
            )
            frame = apply_camera_isp(
                radiance * exposure,
                self.cfg.isp,
                calibration,
                rng,
                deterministic=deterministic_isp,
            )

        return frame, char_box, patch_box
