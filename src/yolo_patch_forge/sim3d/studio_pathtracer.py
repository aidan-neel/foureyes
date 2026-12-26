"""Mitsuba 3 studio renderer. Only the current environment stays resident between jobs."""

from __future__ import annotations

import gc
import math
from pathlib import Path
from typing import TYPE_CHECKING, Any

import drjit as dr
import mitsuba as mi
import numpy as np
import torch

from yolo_patch_forge.sim3d.dust2_callouts import DEFAULT_ASSETS_DIR, DUST2_CALLOUTS
from yolo_patch_forge.sim3d.dust2_world import _load_pbr_bsdf, _mi_mesh, _to_mi_tensor
from yolo_patch_forge.sim3d.eot2d import BoxXYXY
from yolo_patch_forge.sim3d.epson_matte import apply_epson_enhanced_matte
from yolo_patch_forge.sim3d.glb_loader import load_glb_static_meshes
from yolo_patch_forge.sim3d.isp import (
    kelvin_to_rgb_gains,
    linear_to_srgb,
    luminance,
    srgb_to_linear,
)
from yolo_patch_forge.sim3d.meshes import spherical_direction
from yolo_patch_forge.sim3d.mitsuba_world import _transform
from yolo_patch_forge.sim3d.studio_worlds import (
    LIGHTING,
    WORLDS,
    WorldId,
    build_architecture,
    build_mount,
    project_points_aspect,
    threejs_camera_to_mitsuba,
)

if TYPE_CHECKING:
    from yolo_patch_forge.web.studio3d import StudioPathTraceRequest


DUST2_FILE = "dust2_a.webp.glb"
HDRI_FILE = "goegap_2k.exr"
DARK_TARGET_LUMA: dict[str, float] = {
    "night_alley": 0.065,
    "dark_room": 0.042,
    "flashlight_dark": 0.055,
}


def studio_aces_srgb(radiance: torch.Tensor, *, exposure_gain: float) -> torch.Tensor:
    """Apply the same scene-referred gain and ACES curve to both exposures."""
    x = (radiance * exposure_gain).clamp(0, 1e4)
    filmic = x * (2.51 * x + 0.03) / (x * (2.43 * x + 0.59) + 0.14)
    return linear_to_srgb(filmic.clamp(0, 1))


def _rgb(values) -> dict:
    return {"type": "rgb", "value": list(map(float, values))}


def _illumination(req: StudioPathTraceRequest, hdri: Path) -> dict:
    ambient = LIGHTING[req.lighting_id].ambient_intensity
    dark = req.lighting_id in DARK_TARGET_LUMA
    direction = spherical_direction(req.sun_azimuth_deg, req.sun_elevation_deg)
    tint = np.array(kelvin_to_rgb_gains(req.kelvin)) ** 0.55
    power = tint * req.sun_intensity
    if req.lighting_id in ("dark_room", "flashlight_dark") or not hdri.is_file():
        sky_rgb = np.array([0.32, 0.40, 0.62]) if dark else np.array([0.46, 0.56, 0.7])
        lights: dict[str, Any] = {"sky": {"type": "constant", "radiance": _rgb(ambient * sky_rgb)}}
    else:
        lights = {
            "sky": {
                "type": "envmap",
                "filename": str(hdri),
                "scale": ambient,
                "to_world": mi.ScalarTransform4f().rotate([0, 1, 0], 90.0),
            }
        }
    if req.lighting_id in ("gallery_spot", "dusk_streetlamp", "flashlight_dark"):
        aim = np.array(WORLDS[req.world_id].poster_position)
        distance = (
            2.8
            if req.lighting_id == "flashlight_dark"
            else (2.2 if req.lighting_id == "gallery_spot" else 3.5)
        )
        origin = aim + direction * distance
        lights["key"] = {
            "type": "spot",
            "to_world": mi.ScalarTransform4f().look_at(origin=origin, target=aim, up=[0, 1, 0]),
            "intensity": _rgb(power * distance**2),
            "cutoff_angle": 24
            if req.lighting_id == "flashlight_dark"
            else (32 if req.lighting_id == "gallery_spot" else 55),
            "beam_width": 10
            if req.lighting_id == "flashlight_dark"
            else (14 if req.lighting_id == "gallery_spot" else 36),
        }
    else:
        lights["key"] = {
            "type": "directional",
            "direction": (-direction).tolist(),
            "irradiance": _rgb(power),
        }
    if req.world_id == "urban_plaza":
        warm = (
            [5.2, 3.6, 1.75]
            if req.lighting_id == "dusk_streetlamp"
            else (
                [3.8, 2.5, 1.1]
                if req.lighting_id == "night_alley"
                else [0.4, 0.3, 0.15]
                if dark
                else [1.3, 0.95, 0.45]
            )
        )
        lights["streetlamp"] = {
            "type": "sphere",
            "center": [1.27, 2.864, -0.35],
            "radius": 0.168,
            "emitter": {"type": "area", "radiance": _rgb(warm)},
        }
    if req.world_id in ("gallery_hallway", "tactical_warehouse"):
        gallery = req.world_id == "gallery_hallway"
        height = 3.66 if gallery else 5.55
        fixture_power = (
            0.22 if req.lighting_id == "flashlight_dark" else (0.45 if dark else (10 + 6 * ambient))
        )
        for index, z in enumerate((1.5, 4.6, 7.7)):
            transform = mi.ScalarTransform4f().translate([0, height, z]).rotate([1, 0, 0], 90)
            lights[f"fixture{index}"] = {
                "type": "rectangle",
                "to_world": transform.scale([0.85 if gallery else 1.65, 0.17, 1]),
                "emitter": {"type": "area", "radiance": _rgb(tint * fixture_power)},
            }
    return lights


def _sheet_texture(patch: torch.Tensor | None, mode: str) -> torch.Tensor:
    if patch is None or mode == "gray_control":
        linear = apply_epson_enhanced_matte(torch.full((1, 3, 4, 4), 0.5), deterministic=True)
    elif mode == "printed":
        linear = apply_epson_enhanced_matte(patch, deterministic=True)
    else:
        linear = srgb_to_linear(patch)
    return linear[0].permute(1, 2, 0)


def _poster_box(projected: np.ndarray, width: int, height: int) -> BoxXYXY:
    points = projected[projected[:, 2] > 0, :2].clip(0, [width, height])
    if not len(points):
        return (0.0, 0.0, 0.0, 0.0)
    x1, y1 = points.min(axis=0)
    x2, y2 = points.max(axis=0)
    return float(x1), float(y1), float(x2), float(y2)


class Studio3DPathTracer:
    def __init__(self, device: str = "cuda", assets_dir: Path = DEFAULT_ASSETS_DIR) -> None:
        self.assets_dir = assets_dir
        self.variant = "llvm_ad_rgb"
        if (
            device.startswith("cuda")
            and torch.cuda.is_available()
            and "cuda_ad_rgb" in mi.variants()
        ):
            self.variant = "cuda_ad_rgb"
        try:
            mi.set_variant(self.variant)
        except (ImportError, RuntimeError):
            if self.variant == "llvm_ad_rgb":
                raise
            self.variant = "llvm_ad_rgb"
            mi.set_variant(self.variant)
        self._env_id: str | None = None
        self._meshes: dict[str, Any] = {}
        self._denoiser = None
        self._film_size = None

    def unload(self) -> None:
        self._meshes.clear()
        self._env_id = self._film_size = self._denoiser = None
        gc.collect()
        dr.flush_malloc_cache()

    def _environment(self, world_id: WorldId) -> dict[str, Any]:
        key = "dust2" if world_id in DUST2_CALLOUTS else world_id
        if key != self._env_id:
            self._meshes.clear()
            self._env_id = None
            parts = (
                load_glb_static_meshes(self.assets_dir / DUST2_FILE, max_tex_dim=1024)
                if key == "dust2"
                else build_architecture(world_id)
            )
            cache = {}
            self._meshes = {
                part.name: _mi_mesh(part, _load_pbr_bsdf(part.material, cache)) for part in parts
            }
            self._env_id = key
        return self._meshes

    def _scene(self, req: StudioPathTraceRequest) -> tuple[Any, BoxXYXY]:
        camera = req.camera
        transform, fov = threejs_camera_to_mitsuba(
            camera.position, camera.target, camera.up, camera.vfov_deg, req.width, req.height
        )
        inner_integrator = (
            {"type": "volpath", "max_depth": 5}
            if req.mount_id == "transit_lightbox"
            else {"type": "path", "max_depth": 6}
        )
        scene = {
            "type": "scene",
            "integrator": {
                "type": "aov",
                "aovs": "albedo:albedo, normals:sh_normal",
                "integrator": inner_integrator,
            },
            "sensor": {
                "type": "thinlens",
                "fov": fov,
                "fov_axis": "x",
                "aperture_radius": max(camera.aperture_radius, 1e-7),
                "focus_distance": camera.focus_distance
                or math.dist(camera.position, camera.target),
                "to_world": _transform(transform),
                "film": {
                    "type": "hdrfilm",
                    "pixel_format": "rgb",
                    "width": req.width,
                    "height": req.height,
                },
                "sampler": {"type": "independent", "sample_count": req.spp},
            },
            **_illumination(req, self.assets_dir / HDRI_FILE),
            **self._environment(req.world_id),
        }
        sheet, *mount = build_mount(
            req.world_id, req.mount_id, req.physical_side_cm, req.bow_cm, req.tilt_deg
        )
        paper_bsdf = mi.load_dict(
            {
                "type": "twosided",
                "bsdf": {
                    "type": "principled",
                    "base_color": {
                        "type": "bitmap",
                        "bitmap": mi.Bitmap(np.full((4, 4, 3), 0.5, dtype=np.float32)),
                        "raw": True,
                    },
                    "roughness": 0.92,
                    "specular": 0.22,
                    "sheen": 0.08,
                },
            }
        )
        materials = {}
        scene["patch"] = _mi_mesh(sheet, paper_bsdf)
        for part in mount:
            bsdf = (
                mi.load_dict({"type": "thindielectric", "int_ior": 1.5})
                if part.material.material_key == "thindielectric"
                else _load_pbr_bsdf(part.material, materials)
            )
            scene[part.name] = _mi_mesh(part, bsdf)
        projection = project_points_aspect(sheet.vertices, transform, fov, req.width, req.height)
        return mi.load_dict(scene, optimize=False), _poster_box(projection, req.width, req.height)

    def _pass(
        self, scene, params, texture: torch.Tensor, req: StudioPathTraceRequest
    ) -> torch.Tensor:
        params["patch.bsdf.brdf_0.base_color.data"] = _to_mi_tensor(texture, self.variant)
        params.update()
        sensor = scene.sensors()[0]
        size = (req.width, req.height)
        if self.variant == "cuda_ad_rgb" and size != self._film_size:
            self._denoiser = None
            self._denoiser = mi.OptixDenoiser(
                mi.ScalarVector2u(*size), albedo=True, normals=True, temporal=False
            )
            self._film_size = size
        # Bound the number of live paths at large resolutions, using identical seeds per pair.
        batch = max(1, 4_194_304 // (req.width * req.height))

        def trace(start: int, samples: int) -> mi.Bitmap:
            mi.render(scene, params, spp=samples, seed=mi.UInt32(937 + start))
            return sensor.film().bitmap()

        accumulated = trace(0, min(batch, req.spp))
        if req.spp > batch:
            layers = np.asarray(accumulated)
            layers *= batch / req.spp
            for start in range(batch, req.spp, batch):
                samples = min(batch, req.spp - start)
                layers += np.asarray(trace(start, samples)) * (samples / req.spp)
        # Average the radiance and both guide layers before the nonlinear denoising pass.
        if self._denoiser is not None:
            accumulated = self._denoiser(
                accumulated,
                albedo_ch="albedo",
                normals_ch="normals",
                to_sensor=sensor.world_transform().inverse(),
            )
        rgb = torch.from_numpy(np.asarray(accumulated, dtype=np.float32)[:, :, :3].copy())
        return rgb.permute(2, 0, 1).unsqueeze(0).clamp_min_(0)

    @torch.no_grad()
    def render(
        self, req: StudioPathTraceRequest, patch: torch.Tensor | None
    ) -> tuple[np.ndarray, np.ndarray | None, BoxXYXY]:
        if mi.variant() != self.variant:
            mi.set_variant(self.variant)
        scene, box = self._scene(req)
        params = mi.traverse(scene)
        frame = self._pass(scene, params, _sheet_texture(patch, req.surface_mode), req)
        control = None
        if req.include_gray_control:
            control = (
                frame
                if patch is None or req.surface_mode == "gray_control"
                else self._pass(scene, params, _sheet_texture(None, "gray_control"), req)
            )
        reference = frame if control is None else control
        target_luma = DARK_TARGET_LUMA.get(req.lighting_id, 0.22)
        gain = req.exposure * float(
            (target_luma / luminance(reference).mean().clamp_min(1e-4)).clamp(0.05, 8)
        )

        def develop(raw: torch.Tensor) -> np.ndarray:
            rgb = studio_aces_srgb(raw, exposure_gain=gain)[0].permute(1, 2, 0)
            return (rgb * 255).round().byte().contiguous().numpy()

        return develop(frame), None if control is None else develop(control), box
