"""Differentiable Mitsuba 3 world simulator for printed adversarial patches."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import drjit as dr
import mitsuba as mi
import numpy as np
import torch
import torch.nn.functional as F
from pydantic import BaseModel
from torch.utils.dlpack import from_dlpack

from yolo_patch_forge.config import (
    CameraCalibrationProfile,
    Sim3DConfig,
    SurfaceType,
    WorldSceneType,
)
from yolo_patch_forge.sim3d.eot2d import BoxXYXY, fit_box
from yolo_patch_forge.sim3d.isp import (
    apply_camera_isp,
    apply_printer_model,
    kelvin_to_rgb_gains,
    luminance,
    srgb_to_linear,
)
from yolo_patch_forge.sim3d.meshes import (
    MeshGeometry,
    build_patch_mesh,
    look_at_matrix,
    orbit_camera,
    project_points,
    shadow_occluder_frame,
    spherical_direction,
    world_layout,
)

_PATCH_BSDF = "patch.bsdf.brdf_0"
_TEX_KEY = f"{_PATCH_BSDF}.base_color.data"
_AWB_RESIDUAL = 0.35
_PARKED = np.array([0.0, 0.0, -50.0])
_MOUNT_HEIGHT_M = 1.3


class SceneSample(BaseModel):
    """One random draw of camera, lighting, material, and deformation for a render."""

    surface_type: SurfaceType
    world_scene: WorldSceneType
    distance_m: float
    azimuth_deg: float
    elevation_deg: float
    roll_deg: float
    fov_deg: float
    sun_elevation_deg: float
    sun_azimuth_deg: float
    sun_irradiance: float
    ambient_radiance: float
    color_temp_kelvin: float
    roughness: float
    specular: float
    sheen: float
    clearcoat: float
    indoor: bool
    has_occluder_shadow: bool
    deform_strength: float
    seed: int


def _draw(rng: np.random.Generator, pair: tuple[float, float]) -> float:
    return float(rng.uniform(pair[0], pair[1]))


def sample_scene_params(
    cfg: Sim3DConfig,
    rng: np.random.Generator,
    force_world_scene: WorldSceneType | None = None,
    force_surface: SurfaceType | None = None,
) -> SceneSample:
    """Sample a physically plausible scene configuration from the simulator config ranges."""
    world: WorldSceneType = "composite_world"
    if force_world_scene is not None:
        world = force_world_scene
    elif cfg.world_scene_types and rng.random() < cfg.full_world_prob:
        world = cfg.world_scene_types[int(rng.integers(len(cfg.world_scene_types)))]

    lighting = cfg.lighting
    indoor = world == "indoor_office" or (
        world == "composite_world" and bool(rng.random() < lighting.indoor_prob)
    )
    low_k, high_k = lighting.color_temp_kelvin_range
    kelvin_range = (low_k, (low_k + high_k) / 2.0) if indoor else (low_k, high_k)
    material = cfg.material
    camera = cfg.camera

    return SceneSample(
        surface_type=force_surface or material.surface_type,
        world_scene=world,
        distance_m=_draw(rng, camera.distance_m_range),
        azimuth_deg=_draw(rng, camera.azimuth_deg_range),
        elevation_deg=_draw(rng, camera.elevation_deg_range),
        roll_deg=_draw(rng, camera.roll_deg_range),
        fov_deg=_draw(rng, camera.fov_deg_range),
        sun_elevation_deg=_draw(rng, lighting.sun_elevation_deg_range),
        sun_azimuth_deg=_draw(rng, lighting.sun_azimuth_deg_range),
        sun_irradiance=_draw(rng, lighting.sun_irradiance_range) * (0.3 if indoor else 1.0),
        ambient_radiance=_draw(rng, lighting.ambient_radiance_range) * (0.6 if indoor else 1.0),
        color_temp_kelvin=_draw(rng, kelvin_range),
        roughness=_draw(rng, material.roughness_range),
        specular=_draw(rng, material.specular_range),
        sheen=_draw(rng, material.sheen_range),
        clearcoat=_draw(rng, material.clearcoat_range),
        indoor=indoor,
        has_occluder_shadow=bool(rng.random() < lighting.occluder_shadow_prob),
        deform_strength=_draw(rng, (0.4, 1.0)),
        seed=int(rng.integers(0, 2**31 - 1)),
    )


def _transform(matrix: np.ndarray) -> mi.ScalarTransform4f:
    return mi.ScalarTransform4f(matrix.tolist())


def _translation(offset: np.ndarray) -> np.ndarray:
    matrix = np.eye(4)
    matrix[:3, 3] = offset

    return matrix


def _diffuse(rgb: tuple[float, float, float]) -> dict[str, Any]:
    return {"type": "diffuse", "reflectance": {"type": "rgb", "value": list(rgb)}}


def _cube(center: np.ndarray, half: tuple[float, float, float], gray: float) -> dict[str, Any]:
    to_world = _transform(_translation(center) @ np.diag([*half, 1.0]))

    return {"type": "cube", "to_world": to_world, "bsdf": _diffuse((gray, gray, gray))}


def _mask_bounds(mask: torch.Tensor) -> tuple[int, int, int, int] | None:
    rows = torch.nonzero(mask.detach().any(dim=1)).flatten().tolist()
    cols = torch.nonzero(mask.detach().any(dim=0)).flatten().tolist()
    if not rows or not cols:
        return None

    return cols[0], rows[0], cols[-1] + 1, rows[-1] + 1


def _select_variant(cfg: Sim3DConfig, device: str) -> str:
    if cfg.mitsuba_variant != "auto":
        return cfg.mitsuba_variant
    if device.startswith("cuda") and torch.cuda.is_available():
        return "cuda_ad_rgb"

    return "llvm_ad_rgb"


@dataclass(frozen=True)
class _RenderCall:
    """Everything needed to replay one render: the shared scene plus this call's parameters."""

    variant: str
    scene: Any
    params: Any
    configure: Callable[[], None]
    spp: int
    seed: int

    def _to_mitsuba(self, tensor: torch.Tensor) -> mi.TensorXf:
        device = "cuda" if self.variant.startswith("cuda") else "cpu"
        dlpack_source: Any = tensor.detach().to(device=device, dtype=torch.float32).contiguous()

        return mi.TensorXf(dlpack_source)

    def _prepare(self, texture_hwc: torch.Tensor, track_grad: bool) -> mi.TensorXf:
        if mi.variant() != self.variant:
            mi.set_variant(self.variant)

        cuda = self.variant.startswith("cuda")
        dr.detail.new_scope(dr.JitBackend.CUDA if cuda else dr.JitBackend.LLVM)
        self.configure()
        texture = self._to_mitsuba(texture_hwc)
        if track_grad:
            dr.enable_grad(texture)
        self.params[_TEX_KEY] = texture
        self.params.update()

        return texture

    def forward(self, texture_hwc: torch.Tensor) -> torch.Tensor:
        self._prepare(texture_hwc, track_grad=False)
        image = mi.render(self.scene, self.params, spp=self.spp, seed=mi.UInt32(self.seed))

        return from_dlpack(image).to(texture_hwc.device)

    def backward(self, texture_hwc: torch.Tensor, grad_image: torch.Tensor) -> torch.Tensor:
        texture = self._prepare(texture_hwc, track_grad=True)
        grad_in = self._to_mitsuba(grad_image)
        self.scene.integrator().render_backward(
            self.scene, self.params, grad_in, seed=mi.UInt32(self.seed), spp=self.spp
        )

        return from_dlpack(dr.grad(texture)).to(texture_hwc.device)


class _MitsubaRender(torch.autograd.Function):
    """Render op that restores its own scene state before path replay in backward."""

    @staticmethod
    def forward(ctx: Any, texture_hwc: torch.Tensor, call: _RenderCall) -> torch.Tensor:
        ctx.call = call
        ctx.save_for_backward(texture_hwc)

        return call.forward(texture_hwc)

    @staticmethod
    def backward(ctx: Any, *grad_outputs: torch.Tensor) -> tuple[torch.Tensor, None]:
        (texture_hwc,) = ctx.saved_tensors

        return ctx.call.backward(texture_hwc, grad_outputs[0]), None


class MitsubaWorldSimulator:
    """Physically based differentiable renderer for printed patches in composite or 3D worlds."""

    def __init__(self, cfg: Sim3DConfig, device: str = "cuda") -> None:
        self.cfg = cfg
        self.variant = _select_variant(cfg, device)
        mi.set_variant(self.variant)
        self.patch_w_m = cfg.printer.physical_width_cm / 100.0
        self.patch_h_m = cfg.printer.physical_height_cm / 100.0
        self._composite: tuple[Any, Any] | None = None
        self._worlds: dict[int, tuple[Any, Any, dict[str, np.ndarray]]] = {}

    def _mesh(self, surface: SurfaceType, seed: int, strength: float) -> MeshGeometry:
        rng = np.random.default_rng(seed)
        size = (self.patch_w_m, self.patch_h_m)

        return build_patch_mesh(surface, *size, self.cfg.material, rng, strength)

    def _patch_shape(self) -> Any:
        texture = mi.Bitmap(np.full((4, 4, 3), 0.5, dtype=np.float32))
        base_color = {"type": "bitmap", "bitmap": texture, "raw": True}
        principled = {"type": "principled", "base_color": base_color}
        props = mi.Properties()
        props["bsdf"] = mi.load_dict({"type": "twosided", "bsdf": principled})

        geometry = self._mesh("rigid_board", 0, 0.0)
        counts = (len(geometry.vertices), len(geometry.faces))
        flags = {"has_vertex_normals": True, "has_vertex_texcoords": True}
        mesh = mi.Mesh("patch", *counts, props, **flags)
        mesh_params = mi.traverse(mesh)
        mesh_params["faces"] = mi.UInt32(geometry.faces.ravel())
        mesh_params["vertex_texcoords"] = mi.Float(geometry.uvs.ravel())
        mesh_params["vertex_positions"] = mi.Float(geometry.vertices.ravel())
        mesh_params["vertex_normals"] = mi.Float(geometry.normals.ravel())
        mesh_params.update()

        return mesh

    def _base_dict(self, size: int, pixel_format: str, hide_emitters: bool) -> dict[str, Any]:
        eye = look_at_matrix(np.array([0.0, 0.0, 2.0]), np.zeros(3), np.array([0.0, 1.0, 0.0]))
        film = {"type": "hdrfilm", "width": size, "height": size, "pixel_format": pixel_format}
        sampler = {"type": "independent", "sample_count": self.cfg.spp_train}
        sensor = {"type": "perspective", "to_world": _transform(eye), "film": film}
        integrator = {"type": "prb", "max_depth": self.cfg.max_depth}

        return {
            "type": "scene",
            "integrator": {**integrator, "hide_emitters": hide_emitters},
            "sensor": {**sensor, "sampler": sampler},
            "patch": self._patch_shape(),
            "sun": {"type": "directional", "direction": [0.0, 0.0, -1.0], "irradiance": 1.0},
            "sky": {"type": "constant", "radiance": {"type": "rgb", "value": 0.5}},
        }

    def _composite_scene(self) -> tuple[Any, Any]:
        if self._composite is None:
            scene_dict = self._base_dict(self.cfg.camera.render_size, "rgba", hide_emitters=True)
            scene_dict["occluder"] = {
                "type": "rectangle",
                "to_world": _transform(_translation(_PARKED)),
                "bsdf": _diffuse((0.2, 0.2, 0.2)),
            }
            scene = mi.load_dict(scene_dict, optimize=False)
            self._composite = (scene, mi.traverse(scene))

        return self._composite

    def _world_scene(self, size: int) -> tuple[Any, Any, dict[str, np.ndarray]]:
        if size in self._worlds:
            return self._worlds[size]

        scene_dict = self._base_dict(size, "rgb", hide_emitters=False)
        ground = look_at_matrix(np.zeros(3), np.array([0.0, 1.0, 0.0]), np.array([0.0, 0.0, 1.0]))
        scene_dict["ground"] = {
            "type": "rectangle",
            "to_world": _transform(ground @ np.diag([40.0, 40.0, 1.0, 1.0])),
            "bsdf": _diffuse((0.2, 0.2, 0.2)),
        }
        for name in ("back_wall", "side_wall"):
            scene_dict[name] = {"type": "rectangle", "bsdf": _diffuse((0.5, 0.5, 0.5))}

        board_half = (self.patch_w_m * 0.54, self.patch_h_m * 0.54, 0.01)
        board_center = np.array([0.0, _MOUNT_HEIGHT_M, -0.012])
        scene_dict["board"] = _cube(board_center, board_half, 0.12)
        post_half_h = (_MOUNT_HEIGHT_M - board_half[1]) / 2.0
        for name, sign in (("post_left", -1.0), ("post_right", 1.0)):
            center = np.array([sign * self.patch_w_m * 0.3, post_half_h, -0.04])
            scene_dict[name] = _cube(center, (0.015, post_half_h, 0.015), 0.35)
        for name in ("overhang", "pole"):
            scene_dict[name] = _cube(np.zeros(3), (1.0, 1.0, 1.0), 0.3)

        scene = mi.load_dict(scene_dict, optimize=False)
        params = mi.traverse(scene)
        cube_base = {
            name: np.array(params[f"{name}.vertex_positions"]).reshape(-1, 3)
            for name in ("overhang", "pole")
        }
        self._worlds[size] = (scene, params, cube_base)

        return self._worlds[size]

    def _configure_common(
        self, params: Any, sample: SceneSample, vertices: np.ndarray, normals: np.ndarray
    ) -> None:
        params["patch.vertex_positions"] = mi.Float(vertices.astype(np.float32).ravel())
        params["patch.vertex_normals"] = mi.Float(normals.ravel())
        params[f"{_PATCH_BSDF}.specular"] = sample.specular
        for name in ("roughness", "sheen", "clearcoat"):
            params[f"{_PATCH_BSDF}.{name}.value"] = getattr(sample, name)

        sun_tint = [g**_AWB_RESIDUAL for g in kelvin_to_rgb_gains(sample.color_temp_kelvin)]
        sky_kelvin = sample.color_temp_kelvin + (0.0 if sample.indoor else 2500.0)
        sky_tint = [g**_AWB_RESIDUAL for g in kelvin_to_rgb_gains(sky_kelvin)]
        params["sun.irradiance.value"] = mi.Color3f(*(sample.sun_irradiance * t for t in sun_tint))
        params["sky.radiance.value"] = mi.Color3f(*(sample.ambient_radiance * t for t in sky_tint))

        travel = -spherical_direction(sample.sun_azimuth_deg, sample.sun_elevation_deg)
        sun_frame = look_at_matrix(np.zeros(3), travel, np.array([0.0, 1.0, 0.0]))
        params["sun.to_world"] = _transform(sun_frame)

    def _render(
        self,
        scene_params: tuple[Any, Any],
        texture: torch.Tensor,
        configure: Callable[[], None],
        spp: int | None,
        seed: int,
    ) -> torch.Tensor:
        scene, params = scene_params
        call = _RenderCall(self.variant, scene, params, configure, spp or self.cfg.spp_train, seed)
        texture_hwc = texture[0].permute(1, 2, 0).float()
        image = _MitsubaRender.apply(texture_hwc, call)

        return image.permute(2, 0, 1).unsqueeze(0)

    def render_patch_rgba(
        self, patch_linear: torch.Tensor, sample: SceneSample, spp: int | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Render the deformed patch alone; returns premultiplied linear RGB and alpha."""
        scene_params = self._composite_scene()
        params = scene_params[1]
        geometry = self._mesh(sample.surface_type, sample.seed, sample.deform_strength)

        extent = 0.5 * math.hypot(self.patch_w_m, self.patch_h_m)
        extent += float(np.abs(geometry.vertices[:, 2]).max())
        fov = 2.0 * math.degrees(math.atan(1.1 * extent / max(sample.distance_m - extent, 0.05)))
        angles = (sample.azimuth_deg, sample.elevation_deg, sample.distance_m, sample.roll_deg)
        to_world = orbit_camera(np.zeros(3), np.zeros(3), *angles)

        view = spherical_direction(sample.azimuth_deg, sample.elevation_deg)
        sun = spherical_direction(sample.sun_azimuth_deg, sample.sun_elevation_deg)
        half_size = max(self.patch_w_m, self.patch_h_m)
        occluder = None
        if sample.has_occluder_shadow:
            occluder = shadow_occluder_frame(sun, view, sample.distance_m, half_size, sample.seed)
        occluder_frame = _translation(_PARKED) if occluder is None else occluder

        def configure() -> None:
            self._configure_common(params, sample, geometry.vertices, geometry.normals)
            params["sensor.to_world"] = _transform(to_world)
            params["sensor.x_fov"] = fov
            params["occluder.to_world"] = _transform(occluder_frame)

        rgba = self._render(scene_params, patch_linear, configure, spp, sample.seed)

        return rgba[:, :3], rgba[:, 3:4]

    def composite_onto_background(
        self,
        patch_srgb: torch.Tensor,
        bg_srgb: torch.Tensor,
        target_box: BoxXYXY,
        sample: SceneSample,
        calibration: CameraCalibrationProfile | None = None,
        rng: torch.Generator | None = None,
        spp: int | None = None,
        deterministic_isp: bool = False,
    ) -> tuple[torch.Tensor, BoxXYXY]:
        """Render the printed patch in 3D and composite it into ``target_box`` of a real photo."""
        if patch_srgb.shape[0] != 1 or bg_srgb.shape[0] != 1:
            raise ValueError("composite_onto_background expects batch size 1 for patch and bg")

        reflectance = apply_printer_model(patch_srgb, self.cfg.printer, rng, deterministic_isp)
        radiance, alpha = self.render_patch_rgba(reflectance, sample, spp)

        size = alpha.shape[-1]
        c0, r0, c1, r1 = _mask_bounds(alpha[0, 0] > 0.02) or (0, 0, size, size)
        r0, r1, c0, c1 = max(r0 - 1, 0), min(r1 + 1, size), max(c0 - 1, 0), min(c1 + 1, size)

        height, width = bg_srgb.shape[-2], bg_srgb.shape[-1]
        box = fit_box(target_box, (c1 - c0) / (r1 - r0), (height, width))
        x0, y0 = int(round(box[0])), int(round(box[1]))
        x1 = min(max(int(round(box[2])), x0 + 1), width)
        y1 = min(max(int(round(box[3])), y0 + 1), height)

        crop = torch.cat([radiance, alpha], dim=1)[..., r0:r1, c0:c1]
        resized = F.interpolate(
            crop, size=(y1 - y0, x1 - x0), mode="bilinear", align_corners=False, antialias=True
        )
        canvas = F.pad(resized, (x0, width - x1, y0, height - y1))
        patch_rgb, patch_alpha = canvas[:, :3], canvas[:, 3:4]

        bg_linear = srgb_to_linear(bg_srgb.clamp(0.0, 1.0))
        bg_luma = luminance(bg_linear[..., y0:y1, x0:x1]).mean()
        patch_luma = luminance(resized[:, :3]).sum() / resized[:, 3:4].sum().clamp_min(1e-6)
        gain = ((bg_luma / patch_luma.clamp_min(1e-6)) ** 0.6).clamp(0.25, 4.0).detach()

        linear = bg_linear * (1.0 - patch_alpha) + patch_rgb * gain
        frame = apply_camera_isp(linear, self.cfg.isp, calibration, rng, deterministic_isp)
        bounds = _mask_bounds(patch_alpha[0, 0] > 0.5) or (x0, y0, x1, y1)

        return frame, (float(bounds[0]), float(bounds[1]), float(bounds[2]), float(bounds[3]))

    def render_full_world(
        self,
        patch_srgb: torch.Tensor,
        sample: SceneSample,
        img_size: int = 640,
        calibration: CameraCalibrationProfile | None = None,
        rng: torch.Generator | None = None,
        spp: int | None = None,
        deterministic_isp: bool = False,
    ) -> tuple[torch.Tensor, BoxXYXY]:
        """Render the patch mounted in a full 3D scene; returns the frame and its projected box."""
        if patch_srgb.shape[0] != 1:
            raise ValueError("render_full_world expects patch_srgb with batch size 1")

        reflectance = apply_printer_model(patch_srgb, self.cfg.printer, rng, deterministic_isp)
        scene, params, cube_base = self._world_scene(img_size)
        geometry = self._mesh(sample.surface_type, sample.seed, sample.deform_strength)
        offset = np.array([0.0, _MOUNT_HEIGHT_M, 0.004 - float(geometry.vertices[:, 2].min())])
        vertices = geometry.vertices + offset

        center = np.array([0.0, _MOUNT_HEIGHT_M, 0.0])
        spread = 0.3 * sample.distance_m * math.tan(math.radians(sample.fov_deg) / 2.0)
        shift = np.random.default_rng(sample.seed + 29).uniform(-spread, spread, size=2)
        aim = center + np.array([shift[0], shift[1], 0.0])
        angles = (sample.azimuth_deg, sample.elevation_deg, sample.distance_m, sample.roll_deg)
        to_world = orbit_camera(center, aim, *angles, min_height_m=0.3)

        sun = spherical_direction(sample.sun_azimuth_deg, sample.sun_elevation_deg)
        layout = world_layout(sample.world_scene, sun, center, to_world[:3, 3], sample.seed)
        pole = layout.pole if sample.has_occluder_shadow and layout.pole else (_PARKED, 1.0)
        overhang = cube_base["overhang"] * layout.overhang_half + layout.overhang_center
        pole_vertices = cube_base["pole"] * np.array([0.06, pole[1], 0.06]) + pole[0]

        surfaces = ("ground", "back_wall", "side_wall")

        def configure() -> None:
            self._configure_common(params, sample, vertices, geometry.normals)
            params["sensor.to_world"] = _transform(to_world)
            params["sensor.x_fov"] = sample.fov_deg
            for name, albedo in zip(surfaces, layout.albedos.tolist(), strict=True):
                params[f"{name}.bsdf.reflectance.value"] = mi.Color3f(*albedo)
            params["back_wall.to_world"] = _transform(layout.back_wall)
            params["side_wall.to_world"] = _transform(layout.side_wall)
            params["overhang.vertex_positions"] = mi.Float(overhang.astype(np.float32).ravel())
            params["pole.vertex_positions"] = mi.Float(pole_vertices.astype(np.float32).ravel())

        radiance = self._render((scene, params), reflectance, configure, spp, sample.seed)
        exposure = (0.18 / luminance(radiance).mean().clamp_min(1e-4)).clamp(0.05, 20.0).detach()
        frame = apply_camera_isp(
            radiance * exposure, self.cfg.isp, calibration, rng, deterministic=deterministic_isp
        )

        projected = project_points(vertices, to_world, sample.fov_deg, img_size)
        visible = projected[projected[:, 2] > 0.0]
        xs = np.clip(visible[:, 0], 0.0, float(img_size))
        ys = np.clip(visible[:, 1], 0.0, float(img_size))

        return frame, (float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max()))
