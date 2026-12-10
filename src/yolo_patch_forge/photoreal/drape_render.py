"""Mitsuba 3 OptiX pre-renderer for high-resolution (>=512 spp, denoised) cloth drape G-buffers."""

from __future__ import annotations

import gc
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import mitsuba as mi
import numpy as np
import torch
from PIL import Image

from yolo_patch_forge.photoreal.cloth_sim import SimulatedCloth, simulate_cloth
from yolo_patch_forge.photoreal.config import ClothSimConfig, DrapeKind, DrapeRenderConfig
from yolo_patch_forge.photoreal.drape_presets import DRAPE_BANK_PRESETS, LIGHT_RIGS
from yolo_patch_forge.sim3d.dust2_gbuffer import make_uv_ramp_texture
from yolo_patch_forge.sim3d.isp import linear_to_srgb
from yolo_patch_forge.sim3d.meshes import look_at_matrix


@dataclass(frozen=True)
class BakedDrape:
    """Pre-rendered grain-free cloth drape G-buffer stored on CPU fp16."""

    drape_id: str
    kind: DrapeKind
    uv: torch.Tensor  # (H, W, 2) float16 in [0, 1]
    alpha: torch.Tensor  # (1, H, W) float16 in [0, 1]
    normals: torch.Tensor  # (3, H, W) float16 camera-space normals in [-1, 1]
    ao: torch.Tensor  # (1, H, W) float16 in [0, 1]
    depth: torch.Tensor  # (1, H, W) float16 normalized relative height above background in [0, 1]
    shading: dict[str, torch.Tensor]  # preset -> (3, H, W) float16 linear white-cloth shading


def default_drape_bank_configs() -> tuple[ClothSimConfig, ...]:
    """Return the default 12-drape bank (6 FNI torso drapes + 6 FPI hanging/draped banners)."""
    return DRAPE_BANK_PRESETS


def _select_mitsuba_variant() -> str:
    available = set(mi.variants())
    if "cuda_ad_rgb" in available and torch.cuda.is_available():
        return "cuda_ad_rgb"
    if "llvm_ad_rgb" in available:
        return "llvm_ad_rgb"
    return "scalar_rgb"


def _camera_for_cloth(cloth: SimulatedCloth) -> tuple[np.ndarray, float]:
    mins = cloth.vertices.min(axis=0)
    maxs = cloth.vertices.max(axis=0)
    center = 0.5 * (mins + maxs)
    span = float(max(maxs[0] - mins[0], maxs[1] - mins[1]))
    fov_deg = 32.0
    half_rad = np.deg2rad(fov_deg * 0.5)
    margin = 1.02 if cloth.kind == "torso" else 1.14
    dist = (0.5 * span * margin) / float(np.tan(half_rad)) + float(maxs[2] - center[2])

    elev_deg = 14.0 if cloth.kind in ("rail_drape", "table_edge") else 0.0
    elev_rad = np.deg2rad(elev_deg)
    origin = np.array(
        [
            center[0],
            center[1] + dist * float(np.sin(elev_rad)),
            center[2] + dist * float(np.cos(elev_rad)),
        ],
        dtype=np.float32,
    )
    to_world = look_at_matrix(origin, center, np.array([0.0, 1.0, 0.0], dtype=np.float32))

    return to_world, fov_deg


def _build_mi_cloth_mesh(cloth: SimulatedCloth, bsdf_dict: dict[str, Any]) -> Any:
    props = mi.Properties()
    props["bsdf"] = mi.load_dict(bsdf_dict)
    mesh = mi.Mesh(
        "cloth",
        len(cloth.vertices),
        len(cloth.faces),
        props,
        has_vertex_normals=True,
        has_vertex_texcoords=True,
    )
    params = mi.traverse(mesh)
    params["faces"] = mi.UInt32(cloth.faces.ravel())
    params["vertex_positions"] = mi.Float(cloth.vertices.ravel())
    params["vertex_normals"] = mi.Float(cloth.normals.ravel())
    params["vertex_texcoords"] = mi.Float(cloth.uvs.ravel())
    params.update()

    return mesh


def _light_transform(direction: list[float]) -> Any:
    d = np.asarray(direction, dtype=np.float32)
    d = d / max(float(np.linalg.norm(d)), 1e-6)
    up = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    if abs(float(np.dot(d, up))) > 0.98:
        up = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    mat = look_at_matrix(np.zeros(3, dtype=np.float32), d, up)

    return mi.ScalarTransform4f(mat.tolist())


def _dilate_edge_values(field: np.ndarray, alpha: np.ndarray, thresh: float = 0.25) -> np.ndarray:
    """Propagate nearest interior pixel across sub-pixel silhouette edges to avoid dark halos."""
    valid = (alpha[..., 0] >= thresh).astype(np.uint8)
    if valid.all() or not valid.any():
        return field
    _, nearest = cv2.distanceTransformWithLabels(
        1 - valid, cv2.DIST_L2, 3, labelType=cv2.DIST_LABEL_PIXEL
    )
    ys, xs = np.where(valid > 0)
    idx = np.clip(nearest - 1, 0, len(ys) - 1)

    return np.where(valid[..., None] > 0, field, field[ys[idx], xs[idx]])


class DrapeRenderer:
    """Reusable Mitsuba 3 OptiX renderer so shaders compile once across the entire drape bank."""

    def __init__(self, template_cloth: SimulatedCloth, cfg: DrapeRenderConfig) -> None:
        self.cfg = cfg
        self.variant = _select_mitsuba_variant()
        mi.set_variant(self.variant)
        self.denoiser = (
            mi.OptixDenoiser(
                mi.ScalarVector2u(cfg.resolution, cfg.resolution),
                albedo=True,
                normals=True,
                temporal=False,
            )
            if self.variant.startswith("cuda") and hasattr(mi, "OptixDenoiser")
            else None
        )

        # Channel 2 = 1.0 on cloth, 0.0 on background -> exact anti-aliased alpha in albedo AOV!
        uv_tex = make_uv_ramp_texture(512).numpy().astype(np.float32)
        uv_tex[..., 2] = 1.0
        to_world, fov_deg = _camera_for_cloth(template_cloth)
        sensor = {
            "type": "perspective",
            "fov": fov_deg,
            "to_world": mi.ScalarTransform4f(to_world.tolist()),
            "film": {
                "type": "hdrfilm",
                "width": cfg.resolution,
                "height": cfg.resolution,
                "pixel_format": "rgb",
                "rfilter": {"type": "gaussian"},
            },
            "sampler": {"type": "independent", "sample_count": 32},
        }

        uv_bsdf: dict[str, Any] = {
            "type": "twosided",
            "bsdf": {
                "type": "diffuse",
                "reflectance": {"type": "bitmap", "bitmap": mi.Bitmap(uv_tex), "raw": True},
            },
        }
        self._uv_scene = mi.load_dict(
            {
                "type": "scene",
                "integrator": {
                    "type": "aov",
                    "aovs": "albedo:albedo, normals:sh_normal, dist:depth",
                    "integrator": {"type": "path", "max_depth": 2},
                },
                "sensor": sensor,
                "cloth": _build_mi_cloth_mesh(template_cloth, uv_bsdf),
                "env": {"type": "constant", "radiance": {"type": "rgb", "value": [1.0, 1.0, 1.0]}},
            },
            optimize=False,
        )
        self._uv_params = mi.traverse(self._uv_scene)

        white_bsdf: dict[str, Any] = {
            "type": "twosided",
            "bsdf": {
                "type": "principled",
                "base_color": {"type": "rgb", "value": [1.0, 1.0, 1.0]},
                "roughness": cfg.cloth_roughness,
                "sheen": cfg.cloth_sheen,
            },
        }
        self._lit_scene = mi.load_dict(
            {
                "type": "scene",
                "integrator": {
                    "type": "aov",
                    "aovs": "albedo:albedo, normals:sh_normal",
                    "integrator": {"type": "path", "max_depth": cfg.max_depth},
                },
                "sensor": sensor,
                "cloth": _build_mi_cloth_mesh(template_cloth, white_bsdf),
                "key": {
                    "type": "directional",
                    "direction": [0.0, -0.4, -0.9],
                    "irradiance": {"type": "rgb", "value": [2.0, 2.0, 2.0]},
                },
                "fill": {"type": "constant", "radiance": {"type": "rgb", "value": [0.5, 0.5, 0.5]}},
            },
            optimize=False,
        )
        self._lit_params = mi.traverse(self._lit_scene)

    def _update_mesh_and_cam(
        self, params: Any, cloth: SimulatedCloth, to_world: np.ndarray, fov_deg: float
    ) -> None:
        params["cloth.vertex_positions"] = mi.Float(cloth.vertices.ravel())
        params["cloth.vertex_normals"] = mi.Float(cloth.normals.ravel())
        params["sensor.to_world"] = mi.ScalarTransform4f(to_world.tolist())
        params["sensor.x_fov"] = fov_deg

    def _denoise_rgb(self, bmp: Any, to_sensor: Any) -> np.ndarray:
        if self.denoiser is not None:
            denoised = self.denoiser(
                bmp, albedo_ch="albedo", normals_ch="normals", to_sensor=to_sensor
            )
            return np.clip(np.asarray(denoised, dtype=np.float32)[:, :, :3].copy(), 0.0, None)
        channels = dict(bmp.split())
        return np.clip(np.asarray(channels["<root>"], dtype=np.float32)[:, :, :3].copy(), 0.0, None)

    def render(self, cloth: SimulatedCloth, drape_id: str) -> BakedDrape:
        """Render UV, alpha, normals, depth, AO, and multi-light passes for one drape."""
        to_world, fov_deg = _camera_for_cloth(cloth)

        # 1. Geometry AOV pass: UV + exact anti-aliased alpha + normals + depth
        self._update_mesh_and_cam(self._uv_params, cloth, to_world, fov_deg)
        self._uv_params.update()
        mi.render(
            self._uv_scene, self._uv_params, spp=self.cfg.uv_spp, seed=mi.UInt32(self.cfg.seed)
        )
        uv_ch = dict(self._uv_scene.sensors()[0].film().bitmap().split())

        alb = np.asarray(uv_ch["albedo"], dtype=np.float32).copy()
        alpha_np = np.clip(alb[:, :, 2:3], 0.0, 1.0)
        safe_a = np.maximum(alpha_np, 0.05)
        unprem_uv = np.where(alpha_np >= 0.05, np.clip(alb[:, :, :2] / safe_a, 0.0, 1.0), 0.5)
        clean_uv = _dilate_edge_values(unprem_uv, alpha_np, thresh=0.25)

        raw_n = np.asarray(uv_ch["normals"], dtype=np.float32)[:, :, :3].copy()
        cam_rot = to_world[:3, :3].astype(np.float32)
        cam_n = raw_n @ cam_rot
        cam_n[..., 0] = -cam_n[..., 0]
        cam_n[..., 2] = -cam_n[..., 2]
        n_len = np.linalg.norm(cam_n, axis=-1, keepdims=True)
        cam_n = np.where(n_len > 1e-5, cam_n / np.maximum(n_len, 1e-5), np.array([0.0, 0.0, 1.0]))
        cam_n = _dilate_edge_values(cam_n, alpha_np, thresh=0.25)

        raw_d = np.asarray(uv_ch["dist"], dtype=np.float32)
        if raw_d.ndim == 3:
            raw_d = raw_d[:, :, 0]
        valid = (alpha_np[:, :, 0] > 0.5) & (raw_d > 0.0) & np.isfinite(raw_d)
        if valid.any():
            d_near, d_far = float(raw_d[valid].min()), float(raw_d[valid].max())
            depth_norm = np.where(
                valid, np.clip((d_far - raw_d) / max(d_far - d_near, 1e-4), 0.0, 1.0), 0.0
            ).astype(np.float32)
        else:
            depth_norm = np.zeros((self.cfg.resolution, self.cfg.resolution), dtype=np.float32)

        # 2. Ambient Occlusion pass (key=0, uniform white sky=1) at >=512 spp + OptiX denoiser
        self._update_mesh_and_cam(self._lit_params, cloth, to_world, fov_deg)
        self._lit_params["key.irradiance.value"] = mi.Color3f(0.0, 0.0, 0.0)
        self._lit_params["fill.radiance.value"] = mi.Color3f(1.0, 1.0, 1.0)
        self._lit_params.update()
        mi.render(
            self._lit_scene,
            self._lit_params,
            spp=self.cfg.ao_spp,
            seed=mi.UInt32(self.cfg.seed + 1),
        )
        to_sensor = self._lit_scene.sensors()[0].world_transform().inverse()
        ao_rgb = self._denoise_rgb(self._lit_scene.sensors()[0].film().bitmap(), to_sensor)
        ao_gray = ao_rgb.mean(axis=-1, keepdims=True)
        p95_ao = float(np.percentile(ao_gray[valid], 95)) if valid.any() else 1.0
        ao_norm = _dilate_edge_values(np.clip(ao_gray / max(p95_ao, 1e-4), 0.0, 1.0), alpha_np)

        # 3. Multi-light studio shading presets at >=512 spp + OptiX denoiser
        shading_dict: dict[str, torch.Tensor] = {}
        for idx, preset in enumerate(self.cfg.light_presets):
            rig = LIGHT_RIGS[preset]
            self._lit_params["key.to_world"] = _light_transform(rig["key_dir"])
            self._lit_params["key.irradiance.value"] = mi.Color3f(*rig["key_rgb"])
            self._lit_params["fill.radiance.value"] = mi.Color3f(*rig["fill_rgb"])
            self._lit_params.update()
            mi.render(
                self._lit_scene,
                self._lit_params,
                spp=self.cfg.spp,
                seed=mi.UInt32(self.cfg.seed + 10 + idx),
            )
            lit_rgb = self._denoise_rgb(self._lit_scene.sensors()[0].film().bitmap(), to_sensor)
            lit_rgb = _dilate_edge_values(lit_rgb, alpha_np)
            if valid.any():
                med = float(np.median(lit_rgb[valid]))
                lit_rgb = lit_rgb * (0.58 / max(med, 1e-4))
            shading_dict[preset] = (
                torch.from_numpy(lit_rgb.transpose(2, 0, 1).copy()).to(torch.float16).contiguous()
            )

        return BakedDrape(
            drape_id=drape_id,
            kind=cloth.kind,
            uv=torch.from_numpy(clean_uv.astype(np.float32)).to(torch.float16).contiguous(),
            alpha=torch.from_numpy(alpha_np.transpose(2, 0, 1).copy())
            .to(torch.float16)
            .contiguous(),
            normals=torch.from_numpy(cam_n.transpose(2, 0, 1).copy())
            .to(torch.float16)
            .contiguous(),
            ao=torch.from_numpy(ao_norm.transpose(2, 0, 1).copy()).to(torch.float16).contiguous(),
            depth=torch.from_numpy(depth_norm[None, ...].copy()).to(torch.float16).contiguous(),
            shading=shading_dict,
        )

    def close(self) -> None:
        """Release Mitsuba GPU buffers cleanly."""
        del self._uv_scene, self._lit_scene, self.denoiser
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def save_baked_drape(drape: BakedDrape, output_dir: Path) -> Path:
    """Persist a baked drape G-buffer to `.pt` and a 2x2 diagnostic preview PNG."""
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / f"{drape.drape_id}.pt"
    torch.save(
        {
            "drape_id": drape.drape_id,
            "kind": drape.kind,
            "uv": drape.uv,
            "alpha": drape.alpha,
            "normals": drape.normals,
            "ao": drape.ao,
            "depth": drape.depth,
            "shading": drape.shading,
        },
        path,
    )
    preview_dir = output_dir / "previews"
    preview_dir.mkdir(parents=True, exist_ok=True)
    _save_drape_preview(drape, preview_dir / f"{drape.drape_id}.png")

    return path


def load_baked_drape(path: Path) -> BakedDrape:
    """Load a pre-rendered cloth drape G-buffer `.pt` onto CPU."""
    raw = torch.load(path, map_location="cpu", weights_only=True)

    return BakedDrape(
        drape_id=str(raw["drape_id"]),
        kind=raw["kind"],
        uv=raw["uv"],
        alpha=raw["alpha"],
        normals=raw["normals"],
        ao=raw["ao"],
        depth=raw["depth"],
        shading=dict(raw["shading"]),
    )


def load_drape_bank(
    drapes_dir: Path, kind_filter: set[DrapeKind] | None = None
) -> list[BakedDrape]:
    """Load all baked drapes in `drapes_dir`, optionally filtered by drape kind."""
    drapes: list[BakedDrape] = []
    for path in sorted(drapes_dir.glob("*.pt")):
        drape = load_baked_drape(path)
        if kind_filter is None or drape.kind in kind_filter:
            drapes.append(drape)

    return drapes


def _save_drape_preview(drape: BakedDrape, out_path: Path) -> None:
    """Save a 2x2 visual check: left_key shading, AO, normals, and checkerboard UV."""
    alpha = drape.alpha.float()
    bg = torch.full((3, alpha.shape[1], alpha.shape[2]), 0.12)

    def to_u8(chw: torch.Tensor) -> np.ndarray:
        comp = chw * alpha + bg * (1.0 - alpha)
        return (comp.clamp(0.0, 1.0).permute(1, 2, 0).numpy() * 255.0).round().astype(np.uint8)

    lit_key = "left_key" if "left_key" in drape.shading else next(iter(drape.shading))
    lit = linear_to_srgb(drape.shading[lit_key].float().clamp(0.0, 1.0))
    ao = drape.ao.float().expand(3, -1, -1)
    nrm = (drape.normals.float() * 0.5 + 0.5).clamp(0.0, 1.0)
    uv = drape.uv.float()
    chk = (((uv[..., 0] * 12).floor() + (uv[..., 1] * 12).floor()) % 2.0 == 0).float()
    chk_rgb = torch.stack((0.20 + 0.70 * chk, 0.20 + 0.70 * chk, 0.23 + 0.67 * chk), dim=0)
    chk_lit = linear_to_srgb((chk_rgb * drape.shading[lit_key].float()).clamp(0.0, 1.0))

    h, w = alpha.shape[1], alpha.shape[2]
    half = h // 2
    tiles = [
        Image.fromarray(to_u8(t)).resize((half, half), Image.Resampling.LANCZOS)
        for t in (lit, ao, nrm, chk_lit)
    ]
    sheet = Image.new("RGB", (w, h))
    sheet.paste(tiles[0], (0, 0))
    sheet.paste(tiles[1], (half, 0))
    sheet.paste(tiles[2], (0, half))
    sheet.paste(tiles[3], (half, half))
    sheet.save(out_path)


def bake_drape_bank(
    render_cfg: DrapeRenderConfig,
    sim_configs: tuple[ClothSimConfig, ...] | None = None,
    *,
    sim_device: str = "cuda",
    overwrite: bool = False,
) -> list[Path]:
    """Simulate and Mitsuba-OptiX-render the full cloth drape bank at >=512 spp, 1024 px."""
    configs = sim_configs or default_drape_bank_configs()
    render_cfg.output_dir.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    manifest: list[dict[str, object]] = []
    started = time.perf_counter()
    renderer: DrapeRenderer | None = None

    try:
        for idx, scfg in enumerate(configs):
            target = render_cfg.output_dir / f"{scfg.drape_id}.pt"
            if target.is_file() and not overwrite:
                paths.append(target)
                manifest.append({"drape_id": scfg.drape_id, "kind": scfg.kind, "cached": True})
                continue

            t0 = time.perf_counter()
            cloth = simulate_cloth(scfg, device=sim_device if torch.cuda.is_available() else "cpu")
            t_sim = time.perf_counter() - t0
            if renderer is None:
                renderer = DrapeRenderer(cloth, render_cfg)
            drape = renderer.render(cloth, drape_id=scfg.drape_id)
            saved = save_baked_drape(drape, render_cfg.output_dir)
            paths.append(saved)
            dt = time.perf_counter() - t0
            manifest.append(
                {
                    "drape_id": scfg.drape_id,
                    "kind": scfg.kind,
                    "resolution": render_cfg.resolution,
                    "spp": render_cfg.spp,
                    "sim_s": round(t_sim, 2),
                    "total_s": round(dt, 2),
                    "cached": False,
                }
            )
            print(
                f"[drape {idx + 1}/{len(configs)}] {scfg.drape_id} ({scfg.kind}) "
                f"sim={t_sim:.1f}s render={dt - t_sim:.1f}s @ {render_cfg.resolution}px "
                f"{render_cfg.spp}spp",
                flush=True,
            )
    finally:
        if renderer is not None:
            renderer.close()

    meta = {
        "resolution": render_cfg.resolution,
        "spp": render_cfg.spp,
        "ao_spp": render_cfg.ao_spp,
        "elapsed_s": round(time.perf_counter() - started, 1),
        "drapes": manifest,
    }
    (render_cfg.output_dir / "manifest.json").write_text(
        json.dumps(meta, indent=2), encoding="utf-8"
    )

    return paths
