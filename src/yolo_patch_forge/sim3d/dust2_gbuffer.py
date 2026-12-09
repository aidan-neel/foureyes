"""Exact 3D linear-light-transport G-buffer baker & batched GPU compositor for Dust II CS2 agents.

For a rough cloth BSDF (`roughness >= 0.78`), rendered linear pixel radiance is affine in the
patch's diffuse reflectance `rho(u, v)`:

    L(x, y) = L_black(x, y) + rho(u(x, y), v(x, y)) * max(L_white(x, y) - L_black(x, y), 0)

Baking `(L_black, E_irrad, uv_grid)` once per 3D Mitsuba 3 OptiX-denoised viewpoint preserves
exact Dust II shadows, self-occlusion from arms/gear, thin-lens bokeh, and bounce lighting while
allowing batched GPU patch optimization 35x faster than per-step PRB path tracing.
"""

from __future__ import annotations

import gc
import hashlib
import json
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from yolo_patch_forge.config import (
    Dust2CharacterType,
    Dust2WorldSceneType,
    PrinterConfig,
    Sim3DConfig,
)
from yolo_patch_forge.sim3d.dust2_callouts import DUST2_WORLD_SCENES
from yolo_patch_forge.sim3d.dust2_world import Dust2WorldSimulator, cinema_aces_srgb
from yolo_patch_forge.sim3d.eot2d import BoxXYXY
from yolo_patch_forge.sim3d.isp import apply_printer_model
from yolo_patch_forge.sim3d.mitsuba_world import sample_scene_params

# Training viewpoints strictly disjoint from frozen eval viewpoints ((3.3,-14,4), (4.1,18,7)).
# Tuples of (distance_m, azimuth_deg, elevation_deg, sun_irradiance, color_temp_kelvin).
DEFAULT_TRAIN_VIEWPOINTS: tuple[tuple[float, float, float, float, float], ...] = (
    (2.6, -26.0, 2.0, 2.3, 5000.0),
    (2.9, 6.0, 6.0, 2.9, 5700.0),
    (3.5, -4.0, 1.0, 2.5, 5300.0),
    (3.8, 28.0, 9.0, 2.1, 4600.0),
    (4.4, -22.0, 11.0, 2.8, 6100.0),
    (5.0, 10.0, 4.0, 2.4, 5400.0),
)

# Extended 12-viewpoint bank (all 12 strictly disjoint from frozen eval ((3.3,-14,4), (4.1,18,7))).
EXTENDED_TRAIN_VIEWPOINTS: tuple[tuple[float, float, float, float, float], ...] = (
    *DEFAULT_TRAIN_VIEWPOINTS,
    (2.8, -18.0, 5.0, 2.7, 5500.0),
    (3.1, 14.0, 3.0, 2.6, 5200.0),
    (3.6, 22.0, 8.0, 2.7, 5600.0),
    (3.9, -10.0, 6.0, 2.5, 5300.0),
    (4.3, 12.0, 5.0, 2.6, 5400.0),
    (4.6, 24.0, 10.0, 2.4, 5100.0),
)

# All-range 16-viewpoint bank adding far CS2 sightlines (5.5m..7.2m, disjoint from 5.2m/6.5m eval).
FAR_RANGE_TRAIN_VIEWPOINTS: tuple[tuple[float, float, float, float, float], ...] = (
    *EXTENDED_TRAIN_VIEWPOINTS,
    (5.5, -20.0, 5.0, 2.6, 5400.0),
    (5.8, 22.0, 7.0, 2.5, 5300.0),
    (6.2, -6.0, 4.0, 2.7, 5500.0),
    (7.2, 10.0, 6.0, 2.4, 5200.0),
)


@dataclass(frozen=True)
class Dust2GBufferView:
    """Single pre-baked 3D Dust II OptiX linear-light-transport G-buffer on CPU fp16."""

    l_black: torch.Tensor  # (3, H, W) float16
    e_irrad: torch.Tensor  # (3, H, W) float16
    uv_grid: torch.Tensor  # (H, W, 2) float16 in [-1, 1] for F.grid_sample
    char_box: BoxXYXY
    patch_box: BoxXYXY
    agent_id: str
    callout: Dust2WorldSceneType
    distance_m: float
    azimuth_deg: float
    elevation_deg: float
    mask: torch.Tensor | None = None  # (1, H, W) float16 patch-visibility mask (FPI only)


@dataclass(frozen=True)
class Dust2GBufferEoT:
    """Differentiable GPU EoT controls applied on top of baked 3D Dust II G-buffers."""

    uv_shift_max: float = 0.012
    uv_scale_jitter: float = 0.03
    irrad_gain_range: tuple[float, float] = (0.78, 1.25)
    bg_gain_range: tuple[float, float] = (0.85, 1.18)
    color_gain_jitter: float = 0.07
    hflip_prob: float = 0.0
    scale_crop_range: tuple[float, float] = (0.88, 1.0)
    scale_out_range: tuple[float, float] = (0.82, 1.0)
    far_blur_sigma_max: float = 0.0
    sensor_noise_std: float = 0.008
    deterministic: bool = False


def make_uv_ramp_texture(size: int = 256) -> torch.Tensor:
    """Build `(size, size, 3)` linear UV ramp matching `F.grid_sample(align_corners=False)`.

    Channel 0 stores pixel-center `u = (col + 0.5) / W`; channel 1 stores `v = (row + 0.5) / H`.
    """
    coords = (torch.arange(size, dtype=torch.float32) + 0.5) / float(size)
    grid_y, grid_x = torch.meshgrid(coords, coords, indexing="ij")
    blue = torch.full_like(grid_x, 0.5)

    return torch.stack((grid_x, grid_y, blue), dim=-1).contiguous()


def extract_gbuffer_from_passes(
    l_black: torch.Tensor,
    l_white: torch.Tensor,
    uv_albedo: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Extract `(l_black_f16, e_irrad_f16, uv_grid_f16)` from black/white radiance & UV albedo."""
    black = l_black.float().clamp_min(0.0)
    e_irrad = (l_white.float() - black).clamp_min(0.0)
    uv_grid = uv_albedo.float().clamp(0.0, 1.0) * 2.0 - 1.0

    return (
        black.to(torch.float16).contiguous(),
        e_irrad.to(torch.float16).contiguous(),
        uv_grid.to(torch.float16).contiguous(),
    )


def _view_cache_key(
    agent_id: Dust2CharacterType,
    callout: Dust2WorldSceneType,
    vp: tuple[float, float, float, float, float],
    img_size: int,
    spp: int,
    seed: int,
) -> str:
    payload = json.dumps([agent_id, callout, list(vp), img_size, spp, seed])
    digest = hashlib.sha1(payload.encode("utf-8")).hexdigest()[:12]

    return f"{agent_id}_{callout}_{digest}.pt"


def bake_dust2_gbuffer_bank(
    cache_dir: Path,
    *,
    agents: tuple[Dust2CharacterType, ...] = ("t_phoenix", "ct_sas", "t_number_k"),
    callouts: tuple[Dust2WorldSceneType, ...] = DUST2_WORLD_SCENES,
    viewpoints: tuple[tuple[float, float, float, float, float], ...] = DEFAULT_TRAIN_VIEWPOINTS,
    img_size: int = 640,
    spp: int = 16,
    base_seed: int = 9001,
    device: str = "cuda",
) -> list[Dust2GBufferView]:
    """Bake or load cached 3D OptiX Dust II G-buffers for all agent x callout x viewpoints."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    sim: Dust2WorldSimulator | None = None
    sim_cfg = Sim3DConfig(spp_train=4, spp_eval=spp, max_depth=3)
    uv_tex = make_uv_ramp_texture(256)

    views: list[Dust2GBufferView] = []
    baked_now = 0
    started = time.perf_counter()
    total = len(agents) * len(callouts) * len(viewpoints)

    idx = 0
    for agent_id in agents:
        rng = np.random.default_rng(base_seed + agents.index(agent_id) * 131)
        for callout in callouts:
            for vp in viewpoints:
                dist, az, el, sun_irr, kelvin = vp
                view_seed = base_seed + idx * 31
                cache_path = cache_dir / _view_cache_key(
                    agent_id, callout, vp, img_size, spp, view_seed
                )
                if cache_path.is_file():
                    raw = torch.load(cache_path, map_location="cpu", weights_only=True)
                    views.append(
                        Dust2GBufferView(
                            l_black=raw["l_black"],
                            e_irrad=raw["e_irrad"],
                            uv_grid=raw["uv_grid"],
                            char_box=tuple(raw["char_box"]),  # type: ignore[arg-type]
                            patch_box=tuple(raw["patch_box"]),  # type: ignore[arg-type]
                            agent_id=agent_id,
                            callout=callout,
                            distance_m=dist,
                            azimuth_deg=az,
                            elevation_deg=el,
                        )
                    )
                    idx += 1
                    continue

                if sim is None:
                    sim = Dust2WorldSimulator(sim_cfg, device=device)

                sample = sample_scene_params(
                    sim_cfg, rng, force_world_scene=callout, force_surface="cloth_fold"
                ).model_copy(
                    update={
                        "distance_m": dist,
                        "azimuth_deg": az,
                        "elevation_deg": el,
                        "roll_deg": float(rng.uniform(-3.0, 3.0)),
                        "fov_deg": 44.0,
                        "sun_irradiance": sun_irr,
                        "color_temp_kelvin": kelvin,
                        "seed": view_seed,
                    }
                )
                l_b, l_w, uv_alb, char_box, patch_box = sim.render_cinema_gbuffer_passes(
                    uv_tex,
                    sample,
                    character_id=agent_id,
                    img_size=img_size,
                    spp=spp,
                )
                l_black, e_irrad, uv_grid = extract_gbuffer_from_passes(l_b, l_w, uv_alb)
                torch.save(
                    {
                        "l_black": l_black,
                        "e_irrad": e_irrad,
                        "uv_grid": uv_grid,
                        "char_box": list(char_box),
                        "patch_box": list(patch_box),
                    },
                    cache_path,
                )
                views.append(
                    Dust2GBufferView(
                        l_black=l_black,
                        e_irrad=e_irrad,
                        uv_grid=uv_grid,
                        char_box=char_box,
                        patch_box=patch_box,
                        agent_id=agent_id,
                        callout=callout,
                        distance_m=dist,
                        azimuth_deg=az,
                        elevation_deg=el,
                    )
                )
                baked_now += 1
                idx += 1
                if baked_now % 15 == 0 or idx == total:
                    elapsed = time.perf_counter() - started
                    print(
                        f"[gbuffer bake] {idx}/{total} views ready ({baked_now} newly baked, "
                        f"{elapsed:.1f}s)",
                        flush=True,
                    )

    if sim is not None:
        del sim
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    return views


def _random_far_blur_batch(
    frames: torch.Tensor, sigma_max: float, rng: torch.Generator | None
) -> torch.Tensor:
    """Separable Gaussian lens/MTF blur simulating far-distance optical softening."""
    if sigma_max <= 0.05 or float(torch.rand((), generator=rng).item()) > 0.5:
        return frames

    sigma = 0.35 + (sigma_max - 0.35) * float(torch.rand((), generator=rng).item())
    radius = max(int(round(2.0 * sigma)), 1)
    coords = torch.arange(-radius, radius + 1, device=frames.device, dtype=frames.dtype)
    kernel = torch.exp(-(coords * coords) / (2.0 * sigma * sigma))
    kernel = kernel / kernel.sum()
    c = frames.shape[1]
    kx = kernel.view(1, 1, 1, -1).expand(c, 1, 1, -1)
    ky = kernel.view(1, 1, -1, 1).expand(c, 1, -1, 1)
    padded = F.pad(frames, (radius, radius, radius, radius), mode="reflect")
    blurred = F.conv2d(padded, kx, groups=c)

    return F.conv2d(blurred, ky, groups=c)


def _random_scale_jitter_batch(
    frames: torch.Tensor,
    crop_range: tuple[float, float],
    out_range: tuple[float, float],
    rng: torch.Generator | None,
) -> torch.Tensor:
    """Symmetric multi-scale EoT: randomly zoom in (crop) OR zoom out (border-pad) each batch."""
    batch, _, height, width = frames.shape
    if batch == 0:
        return frames

    do_out = out_range[0] < 0.999 and float(torch.rand((), generator=rng).item()) < 0.5
    if do_out:
        low, high = out_range
        scale = low + (high - low) * float(torch.rand((), generator=rng).item())
        sh = max(int(round(height * scale)), 64)
        sw = max(int(round(width * scale)), 64)
        shrunk = F.interpolate(frames, size=(sh, sw), mode="bilinear", align_corners=False)
        pad_h = height - sh
        pad_w = width - sw
        top = int(torch.randint(0, pad_h + 1, (), generator=rng).item()) if pad_h > 0 else 0
        left = int(torch.randint(0, pad_w + 1, (), generator=rng).item()) if pad_w > 0 else 0
        return F.pad(shrunk, (left, pad_w - left, top, pad_h - top), mode="replicate")

    low, high = crop_range
    if high <= low or low >= 0.999:
        return frames

    scale = low + (high - low) * float(torch.rand((), generator=rng).item())
    crop_h = max(int(round(height * scale)), 64)
    crop_w = max(int(round(width * scale)), 64)
    max_y = height - crop_h
    max_x = width - crop_w
    y0 = int(torch.randint(0, max_y + 1, (), generator=rng).item()) if max_y > 0 else 0
    x0 = int(torch.randint(0, max_x + 1, (), generator=rng).item()) if max_x > 0 else 0
    cropped = frames[:, :, y0 : y0 + crop_h, x0 : x0 + crop_w]

    return F.interpolate(cropped, size=(height, width), mode="bilinear", align_corners=False)


def composite_gbuffer_batch(
    patch_srgb: torch.Tensor,
    l_black: torch.Tensor,
    e_irrad: torch.Tensor,
    uv_grid: torch.Tensor,
    printer: PrinterConfig,
    eot: Dust2GBufferEoT,
    rng: torch.Generator | None = None,
) -> torch.Tensor:
    """Composite a `(1, 3, R, R)` patch onto a batch `(B, 3, H, W)` of 3D Dust II G-buffers."""
    frames, _ = composite_gbuffer_batch_masked(
        patch_srgb, l_black, e_irrad, uv_grid, None, printer, eot, rng
    )

    return frames


def composite_gbuffer_batch_masked(
    patch_srgb: torch.Tensor,
    l_black: torch.Tensor,
    e_irrad: torch.Tensor,
    uv_grid: torch.Tensor,
    mask: torch.Tensor | None,
    printer: PrinterConfig,
    eot: Dust2GBufferEoT,
    rng: torch.Generator | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Composite like `composite_gbuffer_batch` and carry a `(B, 1, H, W)` patch mask through
    the same geometric EoT so region-constrained losses stay aligned with the frames."""
    batch = l_black.shape[0]
    device = patch_srgb.device

    patch_b = patch_srgb.expand(batch, -1, -1, -1)
    reflectance = apply_printer_model(patch_b, printer, rng, deterministic=eot.deterministic)

    black = l_black.to(device=device, dtype=torch.float32, non_blocking=True)
    irrad = e_irrad.to(device=device, dtype=torch.float32, non_blocking=True)
    grid = uv_grid.to(device=device, dtype=torch.float32, non_blocking=True)

    if not eot.deterministic:
        if eot.uv_shift_max > 0.0 or eot.uv_scale_jitter > 0.0:
            shift = (torch.rand((batch, 1, 1, 2), generator=rng) * 2.0 - 1.0) * eot.uv_shift_max
            scale = 1.0 + (torch.rand((batch, 1, 1, 2), generator=rng) * 2.0 - 1.0) * (
                eot.uv_scale_jitter
            )
            grid = (grid * scale.to(device) + shift.to(device)).clamp(-1.0, 1.0)

        i_lo, i_hi = eot.irrad_gain_range
        b_lo, b_hi = eot.bg_gain_range
        irrad_gain = i_lo + (i_hi - i_lo) * torch.rand((batch, 1, 1, 1), generator=rng)
        bg_gain = b_lo + (b_hi - b_lo) * torch.rand((batch, 1, 1, 1), generator=rng)
        color_gain = 1.0 + (torch.rand((batch, 3, 1, 1), generator=rng) * 2.0 - 1.0) * (
            eot.color_gain_jitter
        )
        black = black * bg_gain.to(device) * color_gain.to(device)
        irrad = irrad * irrad_gain.to(device) * color_gain.to(device)

    sampled = F.grid_sample(
        reflectance, grid, mode="bilinear", padding_mode="border", align_corners=False
    )
    radiance = (black + sampled * irrad).clamp_min(0.0)
    frames = cinema_aces_srgb(radiance)
    mask_dev = None if mask is None else mask.to(device=device, dtype=torch.float32)

    if eot.deterministic:
        return frames, mask_dev

    stacked = frames if mask_dev is None else torch.cat((frames, mask_dev), dim=1)
    if eot.hflip_prob > 0.0:
        flip_mask = torch.rand((batch,), generator=rng) < eot.hflip_prob
        if flip_mask.any():
            stacked = torch.where(
                flip_mask.view(batch, 1, 1, 1).to(device), torch.flip(stacked, dims=(3,)), stacked
            )
    stacked = _random_scale_jitter_batch(stacked, eot.scale_crop_range, eot.scale_out_range, rng)
    frames = stacked[:, :3]
    mask_dev = None if mask_dev is None else stacked[:, 3:]
    frames = _random_far_blur_batch(frames, eot.far_blur_sigma_max, rng)
    if eot.sensor_noise_std > 0.0:
        noise = torch.randn(frames.shape, generator=rng).to(device) * eot.sensor_noise_std
        frames = (frames + noise).clamp(0.0, 1.0)

    return frames, mask_dev
