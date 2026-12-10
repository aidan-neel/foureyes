"""Photorealistic lighting, color harmonization, resolution matching, JPEG, and hardware FX."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from yolo_patch_forge.photoreal.config import CompositeConfig
from yolo_patch_forge.photoreal.drape_render import BakedDrape
from yolo_patch_forge.photoreal.photo_analysis import PhotoLightingStats, tensor_gaussian_blur
from yolo_patch_forge.sim3d.isp import _jpeg_roundtrip


def sample_uniform(
    shape: tuple[int, ...],
    low: float,
    high: float,
    rng: torch.Generator | None,
    device: torch.device,
) -> torch.Tensor:
    return (low + (high - low) * torch.rand(shape, generator=rng, dtype=torch.float32)).to(device)


def blend_drape_lighting(
    drape: BakedDrape, light_dir_xy: tuple[float, float], device: torch.device
) -> torch.Tensor:
    """Blend pre-rendered studio shading passes to match the photo's dominant light direction."""
    lx, ly = light_dir_xy
    weights = {
        "soft_front": 0.55,
        "left_key": 0.90 * max(-lx, 0.0),
        "right_key": 0.90 * max(lx, 0.0),
        "top_diffuse": 0.65 * max(-ly, 0.0),
    }
    total, accum = 0.0, None
    for name, w in weights.items():
        if name in drape.shading and w > 1e-4:
            term = drape.shading[name].to(device=device, dtype=torch.float32) * w
            accum = term if accum is None else (accum + term)
            total += w
    if accum is None or total <= 1e-6:
        return next(iter(drape.shading.values())).to(device=device, dtype=torch.float32)

    return accum / total


def relight_normals_boost(
    normals_chw: torch.Tensor, light_dir_xy: tuple[float, float]
) -> torch.Tensor:
    """Subtle Lambertian directional shading modulation from camera-space cloth normals."""
    lx, ly = light_dir_xy
    lz = 0.72
    norm = math.sqrt(lx * lx + ly * ly + lz * lz)
    l_vec = normals_chw.new_tensor([lx / norm, -ly / norm, lz / norm]).view(1, 3, 1, 1)
    ndotl = (normals_chw * l_vec).sum(dim=1, keepdim=True).clamp(0.20, 1.15)

    return (ndotl / max(lz / norm, 0.3)).clamp(0.45, 1.35)


def shift_2d(tensor: torch.Tensor, dx: int, dy: int) -> torch.Tensor:
    """Shift `(B, C, H, W)` tensor by `(dx, dy)` pixels with zero padding."""
    if dx == 0 and dy == 0:
        return tensor
    _, _, h, w = tensor.shape
    padded = F.pad(tensor, (max(dx, 0), max(-dx, 0), max(dy, 0), max(-dy, 0)), value=0.0)

    return padded[:, :, max(-dy, 0) : max(-dy, 0) + h, max(-dx, 0) : max(-dx, 0) + w]


def warp_drape(
    drape: BakedDrape, grid: torch.Tensor, light_dir_xy: tuple[float, float], device: torch.device
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Warp drape UV, alpha, AO, depth, normals, and blended lighting onto `grid`."""
    drape_lit = blend_drape_lighting(drape, light_dir_xy, device)
    packed = torch.cat(
        (
            drape.uv.to(device=device, dtype=torch.float32).permute(2, 0, 1),
            drape.alpha.to(device=device, dtype=torch.float32),
            drape.ao.to(device=device, dtype=torch.float32),
            drape.depth.to(device=device, dtype=torch.float32),
            drape.normals.to(device=device, dtype=torch.float32),
            drape_lit,
        ),
        dim=0,
    ).unsqueeze(0)
    w = F.grid_sample(packed, grid, mode="bilinear", padding_mode="zeros", align_corners=False)

    return (
        w[:, 0:2].permute(0, 2, 3, 1),
        w[:, 2:3].clamp(0.0, 1.0),
        w[:, 3:4].clamp(0.10, 1.0),
        w[:, 4:5].clamp(0.0, 1.0),
        w[:, 5:8],
        w[:, 8:11].clamp(0.05, 2.5),
    )


def sample_reflectance_at_scale(
    reflectance_1: torch.Tensor, uv_sample: torch.Tensor, active_mask: torch.Tensor
) -> torch.Tensor:
    """Band-limit the print to the photo's actual target pixel resolution before UV sampling."""
    area_px = float((active_mask > 0.1).sum().item())
    target_px = max(16, int(round(math.sqrt(max(area_px, 1.0)))))
    src = reflectance_1
    if target_px < src.shape[-1]:
        src = F.interpolate(src, size=(target_px, target_px), mode="area")

    return F.grid_sample(
        src, uv_sample, mode="bilinear", padding_mode="border", align_corners=False
    )


def lighting_gains(
    lighting: PhotoLightingStats,
    cfg: CompositeConfig,
    rng: torch.Generator | None,
    ref: torch.Tensor,
    exp_div: float = 1.0,
) -> tuple[torch.Tensor, float]:
    light_rgb = ref.new_tensor(lighting.light_rgb).view(1, 3, 1, 1)
    exp_scale = lighting.exposure_scale / exp_div
    if not cfg.deterministic:
        exp_scale *= float(sample_uniform((), *cfg.exposure_jitter_range, rng, ref.device).item())
        light_rgb = light_rgb * sample_uniform(
            (1, 3, 1, 1), 1.0 - cfg.color_jitter, 1.0 + cfg.color_jitter, rng, ref.device
        )

    return light_rgb, exp_scale


def harmonize_and_clamp_radiance(
    fg_lin: torch.Tensor, lighting: PhotoLightingStats, cfg: CompositeConfig
) -> torch.Tensor:
    """Compress print saturation into local gamut and enforce the illuminated white-ink ceiling."""
    if not (cfg.match_blur or cfg.match_noise or cfg.color_spill_strength > 0.0):
        return fg_lin.clamp(0.0, 1.0)
    lum = 0.2126 * fg_lin[:, 0:1] + 0.7152 * fg_lin[:, 1:2] + 0.0722 * fg_lin[:, 2:3]
    sat_cap = min(max(0.55 + 0.75 * lighting.local_sat_mean, 0.58), 0.96)
    harmonized = lum + (fg_lin - lum) * sat_cap
    lum_h = 0.2126 * harmonized[:, 0:1] + 0.7152 * harmonized[:, 1:2] + 0.0722 * harmonized[:, 2:3]
    ceil = float(lighting.white_ceiling)
    scale_ceil = (ceil / lum_h.clamp_min(1e-5)).clamp_max(1.0)

    return (harmonized * scale_ceil).clamp(0.0, ceil)


def blend_fg_bg(
    bg_lin: torch.Tensor,
    fg_lin: torch.Tensor,
    eff_alpha: torch.Tensor,
    lighting: PhotoLightingStats,
    cfg: CompositeConfig,
    spill_scale: float,
) -> torch.Tensor:
    h = bg_lin.shape[2]
    fg_lin = harmonize_and_clamp_radiance(fg_lin, lighting, cfg)
    if cfg.color_spill_strength > 0.0:
        edge_band = (eff_alpha * (1.0 - eff_alpha) * 4.0).clamp(0.0, 1.0)
        spill_w = spill_scale * cfg.color_spill_strength * edge_band
        fg_lin = (
            fg_lin * (1.0 - spill_w)
            + tensor_gaussian_blur(bg_lin, max(2.0 * h / 640.0, 1.2)) * spill_w
        )
    matched_blur = lighting.blur_sigma * (1.0 + 0.30 * max(float(h) / 640.0 - 1.0, 0.0))
    if cfg.match_blur and matched_blur >= 0.28:
        fg_lin = tensor_gaussian_blur(fg_lin, matched_blur)

    return (bg_lin * (1.0 - eff_alpha) + fg_lin * eff_alpha).clamp(0.0, 1.0)


def apply_camera_matching(
    comp_srgb: torch.Tensor,
    eff_alpha: torch.Tensor,
    lighting: PhotoLightingStats,
    cfg: CompositeConfig,
    rng: torch.Generator | None,
    region_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Match sensor noise and photo JPEG quality in both training and deterministic bench."""
    patched = comp_srgb
    if cfg.match_noise and lighting.noise_std > 0.001:
        local_rng = torch.Generator(device="cpu").manual_seed(1337) if cfg.deterministic else rng
        noise = torch.randn(patched.shape, generator=local_rng, dtype=patched.dtype).to(
            patched.device
        )
        patched = (patched + noise * lighting.noise_std * eff_alpha).clamp(0.0, 1.0)

    if cfg.match_blur and cfg.match_noise:
        q = int(lighting.jpeg_quality)
        if not cfg.deterministic and cfg.jpeg_prob > 0.0:
            delta = int(torch.randint(-4, 4, (), generator=rng).item())
            q = max(68, min(95, q + delta))
        jpeg = _jpeg_roundtrip(patched, q)
        if region_mask is not None:
            active = F.max_pool2d((region_mask > 0.01).float(), kernel_size=17, stride=1, padding=8)
            patched = patched * (1.0 - active) + jpeg * active
        else:
            patched = jpeg

    return patched.clamp(0.0, 1.0)


def finalize_batch(
    out_frames: list[torch.Tensor],
    out_masks: list[torch.Tensor],
    cfg: CompositeConfig,
    rng: torch.Generator | None,
    device: torch.device,
    placed_boxes: list[tuple[float, float, float, float]] | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    frames, masks = torch.cat(out_frames, dim=0), torch.cat(out_masks, dim=0)
    if not cfg.deterministic and cfg.hflip_prob > 0.0:
        batch, _, _, w = frames.shape
        flip = torch.rand((batch,), generator=rng) < cfg.hflip_prob
        if flip.any():
            fmask = flip.view(batch, 1, 1, 1).to(device)
            frames = torch.where(fmask, torch.flip(frames, dims=(3,)), frames)
            masks = torch.where(fmask, torch.flip(masks, dims=(3,)), masks)
            if placed_boxes is not None:
                for idx in range(batch):
                    if bool(flip[idx].item()):
                        bx1, by1, bx2, by2 = placed_boxes[idx]
                        placed_boxes[idx] = (float(w) - bx2, by1, float(w) - bx1, by2)

    return frames.clamp(0.0, 1.0), masks


def _smoothstep(t: torch.Tensor) -> torch.Tensor:
    return t * t * (3.0 - 2.0 * t)


def garment_seam_envelope(w_uv: torch.Tensor) -> torch.Tensor:
    """Build a smooth collar-curved, seam-feathered alpha envelope in drape UV space."""
    u, v = w_uv[..., 0].clamp(0.0, 1.0), w_uv[..., 1].clamp(0.0, 1.0)
    collar_y = 0.070 * torch.exp(-((u - 0.5) / 0.18).pow(2))
    top_t = _smoothstep(((v - collar_y) / 0.08).clamp(0.0, 1.0))
    side_t = _smoothstep((torch.minimum(u, 1.0 - u) / 0.06).clamp(0.0, 1.0))
    bot_t = _smoothstep(((1.0 - v) / 0.06).clamp(0.0, 1.0))

    return (top_t * side_t * bot_t).unsqueeze(1)


def _detect_pin_peaks(
    w_alpha_hw: torch.Tensor, box: tuple[float, float, float, float], n_pins: int
) -> list[tuple[float, float]]:
    h, w = w_alpha_hw.shape
    x1, y1, x2, y2 = box
    bw, bh = max(x2 - x1, 4.0), max(y2 - y1, 4.0)
    sectors = (
        ((0.0, 0.36), (0.64, 1.0)) if n_pins == 2 else ((0.0, 0.28), (0.36, 0.64), (0.72, 1.0))
    )
    iy0, iy1 = max(0, int(math.floor(y1))), min(h, int(math.ceil(y1 + 0.28 * bh)))
    peaks: list[tuple[float, float]] = []
    for f0, f1 in sectors:
        ix0, ix1 = max(0, int(math.floor(x1 + f0 * bw))), min(w, int(math.ceil(x1 + f1 * bw)))
        nz = (
            (w_alpha_hw[iy0:iy1, ix0:ix1] > 0.35).nonzero(as_tuple=False)
            if (iy1 > iy0 and ix1 > ix0)
            else None
        )
        if nz is None or nz.numel() == 0:
            peaks.append((x1 + 0.5 * (f0 + f1) * bw, y1 + 0.03 * bh))
        else:
            top_y = int(nz[:, 0].min().item())
            top_xs = nz[nz[:, 0] <= top_y + 2, 1].float()
            peaks.append((float(ix0) + float(top_xs.mean().item()) + 0.5, float(iy0 + top_y) + 1.5))

    return peaks


def render_mounting_hardware(
    comp_lin: torch.Tensor,
    w_alpha: torch.Tensor,
    box: tuple[float, float, float, float],
    kind: str,
    light_rgb: torch.Tensor,
    light_dir_xy: tuple[float, float],
    exp_scale: float,
    vis: torch.Tensor | None,
) -> torch.Tensor:
    """Composite realistic corner grommets/pins or top rail onto the mounted FPI banner."""
    if kind not in ("hanging_pins_2", "hanging_pins_3", "rail_drape"):
        return comp_lin
    out, (_, _, h, w) = comp_lin.clone(), comp_lin.shape
    x1, y1, x2, y2 = box
    bw, bh = max(x2 - x1, 4.0), max(y2 - y1, 4.0)
    box_side, (lx, ly) = max(bw, bh), light_dir_xy
    metal = (
        light_rgb.new_tensor([0.24, 0.23, 0.22]).view(1, 3, 1, 1) * light_rgb * exp_scale
    ).clamp(0.04, 0.90)

    if kind == "rail_drape":
        rad, y_rail = min(max(0.012 * box_side, 1.5), 4.2), y1 + 0.015 * bh
        rx0, rx1 = max(0, int(math.floor(x1 - 0.05 * bw))), min(w, int(math.ceil(x2 + 0.05 * bw)))
        ry0, ry1 = (
            max(0, int(math.floor(y_rail - 2.5 * rad))),
            min(h, int(math.ceil(y_rail + 4.0 * rad))),
        )
        if rx1 <= rx0 or ry1 <= ry0:
            return out
        ys = torch.arange(ry0, ry1, device=out.device, dtype=torch.float32).view(1, 1, -1, 1) + 0.5
        dy = (ys - y_rail) / rad
        rail_a = (1.0 - (dy.abs() - 0.65) / 0.55).clamp(0.0, 1.0)
        cyl = (0.55 + 0.45 * torch.clamp(1.0 - dy * dy, 0.0, 1.0) - 0.25 * dy).clamp(0.20, 1.35)
        sh_a = (1.0 - ((ys - (y_rail + 1.4 * rad)) / (1.8 * rad)).abs()).clamp(0.0, 1.0) * 0.45
        if vis is not None:
            v_sl = vis[:, :, ry0:ry1, rx0:rx1]
            rail_a, sh_a = rail_a * v_sl, sh_a * v_sl
        out[:, :, ry0:ry1, rx0:rx1] = (
            out[:, :, ry0:ry1, rx0:rx1] * (1.0 - sh_a) * (1.0 - rail_a)
            + (metal * cyl).clamp(0.0, 1.0) * rail_a
        )
        return out

    rad = min(max(0.015 * box_side, 1.8), 5.2)
    for px, py in _detect_pin_peaks(w_alpha[0, 0], box, 2 if kind == "hanging_pins_2" else 3):
        pad = int(math.ceil(rad * 3.0))
        rx0, rx1 = max(0, int(round(px)) - pad), min(w, int(round(px)) + pad + 1)
        ry0, ry1 = max(0, int(round(py)) - pad), min(h, int(round(py)) + pad + 1)
        if rx1 <= rx0 or ry1 <= ry0:
            continue
        xs = torch.arange(rx0, rx1, device=out.device, dtype=torch.float32).view(1, 1, 1, -1) + 0.5
        ys = torch.arange(ry0, ry1, device=out.device, dtype=torch.float32).view(1, 1, -1, 1) + 0.5
        dist = torch.sqrt((xs - px).pow(2) + (ys - py).pow(2) + 1e-6)
        pin_a = (1.0 - (dist - 0.72 * rad) / 0.55).clamp(0.0, 1.0)
        spec = torch.exp(
            -((xs - (px + 0.32 * lx * rad)).pow(2) + (ys - (py + 0.32 * ly * rad)).pow(2))
            / max(0.35 * rad * rad, 0.5)
        )
        sdist = torch.sqrt(
            (xs - (px - 0.7 * lx * rad)).pow(2)
            + (ys - (py + max(-ly, 0.35) * 0.7 * rad)).pow(2)
            + 1e-6
        )
        sh_a = (1.0 - sdist / (1.8 * rad)).clamp(0.0, 1.0) * 0.52
        if vis is not None:
            v_sl = vis[:, :, ry0:ry1, rx0:rx1]
            pin_a, sh_a = pin_a * v_sl, sh_a * v_sl
        pin_col = (metal * 0.85 + spec * 0.45 * light_rgb * exp_scale).clamp(0.0, 1.0)
        out[:, :, ry0:ry1, rx0:rx1] = (
            out[:, :, ry0:ry1, rx0:rx1] * (1.0 - sh_a) * (1.0 - pin_a) + pin_col * pin_a
        )

    return out
