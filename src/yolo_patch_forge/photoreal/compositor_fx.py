"""Photorealistic lighting, color harmonization, resolution matching, JPEG, and hardware FX."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from yolo_patch_forge.photoreal.config import CompositeConfig
from yolo_patch_forge.photoreal.drape_render import BakedDrape
from yolo_patch_forge.photoreal.photo_analysis import PhotoLightingStats, tensor_gaussian_blur
from yolo_patch_forge.sim3d.isp import _jpeg_roundtrip
from yolo_patch_forge.sim3d.physical_optics import jpeg_compress


def sample_uniform(
    shape: tuple[int, ...],
    low: float,
    high: float,
    rng: torch.Generator | None,
    device: torch.device,
) -> torch.Tensor:
    return (low + (high - low) * torch.rand(shape, generator=rng, dtype=torch.float32)).to(device)


def sample_uniform_scalar(low: float, high: float, rng: torch.Generator | None) -> float:
    """Draw one scalar on the generator's own device, so geometry never round-trips to GPU."""
    return low + (high - low) * float(torch.rand((), generator=rng, dtype=torch.float32))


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
    tensors = (drape.uv.permute(2, 0, 1), drape.alpha, drape.ao, drape.depth, drape.normals)
    packed = torch.cat(
        [t.to(device=device, dtype=torch.float32) for t in tensors] + [drape_lit], dim=0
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
    reflectance_1: torch.Tensor,
    uv_sample: torch.Tensor,
    active_mask: torch.Tensor,
    *,
    oversample: int = 1,
) -> torch.Tensor:
    """Band-limit the print to the photo's actual target pixel resolution before UV sampling."""
    area_px = float((active_mask > 0.1).sum().item())
    target_px = max(16, int(round(math.sqrt(max(area_px, 1.0))))) * oversample
    src = reflectance_1
    if target_px < src.shape[-1]:
        src = F.interpolate(src, size=(target_px, target_px), mode="area")
    return F.grid_sample(
        src, uv_sample, mode="bilinear", padding_mode="border", align_corners=False
    )


def sample_reflectance_sharp(
    reflectance_1: torch.Tensor, uv_sample: torch.Tensor, active_mask: torch.Tensor
) -> torch.Tensor:
    """Sample reflectance with 2x oversampled area mip-downsampling to avoid double-blur."""
    return sample_reflectance_at_scale(reflectance_1, uv_sample, active_mask, oversample=2)


def erode_and_feather_v5_alpha(
    quad_m: torch.Tensor,
    garment_m: torch.Tensor,
    limb_m: torch.Tensor,
    cfg: CompositeConfig,
    has_garment_mask: bool,
) -> torch.Tensor:
    """Clip strictly to eroded garment mask and quad with crisp 1.0-1.4 px anti-aliased edge."""
    if has_garment_mask and cfg.fni_seam_margin_px > 0.0:
        rad = max(1, int(round(cfg.fni_seam_margin_px)))
        g_eroded = -F.max_pool2d(-garment_m, kernel_size=2 * rad + 1, stride=1, padding=rad)
    else:
        g_eroded = garment_m

    feather = min(cfg.edge_feather_px, 0.85)
    if feather < 0.25:
        return (quad_m * g_eroded * (1.0 - limb_m)).clamp(0.0, 1.0)
    soft_quad = (tensor_gaussian_blur(quad_m, feather) * quad_m).clamp(0.0, 1.0)
    g_soft = (tensor_gaussian_blur(g_eroded, min(0.85, max(feather, 0.6))) * g_eroded).clamp(
        0.0, 1.0
    )
    return (soft_quad * g_soft * (1.0 - limb_m)).clamp(0.0, 1.0)


def v5_retexture_and_match(
    img_lin: torch.Tensor,
    print_albedo: torch.Tensor,
    shading_lin: torch.Tensor,
    w_ao: torch.Tensor,
    weave_hp: torch.Tensor | None,
    crease_vis_t: torch.Tensor | None,
    spec_t: torch.Tensor | None,
    lighting: PhotoLightingStats,
    mtf_sigma: float,
    cfg: CompositeConfig,
    rng: torch.Generator | None,
    *,
    shading_rgb: torch.Tensor | None = None,
    paper_white: torch.Tensor | None = None,
) -> torch.Tensor:
    """Apply linear-light fabric relighting or white-null-space DTG dyeing + MTF match."""
    flat = (1.0 - (shading_lin - 1.0).abs() * 2.5).clamp(0.0, 1.0)
    ao_mod = 1.0 - 0.15 * cfg.drape_shading_weight * flat * (1.0 - w_ao.clamp(0.2, 1.0))
    w_mod = 1.0 + cfg.fni_weave_strength * (weave_hp - 1.0) if weave_hp is not None else 1.0
    c_sc = cfg.fni_crease_occlusion_strength / 0.75
    c_vis = (
        (1.0 - c_sc * (1.0 - crease_vis_t)).clamp(0.15, 1.0) if crease_vis_t is not None else 1.0
    )
    light_rgb, exp_scale = lighting_gains(lighting, cfg, rng, img_lin)
    bf = float(lighting.black_floor)
    nom = img_lin.new_tensor(lighting.light_rgb).view(1, 3, 1, 1).clamp_min(0.1)
    jit = (
        1.0
        if cfg.deterministic
        else (light_rgb / nom) * (exp_scale / max(lighting.exposure_scale, 0.1))
    )
    spec_rgb: torch.Tensor | float = spec_t if spec_t is not None else 0.0

    if paper_white is not None:
        rho_norm = (print_albedo / paper_white.clamp_min(0.4)).clamp(0.0, 1.0)
        ink_raw = (1.0 - rho_norm.amin(dim=1, keepdim=True)).clamp(0.0, 1.0)
        ink_a: torch.Tensor | float = ((ink_raw + 1e-4).pow(0.85) - (1e-4**0.85)).clamp(0.0, 1.0)
        diff_orig = (img_lin - spec_rgb).clamp_min(0.0)
        mod = (1.0 - 0.25 * ink_a * (1.0 - c_vis)) * (1.0 - 0.20 * ink_a * (1.0 - w_mod))
        mod = mod * (1.0 + ink_a * (ao_mod - 1.0)) * (1.0 + ink_a * (jit - 1.0))
        out, irrad = (diff_orig * rho_norm * mod + spec_rgb).clamp(0.0, 1.0), None
    else:
        ink_a = 1.0
        base_sh = (
            shading_rgb * jit if shading_rgb is not None else light_rgb * exp_scale * shading_lin
        )
        irrad = (base_sh * ao_mod).clamp(0.02, 2.2)
        out = (print_albedo * irrad * w_mod * c_vis * (1.0 - bf) + bf + spec_rgb).clamp(0.0, 1.0)

    if cfg.match_blur or cfg.match_noise or cfg.color_spill_strength > 0.0:
        lum = 0.2126 * out[:, 0:1] + 0.7152 * out[:, 1:2] + 0.0722 * out[:, 2:3]
        sat_cap = min(max(0.86 + 0.22 * lighting.local_sat_mean, 0.88), 1.0)
        out = lum + (out - lum) * (1.0 - ink_a * (1.0 - sat_cap))
    if irrad is not None:
        ceil = (0.92 * irrad * (1.0 - bf) + bf + spec_rgb).clamp(0.0, 1.0)
        out = torch.minimum(out.clamp(0.0, 1.0), ceil)
    if cfg.match_blur and mtf_sigma > 0.42:
        sigma_extra = math.sqrt(max(mtf_sigma**2 - 0.35**2, 0.0))
        if sigma_extra >= 0.25:
            blurred = tensor_gaussian_blur(out, sigma_extra)
            out = blurred if isinstance(ink_a, float) else out * (1.0 - ink_a) + blurred * ink_a
    return out.clamp(0.0, 1.0)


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
        exp_scale *= sample_uniform_scalar(*cfg.exposure_jitter_range, rng)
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
    sat_cap = min(max(0.86 + 0.22 * lighting.local_sat_mean, 0.88), 1.0)
    harmonized = lum + (fg_lin - lum) * sat_cap
    lum_h = 0.2126 * harmonized[:, 0:1] + 0.7152 * harmonized[:, 1:2] + 0.0722 * harmonized[:, 2:3]
    ceil = float(lighting.white_ceiling)
    scale_ceil = (ceil / lum_h.clamp_min(1e-5)).clamp_max(1.0)

    return (harmonized * scale_ceil).clamp(0.0, ceil)


def camera_blur_sigma(lighting: PhotoLightingStats, img_h: int) -> float:
    """Camera PSF sigma in pixels, scaled by how far the frame exceeds the 640 px reference."""
    return lighting.blur_sigma * (1.0 + 0.30 * max(float(img_h) / 640.0 - 1.0, 0.0))


def blend_fg_bg(
    bg_lin: torch.Tensor,
    fg_lin: torch.Tensor,
    eff_alpha: torch.Tensor,
    lighting: PhotoLightingStats,
    cfg: CompositeConfig,
    spill_scale: float,
    *,
    psf_sigma: float | None = None,
) -> torch.Tensor:
    """Composite linear fg over bg with one calibrated camera-PSF blur of the print."""
    h = bg_lin.shape[2]
    fg_lin = harmonize_and_clamp_radiance(fg_lin, lighting, cfg)
    if cfg.color_spill_strength > 0.0:
        edge_band = (eff_alpha * (1.0 - eff_alpha) * 4.0).clamp(0.0, 1.0)
        spill_w = spill_scale * cfg.color_spill_strength * edge_band
        fg_lin = (
            fg_lin * (1.0 - spill_w)
            + tensor_gaussian_blur(bg_lin, max(2.0 * h / 640.0, 1.2)) * spill_w
        )
    matched_blur = psf_sigma if psf_sigma is not None else camera_blur_sigma(lighting, h)
    if cfg.match_blur and matched_blur >= 0.28:
        fg_lin = tensor_gaussian_blur(fg_lin, matched_blur)

    return (bg_lin * (1.0 - eff_alpha) + fg_lin * eff_alpha).clamp(0.0, 1.0)


def _jpeg_quality_draw(
    lighting: PhotoLightingStats,
    cfg: CompositeConfig,
    rng: torch.Generator | None,
) -> float | None:
    """Quality for the 4:2:0 stage, or `None` when this frame skips JPEG entirely."""
    if not (cfg.match_blur and cfg.match_noise):
        return None
    quality = float(lighting.jpeg_quality)
    if cfg.deterministic:
        return quality
    if cfg.jpeg_prob <= 0.0 or sample_uniform_scalar(0.0, 1.0, rng) >= cfg.jpeg_prob:
        return None
    delta = int(torch.randint(-4, 4, (), generator=rng).item())

    return float(max(68, min(95, int(quality) + delta)))


def _jpeg_match(patched: torch.Tensor, quality: float) -> torch.Tensor:
    """Apply 4:2:0 JPEG with straight-through gradients, on the frame's own device.

    CUDA frames run the batched DCT, so a training step never copies a frame to the host for a
    PIL encode/decode and back. CPU frames keep the PIL round trip, which is faster there and
    leaves the deterministic audit renders byte-identical to the previous ones.
    """
    if patched.device.type != "cuda":
        return _jpeg_roundtrip(patched, int(round(quality)))

    q = patched.new_full((patched.shape[0],), float(quality))

    return jpeg_compress(patched, q).clamp(0.0, 1.0)


def _camera_grain(
    shape: tuple[int, int, int, int],
    dtype: torch.dtype,
    generator: torch.Generator | None,
) -> torch.Tensor:
    """Luminance-dominant sensor grain with a weaker, softened chroma component."""
    batch, _, h, w = shape
    lum = torch.randn((batch, 1, h, w), generator=generator, dtype=dtype)
    chroma = torch.randn((batch, 3, h, w), generator=generator, dtype=dtype)
    chroma = F.avg_pool2d(chroma - chroma.mean(dim=1, keepdim=True), 3, stride=1, padding=1)

    return 0.80 * lum + 0.34 * chroma


def apply_camera_matching(
    comp_srgb: torch.Tensor,
    eff_alpha: torch.Tensor,
    lighting: PhotoLightingStats,
    cfg: CompositeConfig,
    rng: torch.Generator | None,
    region_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Match sensor noise and photo JPEG quality in both training and deterministic bench.

    Training draws the JPEG stage with probability `cfg.jpeg_prob`, which is both more faithful
    to the sensor pipeline and cheaper than running it on every frame. The deterministic bench
    always applies it, because the frozen renders were measured that way.
    """
    patched = comp_srgb
    if cfg.match_noise and lighting.noise_std > 0.001:
        local_rng = torch.Generator(device="cpu").manual_seed(1337) if cfg.deterministic else rng
        grain = _camera_grain(patched.shape, patched.dtype, local_rng).to(patched.device)
        patched = (patched + grain * lighting.noise_std * eff_alpha).clamp(0.0, 1.0)

    quality = _jpeg_quality_draw(lighting, cfg, rng)
    if quality is not None:
        jpeg = _jpeg_match(patched, quality)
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
        ry0 = max(0, int(math.floor(y_rail - 2.5 * rad)))
        ry1 = min(h, int(math.ceil(y_rail + 4.0 * rad)))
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
        r_col = (metal * cyl).clamp(0.0, 1.0) * rail_a
        out[:, :, ry0:ry1, rx0:rx1] = (
            out[:, :, ry0:ry1, rx0:rx1] * (1.0 - sh_a) * (1.0 - rail_a) + r_col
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
        dx_s, dy_s = xs - (px - 0.7 * lx * rad), ys - (py + max(-ly, 0.35) * 0.7 * rad)
        sdist = torch.sqrt(dx_s * dx_s + dy_s * dy_s + 1e-6)
        sh_a = (1.0 - sdist / (1.8 * rad)).clamp(0.0, 1.0) * 0.52
        if vis is not None:
            v_sl = vis[:, :, ry0:ry1, rx0:rx1]
            pin_a, sh_a = pin_a * v_sl, sh_a * v_sl
        pin_col = (metal * 0.85 + spec * 0.45 * light_rgb * exp_scale).clamp(0.0, 1.0) * pin_a
        out[:, :, ry0:ry1, rx0:rx1] = (
            out[:, :, ry0:ry1, rx0:rx1] * (1.0 - sh_a) * (1.0 - pin_a) + pin_col
        )

    return out
