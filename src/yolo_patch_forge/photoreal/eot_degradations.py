"""Differentiable multi-axis physical EoT degradations for photoreal training."""

from __future__ import annotations

import math

import torch

from yolo_patch_forge.photoreal.config import EotConfig
from yolo_patch_forge.sim3d.isp import linear_to_srgb, luminance, srgb_to_linear
from yolo_patch_forge.sim3d.physical_optics import defocus_motion_blur, kelvin_gains

_EPS = 1e-4


def _uniform(
    shape: tuple[int, ...], low: float, high: float, rng: torch.Generator | None
) -> torch.Tensor:
    return low + (high - low) * torch.rand(shape, generator=rng)


def _mask_boxes(masks: torch.Tensor) -> tuple[torch.Tensor, ...]:
    batch, _, height, width = masks.shape
    device = masks.device
    occupied = masks[:, 0] > 0.5
    cols, rows = occupied.any(dim=2), occupied.any(dim=1)
    present = cols.any(dim=1) & rows.any(dim=1)
    zeros = torch.zeros(batch, device=device)
    full_w = torch.full((batch,), float(width), device=device)
    full_h = torch.full((batch,), float(height), device=device)
    x0 = torch.where(present, cols.float().argmax(dim=1).float(), zeros)
    x1 = torch.where(present, (width - cols.flip(1).float().argmax(dim=1)).float(), full_w)
    y0 = torch.where(present, rows.float().argmax(dim=1).float(), zeros)
    y1 = torch.where(present, (height - rows.flip(1).float().argmax(dim=1)).float(), full_h)

    return x0, y0, x1, y1


def _rect_cut_mask(
    batch: int,
    height: int,
    width: int,
    boxes: tuple[torch.Tensor, ...],
    holes: int,
    min_frac: float,
    max_frac: float,
    active: torch.Tensor,
    rng: torch.Generator | None,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    x0, y0, x1, y1 = boxes
    box_w, box_h = (x1 - x0).clamp_min(1.0), (y1 - y0).clamp_min(1.0)
    xs = (torch.arange(width, device=device, dtype=dtype) + 0.5).view(1, 1, 1, width)
    ys = (torch.arange(height, device=device, dtype=dtype) + 0.5).view(1, 1, height, 1)
    n_holes = torch.randint(1, holes + 1, (batch,), generator=rng).to(device)
    cut = torch.zeros((batch, 1, height, width), device=device, dtype=dtype)
    for hole in range(holes):
        frac_w = _uniform((batch,), min_frac, max_frac, rng).to(device=device, dtype=dtype)
        frac_h = _uniform((batch,), min_frac, max_frac, rng).to(device=device, dtype=dtype)
        rect_w, rect_h = (box_w * frac_w).clamp_min(1.0), (box_h * frac_h).clamp_min(1.0)
        draw_x = _uniform((batch,), 0.0, 1.0, rng).to(device=device, dtype=dtype)
        draw_y = _uniform((batch,), 0.0, 1.0, rng).to(device=device, dtype=dtype)
        rx0 = x0 + draw_x * (box_w - rect_w).clamp_min(0.0)
        ry0 = y0 + draw_y * (box_h - rect_h).clamp_min(0.0)
        shape_b = (batch, 1, 1, 1)
        inside_x = (xs >= rx0.view(shape_b)) & (xs <= (rx0 + rect_w).view(shape_b))
        inside_y = (ys >= ry0.view(shape_b)) & (ys <= (ry0 + rect_h).view(shape_b))
        enabled = (n_holes > hole).to(dtype).view(shape_b)
        cut = torch.maximum(cut, (inside_x & inside_y).to(dtype) * enabled)

    return cut * active.to(device=device, dtype=dtype).view(batch, 1, 1, 1)


def apply_mask_cutout_eot(
    frames: torch.Tensor,
    masks: torch.Tensor,
    clean: torch.Tensor | None,
    prob: float,
    holes: int = 2,
    min_frac: float = 0.08,
    max_frac: float = 0.22,
    rng: torch.Generator | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-sample T-SEA patch dropout inside each mask's bounding box."""
    if prob <= 0.0 or holes < 1:
        return frames, masks
    batch, _, height, width = frames.shape
    active = torch.rand((batch,), generator=rng) < prob
    if not bool(active.any()):
        return frames, masks
    cut = _rect_cut_mask(
        batch,
        height,
        width,
        _mask_boxes(masks),
        holes,
        min_frac,
        max_frac,
        active,
        rng,
        frames.device,
        frames.dtype,
    )
    if clean is not None:
        fill = clean.to(device=frames.device, dtype=frames.dtype)
    else:
        fill = frames.detach().mean(dim=(2, 3), keepdim=True)

    return frames * (1.0 - cut) + fill * cut, masks * (1.0 - cut)


def _sample_blur_params(
    batch: int,
    prob: float,
    max_sigma: float,
    max_motion_len: float,
    rng: torch.Generator | None,
) -> tuple[torch.Tensor, ...]:
    active = (torch.rand((batch,), generator=rng) < prob).to(torch.float32)
    if max_sigma > 0.0:
        sigma = _uniform((batch,), 0.0, max_sigma, rng) * active
    else:
        sigma = torch.zeros(batch)
    motion_on = (torch.rand((batch,), generator=rng) < 0.5).to(torch.float32)
    if max_motion_len > 2.0:
        motion_len = _uniform((batch,), 2.0, max_motion_len, rng) * motion_on * active
    else:
        motion_len = torch.zeros(batch)
    angle = _uniform((batch,), 0.0, math.pi, rng)

    return sigma, motion_len, angle


def _apply_blur_params(frames: torch.Tensor, params: tuple[torch.Tensor, ...]) -> torch.Tensor:
    sigma, motion_len, angle = (p.to(device=frames.device, dtype=torch.float32) for p in params)
    idx = ((sigma > 0.0) | (motion_len > 0.0)).nonzero().squeeze(1)
    if idx.numel() == 0:
        return frames
    sub = frames[idx].to(torch.float32)
    blurred = defocus_motion_blur(sub, sigma[idx], motion_len[idx], angle[idx]).clamp(0.0, 1.0)
    out = frames.index_copy(0, idx, blurred.to(frames.dtype))

    return out


def apply_blur_eot(
    frames: torch.Tensor,
    prob: float,
    max_sigma: float,
    max_motion_len: float,
    rng: torch.Generator | None = None,
) -> torch.Tensor:
    """Per-sample random defocus and linear motion blur via one FFT filter."""
    if prob <= 0.0 or (max_sigma <= 0.0 and max_motion_len <= 0.0):
        return frames

    return _apply_blur_params(
        frames, _sample_blur_params(frames.shape[0], prob, max_sigma, max_motion_len, rng)
    )


def _sample_discolor_params(
    batch: int,
    prob: float,
    rng: torch.Generator | None,
    kelvin_range: tuple[float, float] = (2600.0, 8500.0),
    exposure_range: tuple[float, float] = (0.55, 1.50),
    sat_range: tuple[float, float] = (0.45, 1.25),
    contrast_range: tuple[float, float] = (0.65, 1.30),
    gamma_range: tuple[float, float] = (0.78, 1.28),
    glare_max: float = 0.12,
) -> tuple[torch.Tensor, ...]:
    active = torch.rand((batch,), generator=rng) < prob

    return (
        active,
        _uniform((batch,), *kelvin_range, rng),
        _uniform((batch,), *exposure_range, rng),
        _uniform((batch,), *sat_range, rng),
        _uniform((batch,), *contrast_range, rng),
        _uniform((batch,), *gamma_range, rng),
        _uniform((batch,), 0.0, glare_max, rng),
    )


def _apply_discolor_params(frames: torch.Tensor, params: tuple[torch.Tensor, ...]) -> torch.Tensor:
    active, *values = params
    idx_cpu = active.nonzero().squeeze(1)
    if idx_cpu.numel() == 0:
        return frames
    kelvin, exposure, sat, contrast, gamma, glare = (
        value[idx_cpu].to(device=frames.device, dtype=torch.float32) for value in values
    )
    idx = idx_cpu.to(frames.device)
    sub = frames[idx].to(torch.float32).clamp(0.0, 1.0)
    gains = kelvin_gains(kelvin)
    luma_weights = gains.new_tensor((0.2126, 0.7152, 0.0722))
    gains = gains / (gains * luma_weights).sum(dim=-1, keepdim=True).clamp_min(_EPS)
    lin = srgb_to_linear(sub) * gains.view(-1, 3, 1, 1) * exposure.view(-1, 1, 1, 1)
    mean_level = luminance(lin).mean(dim=(2, 3), keepdim=True)
    lin = lin + glare.view(-1, 1, 1, 1) * mean_level
    srgb = linear_to_srgb(lin)
    luma = luminance(srgb)
    srgb = luma + (srgb - luma) * sat.view(-1, 1, 1, 1)
    srgb = (srgb - 0.5) * contrast.view(-1, 1, 1, 1) + 0.5
    srgb = srgb.clamp_min(_EPS).pow(gamma.view(-1, 1, 1, 1)).clamp(0.0, 1.0)
    out = frames.index_copy(0, idx, srgb.to(frames.dtype))

    return out


def apply_discolor_eot(
    frames: torch.Tensor,
    prob: float,
    kelvin_range: tuple[float, float] = (2600.0, 8500.0),
    exposure_range: tuple[float, float] = (0.55, 1.50),
    sat_range: tuple[float, float] = (0.45, 1.25),
    contrast_range: tuple[float, float] = (0.65, 1.30),
    gamma_range: tuple[float, float] = (0.78, 1.28),
    glare_max: float = 0.12,
    rng: torch.Generator | None = None,
) -> torch.Tensor:
    """Per-sample white balance, exposure, glare, saturation, contrast, and gamma shifts."""
    if prob <= 0.0:
        return frames
    params = _sample_discolor_params(
        frames.shape[0],
        prob,
        rng,
        kelvin_range,
        exposure_range,
        sat_range,
        contrast_range,
        gamma_range,
        glare_max,
    )

    return _apply_discolor_params(frames, params)


def _sample_shadow_params(
    batch: int,
    prob: float,
    strength_range: tuple[float, float],
    rng: torch.Generator | None,
    masks: torch.Tensor | None = None,
) -> tuple[torch.Tensor, ...]:
    active = (torch.rand((batch,), generator=rng) < prob).to(torch.float32)
    angle = _uniform((batch,), 0.0, math.pi, rng)
    offset = _uniform((batch,), -0.7, 0.7, rng)
    if masks is not None:
        device = masks.device
        height, width = masks.shape[-2:]
        weights = masks[:, 0].to(torch.float32)
        total = weights.sum(dim=(1, 2)).clamp_min(1e-6)
        xs = torch.linspace(-1.0, 1.0, width, device=device)
        ys = torch.linspace(-1.0, 1.0, height, device=device)
        cx = (weights.sum(dim=1) * xs).sum(dim=1) / total
        cy = (weights.sum(dim=2) * ys).sum(dim=1) / total
        angle_d = angle.to(device=device)
        projected = cx * angle_d.cos() + cy * angle_d.sin()
        jitter = _uniform((batch,), -0.25, 0.25, rng).to(device=device)
        offset = projected + jitter
    width = _uniform((batch,), 0.14, 0.42, rng)
    edge = _uniform((batch,), 0.04, 0.16, rng)
    lo, hi = strength_range
    strength = _uniform((batch,), lo, hi, rng) * active

    return angle, offset, width, edge, strength


def _apply_shadow_params(frames: torch.Tensor, params: tuple[torch.Tensor, ...]) -> torch.Tensor:
    angle, offset, width, edge, strength = (
        p.to(device=frames.device, dtype=frames.dtype) for p in params
    )
    height, width_px = frames.shape[-2:]
    xs = torch.linspace(-1.0, 1.0, width_px, device=frames.device, dtype=frames.dtype)
    ys = torch.linspace(-1.0, 1.0, height, device=frames.device, dtype=frames.dtype)
    angle_v = angle.view(-1, 1, 1, 1)
    coord = (
        xs.view(1, 1, 1, width_px) * angle_v.cos()
        + ys.view(1, 1, height, 1) * angle_v.sin()
        - offset.view(-1, 1, 1, 1)
    )
    half = 0.5 * width.view(-1, 1, 1, 1)
    edge_v = edge.view(-1, 1, 1, 1).clamp_min(0.02)
    band = torch.sigmoid((coord + half) / edge_v) * torch.sigmoid((half - coord) / edge_v)
    factor = 1.0 - strength.view(-1, 1, 1, 1) * band

    return (frames * factor).clamp(0.0, 1.0)


def apply_shadow_band_eot(
    frames: torch.Tensor,
    masks: torch.Tensor,
    prob: float,
    strength_range: tuple[float, float] = (0.30, 0.65),
    rng: torch.Generator | None = None,
) -> torch.Tensor:
    """Darken each active frame with a smooth rotated cast-shadow band near its patch."""
    if prob <= 0.0:
        return frames
    params = _sample_shadow_params(frames.shape[0], prob, strength_range, rng, masks=masks)

    return _apply_shadow_params(frames, params)


def clean_anchor_count(batch: int, frac: float) -> int:
    """How many leading samples stay untouched by EoT layers for `clean_anchor_frac`."""
    if frac <= 0.0 or batch <= 1:
        return 0

    return min(batch - 1, max(1, int(round(batch * frac))))


def _apply_all_eot_layers(
    frames: torch.Tensor,
    masks: torch.Tensor,
    clean: torch.Tensor | None,
    cfg: EotConfig,
    rng: torch.Generator | None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, bool]:
    dirty = False
    if cfg.shadow_eot_prob > 0.0:
        shadow = _sample_shadow_params(
            frames.shape[0], cfg.shadow_eot_prob, (0.30, 0.65), rng, masks=masks
        )
        frames = _apply_shadow_params(frames, shadow)
        if clean is not None:
            clean = _apply_shadow_params(clean, shadow)
        dirty = True
    if cfg.patch_cutout_prob > 0.0:
        frames, masks = apply_mask_cutout_eot(frames, masks, clean, cfg.patch_cutout_prob, rng=rng)
    if cfg.blur_eot_prob > 0.0:
        blur = _sample_blur_params(
            frames.shape[0],
            cfg.blur_eot_prob,
            cfg.blur_eot_max_sigma,
            cfg.blur_eot_max_motion_len,
            rng,
        )
        frames = _apply_blur_params(frames, blur)
        if clean is not None:
            clean = _apply_blur_params(clean, blur)
        dirty = True
    if cfg.discolor_eot_prob > 0.0:
        discolor = _sample_discolor_params(frames.shape[0], cfg.discolor_eot_prob, rng)
        frames = _apply_discolor_params(frames, discolor)
        if clean is not None:
            clean = _apply_discolor_params(clean, discolor)
        dirty = True

    return frames, masks, clean, dirty


def apply_training_eot_layers(
    frames: torch.Tensor,
    masks: torch.Tensor,
    clean: torch.Tensor | None,
    cfg: EotConfig,
    rng: torch.Generator | None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, bool]:
    """Apply the configured degradations in physical order; clean tracks frame-level ones."""
    n_clean = clean_anchor_count(frames.shape[0], cfg.clean_anchor_frac)
    if n_clean <= 0:
        return _apply_all_eot_layers(frames, masks, clean, cfg, rng)
    tail_clean = None if clean is None else clean[n_clean:]
    out_frames, out_masks, out_clean, dirty = _apply_all_eot_layers(
        frames[n_clean:], masks[n_clean:], tail_clean, cfg, rng
    )
    frames = torch.cat([frames[:n_clean], out_frames], dim=0)
    masks = torch.cat([masks[:n_clean], out_masks], dim=0)
    if clean is not None:
        assert out_clean is not None
        clean = torch.cat([clean[:n_clean], out_clean], dim=0)

    return frames, masks, clean, dirty
