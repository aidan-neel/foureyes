"""Batched differentiable GPU photo compositor for FNI (shirt-integrated) & FPI (draped cloth)."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from yolo_patch_forge.config import PrinterConfig
from yolo_patch_forge.photoreal.coco_photos import PreparedFniPhoto, PreparedFpiPhoto
from yolo_patch_forge.photoreal.config import CompositeConfig
from yolo_patch_forge.photoreal.drape_render import BakedDrape
from yolo_patch_forge.photoreal.photo_analysis import tensor_gaussian_blur
from yolo_patch_forge.sim3d.isp import (
    _jpeg_roundtrip,
    apply_printer_model,
    linear_to_srgb,
    srgb_to_linear,
)


def _sample_uniform(
    shape: tuple[int, ...],
    low: float,
    high: float,
    rng: torch.Generator | None,
    device: torch.device,
) -> torch.Tensor:
    draw = torch.rand(shape, generator=rng, dtype=torch.float32)

    return (low + (high - low) * draw).to(device)


def _blend_drape_lighting(
    drape: BakedDrape,
    light_dir_xy: tuple[float, float],
    device: torch.device,
) -> torch.Tensor:
    """Blend pre-rendered studio shading passes to match the photo's dominant light direction."""
    lx, ly = light_dir_xy
    # Soft weights across soft_front, left_key (-x), right_key (+x), top_diffuse (-y)
    w_left = max(-lx, 0.0)
    w_right = max(lx, 0.0)
    w_top = max(-ly, 0.0)
    w_front = 0.55
    weights = {
        "soft_front": w_front,
        "left_key": 0.90 * w_left,
        "right_key": 0.90 * w_right,
        "top_diffuse": 0.65 * w_top,
    }
    total = 0.0
    accum: torch.Tensor | None = None
    for name, w in weights.items():
        if name not in drape.shading or w <= 1e-4:
            continue
        term = drape.shading[name].to(device=device, dtype=torch.float32) * w
        accum = term if accum is None else (accum + term)
        total += w

    if accum is None or total <= 1e-6:
        first = next(iter(drape.shading.values()))
        return first.to(device=device, dtype=torch.float32)

    return accum / total


def _relight_normals_boost(
    normals_chw: torch.Tensor,
    light_dir_xy: tuple[float, float],
) -> torch.Tensor:
    """Subtle Lambertian directional shading modulation from camera-space cloth normals."""
    lx, ly = light_dir_xy
    lz = 0.72
    norm = math.sqrt(lx * lx + ly * ly + lz * lz)
    l_vec = normals_chw.new_tensor([lx / norm, -ly / norm, lz / norm]).view(1, 3, 1, 1)
    ndotl = (normals_chw * l_vec).sum(dim=1, keepdim=True).clamp(0.20, 1.15)
    # Normalize around frontal facing (z=1 -> lz/norm)
    ref = max(lz / norm, 0.3)

    return (ndotl / ref).clamp(0.45, 1.35)


def _matched_blur_sigma(blur_sigma: float, img_h: int) -> float:
    return blur_sigma * (1.0 + 0.30 * max(float(img_h) / 640.0 - 1.0, 0.0))


def _shift_2d(tensor: torch.Tensor, dx: int, dy: int) -> torch.Tensor:
    """Shift `(B, C, H, W)` tensor by `(dx, dy)` pixels with zero padding (no wrap-around)."""
    if dx == 0 and dy == 0:
        return tensor
    _, _, h, w = tensor.shape
    pad_l, pad_r = max(dx, 0), max(-dx, 0)
    pad_t, pad_b = max(dy, 0), max(-dy, 0)
    padded = F.pad(tensor, (pad_l, pad_r, pad_t, pad_b), mode="constant", value=0.0)
    x0 = max(-dx, 0)
    y0 = max(-dy, 0)

    return padded[:, :, y0 : y0 + h, x0 : x0 + w]


def _apply_camera_matching(
    comp_srgb: torch.Tensor,
    eff_alpha: torch.Tensor,
    noise_std: float,
    cfg: CompositeConfig,
    rng: torch.Generator | None,
) -> torch.Tensor:
    """Match synthetic-cloth sensor noise to the target real photograph without edge halos."""
    patched = comp_srgb
    if cfg.match_noise and noise_std > 0.001:
        local_rng = torch.Generator(device="cpu").manual_seed(1337) if cfg.deterministic else rng
        noise = torch.randn(patched.shape, generator=local_rng, dtype=patched.dtype).to(
            patched.device
        )
        patched = (patched + noise * noise_std * eff_alpha).clamp(0.0, 1.0)

    return patched


def composite_fni_batch(
    patch_srgb: torch.Tensor,
    photos: list[PreparedFniPhoto],
    drapes: list[BakedDrape],
    printer: PrinterConfig,
    cfg: CompositeConfig,
    rng: torch.Generator | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Differentiably composite `(1, 3, R, R)` patch onto real people's shirts.

    Returns `(frames_srgb (B, 3, H, W), patch_masks (B, 1, H, W))`.
    """
    batch = len(photos)
    if batch == 0 or len(drapes) != batch:
        raise ValueError("photos and drapes must be non-empty and equal length")

    device = patch_srgb.device
    patch_b = patch_srgb.expand(batch, -1, -1, -1)
    reflectance = apply_printer_model(patch_b, printer, rng, deterministic=cfg.deterministic)

    out_frames: list[torch.Tensor] = []
    out_masks: list[torch.Tensor] = []

    for i in range(batch):
        photo = photos[i]
        drape = drapes[i]
        img_srgb = photo.image_srgb.to(device=device, dtype=torch.float32).unsqueeze(0)
        img_lin = srgb_to_linear(img_srgb)
        _, _, h, w = img_lin.shape

        person_m = photo.person_mask.to(device=device, dtype=torch.float32).unsqueeze(0)
        limb_m = photo.limb_mask.to(device=device, dtype=torch.float32).unsqueeze(0)
        shirt_sh = photo.shirt_shading.to(device=device, dtype=torch.float32).unsqueeze(0)
        shirt_fl = photo.shirt_flow.to(device=device, dtype=torch.float32).unsqueeze(0)
        h_grid = photo.homography_grid.to(device=device, dtype=torch.float32).unsqueeze(0)
        quad_m = photo.quad_mask.to(device=device, dtype=torch.float32).unsqueeze(0)

        # Mild stochastic perspective/scale jitter on placement grid during training EoT
        if not cfg.deterministic and (cfg.uv_jitter > 0.0 or cfg.scale_jitter_range != (1.0, 1.0)):
            s_lo, s_hi = cfg.scale_jitter_range
            sc = _sample_uniform((1, 1, 1, 2), s_lo, s_hi, rng, device)
            sh = _sample_uniform((1, 1, 1, 2), -cfg.uv_jitter, cfg.uv_jitter, rng, device)
            h_grid = h_grid * sc + sh
            quad_m = (
                (
                    (h_grid[..., 0] >= -1.0)
                    & (h_grid[..., 0] <= 1.0)
                    & (h_grid[..., 1] >= -1.0)
                    & (h_grid[..., 1] <= 1.0)
                )
                .float()
                .unsqueeze(1)
            )

        # Pack drape channels and warp them onto the person's torso via homography
        drape_lit = _blend_drape_lighting(drape, photo.lighting.light_dir_xy, device)
        drape_uv = drape.uv.to(device=device, dtype=torch.float32).permute(2, 0, 1)  # (2, D, D)
        drape_a = drape.alpha.to(device=device, dtype=torch.float32)  # (1, D, D)
        drape_ao = drape.ao.to(device=device, dtype=torch.float32)  # (1, D, D)
        drape_n = drape.normals.to(device=device, dtype=torch.float32)  # (3, D, D)
        packed = torch.cat((drape_uv, drape_a, drape_ao, drape_n, drape_lit), dim=0).unsqueeze(0)
        warped = F.grid_sample(
            packed, h_grid, mode="bilinear", padding_mode="zeros", align_corners=False
        )
        w_uv = warped[:, 0:2].permute(0, 2, 3, 1)  # (1, H, W, 2) in [0, 1]
        w_alpha = warped[:, 2:3].clamp(0.0, 1.0) * quad_m
        w_ao = warped[:, 3:4].clamp(0.15, 1.0)
        w_nrm = warped[:, 4:7]
        w_lit = warped[:, 7:10].clamp(0.05, 2.0)

        # Combine simulated drape UV with real shirt fold flow
        flow_gain = 1.35 * cfg.shirt_flow_strength
        uv_sample = (w_uv * 2.0 - 1.0 + flow_gain * shirt_fl).clamp(-1.0, 1.0)
        sampled_rho = F.grid_sample(
            reflectance[i : i + 1],
            uv_sample,
            mode="bilinear",
            padding_mode="border",
            align_corners=False,
        )

        # Intrinsic retexturing: real shirt shading + agreeing simulated cloth wrinkle shading
        lit_luma = (0.2126 * w_lit[:, 0:1] + 0.7152 * w_lit[:, 1:2] + 0.0722 * w_lit[:, 2:3]) / 0.75
        nrm_mod = _relight_normals_boost(w_nrm, photo.lighting.light_dir_xy)
        sim_wrinkle = (0.65 * lit_luma + 0.35 * nrm_mod).clamp(0.45, 1.35)
        sim_ao = (1.0 - cfg.fni_ao_strength) + cfg.fni_ao_strength * w_ao

        # Attenuate simulated wrinkles slightly where real shirt folds are already strong
        real_dev = (shirt_sh - 1.0).abs().clamp(0.0, 0.8)
        sim_blend = cfg.drape_shading_weight * (1.0 - 0.55 * real_dev)
        combined_shading = shirt_sh * ((1.0 - sim_blend) + sim_blend * sim_wrinkle) * sim_ao

        light_rgb = img_lin.new_tensor(photo.lighting.light_rgb).view(1, 3, 1, 1)
        exp_scale = photo.lighting.exposure_scale
        if not cfg.deterministic:
            e_lo, e_hi = cfg.exposure_jitter_range
            exp_scale = exp_scale * float(_sample_uniform((), e_lo, e_hi, rng, device).item())
            c_jit = _sample_uniform(
                (1, 3, 1, 1), 1.0 - cfg.color_jitter, 1.0 + cfg.color_jitter, rng, device
            )
            light_rgb = light_rgb * c_jit

        # Match photo black floor & subtle fabric sheen so dark ink never looks artificially crushed
        black_floor = photo.lighting.black_floor
        patch_lin = (
            sampled_rho * combined_shading * light_rgb * exp_scale * (1.0 - black_floor)
            + black_floor
        ).clamp(0.0, 1.0)

        # Feathered anti-aliased alpha clipped to person segmentation & occluded by arms/hands
        feather_sigma = cfg.edge_feather_px * (0.65 + 0.35 * float(h) / 1024.0)
        soft_quad = (
            tensor_gaussian_blur(w_alpha, feather_sigma) if feather_sigma >= 0.25 else w_alpha
        )
        eff_alpha = (soft_quad * person_m * (1.0 - limb_m)).clamp(0.0, 1.0)

        # Subtle color spill from the surrounding real shirt fabric near print edges
        if cfg.color_spill_strength > 0.0:
            edge_band = (eff_alpha * (1.0 - eff_alpha) * 4.0).clamp(0.0, 1.0)
            surr_lin = tensor_gaussian_blur(img_lin, max(2.0 * h / 640.0, 1.2))
            spill_w = 0.85 * cfg.color_spill_strength * edge_band
            patch_lin = patch_lin * (1.0 - spill_w) + surr_lin * spill_w

        matched_blur = _matched_blur_sigma(photo.lighting.blur_sigma, h)
        if cfg.match_blur and matched_blur >= 0.28:
            patch_lin = tensor_gaussian_blur(patch_lin, matched_blur)

        comp_lin = (img_lin * (1.0 - eff_alpha) + patch_lin * eff_alpha).clamp(0.0, 1.0)
        comp_srgb = linear_to_srgb(comp_lin)
        comp_srgb = _apply_camera_matching(comp_srgb, eff_alpha, photo.lighting.noise_std, cfg, rng)
        out_frames.append(comp_srgb)
        out_masks.append(eff_alpha)

    frames = torch.cat(out_frames, dim=0)
    masks = torch.cat(out_masks, dim=0)

    if not cfg.deterministic:
        if cfg.hflip_prob > 0.0:
            flip = torch.rand((batch,), generator=rng) < cfg.hflip_prob
            if flip.any():
                fmask = flip.view(batch, 1, 1, 1).to(device)
                frames = torch.where(fmask, torch.flip(frames, dims=(3,)), frames)
                masks = torch.where(fmask, torch.flip(masks, dims=(3,)), masks)
        if cfg.jpeg_prob > 0.0 and float(torch.rand((), generator=rng).item()) < cfg.jpeg_prob:
            q_lo, q_hi = cfg.jpeg_quality_range
            quality = int(torch.randint(q_lo, q_hi + 1, (), generator=rng).item())
            frames = _jpeg_roundtrip(frames, quality)

    return frames.clamp(0.0, 1.0), masks


def _placement_box_to_grid(
    box: tuple[float, float, float, float],
    img_h: int,
    img_w: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Axis-aligned grid `(1, H, W, 2)` in `[-1, 1]` mapping `[0, 1]^2` drape onto `box`."""
    x1, y1, x2, y2 = box
    bw = max(x2 - x1, 4.0)
    bh = max(y2 - y1, 4.0)
    xs = (torch.arange(img_w, device=device, dtype=torch.float32) + 0.5 - x1) / bw
    ys = (torch.arange(img_h, device=device, dtype=torch.float32) + 0.5 - y1) / bh
    gy, gx = torch.meshgrid(ys, xs, indexing="ij")
    inside = (
        ((gx >= 0.0) & (gx <= 1.0) & (gy >= 0.0) & (gy <= 1.0)).float().view(1, 1, img_h, img_w)
    )
    grid = torch.stack((gx * 2.0 - 1.0, gy * 2.0 - 1.0), dim=-1).unsqueeze(0)

    return grid, inside


def composite_fpi_batch(
    patch_srgb: torch.Tensor,
    photos: list[PreparedFpiPhoto],
    drapes: list[BakedDrape],
    printer: PrinterConfig,
    cfg: CompositeConfig,
    rng: torch.Generator | None = None,
) -> tuple[torch.Tensor, torch.Tensor, list[tuple[float, float, float, float]]]:
    """Differentiably composite `(1, 3, R, R)` draped cloth onto person-free real photos.

    Returns `(frames_srgb (B, 3, H, W), cloth_masks (B, 1, H, W), placed_boxes_xyxy)`.
    """
    batch = len(photos)
    if batch == 0 or len(drapes) != batch:
        raise ValueError("photos and drapes must be non-empty and equal length")

    device = patch_srgb.device
    patch_b = patch_srgb.expand(batch, -1, -1, -1)
    reflectance = apply_printer_model(patch_b, printer, rng, deterministic=cfg.deterministic)

    out_frames: list[torch.Tensor] = []
    out_masks: list[torch.Tensor] = []
    placed_boxes: list[tuple[float, float, float, float]] = []

    for i in range(batch):
        photo = photos[i]
        drape = drapes[i]
        img_srgb = photo.image_srgb.to(device=device, dtype=torch.float32).unsqueeze(0)
        img_lin = srgb_to_linear(img_srgb)
        _, _, h, w = img_lin.shape

        x1, y1, x2, y2 = photo.placement_box
        vx0, vy0, vx1, vy1 = photo.valid_rect
        if not cfg.deterministic:
            # EoT over plausible scale (15-45% of image height) and position inside valid photo
            valid_h = float(vy1 - vy0)
            valid_w = float(vx1 - vx0)
            side = valid_h * float(_sample_uniform((), 0.17, 0.44, rng, device).item())
            side = min(side, valid_w * 0.72)
            max_x = max(vx1 - side - 0.04 * valid_w, vx0 + 0.04 * valid_w + 1.0)
            max_y = max(vy1 - side - 0.04 * valid_h, vy0 + 0.04 * valid_h + 1.0)
            x1 = float(_sample_uniform((), vx0 + 0.04 * valid_w, max_x, rng, device).item())
            y1 = float(_sample_uniform((), vy0 + 0.04 * valid_h, max_y, rng, device).item())
            x2, y2 = x1 + side, y1 + side

        box = (x1, y1, x2, y2)
        grid, inside = _placement_box_to_grid(box, h, w, device)

        # Warp pre-rendered grain-free Mitsuba drape passes onto the placement box
        drape_lit = _blend_drape_lighting(drape, photo.lighting.light_dir_xy, device)
        drape_uv = drape.uv.to(device=device, dtype=torch.float32).permute(2, 0, 1)
        drape_a = drape.alpha.to(device=device, dtype=torch.float32)
        drape_ao = drape.ao.to(device=device, dtype=torch.float32)
        drape_n = drape.normals.to(device=device, dtype=torch.float32)
        drape_d = drape.depth.to(device=device, dtype=torch.float32)
        packed = torch.cat(
            (drape_uv, drape_a, drape_ao, drape_d, drape_n, drape_lit), dim=0
        ).unsqueeze(0)
        warped = F.grid_sample(
            packed, grid, mode="bilinear", padding_mode="zeros", align_corners=False
        )
        w_uv = warped[:, 0:2].permute(0, 2, 3, 1)
        w_alpha = warped[:, 2:3].clamp(0.0, 1.0) * inside
        w_ao = warped[:, 3:4].clamp(0.10, 1.0)
        w_depth = warped[:, 4:5].clamp(0.0, 1.0)
        w_nrm = warped[:, 5:8]
        w_lit = warped[:, 8:11].clamp(0.05, 2.5)

        # Sample Epson-matte-printed patch reflectance through the cloth UV fold map
        uv_sample = (w_uv * 2.0 - 1.0).clamp(-1.0, 1.0)
        sampled_rho = F.grid_sample(
            reflectance[i : i + 1],
            uv_sample,
            mode="bilinear",
            padding_mode="border",
            align_corners=False,
        )

        # Physically grounded relighting matching local photo illumination & direction
        nrm_mod = _relight_normals_boost(w_nrm, photo.lighting.light_dir_xy)
        ao_mod = (1.0 - cfg.fpi_ao_strength) + cfg.fpi_ao_strength * w_ao
        light_rgb = img_lin.new_tensor(photo.lighting.light_rgb).view(1, 3, 1, 1)
        exp_scale = photo.lighting.exposure_scale / 0.75
        if not cfg.deterministic:
            e_lo, e_hi = cfg.exposure_jitter_range
            exp_scale = exp_scale * float(_sample_uniform((), e_lo, e_hi, rng, device).item())
            c_jit = _sample_uniform(
                (1, 3, 1, 1), 1.0 - cfg.color_jitter, 1.0 + cfg.color_jitter, rng, device
            )
            light_rgb = light_rgb * c_jit

        black_floor = photo.lighting.black_floor
        cloth_lin = (
            sampled_rho
            * w_lit
            * (0.70 + 0.30 * nrm_mod)
            * ao_mod
            * light_rgb
            * exp_scale
            * (1.0 - black_floor)
            + black_floor
        ).clamp(0.0, 1.0)

        # Cool-tinted cast shadow + tight contact AO behind cloth opposite the light direction
        lx, ly = photo.lighting.light_dir_xy
        box_side = max(x2 - x1, y2 - y1)
        shift_x = int(round(-lx * box_side * 0.065))
        shift_y = int(round(max(-ly, 0.25) * box_side * 0.065))
        shifted_a = _shift_2d(w_alpha, shift_x, shift_y)
        soft_shadow = tensor_gaussian_blur(shifted_a, max(box_side * 0.038, 2.0))
        contact_ao = tensor_gaussian_blur(
            w_alpha * (1.15 - 0.55 * w_depth), max(box_side * 0.012, 1.0)
        )
        shadow_map = (0.52 * soft_shadow + 0.48 * contact_ao).clamp(0.0, 1.0)
        shadow_tint = img_lin.new_tensor([1.06, 1.00, 0.90]).view(1, 3, 1, 1)
        atten = (1.0 - cfg.fpi_shadow_strength * shadow_map * shadow_tint * (1.0 - w_alpha)).clamp(
            0.08, 1.0
        )
        bg_shadowed = img_lin * atten

        # Crisp anti-aliased edge + gentle background color bounce (no blur halo)
        fpi_feather = min(cfg.edge_feather_px * (float(h) / 1024.0), 0.70)
        eff_alpha = (
            tensor_gaussian_blur(w_alpha, fpi_feather) if fpi_feather >= 0.25 else w_alpha
        ).clamp(0.0, 1.0)
        if cfg.color_spill_strength > 0.0:
            edge_band = (eff_alpha * (1.0 - eff_alpha) * 4.0).clamp(0.0, 1.0)
            surr_lin = tensor_gaussian_blur(bg_shadowed, max(2.0 * h / 640.0, 1.2))
            bounce_w = 0.55 * cfg.color_spill_strength * edge_band
            cloth_lin = cloth_lin * (1.0 - bounce_w) + surr_lin * bounce_w

        matched_blur = _matched_blur_sigma(photo.lighting.blur_sigma, h)
        if cfg.match_blur and matched_blur >= 0.28:
            cloth_lin = tensor_gaussian_blur(cloth_lin, matched_blur)

        comp_lin = (bg_shadowed * (1.0 - eff_alpha) + cloth_lin * eff_alpha).clamp(0.0, 1.0)
        comp_srgb = linear_to_srgb(comp_lin)
        comp_srgb = _apply_camera_matching(comp_srgb, eff_alpha, photo.lighting.noise_std, cfg, rng)

        # Tighten placed box to actual non-zero cloth pixels for accurate FPI region evaluation
        nz = (eff_alpha[0, 0] > 0.15).nonzero(as_tuple=False)
        if nz.numel() > 0:
            py1, px1 = float(nz[:, 0].min().item()), float(nz[:, 1].min().item())
            py2, px2 = float(nz[:, 0].max().item()), float(nz[:, 1].max().item())
            placed_boxes.append((px1, py1, px2, py2))
        else:
            placed_boxes.append(box)

        out_frames.append(comp_srgb)
        out_masks.append(eff_alpha)

    frames = torch.cat(out_frames, dim=0)
    masks = torch.cat(out_masks, dim=0)

    if not cfg.deterministic:
        if cfg.hflip_prob > 0.0:
            flip = torch.rand((batch,), generator=rng) < cfg.hflip_prob
            if flip.any():
                fmask = flip.view(batch, 1, 1, 1).to(device)
                frames = torch.where(fmask, torch.flip(frames, dims=(3,)), frames)
                masks = torch.where(fmask, torch.flip(masks, dims=(3,)), masks)
                for idx in range(batch):
                    if bool(flip[idx].item()):
                        bx1, by1, bx2, by2 = placed_boxes[idx]
                        placed_boxes[idx] = (float(w) - bx2, by1, float(w) - bx1, by2)
        if cfg.jpeg_prob > 0.0 and float(torch.rand((), generator=rng).item()) < cfg.jpeg_prob:
            q_lo, q_hi = cfg.jpeg_quality_range
            quality = int(torch.randint(q_lo, q_hi + 1, (), generator=rng).item())
            frames = _jpeg_roundtrip(frames, quality)

    return frames.clamp(0.0, 1.0), masks, placed_boxes
