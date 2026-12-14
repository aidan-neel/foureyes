"""Differentiable 40x40 inch Epson Enhanced Matte paper poster compositors."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch

from yolo_patch_forge.config import PrinterConfig
from yolo_patch_forge.photoreal import compositor_fx as fx
from yolo_patch_forge.photoreal import photo_analysis as pa
from yolo_patch_forge.photoreal.config import DEFAULT_POSTER_SIDE_CM, CompositeConfig
from yolo_patch_forge.photoreal.paper_geometry import (
    _fg_occluder_overlay,
    _project_poster_quad,
    _real_arm_overlay,
    _render_poster,
    _uniform,
    compute_handheld_poster_quad,
    contact_ao_band,
    luma_spatial_modulation,
    paper_edge_rim,
    wall_plane_yaw_pitch_deg,
)
from yolo_patch_forge.photoreal.paper_mounts import (
    _render_mount_hardware,
    find_best_poster_wall_mount,
)
from yolo_patch_forge.sim3d.isp import apply_printer_model, linear_to_srgb, srgb_to_linear

if TYPE_CHECKING:
    from yolo_patch_forge.photoreal.coco_photos import PreparedFniPhoto, PreparedFpiPhoto
    from yolo_patch_forge.photoreal.drape_render import BakedDrape

BoxXYXY = tuple[float, float, float, float]

__all__ = (
    "composite_fni_poster_batch",
    "composite_fpi_poster_batch",
    "find_best_poster_wall_mount",
)


def composite_fni_poster_batch(
    patch_srgb: torch.Tensor,
    photos: list[PreparedFniPhoto],
    drapes: list[BakedDrape] | None,
    printer: PrinterConfig,
    cfg: CompositeConfig,
    rng: torch.Generator | None = None,
    *,
    board_side_cm_out: list[float] | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Composite a person-held 40x40 inch matte board while preserving arms and head.

    `board_side_cm_out`, when given, receives the printed side drawn for each photo, in order, so
    the trainer can price the guard terms by sample size.
    """
    batch = len(photos)
    if batch == 0 or (drapes is not None and len(drapes) > 0 and len(drapes) != batch):
        raise ValueError("photos must be non-empty; optional drapes must match their length")
    device = patch_srgb.device
    reflectance = apply_printer_model(
        patch_srgb.expand(batch, -1, -1, -1), printer, rng, cfg.deterministic
    )
    frames: list[torch.Tensor] = []
    masks: list[torch.Tensor] = []
    for index, photo in enumerate(photos):
        image = srgb_to_linear(photo.image_srgb.to(device=device, dtype=torch.float32).unsqueeze(0))
        _, _, img_h, img_w = image.shape
        quad, meta = compute_handheld_poster_quad(
            photo,
            img_h,
            img_w,
            side_cm=cfg.fni_physical_side_cm,
            bow_cm=cfg.poster_bow_cm,
            tilt_deg=cfg.poster_tilt_deg,
            cfg=cfg,
            rng=rng,
        )
        if board_side_cm_out is not None:
            board_side_cm_out.append(float(meta["side_cm"]))
        _, rot = _project_poster_quad(
            0.0,
            0.0,
            meta["side_px"],
            (img_h, img_w),
            0.85 * max(img_h, img_w),
            (meta["yaw"], meta["pitch"], meta["roll"]),
        )
        light_rgb, exposure = fx.lighting_gains(photo.lighting, cfg, rng, image)
        sh_coeffs = (
            photo.sh_coeffs.to(device=device, dtype=torch.float32)
            if photo.sh_coeffs is not None
            else None
        )
        geom = (
            meta["side_cm"],
            meta["bow_x"],
            meta["bow_y"],
            0.0,
            float(photo.image_id % 17) * 0.37,
        )
        paper, alpha, _ = _render_poster(
            reflectance[index : index + 1],
            quad,
            (img_h, img_w),
            geom,
            rot,
            photo.lighting,
            light_rgb,
            exposure,
            sh_coeffs,
            spatial_mod=luma_spatial_modulation(
                image,
                photo.person_mask.to(device=device, dtype=torch.float32).unsqueeze(0),
                lo=0.70,
                hi=1.32,
                blend=0.40,
                sigma_px=max(0.05 * float(min(img_h, img_w)), 5.0),
            ),
        )
        arms = _real_arm_overlay(photo, device)
        occluder = _fg_occluder_overlay(photo, device)
        if occluder is not None:
            arms = torch.maximum(arms, occluder)
        paper_alpha = (alpha * (1.0 - arms)).clamp(0.0, 1.0)
        lx, ly = photo.lighting.light_dir_xy
        rim = paper_edge_rim(alpha, (lx, ly)) * 0.05 * exposure
        paper = (paper + rim * light_rgb).clamp(0.0, 1.0)
        shadow_shift = (
            int(round(-lx * meta["side_px"] * 0.055)),
            int(round(max(-ly, 0.20) * meta["side_px"] * 0.055)),
        )
        person = photo.person_mask.to(device=device, dtype=torch.float32).unsqueeze(0)
        below = torch.arange(img_h, device=device, dtype=torch.float32).view(1, 1, img_h, 1)
        below = (below + 0.5 >= meta["top_y"]).float()
        body_shadow = (
            pa.tensor_gaussian_blur(
                fx.shift_2d(alpha, *shadow_shift), max(meta["side_px"] * 0.030, 1.8)
            )
            * person
            * below
            * (1.0 - alpha)
        ).clamp(0.0, 1.0)
        contact = contact_ao_band(alpha, 1.9) * person
        occlusion = (0.36 * body_shadow + 0.42 * contact).clamp(0.0, 0.9)
        arm_edge = pa.tensor_gaussian_blur(arms, max(0.010 * meta["side_px"], 1.0)) * alpha
        paper_shaded = (paper * (1.0 - 0.20 * arm_edge)).clamp(0.0, 1.0)
        background = (image * (1.0 - occlusion)).clamp(0.0, 1.0)
        psf = photo.lighting.blur_sigma * (1.0 + 0.30 * max(float(img_h) / 640.0 - 1.0, 0.0))
        if photo.shirt_mtf_sigma > 0.45:
            psf = max(psf, math.sqrt(max(photo.shirt_mtf_sigma**2 - 0.35**2, 0.0)))
        composite = fx.blend_fg_bg(
            background, paper_shaded, paper_alpha, photo.lighting, cfg, 0.0, psf_sigma=psf
        )
        frames.append(
            fx.apply_camera_matching(
                linear_to_srgb(composite),
                paper_alpha,
                photo.lighting,
                cfg,
                rng,
                region_mask=paper_alpha,
            )
        )
        masks.append(paper_alpha)

    return fx.finalize_batch(frames, masks, cfg, rng, device)


def composite_fpi_poster_batch(
    patch_srgb: torch.Tensor,
    photos: list[PreparedFpiPhoto],
    drapes: list[BakedDrape] | None,
    printer: PrinterConfig,
    cfg: CompositeConfig,
    rng: torch.Generator | None = None,
) -> tuple[torch.Tensor, torch.Tensor, list[BoxXYXY]]:
    """Composite a wall-mounted 40x40 inch matte poster with tape/pins and occlusion."""
    batch = len(photos)
    if batch == 0 or (drapes is not None and len(drapes) > 0 and len(drapes) != batch):
        raise ValueError("photos must be non-empty; optional drapes must match their length")
    device = patch_srgb.device
    reflectance = apply_printer_model(
        patch_srgb.expand(batch, -1, -1, -1), printer, rng, cfg.deterministic
    )
    frames: list[torch.Tensor] = []
    masks: list[torch.Tensor] = []
    placed: list[BoxXYXY] = []
    for index, photo in enumerate(photos):
        image = srgb_to_linear(photo.image_srgb.to(device=device, dtype=torch.float32).unsqueeze(0))
        _, _, img_h, img_w = image.shape
        x1, y1, x2, y2 = photo.placement_box
        vx0, vy0, vx1, vy1 = photo.valid_rect
        valid_w, valid_h = max(float(vx1 - vx0), 8.0), max(float(vy1 - vy0), 8.0)
        base_side = 0.5 * (max(x2 - x1, 4.0) + max(y2 - y1, 4.0))
        center_x = 0.5 * (x1 + x2)
        if cfg.deterministic:
            side_cm = cfg.fpi_physical_side_cm
            jitter_x = jitter_y = roll = 0.0
            bow_cm, curl_cm = cfg.poster_bow_cm, 0.55 if cfg.poster_bow_cm > 0.0 else 0.0
        else:
            side_cm = (
                _uniform(*cfg.fpi_size_range_cm, rng, device)
                if cfg.fpi_size_range_cm is not None
                else cfg.fpi_physical_side_cm * _uniform(*cfg.scale_jitter_range, rng, device)
            )
            jitter_x = _uniform(-0.04 * valid_w, 0.04 * valid_w, rng, device)
            jitter_y = _uniform(-0.03 * valid_h, 0.03 * valid_h, rng, device)
            roll = _uniform(-2.5, 2.5, rng, device)
            bow_cm = _uniform(0.4, 2.6, rng, device) if cfg.poster_bow_cm > 0.0 else 0.0
            curl_cm = _uniform(0.35, 0.80, rng, device) if cfg.poster_bow_cm > 0.0 else 0.0
        side_px = min(
            base_side * (side_cm / DEFAULT_POSTER_SIDE_CM), 0.92 * valid_w, 0.92 * valid_h
        )
        nx1 = min(max(center_x + jitter_x - 0.5 * side_px, float(vx0)), float(vx1) - side_px)
        ny1 = min(max(y1 + jitter_y, float(vy0)), float(vy1) - side_px)
        box = (float(nx1), float(ny1), float(nx1 + side_px), float(ny1 + side_px))
        focal_px = 0.9 * max(img_h, img_w)
        yaw, pitch = 0.0, 0.0
        if photo.plane_abc is not None:
            yaw, pitch = wall_plane_yaw_pitch_deg(
                photo.plane_abc, photo.wall_depth_m, img_h, img_w, focal_px
            )
            if not cfg.deterministic:
                yaw += _uniform(-1.2, 1.2, rng, device)
                pitch += _uniform(-0.8, 0.8, rng, device)
        quad, rot = _project_poster_quad(
            nx1 + 0.5 * side_px,
            ny1 + 0.5 * side_px,
            side_px,
            (img_h, img_w),
            focal_px,
            (yaw, pitch, roll),
        )
        light_rgb, exposure = fx.lighting_gains(photo.lighting, cfg, rng, image, exp_div=0.75)
        geom = (side_cm, bow_cm, 0.40 * bow_cm, curl_cm, float(photo.image_id % 19) * 0.41)
        wall_region = torch.zeros((1, 1, img_h, img_w), device=device, dtype=torch.float32)
        wall_region[:, :, int(vy0) : int(vy1), int(vx0) : int(vx1)] = 1.0
        paper, alpha, lift = _render_poster(
            reflectance[index : index + 1],
            quad,
            (img_h, img_w),
            geom,
            rot,
            photo.lighting,
            light_rgb,
            exposure,
            None,
            spatial_mod=luma_spatial_modulation(
                image,
                wall_region,
                lo=0.60,
                hi=1.40,
                blend=0.60,
                sigma_px=max(0.055 * float(min(img_h, img_w)), 6.0),
            ),
        )
        visibility = (
            (
                1.0 - photo.fg_occluder_mask.to(device=device, dtype=torch.float32).unsqueeze(0)
            ).clamp(0.0, 1.0)
            if cfg.fpi_use_depth_occlusion and photo.fg_occluder_mask is not None
            else None
        )
        lx, ly = photo.lighting.light_dir_xy
        rim = paper_edge_rim(alpha, (lx, ly)) * 0.05 * exposure
        paper = (paper + rim * light_rgb).clamp(0.0, 1.0)
        lift_weight = (0.35 + 0.65 * (lift / max(curl_cm + bow_cm, 0.4)).clamp(0.0, 1.0)) * alpha
        shifted = fx.shift_2d(
            lift_weight,
            int(round(-lx * side_px * 0.045)),
            int(round(max(-ly, 0.20) * side_px * 0.045)),
        )
        contact = contact_ao_band(alpha, 1.9)
        shadow_map = (
            0.42 * pa.tensor_gaussian_blur(shifted, max(side_px * 0.032, 1.8))
            + 0.33 * pa.tensor_gaussian_blur(lift_weight, max(side_px * 0.008, 1.0))
            + 0.55 * contact
        ).clamp(0.0, 1.0)
        if visibility is not None:
            shadow_map *= visibility
        tint = image.new_tensor((1.05, 1.00, 0.91)).view(1, 3, 1, 1)
        background = image * (
            1.0 - cfg.fpi_shadow_strength * shadow_map * tint * (1.0 - alpha)
        ).clamp(0.0, 1.0)
        if visibility is not None:
            alpha = alpha * visibility
        psf = photo.lighting.blur_sigma * (1.0 + 0.30 * max(float(img_h) / 640.0 - 1.0, 0.0))
        composite = fx.blend_fg_bg(
            background, paper, alpha, photo.lighting, cfg, 0.0, psf_sigma=psf
        )
        if cfg.fpi_render_hardware:
            style = (
                "tape"
                if (
                    photo.image_id % 2 == 0
                    if cfg.deterministic
                    else _uniform(0.0, 1.0, rng, device) < 0.5
                )
                else "pins"
            )
            composite = _render_mount_hardware(
                composite,
                box,
                style if cfg.poster_mount_style == "auto" else cfg.poster_mount_style,
                light_rgb,
                (lx, ly),
                exposure,
                visibility,
                quad=quad,
            )
        region = (alpha + shadow_map * (1.0 - alpha)).clamp(0.0, 1.0)
        frames.append(
            fx.apply_camera_matching(
                linear_to_srgb(composite), alpha, photo.lighting, cfg, rng, region_mask=region
            )
        )
        masks.append(alpha)
        nonzero = (alpha[0, 0] > 0.15).nonzero(as_tuple=False)
        placed.append(
            (
                float(nonzero[:, 1].min()),
                float(nonzero[:, 0].min()),
                float(nonzero[:, 1].max()),
                float(nonzero[:, 0].max()),
            )
            if nonzero.numel() > 0
            else box
        )
    frames_t, masks_t = fx.finalize_batch(frames, masks, cfg, rng, device, placed_boxes=placed)

    return frames_t, masks_t, placed
