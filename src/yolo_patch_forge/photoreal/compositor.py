"""Batched differentiable GPU photo compositor for FNI (shirt-integrated) & FPI (draped cloth)."""

from __future__ import annotations

import math

import torch

from yolo_patch_forge.config import PrinterConfig
from yolo_patch_forge.photoreal.coco_photos import PreparedFniPhoto, PreparedFpiPhoto
from yolo_patch_forge.photoreal.compositor_fx import (
    apply_camera_matching,
    blend_fg_bg,
    erode_and_feather_v5_alpha,
    finalize_batch,
    garment_seam_envelope,
    lighting_gains,
    relight_normals_boost,
    render_mounting_hardware,
    sample_reflectance_at_scale,
    sample_reflectance_sharp,
    sample_uniform,
    shift_2d,
    v5_retexture_and_match,
    warp_drape,
)
from yolo_patch_forge.photoreal.config import CompositeConfig
from yolo_patch_forge.photoreal.drape_render import BakedDrape
from yolo_patch_forge.photoreal.garment_print import (
    anchor_underbase_irradiance,
    print_scale_for_side,
    scale_print_area,
)
from yolo_patch_forge.photoreal.paper_poster import (
    composite_fni_poster_batch,
    composite_fpi_poster_batch,
)
from yolo_patch_forge.photoreal.photo_analysis import tensor_gaussian_blur
from yolo_patch_forge.sim3d.isp import (
    apply_printer_model,
    linear_to_srgb,
    luminance,
    srgb_to_linear,
)


def _u4(tensor: torch.Tensor, device: torch.device) -> torch.Tensor:
    return tensor.to(device=device, dtype=torch.float32).unsqueeze(0)


def _occluder_mask(
    photo: PreparedFniPhoto, limb_m: torch.Tensor, device: torch.device
) -> torch.Tensor:
    """Everything that must hide the print: limbs plus anything nearer than the board."""
    if photo.fg_occluder_mask is None:
        return limb_m

    return torch.maximum(limb_m, _u4(photo.fg_occluder_mask, device).clamp(0.0, 1.0))


def _occluder_contact_shadow(occluder: torch.Tensor, sigma: float = 2.0) -> torch.Tensor:
    """Thin shadow cast onto the print by an occluder that touches it."""
    band = tensor_gaussian_blur(occluder, sigma) * (1.0 - occluder)

    return band.clamp(0.0, 1.0)


def _jitter_uv_and_quad(
    uv_grid: torch.Tensor,
    orig_quad_m: torch.Tensor,
    cfg: CompositeConfig,
    rng: torch.Generator | None,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    if cfg.deterministic or (cfg.uv_jitter <= 0.0 and cfg.scale_jitter_range == (1.0, 1.0)):
        return uv_grid, orig_quad_m
    uv = uv_grid * sample_uniform((1, 1, 1, 2), *cfg.scale_jitter_range, rng, device)
    uv = uv + sample_uniform((1, 1, 1, 2), -cfg.uv_jitter, cfg.uv_jitter, rng, device)
    return uv, orig_quad_m * (
        (uv[..., 0].abs() <= 1.0) & (uv[..., 1].abs() <= 1.0)
    ).float().unsqueeze(1)


def _composite_fni_v4_item(
    reflectance_1: torch.Tensor,
    photo: PreparedFniPhoto,
    drape: BakedDrape,
    cfg: CompositeConfig,
    rng: torch.Generator | None,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    img_lin = srgb_to_linear(_u4(photo.image_srgb, device))
    h = img_lin.shape[2]
    person_m, limb_m = _u4(photo.person_mask, device), _u4(photo.limb_mask, device)
    shirt_sh, shirt_fl = _u4(photo.shirt_shading, device), _u4(photo.shirt_flow, device)
    h_grid, quad_m = _jitter_uv_and_quad(
        _u4(photo.homography_grid, device), _u4(photo.quad_mask, device), cfg, rng, device
    )

    w_uv, w_alpha, w_ao, _, w_nrm, w_lit = warp_drape(
        drape, h_grid, photo.lighting.light_dir_xy, device
    )
    w_alpha = w_alpha * quad_m * garment_seam_envelope(w_uv)
    nrm_warp = w_nrm[:, :2].permute(0, 2, 3, 1)
    uv_warp = 1.45 * cfg.shirt_flow_strength * shirt_fl + 0.35 * cfg.shirt_flow_strength * nrm_warp
    uv_sample = (w_uv * 2.0 - 1.0 + uv_warp).clamp(-1.0, 1.0)
    sampled_rho = sample_reflectance_at_scale(reflectance_1, uv_sample, w_alpha * person_m)

    lit_luma = luminance(w_lit) / 0.75
    sim_wrinkle = (
        0.65 * lit_luma + 0.35 * relight_normals_boost(w_nrm, photo.lighting.light_dir_xy)
    ).clamp(0.45, 1.35)
    sim_ao = (1.0 - cfg.fni_ao_strength) + cfg.fni_ao_strength * w_ao.clamp(0.15, 1.0)
    shirt_sh_mod = shirt_sh.clamp(0.05, 2.5).pow(cfg.fni_shading_contrast).clamp(0.12, 2.2)
    weave = (
        1.0
        + 0.022
        * torch.sin(w_uv[..., 0] * (math.pi * 160.0))
        * torch.sin(w_uv[..., 1] * (math.pi * 160.0))
    ).unsqueeze(1)
    sim_blend = cfg.drape_shading_weight * (1.0 - 0.55 * (shirt_sh_mod - 1.0).abs().clamp(0.0, 0.8))
    comb_sh = shirt_sh_mod * ((1.0 - sim_blend) + sim_blend * sim_wrinkle) * sim_ao * weave

    light_rgb, exp_scale = lighting_gains(photo.lighting, cfg, rng, img_lin)
    bf = photo.lighting.black_floor
    patch_lin = (sampled_rho * comb_sh * light_rgb * exp_scale * (1.0 - bf) + bf).clamp(0.0, 1.0)

    occluder = _occluder_mask(photo, limb_m, device)
    patch_lin = (patch_lin * (1.0 - 0.16 * _occluder_contact_shadow(occluder))).clamp(0.0, 1.0)
    feather = cfg.edge_feather_px * (0.65 + 0.35 * float(h) / 1024.0)
    soft_quad = tensor_gaussian_blur(w_alpha, feather) if feather >= 0.25 else w_alpha
    person_soft = (
        tensor_gaussian_blur(person_m, max(1.3 * float(h) / 640.0, 0.7)) * person_m
    ).clamp(0.0, 1.0)
    eff_alpha = (soft_quad * person_soft * (1.0 - occluder)).clamp(0.0, 1.0)

    comp_lin = blend_fg_bg(img_lin, patch_lin, eff_alpha, photo.lighting, cfg, 0.85)
    comp_srgb = apply_camera_matching(
        linear_to_srgb(comp_lin), eff_alpha, photo.lighting, cfg, rng, region_mask=eff_alpha
    )
    return comp_srgb, eff_alpha


def _composite_fni_v5_item(
    reflectance_1: torch.Tensor,
    photo: PreparedFniPhoto,
    drape: BakedDrape,
    cfg: CompositeConfig,
    rng: torch.Generator | None,
    device: torch.device,
    *,
    paper_white: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    img_lin = srgb_to_linear(_u4(photo.image_srgb, device))
    person_m, limb_m = _u4(photo.person_mask, device), _u4(photo.limb_mask, device)
    occluder = _occluder_mask(photo, limb_m, device)
    h_grid = _u4(photo.homography_grid, device)
    has_surf = photo.surface_uv_grid is not None
    base_uv = _u4(photo.surface_uv_grid, device) if photo.surface_uv_grid is not None else h_grid
    uv_grid, quad_m = _jitter_uv_and_quad(base_uv, _u4(photo.quad_mask, device), cfg, rng, device)

    w_uv, w_alpha, w_ao, _, w_nrm, _ = warp_drape(
        drape, h_grid, photo.lighting.light_dir_xy, device
    )
    if has_surf:
        uv_sample = uv_grid.clamp(-1.0, 1.0)
    else:
        nrm_warp = w_nrm[:, :2].permute(0, 2, 3, 1)
        shirt_fl = _u4(photo.shirt_flow, device)
        uv_warp = (
            1.45 * cfg.shirt_flow_strength * shirt_fl + 0.35 * cfg.shirt_flow_strength * nrm_warp
        )
        uv_sample = (w_uv * 2.0 - 1.0 + uv_warp).clamp(-1.0, 1.0)
        quad_m = quad_m * w_alpha

    has_gm = photo.garment_mask is not None
    g_mask = _u4(photo.garment_mask, device) if photo.garment_mask is not None else person_m
    print_scale = print_scale_for_side(cfg.fni_physical_side_cm)
    uv_sample, quad_m = scale_print_area(uv_sample, quad_m, print_scale)
    sampled_rho = sample_reflectance_sharp(
        reflectance_1, uv_sample, quad_m * g_mask * (1.0 - limb_m)
    )

    has_alb = photo.shirt_albedo_rgb is not None
    albedo_rgb = (
        _u4(photo.shirt_albedo_rgb, device)
        if photo.shirt_albedo_rgb is not None
        else img_lin.clamp(0.02, 0.95)
    )
    sh_rgb = _u4(photo.shirt_shading_rgb, device) if photo.shirt_shading_rgb is not None else None
    if photo.shirt_shading_lin is not None:
        shading_lin = _u4(photo.shirt_shading_lin, device)
    elif has_alb:
        shading_lin = (luminance(img_lin) / luminance(albedo_rgb).clamp_min(0.035)).clamp(0.08, 2.4)
    else:
        shading_lin = _u4(photo.shirt_shading, device)

    albedo_luma = photo.shirt_albedo_luma if has_alb else float(luminance(img_lin).median().item())
    is_light = albedo_luma >= cfg.fni_dark_shirt_albedo_thresh
    use_null = cfg.fni_white_null_space and is_light and (has_alb or sh_rgb is not None)
    if paper_white is not None and use_null:
        print_albedo, pw_arg = sampled_rho, paper_white
        rho_n = (sampled_rho / paper_white.clamp_min(0.4)).clamp(0.0, 1.0)
        ink_r = (1.0 - rho_n.amin(dim=1, keepdim=True)).clamp(0.0, 1.0)
        ink_a: torch.Tensor | float = ((ink_r + 1e-4).pow(0.85) - (1e-4**0.85)).clamp(0.0, 1.0)
    else:
        pw_arg, ink_a = None, 1.0
        if is_light:
            norm_c = (albedo_rgb / luminance(albedo_rgb).clamp_min(1e-4)).clamp(0.80, 1.20)
            print_albedo = (sampled_rho * (0.85 + 0.15 * norm_c)).clamp(0.0, 1.0)
        else:
            # Opaque DTG/heat-transfer ink: the underbase hides the dark dye, so the print keeps
            # the ink's own reflectance instead of being tinted down toward the garment colour.
            print_albedo = sampled_rho.clamp(0.0, 1.0)

    weave = _u4(photo.shirt_weave_hp, device) if photo.shirt_weave_hp is not None else None
    crease = _u4(photo.crease_visibility, device) if photo.crease_visibility is not None else None
    spec = _u4(photo.shirt_specular, device) if photo.shirt_specular is not None else None
    print_shading = sh_rgb
    if not is_light:
        print_shading = anchor_underbase_irradiance(
            sh_rgb, g_mask, float(photo.lighting.exposure_scale)
        )
    output_lin = v5_retexture_and_match(
        img_lin,
        print_albedo,
        shading_lin,
        w_ao,
        weave,
        crease,
        spec,
        photo.lighting,
        photo.shirt_mtf_sigma,
        cfg,
        rng,
        shading_rgb=print_shading,
        paper_white=pw_arg,
    )
    eff_alpha = erode_and_feather_v5_alpha(quad_m, g_mask, occluder, cfg, has_gm)
    output_lin = (output_lin * (1.0 - 0.16 * _occluder_contact_shadow(occluder))).clamp(0.0, 1.0)
    comp_lin = (img_lin * (1.0 - eff_alpha) + output_lin * eff_alpha).clamp(0.0, 1.0)
    match_a = eff_alpha if isinstance(ink_a, float) else eff_alpha * ink_a
    return apply_camera_matching(
        linear_to_srgb(comp_lin), match_a, photo.lighting, cfg, rng, region_mask=match_a
    ), eff_alpha


def composite_fni_batch(
    patch_srgb: torch.Tensor,
    photos: list[PreparedFniPhoto],
    drapes: list[BakedDrape],
    printer: PrinterConfig,
    cfg: CompositeConfig,
    rng: torch.Generator | None = None,
    *,
    board_side_cm_out: list[float] | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Differentiably composite `(1, 3, R, R)` patch onto real people's shirts or held posters.

    `board_side_cm_out`, when given, receives the printed side drawn per photo on the handheld
    poster path; the other FNI modes print a fixed side and leave it empty.
    """
    if cfg.fni_mode == "poster_handheld" and cfg.media == "paper":
        return composite_fni_poster_batch(
            patch_srgb, photos, drapes, printer, cfg, rng, board_side_cm_out=board_side_cm_out
        )

    batch = len(photos)
    if batch == 0 or len(drapes) != batch:
        raise ValueError("photos and drapes must be non-empty and equal length")

    device = patch_srgb.device
    reflectance = apply_printer_model(
        patch_srgb.expand(batch, -1, -1, -1), printer, rng, deterministic=cfg.deterministic
    )
    ones = torch.ones((1, 3, 1, 1), device=device, dtype=torch.float32)
    pw = (
        apply_printer_model(ones, printer, rng, deterministic=True).float()
        if (cfg.fni_mode == "v5" and cfg.fni_white_null_space)
        else None
    )
    out_frames: list[torch.Tensor] = []
    out_masks: list[torch.Tensor] = []

    for i, (photo, drape) in enumerate(zip(photos, drapes, strict=True)):
        rho_i = reflectance[i : i + 1]
        if cfg.fni_mode in ("v1", "v4"):
            comp_srgb, eff_alpha = _composite_fni_v4_item(rho_i, photo, drape, cfg, rng, device)
        else:
            comp_srgb, eff_alpha = _composite_fni_v5_item(
                rho_i, photo, drape, cfg, rng, device, paper_white=pw
            )
        out_frames.append(comp_srgb)
        out_masks.append(eff_alpha)

    return finalize_batch(out_frames, out_masks, cfg, rng, device)


def _placement_box_to_grid(
    box: tuple[float, float, float, float], img_h: int, img_w: int, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    x1, y1, x2, y2 = box
    bw, bh = max(x2 - x1, 4.0), max(y2 - y1, 4.0)
    xs = (torch.arange(img_w, device=device, dtype=torch.float32) + 0.5 - x1) / bw
    ys = (torch.arange(img_h, device=device, dtype=torch.float32) + 0.5 - y1) / bh
    gy, gx = torch.meshgrid(ys, xs, indexing="ij")
    inside = (
        ((gx >= 0.0) & (gx <= 1.0) & (gy >= 0.0) & (gy <= 1.0)).float().view(1, 1, img_h, img_w)
    )

    return torch.stack((gx * 2.0 - 1.0, gy * 2.0 - 1.0), dim=-1).unsqueeze(0), inside


def _metric_fpi_box(
    photo: PreparedFpiPhoto, cfg: CompositeConfig, rng: torch.Generator | None, device: torch.device
) -> tuple[float, float, float, float]:
    x1, y1, x2, y2 = photo.placement_box
    vx0, vy0, vx1, vy1 = photo.valid_rect
    cx, y_top, base_w, base_h = 0.5 * (x1 + x2), y1, max(x2 - x1, 4.0), max(y2 - y1, 4.0)
    if cfg.deterministic:
        side_cm, jx, jy = cfg.fpi_physical_side_cm, 0.0, 0.0
    else:
        side_cm = (
            float(sample_uniform((), *cfg.fpi_size_range_cm, rng, device).item())
            if cfg.fpi_size_range_cm is not None
            else cfg.fpi_physical_side_cm
            * float(sample_uniform((), *cfg.scale_jitter_range, rng, device).item())
        )
        vw, vh = float(vx1 - vx0), float(vy1 - vy0)
        jx = float(sample_uniform((), -0.04 * vw, 0.04 * vw, rng, device).item())
        jy = float(sample_uniform((), -0.03 * vh, 0.03 * vh, rng, device).item())

    scale_cm = side_cm / 61.0
    bw = min(base_w * scale_cm, float(vx1 - vx0) * 0.92)
    bh = min(base_h * scale_cm, float(vy1 - vy0) * 0.92)
    nx1 = min(max(cx + jx - 0.5 * bw, float(vx0)), max(float(vx0), float(vx1) - bw))
    ny1 = min(max(y_top + jy, float(vy0)), max(float(vy0), float(vy1) - bh))

    return (nx1, ny1, nx1 + bw, ny1 + bh)


def composite_fpi_batch(
    patch_srgb: torch.Tensor,
    photos: list[PreparedFpiPhoto],
    drapes: list[BakedDrape],
    printer: PrinterConfig,
    cfg: CompositeConfig,
    rng: torch.Generator | None = None,
) -> tuple[torch.Tensor, torch.Tensor, list[tuple[float, float, float, float]]]:
    """Differentiably composite `(1, 3, R, R)` cloth or poster onto person-free real photos."""
    if cfg.fpi_mode == "poster_wall" and cfg.media == "paper":
        return composite_fpi_poster_batch(patch_srgb, photos, drapes, printer, cfg, rng)

    batch = len(photos)
    if batch == 0 or len(drapes) != batch:
        raise ValueError("photos and drapes must be non-empty and equal length")

    device = patch_srgb.device
    reflectance = apply_printer_model(
        patch_srgb.expand(batch, -1, -1, -1), printer, rng, deterministic=cfg.deterministic
    )
    out_frames: list[torch.Tensor] = []
    out_masks: list[torch.Tensor] = []
    placed_boxes: list[tuple[float, float, float, float]] = []

    for i, (photo, drape) in enumerate(zip(photos, drapes, strict=True)):
        img_lin = srgb_to_linear(
            photo.image_srgb.to(device=device, dtype=torch.float32).unsqueeze(0)
        )
        _, _, h, w = img_lin.shape
        box = _metric_fpi_box(photo, cfg, rng, device)
        grid, inside = _placement_box_to_grid(box, h, w, device)
        w_uv, w_alpha, w_ao, w_depth, w_nrm, w_lit = warp_drape(
            drape, grid, photo.lighting.light_dir_xy, device
        )
        w_alpha = w_alpha * inside
        sampled_rho = sample_reflectance_at_scale(
            reflectance[i : i + 1], (w_uv * 2.0 - 1.0).clamp(-1.0, 1.0), w_alpha
        )

        nrm_mod = relight_normals_boost(w_nrm, photo.lighting.light_dir_xy)
        ao_mod = (1.0 - cfg.fpi_ao_strength) + cfg.fpi_ao_strength * w_ao
        light_rgb, exp_scale = lighting_gains(photo.lighting, cfg, rng, img_lin, exp_div=0.75)
        bf = photo.lighting.black_floor
        cloth_lin = (
            sampled_rho
            * w_lit
            * (0.70 + 0.30 * nrm_mod)
            * ao_mod
            * light_rgb
            * exp_scale
            * (1.0 - bf)
            + bf
        ).clamp(0.0, 1.0)

        vis = (
            (
                1.0 - photo.fg_occluder_mask.to(device=device, dtype=torch.float32).unsqueeze(0)
            ).clamp(0.0, 1.0)
            if (cfg.fpi_use_depth_occlusion and photo.fg_occluder_mask is not None)
            else None
        )
        lx, ly = photo.lighting.light_dir_xy
        box_side = max(box[2] - box[0], box[3] - box[1])
        shifted_a = shift_2d(
            w_alpha,
            int(round(-lx * box_side * 0.065)),
            int(round(max(-ly, 0.25) * box_side * 0.065)),
        )
        shadow_map = (
            0.52 * tensor_gaussian_blur(shifted_a, max(box_side * 0.038, 2.0))
            + 0.48
            * tensor_gaussian_blur(w_alpha * (1.15 - 0.55 * w_depth), max(box_side * 0.012, 1.0))
        ).clamp(0.0, 1.0)
        if vis is not None:
            shadow_map = shadow_map * vis
        shadow_tint = img_lin.new_tensor([1.06, 1.00, 0.90]).view(1, 3, 1, 1)
        bg_shadowed = img_lin * (
            1.0 - cfg.fpi_shadow_strength * shadow_map * shadow_tint * (1.0 - w_alpha)
        ).clamp(0.08, 1.0)

        fpi_feather = min(cfg.edge_feather_px * (float(h) / 1024.0), 0.70)
        eff_alpha = (
            tensor_gaussian_blur(w_alpha, fpi_feather) if fpi_feather >= 0.25 else w_alpha
        ).clamp(0.0, 1.0)
        if vis is not None:
            eff_alpha = eff_alpha * vis

        comp_lin = blend_fg_bg(bg_shadowed, cloth_lin, eff_alpha, photo.lighting, cfg, 0.55)
        if cfg.fpi_render_hardware:
            comp_lin = render_mounting_hardware(
                comp_lin,
                w_alpha,
                box,
                drape.kind,
                light_rgb,
                photo.lighting.light_dir_xy,
                exp_scale,
                vis,
            )
        comp_region = (eff_alpha + shadow_map * (1.0 - eff_alpha)).clamp(0.0, 1.0)
        comp_srgb = apply_camera_matching(
            linear_to_srgb(comp_lin), eff_alpha, photo.lighting, cfg, rng, region_mask=comp_region
        )
        out_frames.append(comp_srgb)
        out_masks.append(eff_alpha)

        nz = (eff_alpha[0, 0] > 0.15).nonzero(as_tuple=False)
        placed_boxes.append(
            (
                float(nz[:, 1].min()),
                float(nz[:, 0].min()),
                float(nz[:, 1].max()),
                float(nz[:, 0].max()),
            )
            if nz.numel() > 0
            else box
        )

    frames, masks = finalize_batch(
        out_frames, out_masks, cfg, rng, device, placed_boxes=placed_boxes
    )
    return frames, masks, placed_boxes
