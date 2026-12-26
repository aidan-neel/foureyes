"""Preset definitions and 3D G-buffer loader for FPI v6 prototype training."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import torch
import torch.nn.functional as F

from yolo_patch_forge.attacks.losses import compute_nps_loss, compute_tv_loss
from yolo_patch_forge.config import PrinterConfig
from yolo_patch_forge.models.yolo_adapter import YOLOEnsemble
from yolo_patch_forge.photoreal.batch_ops import composite_batch
from yolo_patch_forge.photoreal.coco_photos import PreparedFpiPhoto
from yolo_patch_forge.photoreal.config import CompositeConfig
from yolo_patch_forge.photoreal.drape_render import BakedDrape
from yolo_patch_forge.photoreal.fpi_v6_objectives import (
    compute_editorial_smoothness_loss,
    compute_fpi_v6_loss,
)
from yolo_patch_forge.photoreal.objectives import compute_ink_budget_loss
from yolo_patch_forge.sim3d.dust2_gbuffer import (
    Dust2GBufferEoT,
    Dust2GBufferView,
    composite_gbuffer_batch_masked,
)
from yolo_patch_forge.sim3d.epson_matte import compute_epson_gamut_loss
from yolo_patch_forge.sim3d.isp import apply_printer_model
from yolo_patch_forge.sim3d.physical_optics import defocus_motion_blur

PresetName = Literal[
    "apex_universal", "crowd_swarm", "micro_far", "editorial_stealth", "night_vision"
]

# Strictly excludes held-out yolo11m.pt and yolo11x.pt.
TRAIN_MODELS: tuple[str, ...] = (
    "yolo11n.pt",
    "yolov8n.pt",
    "yolo11s.pt",
    "yolov8s.pt",
    "yolov8m.pt",
    "yolo11l.pt",
    "yolov8l.pt",
    "yolov9c.pt",
)


@dataclass(frozen=True)
class FpiV6Preset:
    name: PresetName
    run_name: str
    mode: Literal["standard", "crowd_swarm"]
    grid_size: int
    physical_side_cm: float
    size_range_cm: tuple[float, float]
    steps: int
    raw_refine_steps: int
    batch_size: int
    lr: float
    raw_refine_lr: float
    gbuffer_prob: float
    distance_zoom_min: float
    distance_zoom_prob: float
    blur_max_sigma: float
    blur_max_motion: float
    shadow_prob: float
    cutout_prob: float
    attack_size_power: float
    tv_weight: float
    tv_ceiling: float
    nps_weight: float
    gamut_weight: float
    editorial_smooth_weight: float
    ink_budget: float | None
    ink_budget_weight: float
    init_mode: Literal["white_noise", "spectral_noise"]
    param_style: Literal["ms_pixel", "pyramid"]
    seed: int
    dark_prob: float = 0.0


PRESETS: dict[PresetName, FpiV6Preset] = {
    "apex_universal": FpiV6Preset(
        name="apex_universal",
        run_name="fpi_v6_apex_universal",
        mode="standard",
        grid_size=1,
        physical_side_cm=61.0,
        size_range_cm=(13.0, 70.0),
        steps=750,
        raw_refine_steps=180,
        batch_size=8,
        lr=0.022,
        raw_refine_lr=0.007,
        gbuffer_prob=0.35,
        distance_zoom_min=0.38,
        distance_zoom_prob=0.65,
        blur_max_sigma=2.6,
        blur_max_motion=15.0,
        shadow_prob=0.70,
        cutout_prob=0.40,
        attack_size_power=2.0,
        tv_weight=0.045,
        tv_ceiling=0.05,
        nps_weight=0.02,
        gamut_weight=0.06,
        editorial_smooth_weight=0.0,
        ink_budget=None,
        ink_budget_weight=0.0,
        init_mode="spectral_noise",
        param_style="ms_pixel",
        seed=202661,
    ),
    "crowd_swarm": FpiV6Preset(
        name="crowd_swarm",
        run_name="fpi_v6_crowd_swarm",
        mode="crowd_swarm",
        grid_size=3,
        physical_side_cm=61.0,
        size_range_cm=(34.0, 78.0),
        steps=700,
        raw_refine_steps=160,
        batch_size=8,
        lr=0.024,
        raw_refine_lr=0.008,
        gbuffer_prob=0.30,
        distance_zoom_min=0.55,
        distance_zoom_prob=0.40,
        blur_max_sigma=2.0,
        blur_max_motion=10.0,
        shadow_prob=0.55,
        cutout_prob=0.25,
        attack_size_power=0.8,
        tv_weight=0.04,
        tv_ceiling=0.06,
        nps_weight=0.02,
        gamut_weight=0.06,
        editorial_smooth_weight=0.0,
        ink_budget=None,
        ink_budget_weight=0.0,
        init_mode="spectral_noise",
        param_style="ms_pixel",
        seed=202662,
    ),
    "micro_far": FpiV6Preset(
        name="micro_far",
        run_name="fpi_v6_micro_far",
        mode="standard",
        grid_size=1,
        physical_side_cm=24.0,
        size_range_cm=(11.0, 32.0),
        steps=700,
        raw_refine_steps=160,
        batch_size=8,
        lr=0.025,
        raw_refine_lr=0.008,
        gbuffer_prob=0.35,
        distance_zoom_min=0.36,
        distance_zoom_prob=0.72,
        blur_max_sigma=2.8,
        blur_max_motion=15.0,
        shadow_prob=0.68,
        cutout_prob=0.38,
        attack_size_power=2.2,
        tv_weight=0.055,
        tv_ceiling=0.045,
        nps_weight=0.02,
        gamut_weight=0.06,
        editorial_smooth_weight=0.0,
        ink_budget=None,
        ink_budget_weight=0.0,
        init_mode="spectral_noise",
        param_style="ms_pixel",
        seed=202663,
    ),
    "editorial_stealth": FpiV6Preset(
        name="editorial_stealth",
        run_name="fpi_v6_editorial_stealth",
        mode="standard",
        grid_size=1,
        physical_side_cm=61.0,
        size_range_cm=(22.0, 70.0),
        steps=700,
        raw_refine_steps=140,
        batch_size=8,
        lr=0.020,
        raw_refine_lr=0.006,
        gbuffer_prob=0.32,
        distance_zoom_min=0.45,
        distance_zoom_prob=0.55,
        blur_max_sigma=2.2,
        blur_max_motion=12.0,
        shadow_prob=0.60,
        cutout_prob=0.30,
        attack_size_power=1.4,
        tv_weight=0.14,
        tv_ceiling=0.016,
        nps_weight=0.03,
        gamut_weight=0.12,
        editorial_smooth_weight=0.06,
        ink_budget=0.38,
        ink_budget_weight=28.0,
        init_mode="white_noise",
        param_style="ms_pixel",
        seed=202664,
    ),
    "night_vision": FpiV6Preset(
        name="night_vision",
        run_name="fpi_v6_night_vision",
        mode="standard",
        grid_size=1,
        physical_side_cm=61.0,
        size_range_cm=(16.0, 70.0),
        steps=750,
        raw_refine_steps=180,
        batch_size=8,
        lr=0.024,
        raw_refine_lr=0.007,
        gbuffer_prob=0.35,
        distance_zoom_min=0.40,
        distance_zoom_prob=0.60,
        blur_max_sigma=2.4,
        blur_max_motion=13.0,
        shadow_prob=0.65,
        cutout_prob=0.30,
        attack_size_power=1.8,
        tv_weight=0.055,
        tv_ceiling=0.045,
        nps_weight=0.02,
        gamut_weight=0.06,
        editorial_smooth_weight=0.0,
        ink_budget=None,
        ink_budget_weight=0.0,
        init_mode="spectral_noise",
        param_style="ms_pixel",
        seed=202665,
        dark_prob=0.72,
    ),
}


def apply_dark_space_eot(frames: torch.Tensor, *, deterministic: bool = False) -> torch.Tensor:
    """Differentiable low-light, shadow-crush, high-ISO noise, and IR/moonlight EOT."""
    bsz, _, h, w = frames.shape
    dev = frames.device
    if deterministic:
        g = torch.Generator(device=dev).manual_seed(202665)
        x = frames.clamp_min(1e-5).pow(1.28) * 0.14
        return (x + torch.randn(x.shape, generator=g, device=dev) * 0.026).clamp(0.0, 1.0)

    log_gain = torch.empty((bsz, 1, 1, 1), device=dev).uniform_(math.log(0.075), math.log(0.45))
    gain = log_gain.exp()
    gamma = torch.empty((bsz, 1, 1, 1), device=dev).uniform_(1.05, 1.50)
    x = frames.clamp_min(1e-5).pow(gamma) * gain

    mode_u = torch.rand((bsz,), device=dev)
    luma = (0.2126 * x[:, 0:1] + 0.7152 * x[:, 1:2] + 0.0722 * x[:, 2:3]).repeat(1, 3, 1, 1)
    ir_mask = (mode_u < 0.30).view(bsz, 1, 1, 1)
    x = torch.where(ir_mask, luma, x)

    moon_mask = ((mode_u >= 0.30) & (mode_u < 0.60)).view(bsz, 1, 1, 1)
    sodium_mask = ((mode_u >= 0.60) & (mode_u < 0.80)).view(bsz, 1, 1, 1)
    moon = torch.tensor([0.68, 0.85, 1.24], device=dev).view(1, 3, 1, 1)
    sodium = torch.tensor([1.28, 0.94, 0.60], device=dev).view(1, 3, 1, 1)
    x = torch.where(moon_mask, x * moon, torch.where(sodium_mask, x * sodium, x))

    if float(torch.rand(1, device=dev).item()) < 0.30:
        yy = torch.linspace(-1.0, 1.0, h, device=dev).view(1, 1, h, 1)
        xx = torch.linspace(-1.0, 1.0, w, device=dev).view(1, 1, 1, w)
        cx = torch.empty((bsz, 1, 1, 1), device=dev).uniform_(-0.45, 0.45)
        cy = torch.empty((bsz, 1, 1, 1), device=dev).uniform_(-0.45, 0.45)
        r2 = (xx - cx).pow(2) + (yy - cy).pow(2)
        beam = 0.20 + 1.45 * torch.exp(-r2 / 0.38)
        x = x * beam

    shot = torch.empty((bsz, 1, 1, 1), device=dev).uniform_(0.008, 0.025)
    read = torch.empty((bsz, 1, 1, 1), device=dev).uniform_(0.008, 0.032)
    noise = torch.randn_like(x) * (read + shot * x.clamp_min(1e-4).sqrt())
    return (x + noise).clamp(0.0, 1.0)


def load_gbuffer_bank(bank_dir: Path, *, min_mask_px: int = 450) -> list[Dust2GBufferView]:
    """Load pre-baked 3D OptiX poster G-buffers from `bank_dir`, dropping occluded views."""
    views: list[Dust2GBufferView] = []
    if not bank_dir.is_dir():
        return views
    for path in sorted(bank_dir.glob("poster_*.pt")):
        raw = torch.load(path, map_location="cpu", weights_only=True)
        mask = raw["mask"]
        box = tuple(float(c) for c in raw["patch_box"])
        if int((mask > 0.5).sum().item()) < min_mask_px:
            continue
        if (box[2] - box[0]) < 12.0 or (box[3] - box[1]) < 12.0:
            continue
        parts = path.stem.split("_")
        views.append(
            Dust2GBufferView(
                l_black=raw["l_black"],
                e_irrad=raw["e_irrad"],
                uv_grid=raw["uv_grid"],
                char_box=box,  # type: ignore[arg-type]
                patch_box=box,  # type: ignore[arg-type]
                agent_id=parts[1] if len(parts) > 1 else "mount",
                callout="dust2_a_site",
                distance_m=5.0,
                azimuth_deg=45.0,
                elevation_deg=6.0,
                mask=mask,
            )
        )
    return views


def compute_reg_loss(
    patch: torch.Tensor,
    preset: FpiV6Preset,
    printer: PrinterConfig,
    paper_white: torch.Tensor,
) -> tuple[torch.Tensor, float, float, float, float]:
    """Printability, smoothness, gamut, and optional CMYK ink budget regularizer."""
    tv = compute_tv_loss(patch)
    tv_ex = F.relu(tv - preset.tv_ceiling)
    nps = compute_nps_loss(patch)
    gamut = compute_epson_gamut_loss(patch)
    refl = apply_printer_model(patch, printer, None, deterministic=True)
    ink_loss, ink_cmyk, _ = compute_ink_budget_loss(
        refl, preset.ink_budget, preset.ink_budget_weight, metric="cmyk", paper_white=paper_white
    )
    loss = (
        preset.tv_weight * (tv + 4.0 * tv_ex)
        + preset.nps_weight * nps
        + preset.gamut_weight * gamut
        + ink_loss
    )
    if preset.editorial_smooth_weight > 0.0:
        loss = loss + preset.editorial_smooth_weight * compute_editorial_smoothness_loss(patch)
    return loss, float(tv.item()), float(nps.item()), float(gamut.item()), ink_cmyk


def validation_stress_score(
    patch: torch.Tensor,
    val_photos: list[PreparedFpiPhoto],
    drapes: list[BakedDrape],
    gbuffer_val: list[Dust2GBufferView],
    ensemble: YOLOEnsemble,
    printer: PrinterConfig,
    preset: FpiV6Preset,
) -> float:
    """Multi-stress validation failure (lower is better): 61/30/20cm clean+motion + 3D oblique."""
    sizes = (20.0, 30.0, 61.0) if preset.name != "crowd_swarm" else (45.0, 61.0)
    total, count = 0.0, 0
    val_models = ensemble.models[:4]
    dev = patch.device
    with torch.no_grad():
        for side_cm in sizes:
            det_cfg = CompositeConfig(
                deterministic=True,
                media="paper",
                fpi_mode="poster_wall",
                fpi_physical_side_cm=side_cm,
            )
            for start in range(0, min(len(val_photos), 16), 8):
                photos = val_photos[start : start + 8]
                d_sub = [drapes[(start + i) % len(drapes)] for i in range(len(photos))]
                batch = composite_batch(patch, photos, d_sub, printer, det_cfg, None, "fpi")
                bsz = batch.frames.shape[0]
                sig = torch.full((bsz,), 0.8, device=dev)
                mlen = torch.full((bsz,), 10.0, device=dev)
                ang = torch.full((bsz,), math.radians(30.0), device=dev)
                blurred = defocus_motion_blur(batch.frames.float(), sig, mlen, ang).clamp(0.0, 1.0)
                eval_sets = [batch.frames, blurred]
                if preset.dark_prob > 0.0:
                    dark_iso = apply_dark_space_eot(batch.frames.float(), deterministic=True)
                    luma = (
                        0.2126 * batch.frames[:, 0:1]
                        + 0.7152 * batch.frames[:, 1:2]
                        + 0.0722 * batch.frames[:, 2:3]
                    ).clamp_min(1e-5)
                    g_ir = torch.Generator(device=dev).manual_seed(202666)
                    ir_dark = (
                        luma.pow(1.25).repeat(1, 3, 1, 1) * 0.16
                        + torch.randn(batch.frames.shape, generator=g_ir, device=dev) * 0.024
                    ).clamp(0.0, 1.0)
                    eval_sets.extend((dark_iso, ir_dark))
                for frames in eval_sets:
                    for model in val_models:
                        with torch.autocast("cuda", dtype=torch.bfloat16):
                            boxes, probs = model.forward_raw(frames)
                        _, fail = compute_fpi_v6_loss(
                            probs.float(),
                            boxes.float(),
                            batch.masks,
                            0,
                            mode=preset.mode,
                            grid_size=preset.grid_size,
                        )
                        total += float(fail.sum().item())
                        count += int(fail.numel())
        if gbuffer_val:
            sub = gbuffer_val[:8]
            lb = torch.stack([v.l_black for v in sub]).to(dev)
            ei = torch.stack([v.e_irrad for v in sub]).to(dev)
            ug = torch.stack([v.uv_grid for v in sub]).to(dev)
            mk = torch.stack([v.mask for v in sub if v.mask is not None]).to(dev)
            det_eot = Dust2GBufferEoT(deterministic=True)
            frames, masks = composite_gbuffer_batch_masked(patch, lb, ei, ug, mk, printer, det_eot)
            assert masks is not None
            gb_sets = [frames]
            if preset.dark_prob > 0.0:
                gb_sets.append(apply_dark_space_eot(frames.float(), deterministic=True))
            for g_frames in gb_sets:
                for model in val_models:
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        boxes, probs = model.forward_raw(g_frames)
                    _, fail = compute_fpi_v6_loss(
                        probs.float(),
                        boxes.float(),
                        masks,
                        0,
                        mode=preset.mode,
                        grid_size=preset.grid_size,
                    )
                    total += float(fail.sum().item()) * 1.5
                    count += int(fail.numel())
    return total / max(count, 1)
