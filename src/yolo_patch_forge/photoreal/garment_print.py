"""Garment-conformed `v5` print anchoring: opaque underbase level and patch scale."""

from __future__ import annotations

import torch

from yolo_patch_forge.sim3d.isp import luminance

# Shoulder span a full-torso graphic spans, following the handheld-board 42 cm convention.
FULL_PRINT_SIDE_CM = 42.0
MIN_PRINT_SCALE = 0.25
UNDERBASE_EXPOSURE = 0.90


def anchor_underbase_irradiance(
    shading_rgb: torch.Tensor | None,
    garment_m: torch.Tensor,
    exposure_scale: float,
) -> torch.Tensor | None:
    """Lift a dark dye's fitted irradiance to the scene's diffuse white, keeping its folds.

    Dividing a near-black garment's radiance by its estimated albedo underestimates the light
    the garment sits in, so an opaque white DTG underbase would come out as dark grey mud. The
    underbase instead reflects the scene's diffuse white, modulated by the garment's own
    relative fold field, which keeps the hoodie's creases and sheen but restores print contrast.
    """
    if shading_rgb is None:
        return None
    weight = (garment_m > 0.35).float()
    level = float((luminance(shading_rgb) * weight).sum() / weight.sum().clamp_min(1.0))
    anchor = max(level, UNDERBASE_EXPOSURE * exposure_scale)

    return (shading_rgb * (anchor / max(level, 1e-3))).clamp(0.02, 2.2)


def print_scale_for_side(side_cm: float) -> float:
    """Fraction of a full-torso graphic to print for a requested garment print size."""
    return float(min(max(side_cm / FULL_PRINT_SIDE_CM, MIN_PRINT_SCALE), 1.0))


def scale_print_area(
    uv_sample: torch.Tensor, alpha: torch.Tensor, scale: float
) -> tuple[torch.Tensor, torch.Tensor]:
    """Print a sub-torso graphic when the configured side is below a full-torso one."""
    if scale >= 0.999:
        return uv_sample, alpha
    offset = uv_sample.new_tensor((0.0, -0.10 * scale)).view(1, 1, 1, 2)
    rel = (uv_sample - offset) / scale
    outside = (rel.abs().amax(dim=-1, keepdim=True) - 1.0).clamp_min(0.0)
    coverage = (1.0 - outside / 0.02).clamp(0.0, 1.0).permute(0, 3, 1, 2)

    return rel.clamp(-1.0, 1.0), alpha * coverage
