"""CPU-only unit tests for garment print anchoring, coloured light fields, and camera grain."""

from __future__ import annotations

from dataclasses import replace

import pytest
import torch

from yolo_patch_forge.photoreal.compositor_fx import apply_camera_matching
from yolo_patch_forge.photoreal.config import CompositeConfig
from yolo_patch_forge.photoreal.garment_print import (
    anchor_underbase_irradiance,
    print_scale_for_side,
    scale_print_area,
)
from yolo_patch_forge.photoreal.paper_geometry import rgb_spatial_modulation
from yolo_patch_forge.photoreal.photo_analysis import PhotoLightingStats

SIZE = 96
LIGHTING = PhotoLightingStats(
    light_rgb=(1.0, 1.0, 1.0),
    light_dir_xy=(-0.3, -0.8),
    exposure_scale=0.8,
    black_floor=0.0,
    blur_sigma=0.4,
    noise_std=0.0,
)


def test_dark_garment_underbase_anchors_to_scene_light_and_keeps_folds() -> None:
    shading = torch.full((1, 3, 64, 64), 0.25)
    shading[:, :, :, 32:] = 0.15
    garment = torch.ones((1, 1, 64, 64))

    lifted = anchor_underbase_irradiance(shading, garment, 0.6)

    assert lifted is not None
    assert float(lifted.mean()) == pytest.approx(0.90 * 0.6, rel=0.02)
    left, right = float(lifted[..., :32].mean()), float(lifted[..., 32:].mean())
    assert right / left == pytest.approx(0.15 / 0.25, rel=0.02)
    assert anchor_underbase_irradiance(None, garment, 0.6) is None


def test_v5_default_print_side_keeps_the_full_torso_print() -> None:
    uv = torch.zeros((1, SIZE, SIZE, 2))
    alpha = torch.ones((1, 1, SIZE, SIZE))

    same_uv, same_alpha = scale_print_area(uv, alpha, print_scale_for_side(101.6))

    assert torch.equal(same_uv, uv)
    assert torch.equal(same_alpha, alpha)
    small = print_scale_for_side(21.0)
    assert 0.4 < small < 0.6
    edge_uv = torch.full((1, SIZE, SIZE, 2), 0.9)
    _, shrunk = scale_print_area(edge_uv, alpha, small)
    assert shrunk.shape == alpha.shape
    assert float(shrunk.max()) == 0.0
    _, centre = scale_print_area(torch.zeros_like(edge_uv), alpha, small)
    assert float(centre.min()) == 1.0


def test_spatial_modulation_keeps_coloured_light_falloff() -> None:
    image = torch.zeros((1, 3, 64, 64))
    image[:, 0], image[:, 1], image[:, 2] = 0.55, 0.35, 0.20
    image[:, :, :, 32:] = torch.tensor((0.20, 0.35, 0.55)).view(1, 3, 1, 1)
    region = torch.ones((1, 1, 64, 64))

    mod = rgb_spatial_modulation(image, region, lo=0.65, hi=1.40, blend=0.55, sigma_px=4.0)

    warm_left = mod[0, :, :, 8:20].mean(dim=(1, 2))
    cool_right = mod[0, :, :, 44:56].mean(dim=(1, 2))
    assert float(warm_left[0]) > float(warm_left[2]) + 0.2
    assert float(cool_right[2]) > float(cool_right[0]) + 0.2


def test_camera_grain_is_luminance_dominant_not_rgb_static() -> None:
    flat = torch.full((1, 3, 64, 64), 0.5)
    cfg = CompositeConfig(
        deterministic=True,
        media="paper",
        match_blur=False,
        match_noise=True,
        jpeg_prob=0.0,
        color_spill_strength=0.0,
    )
    lighting = replace(LIGHTING, noise_std=0.02)

    out = apply_camera_matching(flat, torch.ones((1, 1, 64, 64)), lighting, cfg, None)
    noise = (out - flat)[0]

    assert float(noise.std()) > 0.008
    red, blue = noise[0].flatten(), noise[2].flatten()
    assert float(torch.corrcoef(torch.stack((red, blue)))[0, 1]) > 0.6
