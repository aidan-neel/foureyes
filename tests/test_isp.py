"""Tests for the differentiable printer model and camera ISP."""

from __future__ import annotations

import pytest
import torch

from yolo_patch_forge.config import (
    CameraCalibrationProfile,
    ISPConfig,
    PrinterConfig,
    TonemapMode,
)
from yolo_patch_forge.sim3d.isp import (
    apply_camera_isp,
    apply_printer_model,
    kelvin_to_rgb_gains,
    linear_to_srgb,
    srgb_to_linear,
)


def _image(seed: int = 0, batch: int = 2, size: int = 32) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)

    return torch.rand((batch, 3, size, size), generator=generator)


def _calibration(noise_std: float) -> CameraCalibrationProfile:
    return CameraCalibrationProfile(
        session_ids=["s1"],
        frame_count=10,
        mean_luma=0.4,
        black_p02=0.03,
        white_p98=0.95,
        estimated_noise_std=noise_std,
        laplacian_sharpness=120.0,
        rgb_channel_gains=(1.1, 1.0, 0.9),
    )


def test_srgb_round_trip_is_identity_within_tolerance() -> None:
    x = torch.linspace(0.0, 1.0, 101)

    assert torch.allclose(linear_to_srgb(srgb_to_linear(x)), x, atol=1e-5)


def test_transfer_functions_have_finite_gradients_at_zero() -> None:
    x = torch.zeros(4, requires_grad=True)
    (srgb_to_linear(x).sum() + linear_to_srgb(x).sum()).backward()

    assert x.grad is not None
    assert torch.isfinite(x.grad).all()


def test_kelvin_gains_are_neutral_at_6600k_and_warm_or_cool_elsewhere() -> None:
    neutral = kelvin_to_rgb_gains(6600.0)
    warm = kelvin_to_rgb_gains(3200.0)
    cool = kelvin_to_rgb_gains(10000.0)

    assert neutral == pytest.approx((1.0, 1.0, 1.0), abs=0.02)
    assert warm[1] == 1.0
    assert warm[0] > 1.0 > warm[2]
    assert cool[2] > 1.0 > cool[0]


def test_printer_model_maps_into_paper_dynamic_range() -> None:
    cfg = PrinterConfig()
    out = apply_printer_model(_image(), cfg, deterministic=True)

    floor = srgb_to_linear(torch.tensor(cfg.black_floor)).item()
    ceil = srgb_to_linear(torch.tensor(cfg.white_ceil)).item()
    assert out.shape == (2, 3, 32, 32)
    assert out.dtype == torch.float32
    assert out.min().item() >= floor - 1e-4
    assert out.max().item() <= ceil + 1e-4


def test_printer_model_is_deterministic_with_seeded_generator() -> None:
    cfg = PrinterConfig()
    first = apply_printer_model(_image(), cfg, rng=torch.Generator().manual_seed(3))
    second = apply_printer_model(_image(), cfg, rng=torch.Generator().manual_seed(3))

    assert torch.equal(first, second)


def test_printer_model_propagates_finite_nonzero_gradients() -> None:
    patch = _image().requires_grad_(True)
    apply_printer_model(
        patch, PrinterConfig(), rng=torch.Generator().manual_seed(1)
    ).sum().backward()

    assert patch.grad is not None
    assert torch.isfinite(patch.grad).all()
    assert patch.grad.abs().sum().item() > 0.0


@pytest.mark.parametrize("mode", ["aces", "reinhard", "clamp"])
def test_camera_isp_outputs_bounded_srgb_for_hdr_input(mode: TonemapMode) -> None:
    cfg = ISPConfig(tonemap_mode=mode, jpeg_prob=1.0, motion_blur_prob=1.0)
    hdr = _image() * 4.0
    out = apply_camera_isp(hdr, cfg, rng=torch.Generator().manual_seed(0))

    assert out.shape == hdr.shape
    assert out.min().item() >= 0.0
    assert out.max().item() <= 1.0


def test_camera_isp_is_deterministic_when_seeded_or_flagged() -> None:
    cfg = ISPConfig(jpeg_prob=1.0, motion_blur_prob=1.0)
    linear = _image()
    seeded_a = apply_camera_isp(linear, cfg, rng=torch.Generator().manual_seed(9))
    seeded_b = apply_camera_isp(linear, cfg, rng=torch.Generator().manual_seed(9))
    flagged_a = apply_camera_isp(linear, cfg, deterministic=True)
    flagged_b = apply_camera_isp(linear, cfg, deterministic=True)

    assert torch.equal(seeded_a, seeded_b)
    assert torch.equal(flagged_a, flagged_b)


def test_camera_isp_gradients_flow_through_blur_noise_and_jpeg() -> None:
    cfg = ISPConfig(jpeg_prob=1.0, motion_blur_prob=1.0, defocus_sigma_range=(1.0, 1.2))
    linear = _image().requires_grad_(True)
    out = apply_camera_isp(linear, cfg, _calibration(0.02), rng=torch.Generator().manual_seed(4))
    out.mean().backward()

    assert linear.grad is not None
    assert torch.isfinite(linear.grad).all()
    assert linear.grad.abs().sum().item() > 0.0


def test_calibrated_noise_level_scales_sensor_noise() -> None:
    cfg = ISPConfig(jpeg_prob=0.0, motion_blur_prob=0.0)
    linear = torch.full((1, 3, 64, 64), 0.2)
    clean = apply_camera_isp(linear, cfg, _calibration(0.0), rng=torch.Generator().manual_seed(5))
    noisy = apply_camera_isp(linear, cfg, _calibration(0.2), rng=torch.Generator().manual_seed(5))

    assert noisy.std().item() > clean.std().item()
