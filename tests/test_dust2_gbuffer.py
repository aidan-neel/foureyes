"""Unit tests for the Dust II 3D linear-light-transport G-buffer compositor & FNI loss."""

from __future__ import annotations

import torch

from yolo_patch_forge.attacks.dust2_gbuffer_trainer import compute_all_anchor_fni_loss
from yolo_patch_forge.config import PrinterConfig
from yolo_patch_forge.sim3d.dust2_gbuffer import (
    Dust2GBufferEoT,
    composite_gbuffer_batch,
    extract_gbuffer_from_passes,
    make_uv_ramp_texture,
)


def test_uv_ramp_and_gbuffer_extract_roundtrip() -> None:
    ramp = make_uv_ramp_texture(64)
    assert ramp.shape == (64, 64, 3)

    l_black = torch.full((3, 32, 32), 0.1)
    e_irrad = torch.zeros((3, 32, 32))
    e_irrad[:, 8:24, 8:24] = 0.8
    uv_albedo = torch.full((32, 32, 2), 0.5)
    uv_sub = make_uv_ramp_texture(16)[..., :2]
    uv_albedo[8:24, 8:24] = uv_sub
    l_white = l_black + e_irrad

    b_out, e_out, grid = extract_gbuffer_from_passes(l_black, l_white, uv_albedo)
    assert b_out.dtype == torch.float16
    assert torch.allclose(e_out.float(), e_irrad, atol=1e-2)

    expected = 2.0 * uv_sub - 1.0
    assert torch.allclose(grid[8:24, 8:24].float(), expected, atol=5e-3)


def test_composite_gbuffer_batch_differentiable_and_bounded() -> None:
    patch = torch.full((1, 3, 64, 64), 0.4, requires_grad=True)
    l_black = torch.full((2, 3, 64, 64), 0.15, dtype=torch.float16)
    e_irrad = torch.full((2, 3, 64, 64), 0.65, dtype=torch.float16)
    ramp = make_uv_ramp_texture(64)[..., :2] * 2.0 - 1.0
    uv_grid = ramp.unsqueeze(0).expand(2, -1, -1, -1).to(torch.float16)

    printer = PrinterConfig(profile="epson_enhanced_matte")
    rng = torch.Generator(device="cpu").manual_seed(7)
    eot = Dust2GBufferEoT(scale_out_range=(0.62, 1.0), far_blur_sigma_max=1.2)
    frames = composite_gbuffer_batch(patch, l_black, e_irrad, uv_grid, printer, eot, rng)
    assert frames.shape == (2, 3, 64, 64)
    assert torch.isfinite(frames).all()
    assert float(frames.detach().min()) >= 0.0 and float(frames.detach().max()) <= 1.0

    frames.mean().backward()
    assert patch.grad is not None
    assert torch.isfinite(patch.grad).all()
    assert float(patch.grad.abs().mean()) > 0.0


def test_all_anchor_fni_loss_monotonic_and_finite() -> None:
    high = torch.full((2, 100, 80), 0.01)
    high[:, 0, 0] = 0.85
    high[:, 1, 0] = 0.60
    high.requires_grad_(True)

    low = torch.full((2, 100, 80), 0.01)
    low[:, 0, 0] = 0.15
    low[:, 1, 0] = 0.10

    loss_hi = compute_all_anchor_fni_loss(high, target_class_id=0)
    loss_lo = compute_all_anchor_fni_loss(low, target_class_id=0)
    assert float(loss_hi.detach()) > float(loss_lo)

    loss_hi.backward()
    assert high.grad is not None
    assert float(high.grad[0, 0, 0]) > float(high.grad[0, 1, 0]) > 0.0


def test_letter_print_sheet_export(tmp_path) -> None:
    from PIL import Image

    from yolo_patch_forge.attacks.patch_io import save_letter_print_sheet, save_tiled_letter_pdf

    patch = torch.full((1, 3, 64, 64), 0.35)
    png_out = tmp_path / "sheet.png"
    pdf_out = tmp_path / "sheet.pdf"
    tiled_out = tmp_path / "tiled_2x2.pdf"
    save_letter_print_sheet(patch, png_out, pdf_path=pdf_out, side_cm=20.0, dpi=150)
    save_tiled_letter_pdf(patch, tiled_out, side_cm=34.0, dpi=150)

    assert png_out.is_file() and pdf_out.is_file() and tiled_out.is_file()
    with Image.open(png_out) as im:
        assert im.size == (1275, 1650)
        assert round(im.info["dpi"][0]) == 150
