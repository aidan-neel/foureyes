"""Tests for the Epson Enhanced Matte print model and the batched physical 3D EoT."""

from __future__ import annotations

import io
import time

import numpy as np
import pytest
import torch
from PIL import Image

from yolo_patch_forge.config import Phys3DEoTConfig, PrinterConfig
from yolo_patch_forge.sim3d.epson_matte import (
    apply_epson_enhanced_matte,
    compute_epson_gamut_loss,
    demichel_weights,
    epson_primaries,
    epson_soft_proof_srgb,
)
from yolo_patch_forge.sim3d.isp import apply_printer_model
from yolo_patch_forge.sim3d.physical_eot import Physical3DEoT
from yolo_patch_forge.sim3d.physical_optics import (
    defocus_motion_blur,
    jpeg_compress,
    lens_distort,
    mask_boxes,
)

EPSON = PrinterConfig(profile="epson_enhanced_matte")
EVERY_EFFECT = Phys3DEoTConfig(
    paper_border_prob=1.0,
    partial_cutoff_prob=0.0,
    occlusion_prob=1.0,
    mixed_lighting_prob=1.0,
    shadow_band_prob=1.0,
    specular_glare_prob=1.0,
    motion_blur_prob=1.0,
    jpeg_prob=1.0,
    chromatic_aberration_px_range=(1.0, 1.6),
    lens_k1_range=(-0.22, -0.1),
)


def _flat(color: tuple[float, float, float], size: int = 8) -> torch.Tensor:
    return torch.tensor(color).view(1, 3, 1, 1).expand(1, 3, size, size).clone()


def _proof_center(color: tuple[float, float, float]) -> torch.Tensor:
    return epson_soft_proof_srgb(_flat(color))[0, :, 4, 4]


def _chroma(rgb: torch.Tensor) -> float:
    return float(rgb.max() - rgb.min())


def test_matte_black_prints_as_lifted_gray_not_zero() -> None:
    black = _proof_center((0.0, 0.0, 0.0))

    assert torch.all(black > 0.16) and torch.all(black < 0.22)


def test_paper_white_prints_slightly_cool_and_below_one() -> None:
    white = _proof_center((1.0, 1.0, 1.0))

    assert torch.all(white > 0.93) and torch.all(white < 0.99)
    assert white[2] > white[0]


@pytest.mark.parametrize("neon", [(0.0, 1.0, 1.0), (1.0, 0.0, 1.0)])
def test_neon_colors_are_compressed_into_matte_gamut(neon: tuple[float, float, float]) -> None:
    proof = _proof_center(neon)

    # UltraChrome PRO12 reaches a matte cyan chroma near 0.62 in sRGB, against 1.0 for the
    # requested neon, and its lifted minimum keeps the print visibly matte rather than glowing.
    assert _chroma(proof) < 0.66
    assert proof.min() > 0.24


def test_gamut_loss_is_lower_for_earthy_colors_than_neon() -> None:
    earthy = [(0.45, 0.35, 0.25), (0.5, 0.5, 0.5), (0.35, 0.42, 0.3)]
    neon = [(0.0, 1.0, 1.0), (1.0, 0.0, 1.0), (0.0, 1.0, 0.0)]
    earthy_loss = max(float(compute_epson_gamut_loss(_flat(c))) for c in earthy)
    neon_loss = min(float(compute_epson_gamut_loss(_flat(c))) for c in neon)

    assert earthy_loss < neon_loss


def test_ultrachrome_pro12_primaries_keep_a_wide_but_matte_gamut() -> None:
    """Bright OBA paper white, extended-gamut inks, and a lifted matte-black density."""
    primaries = epson_primaries()
    matte_black = primaries[8:]

    assert primaries[0].tolist() == pytest.approx([0.92, 0.93, 0.95])
    assert primaries[0, 2] > primaries[0, 0]
    assert matte_black.min().item() > 0.015
    assert matte_black.max().item() < 0.03
    assert primaries[5].argmax().item() == 1
    assert primaries[6].argmax().item() == 0
    assert primaries[3].argmax().item() == 2
    assert _chroma(_proof_center((0.0, 1.0, 1.0))) > 0.58


def test_demichel_weights_are_a_partition_of_unity() -> None:
    ink = torch.rand((2, 4, 5, 5), generator=torch.Generator().manual_seed(1))
    weights = demichel_weights(ink)

    assert weights.shape == (2, 16, 5, 5)
    assert torch.allclose(weights.sum(dim=1), torch.ones(2, 5, 5), atol=1e-6)


def test_epson_model_has_finite_nonzero_gradients_including_extremes() -> None:
    patch = torch.rand((2, 3, 16, 16), generator=torch.Generator().manual_seed(2))
    patch[:, :, :4] = 0.0
    patch[:, :, -4:] = 1.0
    patch.requires_grad_(True)

    loss = apply_epson_enhanced_matte(patch, torch.Generator().manual_seed(3)).mean()
    loss = loss + compute_epson_gamut_loss(patch)
    loss.backward()

    assert patch.grad is not None
    assert torch.isfinite(patch.grad).all()
    assert patch.grad.abs().sum() > 0


def test_stochastic_print_varies_with_seed_and_repeats_with_same_seed() -> None:
    patch = torch.rand((2, 3, 16, 16), generator=torch.Generator().manual_seed(4))

    def run(seed: int) -> torch.Tensor:
        return apply_epson_enhanced_matte(patch, torch.Generator().manual_seed(seed))

    assert torch.equal(run(5), run(5))
    assert not torch.allclose(run(5), run(6))


def test_printer_model_dispatches_to_epson_profile() -> None:
    patch = torch.rand((1, 3, 8, 8), generator=torch.Generator().manual_seed(7))
    expected = apply_epson_enhanced_matte(patch, deterministic=True)

    assert torch.allclose(apply_printer_model(patch, EPSON, deterministic=True), expected)
    assert not torch.allclose(
        apply_printer_model(patch, PrinterConfig(), deterministic=True), expected
    )


def test_mask_boxes_frame_the_mask_with_pixel_edges() -> None:
    mask = torch.zeros(2, 1, 10, 12)
    mask[0, 0, 2:5, 3:9] = 1.0

    assert mask_boxes(mask) == [(3.0, 2.0, 9.0, 5.0), (0.0, 0.0, 0.0, 0.0)]


def _pil_jpeg_error(image: torch.Tensor, quality: int) -> float:
    pixels = (image.permute(1, 2, 0).numpy() * 255.0).round().astype(np.uint8)
    buffer = io.BytesIO()
    Image.fromarray(pixels).save(buffer, format="JPEG", quality=quality, subsampling=2)
    decoded = np.asarray(Image.open(buffer), dtype=np.float32)

    return float(np.abs(decoded - pixels).mean() / 255.0)


def test_dct_jpeg_matches_pil_420_error_and_grows_as_quality_drops() -> None:
    generator = torch.Generator().manual_seed(8)
    image = torch.rand((1, 3, 4, 4), generator=generator)
    image = torch.nn.functional.interpolate(image, size=32, mode="bilinear")
    errors = []
    for quality in (95, 60, 20):
        decoded = jpeg_compress(image, torch.full((1,), float(quality)))
        error = (decoded - image).abs().mean().item()
        errors.append(error)

        assert error == pytest.approx(_pil_jpeg_error(image[0], quality), rel=0.25, abs=2e-3)

    assert errors[0] < errors[1] < errors[2]


@pytest.mark.parametrize("stage", ["lens", "blur", "jpeg"])
def test_optics_stages_pass_gradients(stage: str) -> None:
    image = torch.rand((2, 3, 32, 32), generator=torch.Generator().manual_seed(9))
    image.requires_grad_(True)
    ones = torch.ones(2)

    if stage == "lens":
        out = lens_distort(image, -0.2 * ones, 1.5 * ones)
    elif stage == "blur":
        out = defocus_motion_blur(image, 1.5 * ones, 9.0 * ones, 0.7 * ones)
    else:
        out = jpeg_compress(image, 40.0 * ones)

    (out * torch.linspace(0.0, 1.0, 32)).sum().backward()

    assert image.grad is not None
    assert torch.isfinite(image.grad).all() and image.grad.abs().sum() > 0


def _scene(batch: int, size: int, device: str = "cpu") -> tuple[torch.Tensor, torch.Tensor]:
    generator = torch.Generator().manual_seed(10)
    patch = torch.rand((1, 3, 48, 48), generator=generator).to(device)
    backgrounds = 0.2 + 0.6 * torch.rand((batch, 3, size, size), generator=generator)

    return patch.requires_grad_(True), backgrounds.to(device)


def _assert_valid_boxes(boxes: list[tuple[float, float, float, float]], size: int) -> None:
    for x0, y0, x1, y1 in boxes:
        assert 0.0 <= x0 < x1 <= size
        assert 0.0 <= y0 < y1 <= size


def test_phys3d_eot_outputs_bounded_frames_boxes_and_masks() -> None:
    patch, backgrounds = _scene(batch=4, size=96)
    eot = Physical3DEoT(Phys3DEoTConfig(partial_cutoff_prob=0.0), EPSON)
    out, boxes, masks = eot.forward(patch, backgrounds, generator=torch.Generator().manual_seed(0))

    assert out.shape == (4, 3, 96, 96)
    assert masks.shape == (4, 1, 96, 96)
    assert out.min() >= 0.0 and out.max() <= 1.0
    assert len(boxes) == 4
    _assert_valid_boxes(boxes, 96)


def test_phys3d_eot_gradients_reach_patch_through_every_effect() -> None:
    patch, backgrounds = _scene(batch=3, size=96)
    eot = Physical3DEoT(EVERY_EFFECT, EPSON)
    out, _, masks = eot.forward(patch, backgrounds, generator=torch.Generator().manual_seed(1))
    (out * masks).sum().backward()

    assert patch.grad is not None
    assert torch.isfinite(patch.grad).all()
    assert patch.grad.abs().sum() > 0


def test_phys3d_eot_repeats_with_the_same_seed() -> None:
    patch, backgrounds = _scene(batch=2, size=64)
    eot = Physical3DEoT(Phys3DEoTConfig(), EPSON)

    def run() -> torch.Tensor:
        return eot.forward(patch, backgrounds, generator=torch.Generator().manual_seed(2))[0]

    assert torch.equal(run(), run())


def test_phys3d_eot_places_fni_patch_inside_target_boxes() -> None:
    patch, backgrounds = _scene(batch=2, size=128)
    targets = [(20.0, 30.0, 70.0, 120.0), (60.0, 10.0, 120.0, 70.0)]
    cfg = Phys3DEoTConfig(paper_border_prob=0.0)
    _, boxes, _ = Physical3DEoT(cfg, EPSON).forward(
        patch, backgrounds, targets, mode="fni", generator=torch.Generator().manual_seed(3)
    )

    for (x0, y0, x1, y1), (tx0, ty0, tx1, ty1) in zip(boxes, targets, strict=True):
        cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0
        assert tx0 < cx < tx1 and ty0 < cy < ty1
        assert (x1 - x0) < (tx1 - tx0)


def test_phys3d_eot_rejects_fni_without_one_target_box_per_background() -> None:
    patch, backgrounds = _scene(batch=2, size=64)

    with pytest.raises(ValueError, match="one target box per background"):
        Physical3DEoT(Phys3DEoTConfig(), EPSON).forward(patch, backgrounds, mode="fni")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="throughput benchmark needs CUDA")
def test_phys3d_eot_cuda_throughput_at_batch_16_640px() -> None:
    patch, backgrounds = _scene(batch=16, size=640, device="cuda")
    patch = torch.nn.functional.interpolate(patch.detach(), size=300).requires_grad_(True)
    eot = Physical3DEoT(Phys3DEoTConfig(), EPSON)
    generator = torch.Generator().manual_seed(4)

    def step() -> None:
        out, _, _ = eot.forward(patch, backgrounds, generator=generator)
        out.mean().backward()

    for _ in range(3):
        step()

    torch.cuda.synchronize()
    start = time.perf_counter()
    iterations = 8
    for _ in range(iterations):
        step()

    torch.cuda.synchronize()
    samples_per_sec = iterations * 16 / (time.perf_counter() - start)
    print(f"phys3d_eot fwd+bwd throughput: {samples_per_sec:.1f} samples/sec (B=16, 640x640)")

    assert samples_per_sec > 10.0


def test_saved_pngs_carry_srgb_icc_and_exact_physical_dimensions(tmp_path) -> None:
    from PIL import ImageCms

    from yolo_patch_forge.attacks.patch_io import save_patch_pngs, srgb_icc_profile

    patch = torch.full((1, 3, 64, 64), 0.42)
    raw_path, print_path = tmp_path / "raw.png", tmp_path / "print.png"
    printer = PrinterConfig(
        profile="epson_enhanced_matte", physical_width_cm=30.0, physical_height_cm=30.0
    )
    save_patch_pngs(patch, raw_path, print_path, printer)

    with Image.open(raw_path) as raw:
        assert raw.info["icc_profile"] == srgb_icc_profile()
    with Image.open(print_path) as printed:
        profile = ImageCms.ImageCmsProfile(io.BytesIO(printed.info["icc_profile"]))
        dpi = float(printed.info["dpi"][0])
        assert profile.profile.xcolor_space.strip().lower() == "rgb"
        assert dpi == pytest.approx(300.0, abs=0.5)
        assert printed.size[0] / dpi * 2.54 == pytest.approx(30.0, abs=0.1)
        assert printed.size[1] / dpi * 2.54 == pytest.approx(30.0, abs=0.1)


def test_letter_print_sheet_png_carries_srgb_icc_and_letter_dpi(tmp_path) -> None:
    from yolo_patch_forge.attacks.patch_io import save_letter_print_sheet, srgb_icc_profile

    sheet_path = tmp_path / "sheet.png"
    save_letter_print_sheet(torch.full((1, 3, 32, 32), 0.6), sheet_path)

    with Image.open(sheet_path) as sheet:
        assert sheet.info["icc_profile"] == srgb_icc_profile()
        assert float(sheet.info["dpi"][0]) == pytest.approx(300.0, abs=0.5)
        assert sheet.size[0] / 300.0 * 2.54 == pytest.approx(8.5 * 2.54, abs=0.2)
