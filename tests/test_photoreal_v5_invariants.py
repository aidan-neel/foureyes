"""CPU-only invariant tests for FNI v5 intrinsics, UV surface, compositor, and sources."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest
import torch

from yolo_patch_forge.config import PrinterConfig
from yolo_patch_forge.photoreal.clip_filter import load_safetensors_pure
from yolo_patch_forge.photoreal.coco_photos import (
    FniPhotoRecord,
    FpiPhotoRecord,
    PhotoSplitManifest,
    PreparedFniPhoto,
)
from yolo_patch_forge.photoreal.compositor import composite_fni_batch
from yolo_patch_forge.photoreal.compositor_fx import warp_drape
from yolo_patch_forge.photoreal.config import CompositeConfig
from yolo_patch_forge.photoreal.drape_render import BakedDrape
from yolo_patch_forge.photoreal.photo_analysis import PhotoLightingStats
from yolo_patch_forge.photoreal.shirt_surface import (
    ShirtIntrinsic,
    build_torso_height_and_uv,
    decompose_shirt_intrinsic,
    estimate_shirt_mtf_sigma,
)
from yolo_patch_forge.photoreal.stock_sources import (
    compute_phash64,
    normalize_creator_key,
    normalize_license,
    phash_hamming,
)
from yolo_patch_forge.sim3d.isp import linear_to_srgb, luminance, srgb_to_linear

SIZE = 256
FNI_SIZE = 64
LIGHT_PRESETS = ("soft_front", "left_key", "right_key", "top_diffuse")
LIGHTING = PhotoLightingStats(
    light_rgb=(1.0, 1.0, 1.0),
    light_dir_xy=(-0.35, -0.75),
    exposure_scale=1.0,
    black_floor=0.0,
    blur_sigma=0.0,
    noise_std=0.0,
)


def _grid(size: int = SIZE) -> tuple[np.ndarray, np.ndarray]:
    yy, xx = np.mgrid[0:size, 0:size]

    return yy.astype(np.float32), xx.astype(np.float32)


def _fold_field(xx: np.ndarray, yy: np.ndarray) -> np.ndarray:
    phase = xx * 0.055 + yy * 0.075

    return np.sin(phase) + 0.45 * np.sin(1.7 * phase + 0.8)


def _ellipse_mask() -> np.ndarray:
    yy, xx = _grid()
    inside = ((xx - SIZE / 2) / (0.44 * SIZE)) ** 2 + ((yy - SIZE / 2) / (0.46 * SIZE)) ** 2 <= 1.0

    return inside.astype(np.float32)


def _wrinkled_shirt(base: float, amp: float, *, specular: bool) -> np.ndarray:
    yy, xx = _grid()
    fold = _fold_field(xx, yy)
    value = base * np.clip(1.0 + amp * fold, 0.30, 1.80)
    value = value * (1.0 + 0.012 * np.sin(xx * 1.9) * np.sin(yy * 1.7))
    if specular:
        value = np.where(fold > 1.05, np.minimum(value + 45.0, 255.0), value)
    tint = (0.995, 0.985) if specular else (0.98, 1.02)
    rgb = np.stack((value, value * tint[0], value * tint[1]), axis=-1)

    return np.clip(rgb, 0.0, 255.0).astype(np.uint8)


def _shading_on(mask: np.ndarray, intrinsic: ShirtIntrinsic) -> np.ndarray:
    return intrinsic.shading_lin[mask > 0.35]


def test_light_shirt_decomposition_recovers_shading_specular_and_weave() -> None:
    mask = _ellipse_mask()
    intrinsic = decompose_shirt_intrinsic(_wrinkled_shirt(198.0, 0.42, specular=True), mask)
    shading = _shading_on(mask, intrinsic)
    weave = intrinsic.weave_hp[mask > 0.35]
    specular = intrinsic.specular_rgb[mask > 0.35]

    assert intrinsic.shirt_albedo_luma > 0.24
    assert float(shading.min()) < 0.7
    assert float(shading.max()) > 1.2
    assert float(np.median(shading)) == pytest.approx(1.0, abs=0.08)
    assert float(specular.max()) > 0.0
    assert float(np.median(weave)) == pytest.approx(1.0, abs=0.05)
    assert intrinsic.wrinkle_score > 0.2


def test_dark_shirt_decomposition_keeps_fold_contrast_instead_of_crushing() -> None:
    mask = _ellipse_mask()
    light = decompose_shirt_intrinsic(_wrinkled_shirt(198.0, 0.42, specular=True), mask)
    intrinsic = decompose_shirt_intrinsic(_wrinkled_shirt(44.0, 0.5, specular=False), mask)
    dark = _shading_on(mask, intrinsic)

    assert intrinsic.shirt_albedo_luma < 0.15
    assert float(np.median(dark)) == pytest.approx(1.0, abs=0.15)
    assert float(np.std(dark)) > 0.1
    assert float(np.std(dark)) > 0.5 * float(np.std(_shading_on(mask, light)))
    assert float(np.percentile(dark, 10)) > 0.1
    assert float(np.percentile(dark, 90) - np.percentile(dark, 10)) > 0.4


def test_torso_surface_uv_bends_line_across_fold_and_marks_creases() -> None:
    yy, xx = _grid()
    shading = np.clip(1.0 + 0.35 * np.sin(xx * 0.06 + yy * 0.07), 0.3, 1.8)
    distance = np.abs((xx - yy) / np.sqrt(2.0))
    shading = (shading * (1.0 - 0.75 * np.exp(-((distance / 9.0) ** 2)))).astype(np.float32)
    quad = np.array([[36.0, 30.0], [220.0, 30.0], [220.0, 226.0], [36.0, 226.0]], dtype=np.float32)
    garment = np.ones((SIZE, SIZE), dtype=np.float32)
    surface = build_torso_height_and_uv(quad, SIZE, SIZE, garment, shading, (-0.4, -0.7), None)
    assert bool(surface.inside_quad.any())

    v_row = surface.surface_uv_grid[128][surface.inside_quad[128]][:, 1]
    assert float(v_row.max() - v_row.min()) > 0.015
    assert float(surface.crease_visibility[surface.inside_quad].min()) < 0.85
    assert float(surface.height_field[surface.inside_quad].max()) > 0.0


def _edge_image(sigma: float) -> np.ndarray:
    edge = np.full((SIZE, SIZE, 3), 60.0, dtype=np.float32)
    edge[:, SIZE // 2 :, :] = 220.0
    if sigma > 0.0:
        edge = cv2.GaussianBlur(edge, (0, 0), sigma)

    return np.clip(edge, 0.0, 255.0).astype(np.uint8)


def test_mtf_sigma_grows_for_gaussian_blurred_edge() -> None:
    mask = np.ones((SIZE, SIZE), dtype=np.float32)
    box = (40.0, 40.0, 216.0, 216.0)
    sharp = estimate_shirt_mtf_sigma(_edge_image(0.0), mask, box)
    blurred = estimate_shirt_mtf_sigma(_edge_image(1.0), mask, box)

    assert sharp <= 0.45
    assert blurred > sharp + 0.15


def _synthetic_drape(resolution: int = 16) -> BakedDrape:
    ys, xs = np.mgrid[0:resolution, 0:resolution]
    uv = (np.stack((xs + 0.5, ys + 0.5), axis=-1) / resolution).astype(np.float32)
    ones = torch.ones((1, resolution, resolution), dtype=torch.float16)
    normals = torch.zeros((3, resolution, resolution), dtype=torch.float16)
    normals[2] = 1.0
    ramp = np.linspace(0.65, 1.0, resolution, dtype=np.float32)
    ao = torch.from_numpy(np.tile(ramp[None, :, None], (1, 1, resolution))).to(torch.float16)

    return BakedDrape(
        drape_id="synthetic_v5",
        kind="torso",
        uv=torch.from_numpy(uv).to(torch.float16),
        alpha=ones,
        normals=normals,
        ao=ao,
        depth=ones * 0.5,
        shading={preset: ones.repeat(3, 1, 1) for preset in LIGHT_PRESETS},
    )


def _prepared_fni_photo(
    base_srgb: float, *, garment_strip: bool = False, creases: bool = False
) -> PreparedFniPhoto:
    yy, xx = _grid(FNI_SIZE)
    value = base_srgb * (1.0 - 0.18 * ((xx - FNI_SIZE / 2) / FNI_SIZE) ** 2)
    image = np.stack((value, value, value), axis=0).astype(np.float32)
    albedo = srgb_to_linear(torch.from_numpy(image))
    uv_px = np.stack(((xx + 0.5) / FNI_SIZE, (yy + 0.5) / FNI_SIZE), axis=-1)
    surface = (uv_px * 2.0 - 1.0).astype(np.float32)
    garment = np.ones((FNI_SIZE, FNI_SIZE), dtype=np.float32)
    if garment_strip:
        garment[:, 28:36] = 0.0
    crease = np.ones((FNI_SIZE, FNI_SIZE), dtype=np.float32)
    if creases:
        crease = np.clip(0.95 - 0.45 * np.sin(xx * 0.55) ** 2, 0.35, 1.0)
    shading = np.clip(1.0 - 0.25 * ((xx - FNI_SIZE / 2) / FNI_SIZE) ** 2, 0.7, 1.0)
    shading_t = torch.from_numpy(shading.astype(np.float32))[None].to(torch.float16)

    return PreparedFniPhoto(
        image_id=7,
        image_srgb=torch.from_numpy(image).to(torch.float16),
        person_mask=torch.ones((1, FNI_SIZE, FNI_SIZE), dtype=torch.float16),
        limb_mask=torch.zeros((1, FNI_SIZE, FNI_SIZE), dtype=torch.float16),
        shirt_shading=shading_t,
        shirt_flow=torch.zeros((FNI_SIZE, FNI_SIZE, 2), dtype=torch.float16),
        homography_grid=torch.from_numpy(surface).to(torch.float16),
        quad_mask=torch.ones((1, FNI_SIZE, FNI_SIZE), dtype=torch.float16),
        gt_person_box=(4.0, 4.0, 60.0, 60.0),
        lighting=LIGHTING,
        garment_mask=torch.from_numpy(garment)[None].to(torch.float16),
        surface_uv_grid=torch.from_numpy(surface).to(torch.float16),
        crease_visibility=torch.from_numpy(crease)[None].to(torch.float16),
        shirt_albedo_rgb=albedo.to(torch.float16),
        shirt_shading_lin=shading_t,
        shirt_specular=torch.zeros((3, FNI_SIZE, FNI_SIZE), dtype=torch.float16),
        shirt_weave_hp=torch.ones((1, FNI_SIZE, FNI_SIZE), dtype=torch.float16),
        shirt_albedo_luma=float(np.median(albedo.mean(dim=0).numpy())),
        shirt_mtf_sigma=0.25,
    )


def _v5_config() -> CompositeConfig:
    return CompositeConfig(
        deterministic=True,
        media="cloth",
        fni_mode="v5",
        match_blur=False,
        match_noise=False,
        jpeg_prob=0.0,
        color_spill_strength=0.0,
        edge_feather_px=0.0,
    )


@pytest.mark.parametrize("base_srgb", [0.72, 0.17], ids=["light", "dark"])
def test_v5_composite_is_differentiable_and_bounded(base_srgb: float) -> None:
    photo = _prepared_fni_photo(base_srgb)
    patch = torch.full((1, 3, 16, 16), 0.95, requires_grad=True)
    frames, masks = composite_fni_batch(
        patch, [photo], [_synthetic_drape()], PrinterConfig(), _v5_config()
    )
    (frames.sum() + masks.sum()).backward()

    assert bool(torch.isfinite(frames).all())
    assert float(frames.detach().min()) >= 0.0
    assert float(frames.detach().max()) <= 1.0
    assert float(masks.max()) <= 1.0
    assert patch.grad is not None
    assert bool(torch.isfinite(patch.grad).all())
    assert float(patch.grad.abs().sum()) > 0.0


def _v5_white_ceiling(photo: PreparedFniPhoto, drape: BakedDrape) -> torch.Tensor:
    shading, specular = photo.shirt_shading_lin, photo.shirt_specular
    assert shading is not None and specular is not None
    _, _, w_ao, _, _, _ = warp_drape(
        drape, photo.homography_grid.float()[None], LIGHTING.light_dir_xy, torch.device("cpu")
    )
    sh = shading.float()[None]
    cfg = _v5_config()
    flatness = (1.0 - (sh - 1.0).abs() * 2.5).clamp(0.0, 1.0)
    ao_mod = 1.0 - 0.15 * cfg.drape_shading_weight * flatness * (1.0 - w_ao.clamp(0.2, 1.0))
    light_rgb = torch.tensor(LIGHTING.light_rgb).view(1, 3, 1, 1)
    irrad = (light_rgb * LIGHTING.exposure_scale * sh * ao_mod).clamp(0.02, 2.2)
    bf = LIGHTING.black_floor

    return (0.92 * irrad * (1.0 - bf) + bf + specular.float()[None]).clamp(0.0, 1.0)


def test_v5_dark_jacket_white_patch_is_legible_and_obeys_white_ceiling() -> None:
    photo = _prepared_fni_photo(0.17, creases=True)
    drape = _synthetic_drape()
    patch = torch.full((1, 3, 16, 16), 0.95)
    frames, masks = composite_fni_batch(patch, [photo], [drape], PrinterConfig(), _v5_config())

    assert photo.shirt_albedo_luma < 0.10
    interior = masks.detach() > 0.999
    assert bool(interior.any())
    composite_lin = srgb_to_linear(frames.detach())
    ceiling = _v5_white_ceiling(photo, drape)
    excess = (composite_lin - ceiling)[interior.expand(-1, 3, -1, -1)]
    assert float(excess.max()) <= 1e-4

    luma = luminance(composite_lin)[0, 0]
    albedo = photo.shirt_albedo_rgb
    assert albedo is not None
    dye = luminance(albedo.float()[None])[0, 0]
    patch_luma = luma[interior[0, 0]]
    dye_luma = dye[interior[0, 0]]
    assert float(patch_luma.median()) > 3.0 * float(dye_luma.median())

    spread = float(patch_luma.quantile(0.95) / patch_luma.quantile(0.05).clamp_min(1e-6))
    assert spread > 1.15


def test_v5_composite_never_paints_outside_garment_mask() -> None:
    photo = _prepared_fni_photo(0.72, garment_strip=True)
    patch = torch.full((1, 3, 16, 16), 0.2)
    frames, masks = composite_fni_batch(
        patch, [photo], [_synthetic_drape()], PrinterConfig(), _v5_config()
    )
    clean = linear_to_srgb(srgb_to_linear(photo.image_srgb.float()[None]))
    diff = (frames.detach() - clean).abs()

    assert float(masks.detach()[0, 0, :, 28:36].max()) == 0.0
    assert float(diff[0, :, :, 28:36].max()) < 1e-4
    assert float(diff[0, :, :, 0:20].max()) > 0.05


def _fni_record(image_id: int) -> FniPhotoRecord:
    return FniPhotoRecord(
        image_id=image_id,
        file_name=f"image_{image_id:012d}.jpg",
        width=FNI_SIZE,
        height=FNI_SIZE,
        bbox_xyxy=(10.0, 4.0, 54.0, 62.0),
        keypoints=[0.0] * 51,
        segmentation=[[10.0, 10.0, 54.0, 10.0, 54.0, 60.0, 10.0, 60.0]],
        torso_quad=[[12.0, 14.0], [52.0, 14.0], [52.0, 50.0], [12.0, 50.0]],
        plainness_score=0.5,
        person_count=1,
    )


def _fpi_record(image_id: int) -> FpiPhotoRecord:
    return FpiPhotoRecord(
        image_id=image_id,
        file_name=f"image_{image_id:012d}.jpg",
        width=FNI_SIZE,
        height=FNI_SIZE,
        placement_box_norm=(0.1, 0.1, 0.9, 0.9),
    )


def _manifest() -> PhotoSplitManifest:
    return PhotoSplitManifest(
        seed=5,
        fni_train=[_fni_record(1), _fni_record(2)],
        fni_val=[_fni_record(3)],
        fni_test=[_fni_record(4)],
        fpi_train=[_fpi_record(11)],
        fpi_val=[_fpi_record(12)],
        fpi_test=[_fpi_record(13)],
        fni_test_v1_burned=[90],
    )


@pytest.mark.parametrize("field", ["fni_train", "fni_val", "fni_test", "fni_test_v1_burned"])
def test_v5_manifest_rejects_fni_test_v2_burned_collision(field: str) -> None:
    manifest = _manifest()
    manifest.verify_disjoint()

    with pytest.raises(ValueError, match="FNI"):
        manifest.model_copy(update={"fni_test_v2_burned": [501], field: [501]}).verify_disjoint()


@pytest.mark.parametrize(
    ("label", "expected"),
    [
        ("cc0", "cc0"),
        ("pdm", "pdm"),
        ("by", "by"),
        ("by-sa", "by-sa"),
        ("CC BY-SA 4.0", "by-sa"),
        ("Public domain", "pdm"),
        ("CC BY-NC 4.0", None),
        ("CC BY-ND 3.0", None),
        ("All rights reserved", None),
        ("Fair use", None),
        ("", None),
    ],
)
def test_normalize_license_enforces_strict_allow_list(label: str, expected: str | None) -> None:
    assert normalize_license(label) == expected


def test_phash64_separates_identical_near_and_unrelated_images() -> None:
    yy, xx = _grid(128)
    base = np.clip(60.0 + 120.0 * np.sin(xx / 17.0) * np.cos(yy / 23.0), 0.0, 255.0)
    rgb = np.stack((base, 0.9 * base + 10.0, 0.8 * base + 20.0), axis=-1).astype(np.uint8)
    digest = compute_phash64(rgb)
    rng = np.random.default_rng(3)
    perturbed = np.clip(rgb.astype(np.int16) + rng.integers(-2, 3, rgb.shape), 0, 255)
    noise = rng.integers(0, 256, rgb.shape, dtype=np.uint8)

    assert len(digest) == 16
    assert digest == digest.lower()
    assert phash_hamming(digest, digest) == 0
    assert phash_hamming(digest, compute_phash64(perturbed.astype(np.uint8))) <= 6
    assert phash_hamming(digest, compute_phash64(noise)) > 10


def test_normalize_creator_key_strips_html_markup() -> None:
    assert normalize_creator_key("<a href='x'>Jane Doe</a>", "https://example.com/a") == "jane doe"
    assert normalize_creator_key("  Jane   Doe ", "https://example.com/a") == "jane doe"


def _write_tiny_safetensors(path: Path) -> dict[str, torch.Tensor]:
    tensors = {
        "f32": torch.tensor([[1.5, -2.25], [0.125, 3.0]], dtype=torch.float32),
        "f16": torch.tensor([0.5, -1.25, 2.0], dtype=torch.float16),
        "bf16": torch.tensor([1.5, -2.0, 0.25], dtype=torch.bfloat16),
        "i64": torch.tensor([-3, 7, 1 << 40], dtype=torch.int64),
    }
    header: dict[str, Any] = {"__metadata__": {"format": "pt"}}
    names = {"float32": "F32", "float16": "F16", "int64": "I64"}
    chunks: list[bytes] = []
    offset = 0
    for name, tensor in tensors.items():
        if tensor.dtype == torch.bfloat16:
            raw, dtype = tensor.view(torch.uint16).numpy().tobytes(), "BF16"
        else:
            raw, dtype = tensor.numpy().tobytes(), names[str(tensor.dtype)[6:]]
        header[name] = {
            "dtype": dtype,
            "shape": list(tensor.shape),
            "data_offsets": [offset, offset + len(raw)],
        }
        offset += len(raw)
        chunks.append(raw)
    blob_header = json.dumps(header).encode("utf-8")
    path.write_bytes(len(blob_header).to_bytes(8, "little") + blob_header + b"".join(chunks))

    return tensors


def test_load_safetensors_pure_round_trips_f32_f16_bf16_i64(tmp_path: Path) -> None:
    path = tmp_path / "tiny.safetensors"
    expected = _write_tiny_safetensors(path)
    loaded = load_safetensors_pure(path)

    assert set(loaded) == set(expected)
    for name, tensor in expected.items():
        assert loaded[name].dtype == tensor.dtype
        assert loaded[name].shape == tensor.shape
        assert torch.equal(loaded[name], tensor)
