"""CPU-only unit tests for cloth physics, photo geometry, shading, and the compositor."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from yolo_patch_forge.config import PrinterConfig
from yolo_patch_forge.photoreal.cloth_sim import cloth_edge_strain_stats, simulate_cloth
from yolo_patch_forge.photoreal.coco_photos import PreparedFniPhoto, PreparedFpiPhoto
from yolo_patch_forge.photoreal.compositor import composite_fni_batch, composite_fpi_batch
from yolo_patch_forge.photoreal.config import ClothSimConfig, CompositeConfig, DrapeKind
from yolo_patch_forge.photoreal.drape_render import BakedDrape
from yolo_patch_forge.photoreal.photo_analysis import (
    KP_LEFT_ELBOW,
    KP_LEFT_HIP,
    KP_LEFT_SHOULDER,
    KP_LEFT_WRIST,
    KP_RIGHT_ELBOW,
    KP_RIGHT_HIP,
    KP_RIGHT_SHOULDER,
    KP_RIGHT_WRIST,
    PhotoLightingStats,
    build_limb_occlusion_mask,
    compute_homography_grid,
    compute_torso_patch_quad,
    extract_shirt_shading_and_flow,
)

DRAPE_KINDS = ("torso", "hanging_pins_2", "hanging_pins_3", "rail_drape", "table_edge")
IMG_H = 96
IMG_W = 96
TORSO_QUAD = np.array([[28.0, 24.0], [68.0, 24.0], [68.0, 72.0], [28.0, 72.0]], dtype=np.float32)


def _keypoints(
    left_shoulder: tuple[float, float],
    right_shoulder: tuple[float, float],
    left_hip: tuple[float, float],
    right_hip: tuple[float, float],
    extra: dict[int, tuple[float, float]] | None = None,
) -> np.ndarray:
    kp = np.zeros((17, 3), dtype=np.float32)
    for idx, (x, y) in (
        (KP_LEFT_SHOULDER, left_shoulder),
        (KP_RIGHT_SHOULDER, right_shoulder),
        (KP_LEFT_HIP, left_hip),
        (KP_RIGHT_HIP, right_hip),
    ):
        kp[idx] = (x, y, 2.0)
    for idx, (x, y) in (extra or {}).items():
        kp[idx] = (x, y, 2.0)

    return kp


def _lighting() -> PhotoLightingStats:
    return PhotoLightingStats(
        light_rgb=(1.0, 1.0, 1.0),
        light_dir_xy=(-0.3, -0.8),
        exposure_scale=0.8,
        black_floor=0.0,
        blur_sigma=0.4,
        noise_std=0.0,
    )


def _make_drape(kind: DrapeKind = "torso", resolution: int = 32) -> BakedDrape:
    ys, xs = np.mgrid[0:resolution, 0:resolution]
    uv = np.stack(((xs + 0.5) / resolution, (ys + 0.5) / resolution), axis=-1).astype(np.float32)
    normals = np.zeros((3, resolution, resolution), dtype=np.float32)
    normals[2] = 1.0
    shading = {
        preset: torch.ones((3, resolution, resolution), dtype=torch.float16)
        for preset in ("soft_front", "left_key", "right_key", "top_diffuse")
    }

    return BakedDrape(
        drape_id=f"synthetic_{kind}",
        kind=kind,
        uv=torch.from_numpy(uv).to(torch.float16),
        alpha=torch.ones((1, resolution, resolution), dtype=torch.float16),
        normals=torch.from_numpy(normals).to(torch.float16),
        ao=torch.ones((1, resolution, resolution), dtype=torch.float16),
        depth=torch.full((1, resolution, resolution), 0.5, dtype=torch.float16),
        shading=shading,
    )


def _det_composite_cfg() -> CompositeConfig:
    return CompositeConfig(
        deterministic=True,
        media="cloth",
        fni_mode="v5",
        fpi_mode="cloth_v2",
        fpi_physical_side_cm=61.0,
        match_blur=False,
        match_noise=False,
        color_spill_strength=0.0,
        edge_feather_px=0.0,
        shirt_flow_strength=0.0,
    )


@pytest.mark.parametrize("kind", DRAPE_KINDS)
def test_simulate_cloth_invariants(kind: DrapeKind) -> None:
    grid = 16
    cfg = ClothSimConfig(
        drape_id=f"synthetic_{kind}",
        kind=kind,
        grid_size=grid,
        steps=25,
        substeps=4,
    )
    cloth = simulate_cloth(cfg, device="cpu")

    verts = cloth.vertices
    normals = cloth.normals
    uvs = cloth.uvs
    faces = cloth.faces

    assert verts.shape == (grid * grid, 3)
    assert uvs.shape == (grid * grid, 2)
    assert normals.shape == (grid * grid, 3)
    assert faces.shape == (2 * (grid - 1) * (grid - 1), 3)
    assert faces.dtype == np.uint32
    assert cloth.grid_size == grid
    assert cloth.kind == kind
    assert cloth.rest_dx > 0.0 and cloth.rest_dy > 0.0

    assert np.isfinite(verts).all()
    assert np.isfinite(normals).all()
    assert np.isfinite(uvs).all()

    face_idx = faces.astype(np.int64)
    assert int(face_idx.min()) >= 0
    assert int(face_idx.max()) < verts.shape[0]

    assert float(uvs.min()) >= 0.0 and float(uvs.max()) <= 1.0

    normal_lengths = np.linalg.norm(normals, axis=1)
    assert np.allclose(normal_lengths, 1.0, atol=1e-4)

    # A real drape must have fold relief, not a flat sheet.
    assert float(np.ptp(verts[:, 2])) > 1e-3

    mean_strain, max_strain = cloth_edge_strain_stats(cloth)
    assert mean_strain < 0.20
    assert max_strain < 0.45

    assert cloth.pinned_mask.shape == (grid, grid)
    assert cloth.pinned_mask.dtype == np.bool_
    assert int(cloth.pinned_mask.sum()) >= 2


def test_torso_quad_is_clockwise_and_viewpoint_invariant() -> None:
    img_w, img_h = 320, 320
    # Front-facing: right shoulder sits left of left shoulder in image X.
    front = _keypoints(
        left_shoulder=(200.0, 104.0),
        right_shoulder=(120.0, 96.0),
        left_hip=(186.0, 214.0),
        right_hip=(132.0, 222.0),
    )
    # Back-facing: left shoulder sits left of right shoulder in image X.
    back = _keypoints(
        left_shoulder=(120.0, 96.0),
        right_shoulder=(200.0, 104.0),
        left_hip=(132.0, 222.0),
        right_hip=(186.0, 214.0),
    )

    front_quad = compute_torso_patch_quad(front, img_w, img_h)
    back_quad = compute_torso_patch_quad(back, img_w, img_h)

    for quad in (front_quad, back_quad):
        assert quad.shape == (4, 2)
        tl, tr, br, bl = quad
        assert tl[0] < tr[0]
        assert bl[0] < br[0]
        assert tl[1] < bl[1]
        assert tr[1] < br[1]
        assert float(quad[:, 0].min()) >= 0.0
        assert float(quad[:, 0].max()) <= img_w - 1
        assert float(quad[:, 1].min()) >= 0.0
        assert float(quad[:, 1].max()) <= img_h - 1
        width = float(np.linalg.norm(tr - tl))
        height = float(np.linalg.norm(bl - tl))
        assert 0.5 < width / height < 2.0

    assert np.allclose(front_quad, back_quad, atol=1e-5)


def test_homography_grid_marks_inside_and_spans_unit_range() -> None:
    img_h, img_w = 320, 300
    quad = np.array([[70.0, 50.0], [250.0, 66.0], [232.0, 280.0], [54.0, 262.0]], dtype=np.float32)
    grid, inside = compute_homography_grid(quad, img_h, img_w)

    assert grid.shape == (img_h, img_w, 2)
    assert grid.dtype == np.float32
    assert inside.shape == (img_h, img_w)
    assert inside.dtype == np.bool_

    center_y = int(round(float(quad[:, 1].mean())))
    center_x = int(round(float(quad[:, 0].mean())))
    assert inside[center_y, center_x]
    for row, col in ((0, 0), (img_h - 1, img_w - 1), (0, img_w - 1), (img_h - 1, 0)):
        assert not inside[row, col]

    inside_x = grid[..., 0][inside]
    inside_y = grid[..., 1][inside]
    assert float(inside_x.min()) <= -0.9
    assert float(inside_x.max()) >= 0.9
    assert float(inside_y.min()) <= -0.9
    assert float(inside_y.max()) >= 0.9

    assert np.allclose(grid[center_y, center_x], (0.0, 0.0), atol=0.1)


def test_homography_grid_maps_pixels_to_expected_uv() -> None:
    img_h, img_w = 80, 80
    x1, y1, x2, y2 = 10.0, 20.0, 50.0, 60.0
    quad = np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]], dtype=np.float32)
    grid, inside = compute_homography_grid(quad, img_h, img_w)

    for row, col in ((20, 10), (59, 49), (30, 30), (45, 25)):
        expected_u = (col + 0.5 - x1) / (x2 - x1)
        expected_v = (row + 0.5 - y1) / (y2 - y1)
        assert inside[row, col]
        expected = (expected_u * 2.0 - 1.0, expected_v * 2.0 - 1.0)
        assert np.allclose(grid[row, col], expected, atol=1e-4)

    assert not inside[20, 9]
    assert not inside[60, 30]


def test_limb_occlusion_mask_crossing_arms_occludes_chest() -> None:
    img_h, img_w = 320, 320
    torso_quad = np.array(
        [[100.0, 100.0], [200.0, 100.0], [220.0, 260.0], [80.0, 260.0]], dtype=np.float32
    )
    crossing = _keypoints(
        left_shoulder=(140.0, 100.0),
        right_shoulder=(160.0, 100.0),
        left_hip=(120.0, 280.0),
        right_hip=(180.0, 280.0),
        extra={
            KP_LEFT_ELBOW: (40.0, 180.0),
            KP_RIGHT_ELBOW: (260.0, 180.0),
            KP_LEFT_WRIST: (270.0, 190.0),
            KP_RIGHT_WRIST: (275.0, 180.0),
        },
    )
    chest_mask = build_limb_occlusion_mask(crossing, img_h, img_w, torso_quad)

    assert chest_mask.shape == (img_h, img_w)
    assert chest_mask.dtype == np.float32
    assert float(chest_mask.min()) >= 0.0
    assert float(chest_mask.max()) <= 1.0
    assert float(chest_mask[180, 150]) > 0.6

    hanging = _keypoints(
        left_shoulder=(140.0, 100.0),
        right_shoulder=(160.0, 100.0),
        left_hip=(120.0, 280.0),
        right_hip=(180.0, 280.0),
        extra={
            KP_LEFT_ELBOW: (20.0, 180.0),
            KP_RIGHT_ELBOW: (300.0, 180.0),
            KP_LEFT_WRIST: (20.0, 260.0),
            KP_RIGHT_WRIST: (300.0, 260.0),
        },
    )
    hanging_mask = build_limb_occlusion_mask(hanging, img_h, img_w, torso_quad)
    assert float(hanging_mask[180, 150]) < 0.05


def test_arms_hanging_at_the_sides_never_paint_the_torso() -> None:
    img_h, img_w = 320, 320
    torso_quad = np.array(
        [[100.0, 100.0], [200.0, 100.0], [200.0, 240.0], [100.0, 240.0]], dtype=np.float32
    )
    at_sides = _keypoints(
        left_shoulder=(112.0, 104.0),
        right_shoulder=(188.0, 104.0),
        left_hip=(116.0, 238.0),
        right_hip=(184.0, 238.0),
        extra={
            KP_LEFT_ELBOW: (104.0, 176.0),
            KP_RIGHT_ELBOW: (196.0, 176.0),
            KP_LEFT_WRIST: (102.0, 232.0),
            KP_RIGHT_WRIST: (198.0, 232.0),
        },
    )
    mask = build_limb_occlusion_mask(at_sides, img_h, img_w, torso_quad)

    assert float(mask[108:236, 126:174].max()) < 0.02


def test_extract_shirt_shading_tracks_folds_and_removes_logo() -> None:
    size = 240
    rgb = np.full((size, size, 3), 120, dtype=np.uint8)
    rgb[40:200, 95:110] = 62  # broad vertical fold shadow
    rgb[90:112, 150:172] = (225, 20, 20)  # bright saturated logo square

    torso_mask = np.zeros((size, size), dtype=np.float32)
    torso_mask[40:200, 40:200] = 1.0

    shading_keep, flow_keep = extract_shirt_shading_and_flow(rgb, torso_mask, remove_logo=False)
    shading_clean, flow_clean = extract_shirt_shading_and_flow(rgb, torso_mask, remove_logo=True)

    assert shading_clean.shape == (size, size)
    assert flow_clean.shape == (size, size, 2)
    assert np.isfinite(shading_clean).all()
    assert np.isfinite(flow_clean).all()

    fold_shading = float(shading_clean[120, 102])
    lit_shading = float(shading_clean[120, 60])
    assert fold_shading < 0.7 * lit_shading

    surround = float(shading_clean[100, 135])
    spike_keep = float(np.abs(shading_keep[90:112, 150:172] - surround).max())
    spike_clean = float(np.abs(shading_clean[90:112, 150:172] - surround).max())
    assert spike_clean < 0.5 * spike_keep

    magnitude = np.hypot(flow_clean[..., 0], flow_clean[..., 1])
    assert float(magnitude[90:160, 96:110].max()) > 0.1
    outside = torso_mask < 0.35
    assert float(magnitude[outside].mean()) < 0.02
    assert float(magnitude[:20, :20].max()) == 0.0


def _make_fni_photo(half_shading: bool = True) -> PreparedFniPhoto:
    image = np.zeros((IMG_H, IMG_W, 3), dtype=np.float32)
    image[...] = (0.55, 0.60, 0.70)
    image_t = torch.from_numpy(image.transpose(2, 0, 1).copy()).to(torch.float16)

    person_mask = np.zeros((1, IMG_H, IMG_W), dtype=np.float32)
    person_mask[0, 16:80, 20:76] = 1.0
    limb_mask = np.zeros((1, IMG_H, IMG_W), dtype=np.float32)
    limb_mask[0, 50:64, 44:52] = 1.0

    shirt_shading = np.ones((1, IMG_H, IMG_W), dtype=np.float32)
    if half_shading:
        shirt_shading[0, :, : IMG_W // 2] = 1.4
        shirt_shading[0, :, IMG_W // 2 :] = 0.4

    grid, inside = compute_homography_grid(TORSO_QUAD, IMG_H, IMG_W)

    return PreparedFniPhoto(
        image_id=1,
        image_srgb=image_t,
        person_mask=torch.from_numpy(person_mask).to(torch.float16),
        limb_mask=torch.from_numpy(limb_mask).to(torch.float16),
        shirt_shading=torch.from_numpy(shirt_shading).to(torch.float16),
        shirt_flow=torch.zeros((IMG_H, IMG_W, 2), dtype=torch.float16),
        homography_grid=torch.from_numpy(grid).to(torch.float16),
        quad_mask=torch.from_numpy(inside[None, ...]).to(torch.float16),
        gt_person_box=(20.0, 16.0, 76.0, 80.0),
        lighting=_lighting(),
    )


def test_composite_fni_batch_differentiable_and_shaded() -> None:
    torch.manual_seed(0)
    photo = _make_fni_photo()
    patch = (torch.rand(1, 3, 64, 64) * 0.6 + 0.2).requires_grad_(True)

    frames, masks = composite_fni_batch(
        patch, [photo], [_make_drape()], PrinterConfig(), _det_composite_cfg()
    )

    assert frames.shape == (1, 3, IMG_H, IMG_W)
    assert masks.shape == (1, 1, IMG_H, IMG_W)
    assert torch.isfinite(frames).all()
    assert float(frames.detach().min()) >= 0.0
    assert float(frames.detach().max()) <= 1.0
    assert float(masks.detach().min()) >= 0.0
    assert float(masks.detach().max()) <= 1.0

    frames.mean().backward()
    assert patch.grad is not None
    assert torch.isfinite(patch.grad).all()
    assert float(patch.grad.abs().sum()) > 0.0

    rendered = frames[0].detach().float().permute(1, 2, 0).numpy()
    original = photo.image_srgb.float().permute(1, 2, 0).numpy()

    limb = photo.limb_mask[0].numpy() > 0.5
    assert float(np.abs(rendered - original)[limb].max()) < 5e-3

    _, inside = compute_homography_grid(TORSO_QUAD, IMG_H, IMG_W)
    person = photo.person_mask[0].numpy() > 0.5
    quad_region = inside & person
    changed = np.abs(rendered - original).mean(axis=-1)
    assert float(changed[quad_region].mean()) > 0.02

    luma = rendered.mean(axis=-1)
    cols = np.arange(IMG_W)[None, :]
    lit = float(luma[quad_region & (cols < IMG_W // 2)].mean())
    shadow = float(luma[quad_region & (cols >= IMG_W // 2)].mean())
    assert lit > shadow + 0.1


def _make_fpi_photo(placement_box: tuple[float, float, float, float]) -> PreparedFpiPhoto:
    image = np.full((IMG_H, IMG_W, 3), 0.5, dtype=np.float32)
    image_t = torch.from_numpy(image.transpose(2, 0, 1).copy()).to(torch.float16)

    return PreparedFpiPhoto(
        image_id=2,
        image_srgb=image_t,
        valid_rect=(0, 0, IMG_W, IMG_H),
        placement_box=placement_box,
        lighting=_lighting(),
    )


def test_composite_fpi_batch_places_cloth_and_casts_shadow() -> None:
    torch.manual_seed(1)
    placement_box = (32.0, 32.0, 64.0, 64.0)
    photo = _make_fpi_photo(placement_box)
    patch = (torch.rand(1, 3, 64, 64) * 0.6 + 0.2).requires_grad_(True)

    frames, masks, placed_boxes = composite_fpi_batch(
        patch, [photo], [_make_drape("rail_drape")], PrinterConfig(), _det_composite_cfg()
    )

    assert frames.shape == (1, 3, IMG_H, IMG_W)
    assert masks.shape == (1, 1, IMG_H, IMG_W)
    assert torch.isfinite(frames).all()
    assert float(frames.detach().min()) >= 0.0
    assert float(frames.detach().max()) <= 1.0
    assert len(placed_boxes) == 1

    frames.mean().backward()
    assert patch.grad is not None
    assert torch.isfinite(patch.grad).all()
    assert float(patch.grad.abs().sum()) > 0.0

    placed = placed_boxes[0]
    for got, expected in zip(placed, placement_box, strict=True):
        assert abs(got - expected) <= 3.0

    rendered = frames[0].detach().float().permute(1, 2, 0).numpy()
    cloth = masks[0, 0].detach().numpy()
    assert float(cloth[40:56, 40:56].min()) > 0.9
    assert float(cloth[5:12, 80:92].max()) == 0.0

    inside_cloth = rendered[40:56, 40:56].mean()
    assert abs(float(inside_cloth) - 0.5) > 0.005

    below_box = float(rendered[65:69, 38:58].mean())
    far_away = float(rendered[85:92, 85:92].mean())
    assert below_box < 0.497
    assert abs(far_away - 0.5) < 2e-3
