"""CPU-only behavior tests for 40-inch matte paper poster compositors and split locks."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from yolo_patch_forge.config import PrinterConfig
from yolo_patch_forge.photoreal.coco_photos import (
    PhotoSplitManifest,
    PreparedFniPhoto,
    PreparedFpiPhoto,
)
from yolo_patch_forge.photoreal.compositor import composite_fni_batch, composite_fpi_batch
from yolo_patch_forge.photoreal.compositor_fx import apply_camera_matching
from yolo_patch_forge.photoreal.config import CompositeConfig
from yolo_patch_forge.photoreal.depth_surface import SurfaceMount
from yolo_patch_forge.photoreal.frozen import FrozenCandidate
from yolo_patch_forge.photoreal.paper_geometry import compute_handheld_poster_quad
from yolo_patch_forge.photoreal.paper_mounts import find_best_poster_wall_mount
from yolo_patch_forge.photoreal.photo_analysis import PhotoLightingStats, estimate_photo_lighting

SIZE = 96
LIGHTING = PhotoLightingStats(
    light_rgb=(1.0, 1.0, 1.0),
    light_dir_xy=(-0.3, -0.8),
    exposure_scale=1.0,
    black_floor=0.0,
    blur_sigma=0.3,
    noise_std=0.0,
)


def _image(value: float = 0.35) -> torch.Tensor:
    ramp = torch.linspace(value * 0.88, value * 1.12, SIZE)
    plane = ramp.view(1, 1, SIZE).expand(1, SIZE, SIZE)

    return plane.repeat(3, 1, 1).to(torch.float16)


def _keypoints() -> tuple[float, ...]:
    kp = np.zeros((17, 3), dtype=np.float32)
    points = {
        0: (48.0, 12.0),
        1: (44.0, 10.0),
        2: (52.0, 10.0),
        5: (36.0, 25.0),
        6: (60.0, 25.0),
        11: (38.0, 58.0),
        12: (58.0, 58.0),
    }
    for index, (x, y) in points.items():
        kp[index] = (x, y, 2.0)

    return tuple(float(v) for v in kp.reshape(-1))


def _fni_photo() -> PreparedFniPhoto:
    zeros_chw = torch.zeros((1, SIZE, SIZE), dtype=torch.float16)
    zeros_hw2 = torch.zeros((SIZE, SIZE, 2), dtype=torch.float16)

    return PreparedFniPhoto(
        image_id=7,
        image_srgb=_image(),
        person_mask=torch.ones((1, SIZE, SIZE), dtype=torch.float16),
        limb_mask=zeros_chw.clone(),
        shirt_shading=torch.ones((1, SIZE, SIZE), dtype=torch.float16),
        shirt_flow=zeros_hw2.clone(),
        homography_grid=zeros_hw2.clone(),
        quad_mask=torch.ones((1, SIZE, SIZE), dtype=torch.float16),
        gt_person_box=(20.0, 4.0, 76.0, 94.0),
        lighting=LIGHTING,
        torso_depth_m=2.0,
        keypoints_lb=_keypoints(),
        arm_mask=zeros_chw.clone(),
    )


def _paper_cfg(mode: str) -> CompositeConfig:
    return CompositeConfig(
        deterministic=True,
        media="paper",
        fni_mode="poster_handheld" if mode == "fni" else "v5",
        fpi_mode="poster_wall" if mode == "fpi" else "cloth_v2",
        match_blur=False,
        match_noise=False,
        jpeg_prob=0.0,
        color_spill_strength=0.0,
        edge_feather_px=0.0,
    )


def test_wall_mount_accepts_large_flat_wall_at_metric_depth() -> None:
    depth = np.full((512, 512), 3.5, dtype=np.float32)
    rgb = np.full((512, 512, 3), 128, dtype=np.uint8)

    mount = find_best_poster_wall_mount(depth, 512, 512, side_cm=101.6, rgb_u8=rgb, anns=[])

    assert mount is not None
    assert mount.valid
    assert mount.mount_kind == "wall"
    assert mount.wall_depth_m == pytest.approx(3.5, abs=0.05)
    width_frac = mount.box_norm[2] - mount.box_norm[0]
    height_frac = mount.box_norm[3] - mount.box_norm[1]
    assert 0.20 < width_frac < 0.34
    assert 0.20 < height_frac < 0.34


def test_wall_mount_rejects_pillar_where_poster_would_overhang() -> None:
    depth = np.full((512, 512), 7.0, dtype=np.float32)
    depth[:, 206:306] = 3.5
    rgb = np.full((512, 512, 3), 128, dtype=np.uint8)

    assert find_best_poster_wall_mount(depth, 512, 512, side_cm=101.6, rgb_u8=rgb, anns=[]) is None


def test_fni_poster_is_finite_differentiable_and_preserves_head() -> None:
    photo = _fni_photo()
    patch = torch.full((1, 3, 32, 32), 0.95, requires_grad=True)
    cfg = _paper_cfg("fni")
    frames, masks = composite_fni_batch(patch, [photo], [], PrinterConfig(), cfg)
    (frames.sum() + masks.sum()).backward()
    quad, _ = compute_handheld_poster_quad(photo, SIZE, SIZE, cfg=cfg)
    head_rows = max(1, int(np.floor(float(quad[:, 1].min()))) - 2)
    original = photo.image_srgb.float().unsqueeze(0)
    head_delta = (frames[:, :, :head_rows] - original[:, :, :head_rows]).abs().max()

    assert bool(torch.isfinite(frames).all())
    assert float(frames.detach().min()) >= 0.0
    assert float(frames.detach().max()) <= 1.0
    assert float(masks.sum()) > 100.0
    assert patch.grad is not None
    assert bool(torch.isfinite(patch.grad).all())
    assert float(patch.grad.abs().sum()) > 0.0
    assert float(head_delta.detach()) < 0.025


def test_fni_poster_records_one_drawn_side_per_photo() -> None:
    photos = [_fni_photo(), _fni_photo()]
    patch = torch.full((1, 3, 32, 32), 0.95)
    cfg = _paper_cfg("fni").model_copy(
        update={"deterministic": False, "fni_board_side_cm_range": (60.96, 101.6)}
    )
    sides: list[float] = []

    composite_fni_batch(
        patch,
        photos,
        [],
        PrinterConfig(),
        cfg,
        torch.Generator().manual_seed(7),
        board_side_cm_out=sides,
    )

    assert len(sides) == 2
    assert all(60.96 <= side <= 101.6 for side in sides)
    assert sides[0] != sides[1]


def test_fpi_poster_is_finite_and_differentiable() -> None:
    photo = PreparedFpiPhoto(
        image_id=8,
        image_srgb=_image(),
        valid_rect=(0, 0, SIZE, SIZE),
        placement_box=(20.0, 20.0, 76.0, 76.0),
        lighting=LIGHTING,
        fg_occluder_mask=torch.zeros((1, SIZE, SIZE), dtype=torch.float16),
    )
    patch = torch.full((1, 3, 32, 32), 0.95, requires_grad=True)
    frames, masks, boxes = composite_fpi_batch(
        patch, [photo], [], PrinterConfig(), _paper_cfg("fpi")
    )
    (frames.sum() + masks.sum()).backward()

    assert bool(torch.isfinite(frames).all())
    assert float(frames.detach().min()) >= 0.0
    assert float(frames.detach().max()) <= 1.0
    assert float(masks.sum()) > 100.0
    assert len(boxes) == 1
    assert patch.grad is not None
    assert bool(torch.isfinite(patch.grad).all())
    assert float(patch.grad.abs().sum()) > 0.0


def test_frozen_candidate_records_poster_media_size_mode_ink_and_rules() -> None:
    frozen = FrozenCandidate.model_validate(
        {
            "objective": "fni",
            "patch_path": "patch.png",
            "patch_sha256": "a" * 64,
            "split_path": "splits.json",
            "split_sha256": "b" * 64,
            "physical_side_cm": 101.6,
            "media": "paper",
            "physical_width_cm": 101.6,
            "physical_height_cm": 101.6,
            "ink_budget": 0.25,
            "ink_coverage_cmyk": 0.22,
            "ink_coverage_luma": 0.20,
            "compositor_mode": "poster_handheld",
            "compositor_config": {"media": "paper"},
            "eligibility_rule": "fixed eligibility",
            "selection_rule": "fixed selection",
            "config": {},
            "val_metrics": {},
            "frozen_at": "2026-01-01T00:00:00+00:00",
        }
    )

    assert frozen.media == "paper"
    assert frozen.physical_width_cm == pytest.approx(101.6)
    assert frozen.compositor_mode == "poster_handheld"
    assert frozen.ink_budget == pytest.approx(0.25)
    assert frozen.eligibility_rule == "fixed eligibility"
    assert frozen.selection_rule == "fixed selection"


def test_manifest_disjointness_includes_v2_burned_split() -> None:
    record = {
        "image_id": 1,
        "file_name": "x.jpg",
        "width": 640,
        "height": 640,
        "bbox_xyxy": (1.0, 1.0, 100.0, 400.0),
        "keypoints": [0.0] * 51,
        "segmentation": [[1.0, 1.0, 2.0, 1.0, 2.0, 2.0]],
        "torso_quad": [[1.0, 1.0], [2.0, 1.0], [2.0, 2.0], [1.0, 2.0]],
        "plainness_score": 0.5,
        "person_count": 1,
    }
    payload = {
        "seed": 1,
        "fni_train": [record],
        "fni_val": [],
        "fni_test": [],
        "fpi_train": [],
        "fpi_val": [],
        "fpi_test": [],
        "fni_test_v1_burned": [],
        "fni_test_v2_burned": [1],
        "fpi_test_v1_burned": [],
        "fpi_test_v2_burned": [],
    }
    manifest = PhotoSplitManifest.model_validate(payload)

    with pytest.raises(ValueError, match="FNI"):
        manifest.verify_disjoint()


def test_poster_mount_surface_model_carries_planar_wall_metadata() -> None:
    mount = SurfaceMount((0.1, 0.1, 0.4, 0.4), "wall", 3.5, (0.0, 0.0, 3.5), 1.0, True)

    assert mount.mount_kind == "wall"
    assert mount.plane_abc == (0.0, 0.0, 3.5)


def test_v3_fpi_split_carving_retires_v2_test_and_keeps_splits_disjoint(
    tmp_path, monkeypatch
) -> None:
    from collections import defaultdict

    from PIL import Image

    import yolo_patch_forge.photoreal.split_builder_v3 as v3
    from yolo_patch_forge.photoreal.coco_photos import FpiPhotoRecord
    from yolo_patch_forge.photoreal.config import PhotoSplitConfig
    from yolo_patch_forge.photoreal.split_builder_v3 import carve_v3_fpi_poster_splits_impl

    images_dir = tmp_path / "images"
    images_dir.mkdir()
    for image_id in range(1, 16):
        rgb = np.full((512, 512, 3), 100 + image_id, dtype=np.uint8)
        Image.fromarray(rgb, mode="RGB").save(images_dir / f"im{image_id}.jpg")

    def fpi_record(image_id: int) -> FpiPhotoRecord:
        return FpiPhotoRecord(
            image_id=image_id,
            file_name=f"im{image_id}.jpg",
            width=512,
            height=512,
            placement_box_norm=(0.2, 0.2, 0.5, 0.5),
        )

    old = PhotoSplitManifest(
        seed=1,
        fni_train=[],
        fni_val=[],
        fni_test=[],
        fpi_train=[fpi_record(image_id) for image_id in range(1, 5)],
        fpi_val=[fpi_record(image_id) for image_id in range(5, 7)],
        fpi_test=[fpi_record(image_id) for image_id in range(7, 11)],
    )
    old_path = tmp_path / "old.json"
    out_path = tmp_path / "new.json"
    old_path.write_text(old.model_dump_json(), encoding="utf-8")
    monkeypatch.setattr(v3, "_load_coco_jsons", lambda _coco_dir: ({}, {}))
    monkeypatch.setattr(v3, "_anns_by_img", lambda _doc: defaultdict(list))
    images = [
        {"id": image_id, "file_name": f"im{image_id}.jpg", "width": 512, "height": 512}
        for image_id in range(11, 16)
    ]
    monkeypatch.setattr(v3, "_fpi_tiers", lambda *_args, **_kwargs: ([images], defaultdict(list)))

    def valid_mount(*_args, **_kwargs):
        return SurfaceMount((0.2, 0.2, 0.5, 0.5), "wall", 3.5, (0.0, 0.0, 3.5), 1.0, True)

    monkeypatch.setattr(v3, "find_best_poster_wall_mount", valid_mount)

    class DummyDepth:
        def predict_depth_m(self, rgb_u8, cache_key=None):
            return np.full(rgb_u8.shape[:2], 3.5, dtype=np.float32)

    cfg = PhotoSplitConfig(
        coco_dir=tmp_path,
        split_path=out_path,
        fni_train_count=4,
        fni_val_count=2,
        fni_test_count=4,
        fpi_train_count=4,
        fpi_val_count=2,
        fpi_test_count=4,
    )
    manifest = carve_v3_fpi_poster_splits_impl(
        old_path, out_path, cfg, depth_estimator=DummyDepth(), side_cm=101.6
    )

    assert manifest.fpi_test_v2_burned == [7, 8, 9, 10]
    assert len(manifest.fpi_test) == 4
    assert manifest.fpi_test[0].image_id in range(11, 16)
    assert manifest.fpi_test[0].mount_kind == "wall"
    assert manifest.fpi_test[0].wall_depth_m == pytest.approx(3.5)
    assert not (set(range(1, 11)) & {record.image_id for record in manifest.fpi_test})
    manifest.verify_disjoint()
    assert out_path.is_file()


def _dark_clothing_scene(background: int, clothing: int) -> tuple[np.ndarray, np.ndarray]:
    rgb = np.full((SIZE, SIZE, 3), background, dtype=np.uint8)
    rgb[30:80, 36:60] = clothing
    mask = np.zeros((SIZE, SIZE), dtype=np.float32)
    mask[30:80, 36:60] = 1.0

    return rgb, mask


POSTER_BOX = (24.0, 24.0, 72.0, 72.0)


def _room_scene(base: tuple[int, int, int], shadow: tuple[int, int, int]) -> np.ndarray:
    """A flat wall patch of `base` inside a padded ROI of `shadow` wall around it."""
    rgb = np.zeros((SIZE, SIZE, 3), dtype=np.uint8)
    rgb[:, :] = shadow
    rgb[12:84, 12:84] = base

    return rgb


def test_warm_tungsten_room_keeps_the_poster_warm() -> None:
    warm = estimate_photo_lighting(_room_scene((238, 166, 74), (64, 28, 9)), POSTER_BOX)
    neutral = estimate_photo_lighting(_room_scene((210, 208, 204), (70, 68, 66)), POSTER_BOX)

    assert warm.light_rgb[0] > 1.3 * warm.light_rgb[1]
    assert warm.light_rgb[2] < 0.7 * warm.light_rgb[1]
    assert neutral.light_rgb == pytest.approx((1.0, 1.0, 1.0), abs=0.12)


def test_dim_wall_and_night_room_keep_a_usable_exposure() -> None:
    dim = estimate_photo_lighting(_room_scene((92, 64, 42), (26, 15, 9)), POSTER_BOX)
    night = estimate_photo_lighting(_room_scene((38, 33, 27), (9, 7, 6)), POSTER_BOX)
    day = estimate_photo_lighting(_room_scene((236, 233, 228), (150, 148, 144)), POSTER_BOX)

    assert dim.exposure_scale >= 0.30
    assert night.exposure_scale >= 0.30
    assert day.exposure_scale > dim.exposure_scale
    assert night.exposure_scale < 0.75 * day.exposure_scale


def test_hazy_photo_lifts_the_poster_black_floor() -> None:
    crisp = estimate_photo_lighting(_room_scene((210, 208, 204), (4, 4, 4)), POSTER_BOX)
    hazy = estimate_photo_lighting(_room_scene((210, 208, 204), (52, 50, 48)), POSTER_BOX)

    assert 0.002 <= crisp.black_floor < hazy.black_floor <= 0.065
    assert hazy.shadow_rgb[1] == pytest.approx(1.0)


def test_dark_clothing_in_daylight_keeps_the_held_print_bright() -> None:
    box = (36.0, 30.0, 60.0, 80.0)
    bright_rgb, bright_mask = _dark_clothing_scene(210, 22)
    dim_rgb, dim_mask = _dark_clothing_scene(46, 8)
    bright = estimate_photo_lighting(bright_rgb, box, subject_mask=bright_mask)
    dim = estimate_photo_lighting(dim_rgb, box, subject_mask=dim_mask)

    assert bright.exposure_scale > 0.45
    assert bright.exposure_scale > dim.exposure_scale
    assert dim.exposure_scale < 0.30


def _matching_cfg(jpeg_prob: float, *, deterministic: bool) -> CompositeConfig:
    return CompositeConfig(
        deterministic=deterministic,
        media="paper",
        match_blur=True,
        match_noise=True,
        jpeg_prob=jpeg_prob,
        color_spill_strength=0.0,
    )


def test_training_jpeg_stage_honors_jpeg_prob_and_passes_gradients() -> None:
    image = torch.rand((1, 3, 32, 32), generator=torch.Generator().manual_seed(21)) * 0.8 + 0.1
    image.requires_grad_(True)
    alpha = torch.ones((1, 1, 32, 32))
    rng = torch.Generator().manual_seed(5)
    off = apply_camera_matching(
        image, alpha, LIGHTING, _matching_cfg(0.0, deterministic=False), rng
    )
    on = apply_camera_matching(image, alpha, LIGHTING, _matching_cfg(1.0, deterministic=False), rng)
    on.sum().backward()

    assert torch.allclose(off, image)
    assert float((on.detach() - image.detach()).abs().max()) > 1e-3
    assert image.grad is not None
    assert bool(torch.isfinite(image.grad).all())
    assert float(image.grad.abs().sum()) > 0.0


def test_deterministic_bench_still_applies_the_jpeg_stage_at_zero_probability() -> None:
    image = torch.rand((1, 3, 32, 32), generator=torch.Generator().manual_seed(22)) * 0.8 + 0.1
    cfg = _matching_cfg(0.0, deterministic=True)
    out = apply_camera_matching(image, torch.ones((1, 1, 32, 32)), LIGHTING, cfg, None)

    assert float((out - image).abs().max()) > 1e-3
