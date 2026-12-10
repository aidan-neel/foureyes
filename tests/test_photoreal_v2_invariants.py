"""CPU-only invariant tests for the v2 photoreal splits, frozen lock, depth, and drape pipeline."""

from __future__ import annotations

import json
import zipfile
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from yolo_patch_forge.config import PrinterConfig
from yolo_patch_forge.photoreal.benchmark import compare_v1_vs_v2_on_val, run_fpi_size_sweep
from yolo_patch_forge.photoreal.cloth_sim import simulate_cloth
from yolo_patch_forge.photoreal.coco_photos import (
    FniPhotoRecord,
    FpiPhotoRecord,
    PhotoSplitManifest,
    PreparedFpiPhoto,
    build_or_load_splits,
    carve_v2_splits,
)
from yolo_patch_forge.photoreal.compositor import composite_fpi_batch
from yolo_patch_forge.photoreal.config import (
    ClothSimConfig,
    CompositeConfig,
    DrapeKind,
    PhotorealBenchConfig,
    PhotoSplitConfig,
)
from yolo_patch_forge.photoreal.depth_surface import (
    compute_foreground_occlusion_mask,
    estimate_normals_from_depth,
    find_best_support_mount,
)
from yolo_patch_forge.photoreal.drape_render import BakedDrape
from yolo_patch_forge.photoreal.frozen import (
    freeze_candidate,
    guard_and_mark_frozen_test,
    mark_frozen_test_scored,
    sha256_file,
)
from yolo_patch_forge.photoreal.objectives import compute_vanishing_fni_loss
from yolo_patch_forge.photoreal.photo_analysis import PhotoLightingStats

ANNOTATION_ZIP = "annotations_trainval2017.zip"
KEYPOINTS_MEMBER = "annotations/person_keypoints_val2017.json"
INSTANCES_MEMBER = "annotations/instances_val2017.json"
LIGHT_PRESETS = ("soft_front", "left_key", "right_key", "top_diffuse")
IMAGE_SIZE = 512
FNI_IDS = tuple(range(1, 17))
FPI_IDS = tuple(range(101, 117))
WALL_SIZE = 512
SIDE_CM = 61.0
FPI_H = 96
FPI_W = 96
FPI_BOX = (32.0, 26.0, 64.0, 58.0)
Box4 = tuple[float, float, float, float]
LIGHTING = PhotoLightingStats(
    light_rgb=(1.0, 1.0, 1.0),
    light_dir_xy=(-0.3, -0.8),
    exposure_scale=0.8,
    black_floor=0.0,
    blur_sigma=0.4,
    noise_std=0.0,
)


def _fname(image_id: int) -> str:
    return f"image_{image_id:012d}.jpg"


def _fni_record(image_id: int) -> FniPhotoRecord:
    return FniPhotoRecord(
        image_id=image_id,
        file_name=_fname(image_id),
        width=IMAGE_SIZE,
        height=IMAGE_SIZE,
        bbox_xyxy=(170.0, 70.0, 350.0, 450.0),
        keypoints=[0.0] * 51,
        segmentation=[[170.0, 180.0, 330.0, 180.0, 330.0, 460.0, 170.0, 460.0]],
        torso_quad=[[180.0, 200.0], [320.0, 200.0], [320.0, 380.0], [180.0, 380.0]],
        plainness_score=0.5,
        person_count=1,
    )


def _fpi_record(image_id: int) -> FpiPhotoRecord:
    return FpiPhotoRecord(
        image_id=image_id,
        file_name=_fname(image_id),
        width=IMAGE_SIZE,
        height=IMAGE_SIZE,
        placement_box_norm=(0.20, 0.22, 0.60, 0.62),
    )


def _tiny_manifest() -> PhotoSplitManifest:
    return PhotoSplitManifest(
        seed=7,
        fni_train=[_fni_record(i) for i in (1, 2)],
        fni_val=[_fni_record(i) for i in (3, 4)],
        fni_test=[_fni_record(i) for i in (5, 6)],
        fpi_train=[_fpi_record(i) for i in (11, 12)],
        fpi_val=[_fpi_record(i) for i in (13, 14)],
        fpi_test=[_fpi_record(i) for i in (15, 16)],
    )


def _write_image(path: Path, seed: int) -> None:
    n = IMAGE_SIZE
    ramp = np.linspace(20.0, 235.0, n, dtype=np.float32)
    rgb = np.stack((np.tile(ramp[None, :], (n, 1)), np.tile(ramp[:, None], (1, n))), axis=-1)
    rgb = np.concatenate((rgb, np.full((n, n, 1), 140.0)), axis=-1)
    rgb += np.random.default_rng(seed).normal(0.0, 2.0, rgb.shape)

    Image.fromarray(np.clip(rgb, 0.0, 255.0).astype(np.uint8), mode="RGB").save(path, "JPEG")


def _person_keypoints() -> list[float]:
    kp = np.zeros((17, 3), dtype=np.float32)
    kp[5] = (190.0, 205.0, 2.0)
    kp[6] = (310.0, 205.0, 2.0)
    kp[11] = (206.0, 430.0, 2.0)
    kp[12] = (294.0, 430.0, 2.0)

    return [float(v) for v in kp.reshape(-1)]


def _build_coco_fixture(root: Path) -> None:
    (root / "images").mkdir(parents=True)
    all_ids = (*FNI_IDS, *FPI_IDS)
    for index, image_id in enumerate(all_ids):
        _write_image(root / "images" / _fname(image_id), seed=image_id + index)

    images = [
        {"id": i, "file_name": _fname(i), "width": IMAGE_SIZE, "height": IMAGE_SIZE}
        for i in all_ids
    ]
    person_anns = [
        {
            "image_id": image_id,
            "category_id": 1,
            "bbox": [170.0, 70.0, 180.0, 380.0],
            "segmentation": [[170.0, 180.0, 330.0, 180.0, 330.0, 460.0, 170.0, 460.0]],
            "keypoints": _person_keypoints(),
        }
        for image_id in FNI_IDS
    ]
    keypoints_doc = {"images": images, "annotations": person_anns}
    instances_doc = {
        "images": images,
        "annotations": [{"image_id": image_id, "category_id": 1} for image_id in FNI_IDS],
    }
    with zipfile.ZipFile(root / ANNOTATION_ZIP, "w") as zf:
        zf.writestr(KEYPOINTS_MEMBER, json.dumps(keypoints_doc))
        zf.writestr(INSTANCES_MEMBER, json.dumps(instances_doc))


def _split_config(root: Path, split_path: Path) -> PhotoSplitConfig:
    return PhotoSplitConfig(
        coco_dir=root,
        split_path=split_path,
        fni_train_count=4,
        fni_val_count=2,
        fni_test_count=4,
        fpi_train_count=4,
        fpi_val_count=2,
        fpi_test_count=4,
    )


def _ids(records: list[FniPhotoRecord] | list[FpiPhotoRecord]) -> set[int]:
    return {record.image_id for record in records}


def test_verify_disjoint_rejects_burned_test_id_collision() -> None:
    manifest = _tiny_manifest()
    manifest.verify_disjoint()

    groups = {
        "FNI": ("fni_test_v1_burned", [manifest.fni_train, manifest.fni_val, manifest.fni_test]),
        "FPI": ("fpi_test_v1_burned", [manifest.fpi_train, manifest.fpi_val, manifest.fpi_test]),
    }
    for label, (field, splits) in groups.items():
        for records in splits:
            collided = manifest.model_copy(update={field: [records[0].image_id]})
            with pytest.raises(ValueError, match=label):
                collided.verify_disjoint()


def test_carve_v2_splits_retire_v1_test_ids(tmp_path: Path) -> None:
    _build_coco_fixture(tmp_path)
    v1_cfg = _split_config(tmp_path, tmp_path / "splits_v1.json")
    v1 = build_or_load_splits(v1_cfg)
    v2_cfg = _split_config(tmp_path, tmp_path / "splits_v2.json")
    v2 = carve_v2_splits(v1_cfg.split_path, v2_cfg)
    v2.verify_disjoint()

    assert [r.image_id for r in v2.fni_train] == [r.image_id for r in v1.fni_train]
    assert [r.image_id for r in v2.fni_val] == [r.image_id for r in v1.fni_val]
    assert set(v2.fni_test_v1_burned) == _ids(v1.fni_test)
    assert set(v2.fpi_test_v1_burned) == _ids(v1.fpi_test)

    for label, train, val, test, burned in (
        ("FNI", v2.fni_train, v2.fni_val, v2.fni_test, v2.fni_test_v1_burned),
        ("FPI", v2.fpi_train, v2.fpi_val, v2.fpi_test, v2.fpi_test_v1_burned),
    ):
        train_ids, val_ids, test_ids = _ids(train), _ids(val), _ids(test)
        assert len(test_ids) == v2_cfg.fni_test_count, label
        assert not (test_ids & (train_ids | val_ids | set(burned))), label


def test_frozen_candidate_locks_hashes_and_guards_test(tmp_path: Path) -> None:
    patch_path, split_path = tmp_path / "patch.png", tmp_path / "splits.json"
    patch_path.write_bytes(b"frozen-patch-bytes")
    split_path.write_text(_tiny_manifest().model_dump_json(indent=2), encoding="utf-8")
    frozen_path, bench_path = tmp_path / "frozen.json", tmp_path / "bench.json"
    cfg = PhotorealBenchConfig(objective="fpi", fpi_physical_side_cm=61.0)

    frozen = freeze_candidate(patch_path, split_path, cfg, {"recall": 0.1}, out_path=frozen_path)
    saved = json.loads(frozen_path.read_text(encoding="utf-8"))

    assert frozen.patch_sha256 == sha256_file(patch_path)
    assert frozen.split_sha256 == sha256_file(split_path)
    assert frozen.physical_side_cm == pytest.approx(61.0)
    assert frozen.test_scored is False
    assert saved["test_scored"] is False
    assert saved["patch_sha256"] == frozen.patch_sha256
    assert saved["split_sha256"] == frozen.split_sha256

    assert guard_and_mark_frozen_test(frozen_path, patch_path, split_path).test_scored is False

    scored = mark_frozen_test_scored(frozen_path, bench_path)
    assert scored.test_scored is True
    assert scored.test_benchmark_path == str(bench_path)

    with pytest.raises(RuntimeError, match="already scored"):
        guard_and_mark_frozen_test(frozen_path, patch_path, split_path)

    rescored = guard_and_mark_frozen_test(frozen_path, patch_path, split_path, allow_rescore=True)
    assert rescored.test_scored is True

    patch_path.write_bytes(b"tampered-patch-bytes")
    with pytest.raises(ValueError, match="SHA-256"):
        guard_and_mark_frozen_test(frozen_path, patch_path, split_path, allow_rescore=True)


def test_val_only_benchmarks_reject_test_split() -> None:
    manifest = _tiny_manifest()
    cfg = PhotorealBenchConfig(objective="fpi")

    with pytest.raises(ValueError, match="val split"):
        run_fpi_size_sweep(Path("unused.png"), manifest, [], Path("unused"), cfg, split="test")

    with pytest.raises(ValueError, match="val split"):
        compare_v1_vs_v2_on_val(Path("unused.png"), manifest, [], Path("unused"), cfg, split="test")


def _flat_depth(z_m: float, size: int = WALL_SIZE) -> np.ndarray:
    return np.full((size, size), z_m, dtype=np.float32)


def _wall_rgb(size: int = WALL_SIZE) -> np.ndarray:
    ys, xs = np.mgrid[0:size, 0:size].astype(np.float32)
    base = 128.0 + 26.0 * np.sin(ys / 21.0) + 18.0 * np.cos(xs / 27.0)
    rgb = np.stack((base, 0.98 * base, 1.02 * base), axis=-1)

    return np.clip(rgb, 0.0, 255.0).astype(np.uint8)


def test_flat_wall_normals_face_camera() -> None:
    normals = estimate_normals_from_depth(_flat_depth(3.0))

    assert normals.shape == (WALL_SIZE, WALL_SIZE, 3)
    assert np.allclose(np.linalg.norm(normals, axis=-1), 1.0, atol=1e-4)

    core = normals[8:-8, 8:-8]
    assert float(np.abs(core[..., 1]).max()) < 0.05
    assert float(core[..., 2].min()) > 0.95


def test_find_best_support_mount_metric_side_on_wall() -> None:
    rgb = _wall_rgb()

    mount = find_best_support_mount(rgb, _flat_depth(3.0), None, side_cm=SIDE_CM)

    assert mount is not None
    assert mount.valid is True
    assert mount.mount_kind == "wall"
    assert mount.wall_depth_m == pytest.approx(3.0, abs=0.05)

    px_side = (mount.box_norm[2] - mount.box_norm[0]) * WALL_SIZE
    expected_px = 0.9 * WALL_SIZE * (SIDE_CM / 100.0) / 3.0
    assert abs(px_side - expected_px) <= 0.20 * expected_px

    assert find_best_support_mount(rgb, _flat_depth(0.35), None, side_cm=SIDE_CM) is None
    assert find_best_support_mount(rgb, _flat_depth(15.0), None, side_cm=SIDE_CM) is None


def test_foreground_occlusion_mask_marks_closer_block() -> None:
    depth = _flat_depth(3.0)
    depth[100:400, 120:380] = 1.5

    mask = compute_foreground_occlusion_mask(depth, (0.0, 0.0, 3.0), 3.0)

    assert mask.shape == depth.shape
    assert float(mask[120:380, 140:360].min()) > 0.8
    assert float(mask[420:480, :].max()) < 0.05
    assert float(mask[:60, :].max()) < 0.05


def test_vanishing_fni_loss_hinge_and_gradient() -> None:
    centers = torch.linspace(110.0, 190.0, 16)
    boxes, targets = torch.zeros(1, 16, 4), [(100.0, 100.0, 200.0, 300.0)]
    boxes[0, :, 0], boxes[0, :, 2] = centers - 12.0, centers + 12.0
    boxes[0, :, 1], boxes[0, :, 3] = 100.0, 300.0

    below = torch.full((1, 16, 3), 0.01)
    below[0, :, 0] = 0.05
    loss_low, p_max_low = compute_vanishing_fni_loss(below, boxes, targets)
    assert float(p_max_low) == pytest.approx(0.05, abs=1e-3)
    assert 0.0 < float(loss_low) < 0.05

    above = torch.full((1, 16, 3), 0.01)
    above[0, :, 0] = 0.03
    above[0, 3, 0] = 0.85
    above.requires_grad_(True)
    loss_high, p_max_high = compute_vanishing_fni_loss(above, boxes, targets)
    loss_high.backward()

    assert float(p_max_high) == pytest.approx(0.85, abs=1e-3)
    assert float(loss_high.detach()) > 10.0 * float(loss_low)
    assert above.grad is not None
    assert float(above.grad[0, 3, 0]) > 0.0
    assert float(above.grad[0, 0, 0]) == 0.0


@pytest.mark.parametrize("kind", ["hanging_pins_2", "hanging_pins_3"])
def test_hanging_banner_top_hem_is_straight(kind: DrapeKind) -> None:
    cfg = ClothSimConfig(kind=kind, grid_size=16, steps=25, substeps=4)
    cloth = simulate_cloth(cfg, device="cpu")

    assert bool(cloth.pinned_mask[0, :].all())
    top = cloth.vertices.reshape(cloth.grid_size, cloth.grid_size, 3)[0, :, 1]
    top_sag = float(top.max() - top.min())

    assert top_sag < 0.05 * cfg.height_m
    assert float(np.abs(np.diff(top, 2)).max()) < 0.012 * cfg.height_m


def _fpi_drape(resolution: int = 32) -> BakedDrape:
    ys, xs = np.mgrid[0:resolution, 0:resolution]
    uv = (np.stack((xs + 0.5, ys + 0.5), axis=-1) / resolution).astype(np.float32)
    ones = torch.ones((1, resolution, resolution), dtype=torch.float16)
    normals = torch.zeros((3, resolution, resolution), dtype=torch.float16)
    normals[2] = 1.0

    return BakedDrape(
        drape_id="synthetic_fpi",
        kind="hanging_pins_2",
        uv=torch.from_numpy(uv).to(torch.float16),
        alpha=ones,
        normals=normals,
        ao=ones,
        depth=ones * 0.5,
        shading={preset: ones.repeat(3, 1, 1) for preset in LIGHT_PRESETS},
    )


def _fpi_photo(fg_occluder_mask: torch.Tensor | None = None) -> PreparedFpiPhoto:
    image = np.full((FPI_H, FPI_W, 3), 0.5, dtype=np.float32)

    return PreparedFpiPhoto(
        image_id=7,
        image_srgb=torch.from_numpy(image.transpose(2, 0, 1).copy()).to(torch.float16),
        valid_rect=(0, 0, FPI_W, FPI_H),
        placement_box=FPI_BOX,
        lighting=LIGHTING,
        fg_occluder_mask=fg_occluder_mask,
    )


def _fpi_cfg(side_cm: float) -> CompositeConfig:
    return CompositeConfig(
        deterministic=True,
        media="cloth",
        fpi_mode="cloth_v2",
        match_blur=False,
        match_noise=False,
        jpeg_prob=0.0,
        color_spill_strength=0.0,
        edge_feather_px=0.0,
        shirt_flow_strength=0.0,
        fpi_physical_side_cm=side_cm,
        fpi_render_hardware=False,
    )


def _compose_fpi(
    photo: PreparedFpiPhoto, side_cm: float
) -> tuple[torch.Tensor, torch.Tensor, list[Box4]]:
    patch = torch.full((1, 3, 64, 64), 0.9)

    return composite_fpi_batch(patch, [photo], [_fpi_drape()], PrinterConfig(), _fpi_cfg(side_cm))


def test_fpi_metric_scaling_halves_banner_around_top_center() -> None:
    torch.manual_seed(0)
    _, _, full = _compose_fpi(_fpi_photo(), 61.0)
    _, _, half = _compose_fpi(_fpi_photo(), 30.5)

    full_w, half_w = full[0][2] - full[0][0], half[0][2] - half[0][0]
    assert half_w == pytest.approx(0.5 * full_w, rel=0.12)
    assert (half[0][0] + half[0][2]) / 2 == pytest.approx((full[0][0] + full[0][2]) / 2, abs=1.5)
    assert half[0][1] == pytest.approx(full[0][1], abs=1.5)


def test_fpi_foreground_occluder_preserves_photo_pixels() -> None:
    torch.manual_seed(0)
    fg_mask = torch.zeros((1, FPI_H, FPI_W), dtype=torch.float16)
    fg_mask[0, FPI_H // 2 :, :] = 1.0
    photo = _fpi_photo(fg_mask)
    frames, masks, _ = _compose_fpi(photo, 61.0)

    rendered = frames[0].detach().float().permute(1, 2, 0).numpy()
    original = photo.image_srgb.float().permute(1, 2, 0).numpy()

    assert float(masks[0, 0, FPI_H // 2 :].max()) == 0.0
    assert float(masks[0, 0, : FPI_H // 2].max()) > 0.5
    assert float(np.abs(rendered[FPI_H // 2 + 2 :] - original[FPI_H // 2 + 2 :]).max()) < 1e-3
