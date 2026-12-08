import json
import zipfile
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from yolo_patch_forge.data import (
    LetterboxInfo,
    SceneDataset,
    calibrate_from_recorded_sessions,
    load_image_tensor,
    sample_placement_box,
    transform_norm_boxes,
)

# The 80 COCO category ids: 1-90 with ten unused numbers.
COCO_IDS = sorted(set(range(1, 91)) - {12, 26, 29, 30, 45, 66, 68, 69, 71, 83})
CONTROL = "20261207T155944Z_clean_control_office"
REAL_COCO_DIR = Path("/home/aneel/datasets/coco_val2017_clean")
PERSON, CAR = 0, 2


def _write_session(root: Path, name: str, frames: int, rgb: tuple[int, int, int]) -> None:
    frames_dir = root / name / "frames"
    frames_dir.mkdir(parents=True)
    (root / name / "manifest.json").write_text(json.dumps({"session_id": name}))

    rng = np.random.default_rng(0)
    for index in range(frames):
        noisy = np.array(rgb) + rng.normal(0.0, 5.0, (64, 96, 1))
        noisy[:, :48] -= 40
        noisy[:, 48:] += 40
        pixels = np.clip(noisy, 0, 255).astype(np.uint8)
        Image.fromarray(pixels).save(frames_dir / f"frame_{index:04d}.png")


@pytest.fixture
def coco_dir(tmp_path: Path) -> Path:
    root = tmp_path / "coco"
    root.mkdir()
    images = [{"id": i, "file_name": f"{i}.jpg", "width": 100, "height": 200} for i in range(1, 11)]
    annotations = [
        {"image_id": i, "category_id": 1, "bbox": [10, 20, 50, 100], "iscrowd": 0}
        for i in (1, 2, 5, 6)
    ]
    annotations += [
        {"image_id": 3, "category_id": 1, "bbox": [0, 0, 5, 5], "iscrowd": 0},
        {"image_id": 4, "category_id": 1, "bbox": [0, 0, 90, 180], "iscrowd": 1},
        {"image_id": 7, "category_id": 3, "bbox": [0, 0, 20, 40], "iscrowd": 0},
    ]
    instances = {
        "images": images,
        "annotations": annotations,
        "categories": [{"id": i, "name": str(i)} for i in reversed(COCO_IDS)],
    }
    with zipfile.ZipFile(root / "annotations_trainval2017.zip", "w") as archive:
        archive.writestr("annotations/instances_val2017.json", json.dumps(instances))

    subset = {
        "images": [{"image_id": 1, "split": "clean-test"}, {"image_id": 5, "split": "clean-dev"}]
    }
    (root / "clean_subset_n500_seed42.json").write_text(json.dumps(subset))

    return root


def test_category_ids_map_to_dense_class_ids(coco_dir: Path) -> None:
    mapping = SceneDataset(coco_dir).category_to_class_id

    assert len(mapping) == 80
    assert (mapping[1], mapping[3], mapping[13], mapping[90]) == (0, 2, 11, 79)


@pytest.mark.skipif(not REAL_COCO_DIR.is_dir(), reason="local COCO mirror not present")
def test_real_coco_mapping_matches_yolo_class_order() -> None:
    mapping = SceneDataset(REAL_COCO_DIR).category_to_class_id

    assert sorted(mapping) == COCO_IDS
    assert (mapping[1], mapping[3], mapping[13]) == (0, 2, 11)


def test_split_prefers_subset_assignment_over_modulo(coco_dir: Path) -> None:
    dataset = SceneDataset(coco_dir)

    assert [dataset.split_for(i) for i in (1, 5, 6, 10)] == ["val", "train", "train", "val"]


def test_fni_samples_keep_visible_uncrowded_targets_without_leaking(coco_dir: Path) -> None:
    dataset = SceneDataset(coco_dir)

    train = dataset.load_fni_samples(PERSON, "train")
    val = dataset.load_fni_samples(PERSON, "val")

    assert [sample.image_id for sample in train] == ["2", "5", "6"]
    assert [sample.image_id for sample in val] == ["1"]
    assert val[0].target_boxes == [pytest.approx((0.1, 0.1, 0.6, 0.6))]
    assert val[0].image_path == coco_dir / "images" / "1.jpg"
    assert len(dataset.load_fni_samples(PERSON, "train", max_samples=2)) == 2


def test_fpi_backgrounds_exclude_class_and_split_recorded_frames(
    coco_dir: Path, tmp_path: Path
) -> None:
    _write_session(tmp_path / "recorded", CONTROL, 10, (120, 120, 120))
    dataset = SceneDataset(coco_dir, tmp_path / "recorded")

    train = dataset.load_fpi_backgrounds(PERSON, "train")
    val = dataset.load_fpi_backgrounds(PERSON, "val")
    coco_only = dataset.load_fpi_backgrounds(PERSON, "train", include_recorded=False)

    assert [s.image_id for s in coco_only] == ["7", "8", "9"]
    assert [s.split for s in train] == ["recorded"] * 8 + ["train"] * 3
    assert [s.split for s in val] == ["recorded"] * 2 + ["val"]
    assert not {s.image_id for s in train} & {s.image_id for s in val}
    assert len(dataset.load_fpi_backgrounds(PERSON, "train", max_samples=4)) == 4


def test_fpi_backgrounds_report_missing_control_frames(coco_dir: Path, tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="include_recorded=False"):
        SceneDataset(coco_dir, tmp_path).load_fpi_backgrounds(PERSON, "train")


def test_load_image_tensor_letterboxes_with_gray_padding(tmp_path: Path) -> None:
    path = tmp_path / "wide.png"
    Image.new("RGB", (200, 100), (255, 0, 0)).save(path)

    tensor, info = load_image_tensor(path, img_size=640)

    assert tensor.shape == (1, 3, 640, 640)
    assert tensor.dtype == torch.float32
    assert info == LetterboxInfo(3.2, 0.0, 160.0, 200, 100, 640)
    assert tensor[0, :, 0, 0].tolist() == pytest.approx([114 / 255] * 3)
    assert tensor[0, :, 320, 320].tolist() == pytest.approx([1.0, 0.0, 0.0])


def test_transform_norm_boxes_applies_scale_and_padding() -> None:
    info = LetterboxInfo(3.2, 0.0, 160.0, 200, 100, 640)

    boxes = transform_norm_boxes([(0.0, 0.0, 1.0, 1.0), (0.25, 0.5, 0.75, 1.0)], info)

    assert boxes == [
        pytest.approx((0.0, 160.0, 640.0, 480.0)),
        pytest.approx((160.0, 320.0, 480.0, 480.0)),
    ]


@pytest.mark.parametrize(
    ("class_name", "band", "side_base"),
    [("person", (0.18, 0.58), 200.0), ("car", (0.30, 0.85), 160.0)],
)
def test_fni_placement_stays_on_object_region(
    class_name: str, band: tuple[float, float], side_base: float
) -> None:
    target = (200.0, 100.0, 400.0, 500.0)
    small = (0.0, 0.0, 30.0, 30.0)
    rng = np.random.default_rng(1)

    for _ in range(50):
        x1, y1, x2, y2 = sample_placement_box(
            "fni", class_name, [small, target], 640, (0.28, 0.44), rng
        )

        assert 0.28 * side_base - 1e-6 <= x2 - x1 <= 0.44 * side_base + 1e-6
        assert x2 - x1 == pytest.approx(y2 - y1)
        assert 100 + band[0] * 400 <= y1 < y2 <= 100 + band[1] * 400
        assert 250 < (x1 + x2) / 2 < 350


def test_fni_placement_centers_other_classes_on_box() -> None:
    box = sample_placement_box(
        "fni",
        "stop sign",
        [(100.0, 100.0, 300.0, 300.0)],
        640,
        (0.5, 0.5),
        np.random.default_rng(0),
    )

    assert box == pytest.approx((150.0, 150.0, 250.0, 250.0))


def test_fpi_placement_stays_in_central_region() -> None:
    rng = np.random.default_rng(2)

    for _ in range(50):
        x1, y1, x2, y2 = sample_placement_box("fpi", "person", [], 640, (0.28, 0.44), rng)

        assert min(x1, y1) >= 0.12 * 640
        assert max(x2, y2) <= 0.88 * 640 + 1e-6
        assert 0.28 * 640 <= x2 - x1 <= 0.44 * 640


def test_placement_clamps_tiny_edge_targets_to_minimum_side() -> None:
    box = sample_placement_box(
        "fni",
        "person",
        [(630.0, 630.0, 640.0, 640.0)],
        640,
        (0.3, 0.3),
        np.random.default_rng(0),
    )

    assert box == pytest.approx((616.0, 616.0, 640.0, 640.0))


def test_calibration_measures_color_range_and_noise(tmp_path: Path) -> None:
    _write_session(tmp_path, "a_session", 20, (140, 120, 100))
    _write_session(tmp_path, "b_session", 3, (140, 120, 100))

    profile = calibrate_from_recorded_sessions(tmp_path, max_frames_per_session=5)

    assert profile.session_ids == ["a_session", "b_session"]
    assert profile.frame_count == 8
    assert profile.rgb_channel_gains == pytest.approx((140 / 120, 1.0, 100 / 120), abs=0.01)
    assert profile.mean_luma == pytest.approx(122.8 / 255, abs=0.01)
    assert profile.black_p02 < 0.35 < 0.6 < profile.white_p98
    assert profile.estimated_noise_std == pytest.approx(5 / 255, rel=0.2)
    assert profile.laplacian_sharpness > 0.0


def test_calibration_without_png_frames_raises(tmp_path: Path) -> None:
    (tmp_path / "empty" / "frames").mkdir(parents=True)
    (tmp_path / "empty" / "manifest.json").write_text(json.dumps({"session_id": "empty"}))

    with pytest.raises(FileNotFoundError, match="No PNG frames"):
        calibrate_from_recorded_sessions(tmp_path)
