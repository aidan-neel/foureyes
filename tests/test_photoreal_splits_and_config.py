"""CPU-only tests for COCO photo split disjointness and photoreal config validation."""

from __future__ import annotations

import json
import zipfile
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image
from pydantic import ValidationError

from yolo_patch_forge.photoreal.coco_photos import (
    FniPhotoRecord,
    FpiPhotoRecord,
    PhotoSplitManifest,
    build_or_load_splits,
)
from yolo_patch_forge.photoreal.config import (
    DEFAULT_TRAIN_MODELS,
    HELD_OUT_MODEL,
    PhotorealBenchConfig,
    PhotorealTrainConfig,
    PhotoSplitConfig,
)
from yolo_patch_forge.photoreal.frozen import FrozenCandidate
from yolo_patch_forge.photoreal.objectives import compute_ink_budget_loss, compute_ink_coverage

ANNOTATION_ZIP = "annotations_trainval2017.zip"
KEYPOINTS_MEMBER = "annotations/person_keypoints_val2017.json"
INSTANCES_MEMBER = "annotations/instances_val2017.json"
IMAGE_SIZE = 512
FNI_IDS = tuple(range(1, 13))
FPI_IDS = tuple(range(13, 25))


def _write_image(path: Path, seed: int) -> None:
    ramp = np.linspace(20.0, 235.0, IMAGE_SIZE, dtype=np.float32)
    rng = np.random.default_rng(seed)
    red = np.tile(ramp[None, :], (IMAGE_SIZE, 1))
    green = np.tile(ramp[:, None], (1, IMAGE_SIZE))
    blue = np.full((IMAGE_SIZE, IMAGE_SIZE), 140.0, dtype=np.float32)
    rgb = np.stack((red, green, blue), axis=-1)
    rgb = np.clip(rgb + rng.normal(0.0, 2.0, rgb.shape), 0.0, 255.0).astype(np.uint8)
    Image.fromarray(rgb, mode="RGB").save(path, format="JPEG", quality=90)


def _person_keypoints() -> list[float]:
    kp = np.zeros((17, 3), dtype=np.float32)
    kp[5] = (190.0, 205.0, 2.0)
    kp[6] = (310.0, 205.0, 2.0)
    kp[11] = (206.0, 430.0, 2.0)
    kp[12] = (294.0, 430.0, 2.0)

    return [float(v) for v in kp.reshape(-1)]


def _coco_documents() -> tuple[dict[str, object], dict[str, object]]:
    images = [
        {
            "id": image_id,
            "file_name": f"image_{image_id:012d}.jpg",
            "width": IMAGE_SIZE,
            "height": IMAGE_SIZE,
        }
        for image_id in (*FNI_IDS, *FPI_IDS)
    ]
    keypoints_anns = [
        {
            "image_id": image_id,
            "category_id": 1,
            "iscrowd": 0,
            "bbox": [170.0, 70.0, 180.0, 380.0],
            "segmentation": [[170.0, 180.0, 330.0, 180.0, 330.0, 460.0, 170.0, 460.0]],
            "keypoints": _person_keypoints(),
        }
        for image_id in FNI_IDS
    ]
    keypoints_doc: dict[str, object] = {"images": images, "annotations": keypoints_anns}
    instances_doc: dict[str, object] = {
        "images": images,
        "annotations": [{"image_id": image_id, "category_id": 1} for image_id in FNI_IDS],
    }

    return keypoints_doc, instances_doc


def _build_coco_fixture(root: Path) -> None:
    images_dir = root / "images"
    images_dir.mkdir(parents=True)
    for index, image_id in enumerate((*FNI_IDS, *FPI_IDS)):
        _write_image(images_dir / f"image_{image_id:012d}.jpg", seed=image_id + index)

    keypoints_doc, instances_doc = _coco_documents()
    with zipfile.ZipFile(root / ANNOTATION_ZIP, "w") as zf:
        zf.writestr(KEYPOINTS_MEMBER, json.dumps(keypoints_doc))
        zf.writestr(INSTANCES_MEMBER, json.dumps(instances_doc))


def _split_config(root: Path) -> PhotoSplitConfig:
    return PhotoSplitConfig(
        coco_dir=root,
        split_path=root / "splits.json",
        fni_train_count=4,
        fni_val_count=2,
        fni_test_count=4,
        fpi_train_count=4,
        fpi_val_count=2,
        fpi_test_count=4,
    )


def _ids(records: list[FniPhotoRecord] | list[FpiPhotoRecord]) -> set[int]:
    return {record.image_id for record in records}


def test_build_or_load_splits_are_disjoint_and_person_free(tmp_path: Path) -> None:
    _build_coco_fixture(tmp_path)
    cfg = _split_config(tmp_path)

    manifest = build_or_load_splits(cfg)
    manifest.verify_disjoint()

    assert len(manifest.fni_train) == cfg.fni_train_count
    assert len(manifest.fni_val) == cfg.fni_val_count
    assert len(manifest.fni_test) == cfg.fni_test_count
    assert len(manifest.fpi_train) == cfg.fpi_train_count
    assert len(manifest.fpi_val) == cfg.fpi_val_count
    assert len(manifest.fpi_test) == cfg.fpi_test_count

    fni_train = _ids(manifest.fni_train)
    fni_val = _ids(manifest.fni_val)
    fni_test = _ids(manifest.fni_test)
    assert not (fni_train & fni_val)
    assert not (fni_train & fni_test)
    assert not (fni_val & fni_test)

    fpi_train = _ids(manifest.fpi_train)
    fpi_val = _ids(manifest.fpi_val)
    fpi_test = _ids(manifest.fpi_test)
    assert not (fpi_train & fpi_val)
    assert not (fpi_train & fpi_test)
    assert not (fpi_val & fpi_test)

    person_ids = set(FNI_IDS)
    for group in (manifest.fpi_train, manifest.fpi_val, manifest.fpi_test):
        assert not (_ids(group) & person_ids)

    assert manifest.seed == cfg.seed
    assert cfg.split_path.is_file()


def test_saved_splits_reload_identically(tmp_path: Path) -> None:
    _build_coco_fixture(tmp_path)
    cfg = _split_config(tmp_path)

    manifest = build_or_load_splits(cfg)
    saved = json.loads(cfg.split_path.read_text(encoding="utf-8"))
    assert saved["seed"] == cfg.seed
    assert len(saved["fni_train"]) == cfg.fni_train_count

    reloaded = build_or_load_splits(cfg)
    assert reloaded.model_dump() == manifest.model_dump()


def test_verify_disjoint_rejects_duplicate_image_id(tmp_path: Path) -> None:
    _build_coco_fixture(tmp_path)
    manifest = build_or_load_splits(_split_config(tmp_path))

    duplicated_fni = manifest.model_copy(
        update={"fni_test": [manifest.fni_train[0], *manifest.fni_test[1:]]}
    )
    with pytest.raises(ValueError, match="FNI"):
        duplicated_fni.verify_disjoint()

    duplicated_fpi = manifest.model_copy(
        update={"fpi_test": [manifest.fpi_train[0], *manifest.fpi_test[1:]]}
    )
    with pytest.raises(ValueError, match="FPI"):
        duplicated_fpi.verify_disjoint()


def test_manifest_accepts_valid_splits(tmp_path: Path) -> None:
    _build_coco_fixture(tmp_path)
    manifest = build_or_load_splits(_split_config(tmp_path))
    payload = manifest.model_dump()

    rebuilt = PhotoSplitManifest.model_validate(payload)
    rebuilt.verify_disjoint()
    assert rebuilt.model_dump() == payload


def test_photoreal_train_config_rejects_held_out_model() -> None:
    with pytest.raises(ValidationError, match="held out"):
        PhotorealTrainConfig(models=(HELD_OUT_MODEL,))

    with pytest.raises(ValidationError, match="held out"):
        PhotorealTrainConfig(models=("yolo11n.pt", f"weights/{HELD_OUT_MODEL}"))


def test_photoreal_train_config_accepts_default_models() -> None:
    cfg = PhotorealTrainConfig()

    assert cfg.models == DEFAULT_TRAIN_MODELS
    assert HELD_OUT_MODEL not in cfg.models
    assert cfg.objective == "fni"
    assert cfg.patch_resolution >= 64


def test_all_existing_frozen_json_validate() -> None:
    for path in Path("runs/photoreal").glob("*/frozen.json"):
        frozen = FrozenCandidate.model_validate_json(path.read_text(encoding="utf-8"))
        PhotorealBenchConfig.model_validate(frozen.config)
        assert frozen.compositor_mode
        assert frozen.compositor_config


def test_ink_coverage_white_black_and_hinge_gradient() -> None:
    white = torch.ones((1, 3, 4, 4))
    black = torch.zeros((1, 3, 4, 4))
    white_cmyk, white_luma = compute_ink_coverage(white)
    black_cmyk, black_luma = compute_ink_coverage(black)

    assert float(white_cmyk) < 0.01
    assert float(white_luma) < 0.01
    assert float(black_cmyk) > 0.90
    assert float(black_luma) > 0.90

    below, _, _ = compute_ink_budget_loss(white, budget=0.15, weight=2.0)
    assert float(below) == 0.0

    dark = torch.full((1, 3, 4, 4), 0.2, requires_grad=True)
    above, _, _ = compute_ink_budget_loss(dark, budget=0.15, weight=2.0)
    assert float(above.detach()) > 0.0
    above.backward()
    assert dark.grad is not None
    assert float(dark.grad.abs().sum()) > 0.0


def test_public_scoring_helpers_and_aliases() -> None:
    from yolo_patch_forge.photoreal.objectives import (
        _matched_person_conf,
        _on_cloth_person_conf,
        matched_person_conf,
        on_cloth_person_conf,
    )

    assert matched_person_conf is _matched_person_conf
    assert on_cloth_person_conf is _on_cloth_person_conf
