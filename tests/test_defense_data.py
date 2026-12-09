"""Tests that defense data builders and loaders keep images and masks aligned."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import numpy as np
import pytest
import torch
from PIL import Image

from yolo_patch_forge.defense.build_dust2 import (
    FNI_BANKS,
    FPI_BANK,
    MASK_BOX_MARGIN,
    fni_mask,
    view_key,
)
from yolo_patch_forge.defense.composite2d import composite_texture
from yolo_patch_forge.defense.data import FitDataset
from yolo_patch_forge.defense.postprocess import postprocess
from yolo_patch_forge.defense.records import (
    SampleKind,
    SampleRecord,
    load_sample,
    read_index,
    save_mask,
    save_rgb,
    write_index,
)
from yolo_patch_forge.defense.textures import (
    TEXTURE_FAMILIES,
    TEXTURE_SIZE,
    TextureFamily,
    benign_texture,
)


def test_composite_mask_marks_exactly_the_textured_pixels() -> None:
    background = np.zeros((128, 128, 3), dtype=np.uint8)
    texture = np.ones((32, 32, 3), dtype=np.float32)
    image, mask = composite_texture(background, texture, seed=3)
    brightness = image.mean(axis=2)

    assert mask.any()
    assert brightness[mask].min() > 0
    assert brightness[~mask].mean() < brightness[mask].mean() / 4


def test_composite_on_an_anchor_lands_inside_that_box() -> None:
    background = np.zeros((256, 256, 3), dtype=np.uint8)
    texture = np.ones((32, 32, 3), dtype=np.float32)
    _, mask = composite_texture(background, texture, seed=4, anchor=(100, 100, 200, 220))
    rows, cols = np.nonzero(mask)

    assert 100 <= cols.mean() <= 200
    assert 100 <= rows.mean() <= 220


def test_composite_centre_stays_inside_the_photo_bounds() -> None:
    background = np.zeros((256, 256, 3), dtype=np.uint8)
    texture = np.ones((32, 32, 3), dtype=np.float32)
    for seed in range(5):
        _, mask = composite_texture(background, texture, seed, bounds=(0, 64, 256, 192))
        rows, _ = np.nonzero(mask)
        assert 64 <= rows.mean() <= 192


def test_postprocess_keeps_shape_and_is_deterministic_per_seed() -> None:
    image = np.random.default_rng(0).integers(0, 256, size=(64, 96, 3), dtype=np.uint8)

    assert postprocess(image, 5).shape == image.shape
    assert np.array_equal(postprocess(image, 5), postprocess(image, 5))


@pytest.mark.parametrize("family", TEXTURE_FAMILIES)
def test_every_benign_family_renders_a_valid_texture(family: TextureFamily, tmp_path: Path) -> None:
    photo = tmp_path / "photo.png"
    Image.fromarray(np.full((80, 120, 3), 90, dtype=np.uint8)).save(photo)
    texture = benign_texture(family, seed=1, photos=[photo])

    assert texture.shape == (TEXTURE_SIZE, TEXTURE_SIZE, 3)
    assert texture.min() >= 0.0 and texture.max() <= 1.0


def test_fni_mask_keeps_lit_pixels_inside_the_grown_patch_box_only() -> None:
    e_irrad = torch.zeros((3, 64, 64), dtype=torch.float16)
    e_irrad[:, 10:30, 10:30] = 1.0
    e_irrad[:, 50:60, 50:60] = 1.0
    mask = fni_mask(e_irrad, [10.0, 10.0, 30.0, 30.0])

    assert mask[10:30, 10:30].all()
    assert not mask[50:60, 50:60].any()
    assert mask.sum() == 400
    assert MASK_BOX_MARGIN > 0


def _record(sample_id: str, label: Literal[0, 1], kind: SampleKind) -> SampleRecord:
    return SampleRecord(
        sample_id=sample_id,
        suite="train",
        label=label,
        kind=kind,
        image_path=f"images/{sample_id}.png",
        mask_path=f"masks/{sample_id}.png",
        background_id="coco:1",
    )


def test_loader_returns_aligned_mask_and_zero_target_for_benign(tmp_path: Path) -> None:
    folder = tmp_path / "train"
    mask = np.zeros((32, 32), dtype=bool)
    mask[4:12, 6:20] = True
    image = np.zeros((32, 32, 3), dtype=np.uint8)
    image[mask] = 200
    for sample_id in ("pos", "ben"):
        save_rgb(image, folder / f"images/{sample_id}.png")
        save_mask(mask, folder / f"masks/{sample_id}.png")

    write_index([_record("pos", 1, "patch"), _record("ben", 0, "benign")], folder)
    records = read_index("train", tmp_path)
    loaded = load_sample(records[1], tmp_path)
    dataset = FitDataset("train", tmp_path)
    benign_target = dataset[0][1]
    patch_target = dataset[1][1]

    assert loaded.record.sample_id == "pos"
    assert np.array_equal(loaded.mask, mask)
    assert np.array_equal(loaded.image[..., 0] > 0, mask)
    assert benign_target.sum() == 0
    assert torch.equal(patch_target[0] > 0.5, torch.from_numpy(mask))


def test_write_index_refuses_repeated_sample_ids(tmp_path: Path) -> None:
    record = _record("dup", 1, "patch")

    with pytest.raises(ValueError, match="repeat"):
        write_index([record, record], tmp_path / "train")


def test_view_keys_differ_across_banks_that_share_file_stems() -> None:
    stem = "ct_sas_dust2_a_long_5cf76a7ffa23.pt"
    keys = {view_key(path / stem) for path in (*FNI_BANKS.values(), FPI_BANK)}

    assert len(keys) == 3
