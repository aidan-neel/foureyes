"""Shared Pydantic schemas and constants for the leak-free defense v3 segmentation pipeline."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
from PIL import Image
from pydantic import BaseModel

DEFENSE_V3_DIR = Path("runs/defense_v3")
V3_CACHE_DIR = DEFENSE_V3_DIR / "cache"
V3_INDEX_NAME = "index.jsonl"
V3_IMG_SIZE = 640

V3Domain = Literal[
    "v1_render",
    "synth_2d",
    "dust2_shirt",
    "dust2_poster",
    "photoreal",
    "cross_arch",
    "clean_coco",
    "apricot",
    "apricot_tainted",
    "recorded",
]

POSITIVE_VAL_DOMAINS: tuple[V3Domain, ...] = (
    "v1_render",
    "synth_2d",
    "dust2_shirt",
    "dust2_poster",
    "photoreal",
    "cross_arch",
)

V3Suite = Literal[
    "train",
    "val",
    "val_confirm",
    "coco_reserved",
    "test_id",
    "dust2_fni",
    "dust2_fpi",
    "dust2_fresh",
    "photoreal_test",
    "apricot",
    "apricot_tainted",
    "recorded",
]

V3_FIT_SUITES: tuple[V3Suite, ...] = ("train", "val", "val_confirm")
V3_TEST_SUITES: tuple[V3Suite, ...] = (
    "coco_reserved",
    "test_id",
    "dust2_fni",
    "dust2_fpi",
    "dust2_fresh",
    "photoreal_test",
    "apricot",
    "apricot_tainted",
)

V3SampleKind = Literal["patch", "benign", "clean"]
V3AttackMode = Literal["fni", "fpi", "misclassify"]
V3Surface = Literal["shirt", "poster", "cloth", "wall"]


class V3SampleRecord(BaseModel):
    """One cached defense v3 image record; paths are relative to its suite directory."""

    sample_id: str
    suite: V3Suite
    domain: V3Domain
    label: Literal[0, 1]
    kind: V3SampleKind
    image_path: str
    mask_path: str | None = None
    patch_key: str | None = None
    lineage_id: str | None = None
    texture_id: str | None = None
    background_id: str
    view_id: str | None = None
    attack_mode: V3AttackMode | None = None
    target_class_id: int | None = None
    reference_id: str | None = None
    target_box_xyxy: tuple[float, float, float, float] | None = None
    surface: V3Surface | None = None
    view_path: str | None = None
    visible_pixels: int = 0
    is_unseen_benign: bool = False


@dataclass(frozen=True)
class V3LoadedSample:
    """Loaded RGB uint8 image `(H, W, 3)` and boolean target/overlay mask `(H, W)`."""

    record: V3SampleRecord
    image: np.ndarray
    mask: np.ndarray


def v3_suite_dir(suite: V3Suite, cache_dir: Path = V3_CACHE_DIR) -> Path:
    """Directory holding one v3 suite's images, masks, and index."""
    return cache_dir / suite


def write_v3_index(records: list[V3SampleRecord], folder: Path) -> None:
    """Write a deterministic v3 suite index, rejecting duplicate sample ids."""
    ids = [record.sample_id for record in records]
    if len(set(ids)) != len(ids):
        repeated = sorted({i for i in ids if ids.count(i) > 1})
        raise ValueError(f"duplicate sample ids in v3 suite: {repeated[:3]}")

    folder.mkdir(parents=True, exist_ok=True)
    lines = [record.model_dump_json() for record in sorted(records, key=lambda r: r.sample_id)]
    (folder / V3_INDEX_NAME).write_text("\n".join(lines) + "\n")


def read_v3_index(suite: V3Suite, cache_dir: Path = V3_CACHE_DIR) -> list[V3SampleRecord]:
    """Read every record of a built v3 suite."""
    path = v3_suite_dir(suite, cache_dir) / V3_INDEX_NAME
    if not path.is_file():
        raise FileNotFoundError(f"v3 suite {suite!r} missing index at {path}")

    lines = path.read_text().splitlines()

    return [V3SampleRecord.model_validate_json(line) for line in lines if line.strip()]


def read_v3_fit_index(suite: V3Suite, cache_dir: Path = V3_CACHE_DIR) -> list[V3SampleRecord]:
    """Read only fit suites (`train`, `val`, `val_confirm`); refuses every test suite."""
    if suite not in V3_FIT_SUITES:
        raise PermissionError(
            f"suite {suite!r} is a held-out test suite; fit code may only read {V3_FIT_SUITES}"
        )

    return read_v3_index(suite, cache_dir)


def load_v3_sample(record: V3SampleRecord, cache_dir: Path = V3_CACHE_DIR) -> V3LoadedSample:
    """Load RGB image and boolean mask for one `V3SampleRecord`."""
    folder = v3_suite_dir(record.suite, cache_dir)
    img_path = Path(record.image_path)
    if not img_path.is_absolute():
        img_path = folder / img_path

    with Image.open(img_path) as opened:
        image = np.array(opened.convert("RGB"), dtype=np.uint8)

    mask = np.zeros(image.shape[:2], dtype=bool)
    if record.mask_path is not None:
        m_path = Path(record.mask_path)
        if not m_path.is_absolute():
            m_path = folder / m_path
        with Image.open(m_path) as opened:
            mask = np.asarray(opened.convert("L")) > 127

    return V3LoadedSample(record=record, image=image, mask=mask)
