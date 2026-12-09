"""Cached defense samples: one record per image, plus the suite and split each belongs to."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
from PIL import Image
from pydantic import BaseModel

DEFENSE_DIR = Path("runs/defense_v2")
V1_DEFENSE_DIR = Path("runs/defense")
CACHE_DIR = DEFENSE_DIR / "cache"
IMG_SIZE = 640

Suite = Literal[
    "train",
    "val",
    "test_id",
    "dust2_fni",
    "dust2_fpi",
    "dust2_fresh",
    "apricot",
    "apricot_tainted",
    "coco_reserved",
]
FitSplit = Literal["train", "val"]
SampleKind = Literal["patch", "benign", "clean"]
AttackMode = Literal["fni", "fpi", "misclassify"]
Surface = Literal["shirt", "poster"]

FIT_SUITES: tuple[Suite, ...] = ("train", "val")
TEST_SUITES: tuple[Suite, ...] = (
    "test_id",
    "dust2_fni",
    "dust2_fpi",
    "dust2_fresh",
    "apricot",
    "apricot_tainted",
    "coco_reserved",
)
INDEX_NAME = "index.jsonl"


class SampleRecord(BaseModel):
    """One cached image; paths are relative to its suite folder.

    `label` is 1 for an adversarial patch and 0 for benign overlays and clean images.
    `reference_id` names the clean reference of a positive: the benign composite of the same
    Dust II view, or the paired clean v1 frame. `target_box_xyxy` is the hidden object's box
    for Dust II FNI (the agent) and the patch or poster box for FPI; frame-level otherwise.
    `surface` and `view_path` are set on Dust II composites only.
    """

    sample_id: str
    suite: Suite
    label: Literal[0, 1]
    kind: SampleKind
    image_path: str
    mask_path: str | None = None
    patch_key: str | None = None
    texture_id: str | None = None
    background_id: str
    view_id: str | None = None
    attack_mode: AttackMode | None = None
    target_class_id: int | None = None
    reference_id: str | None = None
    target_box_xyxy: tuple[float, float, float, float] | None = None
    surface: Surface | None = None
    view_path: str | None = None


@dataclass(frozen=True)
class DefenseSample:
    """A loaded record: `(H, W, 3)` uint8 image and `(H, W)` bool mask of the overlay pixels."""

    record: SampleRecord
    image: np.ndarray
    mask: np.ndarray

    @property
    def label(self) -> int:
        return self.record.label

    @property
    def suite(self) -> Suite:
        return self.record.suite

    @property
    def group_ids(self) -> dict[str, str | None]:
        """Ids a grouped analysis can stratify by: patch, background, and view."""
        record = self.record

        return {
            "patch": record.patch_key,
            "background": record.background_id,
            "view": record.view_id,
        }


def suite_dir(suite: Suite, cache_dir: Path = CACHE_DIR) -> Path:
    """Folder holding one suite's images, masks, and index."""
    return cache_dir / suite


def write_index(records: list[SampleRecord], folder: Path) -> None:
    """Write a suite index, one JSON record per line, in a stable order.

    Raises when two records share a sample id, since the second would overwrite the first's
    image on disk.
    """
    ids = [record.sample_id for record in records]
    if len(set(ids)) != len(ids):
        repeated = sorted({i for i in ids if ids.count(i) > 1})
        raise ValueError(f"sample ids {repeated[:3]} repeat; make each id unique in its suite")

    folder.mkdir(parents=True, exist_ok=True)
    lines = [record.model_dump_json() for record in sorted(records, key=lambda r: r.sample_id)]
    (folder / INDEX_NAME).write_text("\n".join(lines) + "\n")


def read_index(suite: Suite, cache_dir: Path = CACHE_DIR) -> list[SampleRecord]:
    """Every record of a built suite; raises with the build command when it is missing."""
    path = suite_dir(suite, cache_dir) / INDEX_NAME
    if not path.is_file():
        raise FileNotFoundError(
            f"suite {suite!r} has no index at {path}; run `yolo-patch-forge defense build-data`"
        )

    lines = path.read_text().splitlines()

    return [SampleRecord.model_validate_json(line) for line in lines if line.strip()]


def save_rgb(image: np.ndarray, path: Path) -> None:
    """Save an `(H, W, 3)` uint8 array as PNG, creating parent folders."""
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(image).save(path)


def save_mask(mask: np.ndarray, path: Path) -> None:
    """Save an `(H, W)` bool mask as a 0/255 PNG."""
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(mask.astype(np.uint8) * 255).save(path)


def load_sample(record: SampleRecord, cache_dir: Path = CACHE_DIR) -> DefenseSample:
    """Read one record's image and mask from its suite folder."""
    folder = suite_dir(record.suite, cache_dir)
    with Image.open(folder / record.image_path) as opened:
        image = np.array(opened.convert("RGB"), dtype=np.uint8)

    mask = np.zeros(image.shape[:2], dtype=bool)
    if record.mask_path is not None:
        with Image.open(folder / record.mask_path) as opened:
            mask = np.asarray(opened.convert("L")) > 127

    return DefenseSample(record=record, image=image, mask=mask)


def iter_suite(suite: Suite, cache_dir: Path = CACHE_DIR) -> Iterator[DefenseSample]:
    """Load every sample of a suite in index order."""
    for record in read_index(suite, cache_dir):
        yield load_sample(record, cache_dir)
