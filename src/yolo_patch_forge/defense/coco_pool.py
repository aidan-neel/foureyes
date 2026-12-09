"""Partition COCO val2017 into detector-train, detector-val, and reserved test-only images.

The reserved pool excludes every image a v1 render used and every image any attack run or
attack benchmark could have drawn (the first `ATTACK_POOL_LIMIT` qualifying images per class and
split, a superset of the real draws), so false-alarm and clean-cost numbers use unseen photos.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
from pydantic import BaseModel

from yolo_patch_forge.config import COCO_CLASS_IDS
from yolo_patch_forge.data.datasets import Box, LetterboxInfo, SceneDataset, load_image_tensor
from yolo_patch_forge.defense.records import IMG_SIZE
from yolo_patch_forge.defense.splits import SplitManifest

ATTACK_POOL_LIMIT = 512
RESERVED_COUNT = 500
TEST_TEXTURE_COUNT = 150
PERSON_CLASS_ID = 0
_SPLITS = ("train", "val")


class CocoPartition(BaseModel):
    """COCO image ids for each role; the four id lists are pairwise disjoint."""

    attack_pool_limit: int
    used_by_attacks_or_v1: int
    train_backgrounds: list[int]
    val_backgrounds: list[int]
    reserved_test: list[int]
    test_texture_photos: list[int]

    def assert_disjoint(self) -> None:
        """Raise when an image id serves two roles."""
        roles = {
            "train_backgrounds": set(self.train_backgrounds),
            "val_backgrounds": set(self.val_backgrounds),
            "reserved_test": set(self.reserved_test),
            "test_texture_photos": set(self.test_texture_photos),
        }
        names = sorted(roles)
        for index, a in enumerate(names):
            for b in names[index + 1 :]:
                shared = roles[a] & roles[b]
                if shared:
                    raise ValueError(
                        f"COCO ids {sorted(shared)[:5]} are in both {a} and {b}; "
                        "rebuild the partition with `defense build-data`"
                    )


def _v1_ids(manifest: SplitManifest) -> dict[str, set[int]]:
    used: dict[str, set[int]] = {"train": set(), "val": set(), "test": set()}
    for record in manifest.backgrounds:
        if record.source_id.startswith("coco:") and record.v1_split is not None:
            used[record.v1_split].add(int(record.source_id.removeprefix("coco:")))

    return used


def attack_candidate_ids(dataset: SceneDataset, limit: int = ATTACK_POOL_LIMIT) -> set[int]:
    """Every image the attack trainers and benchmarks could draw for any preset class."""
    used: set[int] = set()
    for class_id in sorted(set(COCO_CLASS_IDS.values())):
        for split in _SPLITS:
            fni = dataset.load_fni_samples(class_id, split, max_samples=limit)
            fpi = dataset.load_fpi_backgrounds(
                class_id, split, include_recorded=False, max_samples=limit
            )
            used |= {int(sample.image_id) for sample in fni + fpi}

    return used


def _hash_order(ids: set[int]) -> list[int]:
    return sorted(ids, key=lambda i: hashlib.sha256(f"coco-reserve:{i}".encode()).hexdigest())


def build_partition(dataset: SceneDataset, manifest: SplitManifest) -> CocoPartition:
    """Assign every COCO image one role; deterministic in the dataset and manifest."""
    v1 = _v1_ids(manifest)
    used = attack_candidate_ids(dataset) | v1["train"] | v1["val"] | v1["test"]
    all_ids = set(dataset.image_paths())
    unused = _hash_order(all_ids - used)
    reserved = unused[:RESERVED_COUNT]
    texture_photos = unused[RESERVED_COUNT : RESERVED_COUNT + TEST_TEXTURE_COUNT]
    held = set(reserved) | set(texture_photos) | v1["test"]
    train = [i for i in all_ids - held - v1["val"] if dataset.split_for(i) == "train"]
    val = [i for i in all_ids - held - v1["train"] if dataset.split_for(i) == "val"]
    partition = CocoPartition(
        attack_pool_limit=ATTACK_POOL_LIMIT,
        used_by_attacks_or_v1=len(used),
        train_backgrounds=sorted(train),
        val_backgrounds=sorted(val),
        reserved_test=sorted(reserved),
        test_texture_photos=sorted(texture_photos),
    )
    partition.assert_disjoint()

    return partition


def letterboxed(path: Path) -> tuple[np.ndarray, LetterboxInfo]:
    """Gray-padded `(640, 640, 3)` uint8 image and its letterbox geometry."""
    tensor, info = load_image_tensor(path, IMG_SIZE)
    scaled = tensor[0].permute(1, 2, 0).mul(255.0).round()
    pixels = scaled.byte().numpy()

    return pixels, info


def letterbox_box(box: Box, info: LetterboxInfo) -> Box:
    """Map an original-pixel `xyxy` box into letterboxed pixels."""
    x1, y1, x2, y2 = box

    return (
        x1 * info.scale + info.pad_x,
        y1 * info.scale + info.pad_y,
        x2 * info.scale + info.pad_x,
        y2 * info.scale + info.pad_y,
    )


def person_free(dataset: SceneDataset, ids: list[int]) -> list[int]:
    """The ids whose annotations contain no person, for natural-photo texture crops."""
    return [i for i in ids if all(cls != PERSON_CLASS_ID for cls, _ in dataset.object_boxes(i))]
