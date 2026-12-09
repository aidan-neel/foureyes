"""Build every defense suite into the cache, and serve fit-split samples to PyTorch."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from yolo_patch_forge.data.datasets import SceneDataset
from yolo_patch_forge.defense.build_dust2 import build_dust2_suite
from yolo_patch_forge.defense.build_dust2_fit import build_dust2_split
from yolo_patch_forge.defense.build_external import build_apricot_suites, build_coco_reserved
from yolo_patch_forge.defense.build_synth import build_synth_suite, build_v1_suite
from yolo_patch_forge.defense.coco_pool import CocoPartition, build_partition, person_free
from yolo_patch_forge.defense.records import (
    FIT_SUITES,
    SampleRecord,
    Suite,
    load_sample,
    read_index,
    write_index,
)
from yolo_patch_forge.defense.splits import SplitManifest

PARTITION_NAME = "coco_partition.json"
V1_DATASET = Path("datasets/patch_forge_v1")
BUILD_ORDER: tuple[Suite, ...] = (
    "train",
    "val",
    "test_id",
    "dust2_fni",
    "dust2_fpi",
    "dust2_fresh",
    "apricot",
    "coco_reserved",
)


def load_partition(cache_dir: Path) -> CocoPartition:
    """The COCO partition written by `build_data`."""
    return CocoPartition.model_validate_json((cache_dir / PARTITION_NAME).read_text())


def build_data(
    suites: Sequence[Suite],
    manifest: SplitManifest,
    dataset: SceneDataset,
    root: Path,
    apricot_dir: Path,
    cache_dir: Path,
    device: str,
) -> dict[Suite, int]:
    """Build the requested suites and return each one's sample count."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    partition = build_partition(dataset, manifest)
    (cache_dir / PARTITION_NAME).write_text(partition.model_dump_json(indent=2) + "\n")
    counts: dict[Suite, int] = {}
    for suite in suites:
        built = _build_suite(
            suite, manifest, dataset, partition, root, apricot_dir, cache_dir, device
        )
        for name, records in built.items():
            write_index(records, cache_dir / name)
            counts[name] = len(records)

    return counts


def _build_suite(
    suite: Suite,
    manifest: SplitManifest,
    dataset: SceneDataset,
    partition: CocoPartition,
    root: Path,
    apricot_dir: Path,
    cache_dir: Path,
    device: str,
) -> dict[Suite, list[SampleRecord]]:
    v1_dir = root / V1_DATASET
    paths = dataset.image_paths()
    if suite in ("train", "val"):
        pool = partition.train_backgrounds if suite == "train" else partition.val_backgrounds
        photos = [paths[i] for i in person_free(dataset, pool)]
        records = build_v1_suite(suite, v1_dir, manifest, cache_dir)
        records += build_synth_suite(suite, dataset, partition, manifest, root, cache_dir)
        records += build_dust2_split(suite, manifest, root, photos, cache_dir, device)
        return {suite: records}

    if suite == "test_id":
        return {suite: build_v1_suite("test", v1_dir, manifest, cache_dir)}

    test_photos = [paths[i] for i in person_free(dataset, partition.test_texture_photos)]
    if suite in ("dust2_fni", "dust2_fpi"):
        return {suite: build_dust2_suite(suite, manifest, root, test_photos, cache_dir, device)}

    if suite == "dust2_fresh":
        return {suite: build_dust2_split(suite, manifest, root, test_photos, cache_dir, device)}

    if suite in ("apricot", "apricot_tainted"):
        return build_apricot_suites(apricot_dir, manifest, cache_dir)

    return {suite: build_coco_reserved(dataset, partition, cache_dir)}


def _check_fit(suite: Suite) -> None:
    if suite not in FIT_SUITES:
        raise PermissionError(
            f"suite {suite!r} is a test suite; training and calibration may only read "
            f"{FIT_SUITES}. Score test suites once with `yolo-patch-forge defense eval`."
        )


def read_fit_index(suite: Suite, cache_dir: Path) -> list[SampleRecord]:
    """Records of a train or val suite; refuses any test suite."""
    _check_fit(suite)

    return read_index(suite, cache_dir)


class FitDataset(Dataset[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]):
    """Train/val samples as `(image (3, H, W) float, target mask (1, H, W) float, label)`.

    Benign overlays get an all-zero target: only adversarial pixels are positive.
    """

    def __init__(self, suite: Suite, cache_dir: Path) -> None:
        self.records = read_fit_index(suite, cache_dir)
        self.cache_dir = cache_dir

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        sample = load_sample(self.records[index], self.cache_dir)
        image = torch.from_numpy(sample.image).permute(2, 0, 1).float() / 255.0
        target = sample.mask & bool(sample.label)
        mask = torch.from_numpy(np.ascontiguousarray(target)).float()[None]

        return image, mask, torch.tensor(float(sample.label))
