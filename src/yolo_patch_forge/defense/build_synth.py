"""Train/val/test_id suites from patch_forge_v1 renders, plus extra train/val 2D composites.

v1 renders keep their split unless the manifest moved the patch's lineage elsewhere (the hero
patches went to the Dust II family holdout), in which case they are dropped. Each adversarial
render also yields its paired clean frame as a hard negative. Extra composites place only that
split's patches and benign textures on that split's COCO backgrounds.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import NamedTuple

import numpy as np
from PIL import Image

from yolo_patch_forge.data.datasets import LetterboxInfo, SceneDataset
from yolo_patch_forge.dataset_gen.schema import PatchRecord, RenderedSampleRecord
from yolo_patch_forge.defense.coco_pool import (
    CocoPartition,
    letterbox_box,
    letterboxed,
    person_free,
)
from yolo_patch_forge.defense.composite2d import composite_texture
from yolo_patch_forge.defense.postprocess import postprocess, seed_for
from yolo_patch_forge.defense.records import (
    AttackMode,
    FitSplit,
    SampleRecord,
    Suite,
    save_mask,
    save_rgb,
    suite_dir,
)
from yolo_patch_forge.defense.splits import V1_TO_SPLIT, SplitManifest, patch_slug, target_class_id
from yolo_patch_forge.defense.textures import TEXTURE_FAMILIES, benign_texture

SYNTH_COUNTS: dict[FitSplit, tuple[int, int, int]] = {"train": (40, 480, 240), "val": (30, 120, 60)}
SYNTH_ORIGINS = ("patch_forge_v1", "defense_fresh")
V1_KEY_PREFIX = "datasets/patch_forge_v1"
_V1_SUITES: dict[str, Suite] = {"train": "train", "val": "val", "test": "test_id"}


def _load_rgb(path: Path) -> np.ndarray:
    with Image.open(path) as opened:
        return np.asarray(opened.convert("RGB"), dtype=np.uint8)


def _load_mask(path: Path) -> np.ndarray:
    with Image.open(path) as opened:
        return np.asarray(opened.convert("L")) > 127


def _v1_patches(dataset_dir: Path) -> dict[str, PatchRecord]:
    lines = (dataset_dir / "patches.jsonl").read_text().splitlines()
    records = [PatchRecord.model_validate_json(line) for line in lines if line.strip()]

    return {record.patch_id: record for record in records}


def _kept(sample: RenderedSampleRecord, manifest_split: Mapping[str, str]) -> bool:
    if sample.patch_id is None:
        return True

    key = f"{V1_KEY_PREFIX}/patches/raw/{sample.patch_id}.png"

    return manifest_split[key] == V1_TO_SPLIT[sample.split]


def build_v1_suite(
    v1_split: str, dataset_dir: Path, manifest: SplitManifest, cache_dir: Path
) -> list[SampleRecord]:
    """Copy one v1 split (post-processed) into its suite, adding each render's clean pair."""
    suite = _V1_SUITES[v1_split]
    folder = suite_dir(suite, cache_dir)
    patches = _v1_patches(dataset_dir)
    manifest_split = {entry.path: entry.split for entry in manifest.entries}
    lines = (dataset_dir / f"scenes_{v1_split}.jsonl").read_text().splitlines()
    samples = [RenderedSampleRecord.model_validate_json(line) for line in lines if line.strip()]
    records: list[SampleRecord] = []
    for sample in samples:
        if not _kept(sample, manifest_split):
            continue

        seed = seed_for(suite, sample.sample_id)
        adversarial = sample.label == "adversarial_patch"
        patch = patches[sample.patch_id] if sample.patch_id else None
        image_path = f"images/{sample.sample_id}.png"
        save_rgb(postprocess(_load_rgb(dataset_dir / sample.image_path), seed), folder / image_path)
        mask_path = None
        if sample.mask_path is not None:
            mask_path = f"masks/{sample.sample_id}.png"
            save_mask(_load_mask(dataset_dir / sample.mask_path), folder / mask_path)

        pair_id = f"{sample.sample_id}__clean" if adversarial and sample.clean_path else None
        records.append(
            SampleRecord(
                sample_id=sample.sample_id,
                suite=suite,
                label=1 if adversarial else 0,
                kind="patch" if adversarial else "benign" if mask_path else "clean",
                image_path=image_path,
                mask_path=mask_path,
                patch_key=f"{V1_KEY_PREFIX}/{patch.raw_path}" if patch else None,
                background_id=sample.source_scene_id,
                attack_mode=sample.attack_mode,
                target_class_id=patch.target_class_id if patch else None,
                reference_id=pair_id,
                target_box_xyxy=sample.patch_box_xyxy if sample.attack_mode == "fpi" else None,
            )
        )
        if pair_id is None or sample.clean_path is None:
            continue

        pair_path = f"images/{pair_id}.png"
        save_rgb(postprocess(_load_rgb(dataset_dir / sample.clean_path), seed), folder / pair_path)
        records.append(
            SampleRecord(
                sample_id=pair_id,
                suite=suite,
                label=0,
                kind="clean",
                image_path=pair_path,
                background_id=sample.source_scene_id,
                reference_id=sample.sample_id,
            )
        )

    return records


class _SynthPatch(NamedTuple):
    key: str
    mode: AttackMode
    target_class_id: int


class _SynthJob(NamedTuple):
    sample_id: str
    patch: _SynthPatch | None
    benign_index: int | None


def _split_patches(split: FitSplit, manifest: SplitManifest) -> list[_SynthPatch]:
    entries = [e for e in manifest.entries if e.split == split and e.kind == "patch"]

    return [
        _SynthPatch(entry.path, entry.family.split(":")[0], target_class_id(entry))
        for entry in entries
        if entry.origin in SYNTH_ORIGINS
    ]


def _synth_jobs(split: FitSplit, manifest: SplitManifest) -> list[_SynthJob]:
    per_patch, benign_count, clean_count = SYNTH_COUNTS[split]
    slugs = {entry.path: patch_slug(entry) for entry in manifest.entries}
    jobs = [
        _SynthJob(f"synth_{split}_{slugs[patch.key]}_{i:03d}", patch, None)
        for patch in _split_patches(split, manifest)
        for i in range(per_patch)
    ]
    jobs += [_SynthJob(f"synth_{split}_benign_{i:04d}", None, i) for i in range(benign_count)]
    jobs += [_SynthJob(f"synth_{split}_clean_{i:04d}", None, None) for i in range(clean_count)]

    return jobs


def _photo_bounds(info: LetterboxInfo) -> tuple[float, float, float, float]:
    right = info.pad_x + info.orig_w * info.scale
    bottom = info.pad_y + info.orig_h * info.scale

    return info.pad_x, info.pad_y, right, bottom


class _SynthRenderer:
    def __init__(self, split: FitSplit, dataset: SceneDataset, pool: list[int], root: Path) -> None:
        self.split = split
        self.dataset = dataset
        self.pool = pool
        self.root = root
        self.paths = dataset.image_paths()
        self.photos = [self.paths[i] for i in person_free(dataset, pool)]

    def _anchor(
        self, image_id: int, class_id: int | None, info: LetterboxInfo, rng: np.random.Generator
    ) -> tuple[float, float, float, float] | None:
        boxes = [b for c, b in self.dataset.object_boxes(image_id) if class_id in (None, c)]
        large = [b for b in boxes if (b[2] - b[0]) * (b[3] - b[1]) > 64 * 64]
        if not large:
            return None

        return letterbox_box(large[int(rng.integers(len(large)))], info)

    def render(self, job: _SynthJob) -> tuple[np.ndarray, np.ndarray | None, int, str | None]:
        """The composite, its overlay mask, the COCO background id, and the texture id."""
        rng = np.random.default_rng(seed_for(self.split, "synth", job.sample_id))
        image_id = self.pool[int(rng.integers(len(self.pool)))]
        background, info = letterboxed(self.paths[image_id])
        bounds = _photo_bounds(info)
        if job.patch is not None:
            texture = _load_rgb(self.root / job.patch.key).astype(np.float32) / 255.0
            on_object = job.patch.mode != "fpi"
            class_id = job.patch.target_class_id
            anchor = self._anchor(image_id, class_id, info, rng) if on_object else None
            seed = int(rng.integers(2**31))
            image, mask = composite_texture(background, texture, seed, anchor, bounds)
            return image, mask, image_id, None

        if job.benign_index is None:
            return background, None, image_id, None

        index = job.benign_index
        family = TEXTURE_FAMILIES[index % len(TEXTURE_FAMILIES)]
        texture = benign_texture(family, seed_for(self.split, "texture", str(index)), self.photos)
        anchor = self._anchor(image_id, None, info, rng) if index % 2 else None
        seed = int(rng.integers(2**31))
        image, mask = composite_texture(background, texture, seed, anchor, bounds)

        return image, mask, image_id, f"{self.split}:{family}:{index}"


def build_synth_suite(
    split: FitSplit,
    dataset: SceneDataset,
    partition: CocoPartition,
    manifest: SplitManifest,
    root: Path,
    cache_dir: Path,
) -> list[SampleRecord]:
    """Extra 2D composites for one fit split: its patches, benign textures, and clean frames.

    Benign textures sit on an object half the time, as worn FNI patches do, so object overlap
    cannot separate them from patches.
    """
    pool = partition.train_backgrounds if split == "train" else partition.val_backgrounds
    renderer = _SynthRenderer(split, dataset, pool, root)
    folder = suite_dir(split, cache_dir)
    records: list[SampleRecord] = []
    for job in _synth_jobs(split, manifest):
        image, mask, image_id, texture_id = renderer.render(job)
        image_path = f"images/{job.sample_id}.png"
        save_rgb(postprocess(image, seed_for(split, job.sample_id)), folder / image_path)
        mask_path = None
        if mask is not None:
            mask_path = f"masks/{job.sample_id}.png"
            save_mask(mask, folder / mask_path)

        patch = job.patch
        records.append(
            SampleRecord(
                sample_id=job.sample_id,
                suite=split,
                label=1 if patch else 0,
                kind="patch" if patch else "benign" if mask is not None else "clean",
                image_path=image_path,
                mask_path=mask_path,
                patch_key=patch.key if patch else None,
                texture_id=texture_id,
                background_id=f"coco:{image_id}",
                attack_mode=patch.mode if patch else None,
                target_class_id=patch.target_class_id if patch else None,
            )
        )

    return records
