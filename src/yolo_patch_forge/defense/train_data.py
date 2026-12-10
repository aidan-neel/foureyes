"""Training-time sampling and augmentation for the patch segmenter (train split only).

The sampler draws each (domain, label) group at a fixed share, so the many 2D renders cannot
drown out the Dust II shirts and posters. Augmentation zooms in and out (far-range shirt
patches are tiny), crops around the patch most of the time, mirrors, and jitters exposure.
Photometric augmentation (hue, saturation, blur, noise, JPEG) at a variant's strength stops
the segmenter from memorising the colours of the few train patches.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, WeightedRandomSampler

from yolo_patch_forge.defense.data import FitDataset
from yolo_patch_forge.defense.records import SampleRecord, load_sample
from yolo_patch_forge.defense.textures import HARD_FAMILIES, family_of
from yolo_patch_forge.defense.val_metrics import domain_of

DEFAULT_SHARES: dict[str, float] = {
    "2d:1": 0.14,
    "2d:0": 0.14,
    "shirt:1": 0.2,
    "shirt:0": 0.2,
    "poster:1": 0.16,
    "poster:0": 0.16,
}
PATCH_CENTRED_CROP = 0.7
EXPOSURE = (0.8, 1.2)
CONTRAST = (0.85, 1.15)
HUE_SHIFT_DEG = 40.0
SATURATION = (0.6, 1.4)
BLUR_SIGMA = (0.3, 1.5)
NOISE_SIGMA = 0.03
JPEG_QUALITY = (30, 90)


def group_of(record: SampleRecord) -> str:
    """Sampler group: domain and label, e.g. `shirt:1`."""
    return f"{domain_of(record)}:{record.label}"


def sample_weights(
    records: Sequence[SampleRecord], shares: Mapping[str, float], hard_weight: float = 1.0
) -> np.ndarray:
    """Per-record weights so each group is drawn at its share (renormalised over present
    groups); hard benign families count `hard_weight` times inside their group."""
    groups = [group_of(record) for record in records]
    boost = np.array(
        [
            hard_weight
            if record.texture_id and family_of(record.texture_id) in HARD_FAMILIES
            else 1.0
            for record in records
        ]
    )
    totals: dict[str, float] = {}
    for group, weight in zip(groups, boost, strict=True):
        totals[group] = totals.get(group, 0.0) + float(weight)

    present = sum(shares.get(group, 0.0) for group in totals)
    if present <= 0:
        raise ValueError(f"no record falls in a group with a share; groups {sorted(totals)}")

    return np.array(
        [
            shares.get(group, 0.0) / present * weight / totals[group]
            for group, weight in zip(groups, boost, strict=True)
        ]
    )


def _crop_origin(
    mask: np.ndarray, crop: int, rng: np.random.Generator, centred: bool
) -> tuple[int, int]:
    height, width = mask.shape
    if centred and mask.any():
        rows, cols = np.nonzero(mask)
        pick = int(rng.integers(len(rows)))
        top = int(rows[pick]) - int(rng.integers(crop // 8, crop - crop // 8))
        left = int(cols[pick]) - int(rng.integers(crop // 8, crop - crop // 8))
        return int(np.clip(top, 0, height - crop)), int(np.clip(left, 0, width - crop))

    return int(rng.integers(0, height - crop + 1)), int(rng.integers(0, width - crop + 1))


def photometric(image: np.ndarray, rng: np.random.Generator, strength: float) -> np.ndarray:
    """Hue, saturation, blur, noise, and JPEG jitter of a uint8 RGB image; each step fires with
    probability `strength` (colour) or `strength / 2` (the rest)."""
    if rng.uniform() < strength:
        hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV).astype(np.float32)
        hsv[..., 0] = (hsv[..., 0] + rng.uniform(-1, 1) * HUE_SHIFT_DEG / 2) % 180
        hsv[..., 1] = np.clip(hsv[..., 1] * rng.uniform(*SATURATION), 0, 255)
        image = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB)

    if rng.uniform() < strength / 2:
        image = cv2.GaussianBlur(image, (0, 0), rng.uniform(*BLUR_SIGMA))

    if rng.uniform() < strength / 2:
        noise = rng.normal(0.0, rng.uniform(0, NOISE_SIGMA) * 255, image.shape)
        image = np.clip(image + noise, 0, 255).astype(np.uint8)

    if rng.uniform() < strength / 2:
        quality = int(rng.integers(*JPEG_QUALITY))
        _, encoded = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, quality])
        image = cv2.imdecode(encoded, cv2.IMREAD_UNCHANGED)

    return image


def augment(
    image: np.ndarray,
    mask: np.ndarray,
    rng: np.random.Generator,
    crop: int,
    zoom: tuple[float, float],
    positive: bool,
    strength: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Zoom, crop to `crop` x `crop`, mirror, and jitter exposure of a uint8 image and mask,
    plus photometric jitter at `strength`."""
    scale = float(np.exp(rng.uniform(np.log(zoom[0]), np.log(zoom[1]))))
    height, width = image.shape[:2]
    size = (max(crop, round(width * scale)), max(crop, round(height * scale)))
    interpolation = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
    image = cv2.resize(image, size, interpolation=interpolation)
    mask = cv2.resize(mask.astype(np.uint8), size, interpolation=cv2.INTER_NEAREST).astype(bool)
    centred = positive and rng.uniform() < PATCH_CENTRED_CROP
    top, left = _crop_origin(mask, crop, rng, centred)
    image = photometric(image[top : top + crop, left : left + crop], rng, strength)
    image = image.astype(np.float32) / 255.0
    mask = mask[top : top + crop, left : left + crop]
    if rng.uniform() < 0.5:
        image, mask = image[:, ::-1], mask[:, ::-1]

    mean = image.mean()
    image = (image - mean) * rng.uniform(*CONTRAST) + mean
    image = np.clip(image * rng.uniform(*EXPOSURE), 0.0, 1.0)

    return np.ascontiguousarray(image), np.ascontiguousarray(mask)


class AugmentedTrainSet(FitDataset):
    """The train suite with `augment` applied; seeded per worker and sample."""

    def __init__(
        self, cache_dir: Path, crop: int, zoom: tuple[float, float], strength: float = 0.0
    ) -> None:
        super().__init__("train", cache_dir)
        self.crop = crop
        self.zoom = zoom
        self.strength = strength

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        sample = load_sample(self.records[index], self.cache_dir)
        rng = np.random.default_rng((torch.initial_seed() + index) % 2**63)
        target = sample.mask & bool(sample.label)
        positive = bool(sample.label)
        image, mask = augment(
            sample.image, target, rng, self.crop, self.zoom, positive, self.strength
        )
        image_t = torch.from_numpy(image).permute(2, 0, 1)
        mask_t = torch.from_numpy(mask).float()[None]

        return image_t, mask_t, torch.tensor(float(sample.label))


def train_loader(
    dataset: AugmentedTrainSet,
    shares: Mapping[str, float],
    hard_weight: float,
    samples: int,
    batch_size: int,
    seed: int,
) -> DataLoader:
    """Group-balanced loader drawing `samples` augmented samples per epoch."""
    weights = sample_weights(dataset.records, shares, hard_weight)
    generator = torch.Generator().manual_seed(seed)
    sampler = WeightedRandomSampler(weights.tolist(), samples, generator=generator)

    return DataLoader(
        dataset,
        batch_size=batch_size,
        sampler=sampler,
        num_workers=8,
        drop_last=True,
        persistent_workers=False,
    )
