"""Run a detector over cached samples: image scores, pixel masks, and IoU per pixel rule."""

from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence
from pathlib import Path
from typing import Literal

import numpy as np
import torch
from pydantic import BaseModel

from yolo_patch_forge.defense.detectors.baselines import BASELINES, BaselineName, peak_score
from yolo_patch_forge.defense.detectors.segnet import (
    SegnetInference,
    load_segnet,
    segnet_logits,
    topk_score,
)
from yolo_patch_forge.defense.metrics import mask_iou
from yolo_patch_forge.defense.records import DefenseSample, SampleRecord, load_sample

DetectorName = Literal["gradient_energy", "local_entropy", "colourfulness", "segnet"]
DETECTOR_NAMES: tuple[DetectorName, ...] = (
    "gradient_energy",
    "local_entropy",
    "colourfulness",
    "segnet",
)
SEGNET_PIXEL_GRID = (0.3, 0.4, 0.5, 0.6, 0.7)
RELATIVE_PIXEL_GRID = (0.5, 0.6, 0.7, 0.8, 0.9)
BATCH_SIZE = 8

OutputFn = Callable[[torch.Tensor], tuple[torch.Tensor, torch.Tensor]]


class PixelRule(BaseModel):
    """How a score map becomes a mask: `map >= value`, or `map >= value * peak` if relative."""

    relative: bool
    value: float

    def apply(self, maps: torch.Tensor) -> torch.Tensor:
        """Bool `(B, 1, H, W)` mask of a `(B, 1, H, W)` map batch."""
        if not self.relative:
            return maps >= self.value

        peaks = maps.flatten(1).amax(dim=1).view(-1, 1, 1, 1)

        return maps >= self.value * peaks


def pixel_grid(name: DetectorName) -> list[PixelRule]:
    """Candidate pixel rules a detector's mask threshold is chosen from on val."""
    if name == "segnet":
        return [PixelRule(relative=False, value=v) for v in SEGNET_PIXEL_GRID]

    return [PixelRule(relative=True, value=v) for v in RELATIVE_PIXEL_GRID]


class Detector:
    """A detector on one device: pixel score maps and image scores of an image batch."""

    def __init__(
        self,
        name: DetectorName,
        device: str,
        checkpoint: Path | None = None,
        inference: SegnetInference | None = None,
    ) -> None:
        self.name = name
        self.device = device
        if name == "segnet":
            if checkpoint is None:
                raise ValueError("the segnet detector needs a checkpoint path")
            model = load_segnet(checkpoint, device)
            config = inference or SegnetInference(arch=model.arch)

            def segnet(images: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
                logits = segnet_logits(model, images, config.upscale)

                return torch.sigmoid(logits), topk_score(logits, config.topk)

            self._outputs: OutputFn = segnet
        else:
            baseline_name: BaselineName = name
            baseline = BASELINES[baseline_name]

            def peak(images: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
                maps = baseline(images)

                return maps, peak_score(maps)

            self._outputs = peak

    @torch.no_grad()
    def outputs(self, images: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """`(B, 1, H, W)` float maps and `(B,)` image scores of `(B, 3, H, W)` images in [0, 1]."""
        maps, scores = self._outputs(images.to(self.device))

        return maps.float(), scores.float()


class SampleScore(BaseModel):
    """A detector's verdict on one sample; `ious[i]` uses the i-th pixel rule."""

    sample_id: str
    label: int
    kind: str
    score: float
    ious: list[float]
    mask_area: list[float]


def to_tensor(samples: Sequence[DefenseSample]) -> torch.Tensor:
    """Stack samples into a `(B, 3, H, W)` float batch in `[0, 1]`."""
    stacked = np.stack([sample.image for sample in samples])

    return torch.from_numpy(stacked).permute(0, 3, 1, 2).float() / 255.0


def batches(
    records: Sequence[SampleRecord], cache_dir: Path, size: int = BATCH_SIZE
) -> Iterator[list[DefenseSample]]:
    """Load records in fixed-size batches."""
    for start in range(0, len(records), size):
        yield [load_sample(record, cache_dir) for record in records[start : start + size]]


def score_records(
    detector: Detector,
    records: Sequence[SampleRecord],
    rules: Sequence[PixelRule],
    cache_dir: Path,
) -> list[SampleScore]:
    """Image score plus mask IoU and area under every rule, for every record."""
    results: list[SampleScore] = []
    for chunk in batches(records, cache_dir):
        maps, image_scores = detector.outputs(to_tensor(chunk))
        scores = image_scores.cpu().tolist()
        masks = [rule.apply(maps).cpu().numpy()[:, 0] for rule in rules]
        for index, sample in enumerate(chunk):
            truth = sample.mask & bool(sample.label)
            predicted = [mask[index] for mask in masks]
            results.append(
                SampleScore(
                    sample_id=sample.record.sample_id,
                    label=sample.label,
                    kind=sample.record.kind,
                    score=scores[index],
                    ious=[mask_iou(p, truth) for p in predicted],
                    mask_area=[float(p.mean()) for p in predicted],
                )
            )

    return results
