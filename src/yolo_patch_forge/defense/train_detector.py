"""Train the patch segmenter on the train suite and pick the checkpoint on val only.

Each variant trains for a fixed number of epochs; after every epoch it is scored on val, and the
best (variant, epoch) by the val selection score is kept. Test suites are never read here.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from pydantic import BaseModel
from torch.utils.data import DataLoader, WeightedRandomSampler

from yolo_patch_forge.defense.data import FitDataset, read_fit_index
from yolo_patch_forge.defense.detectors.segnet import PatchSegNet, topk_score
from yolo_patch_forge.defense.lineage import sha256_file
from yolo_patch_forge.defense.metrics import (
    auroc,
    mask_iou,
    rate_at_threshold,
    threshold_at_fpr,
)
from yolo_patch_forge.defense.records import DEFENSE_DIR

CROP = 512
POS_WEIGHT = 4.0
DICE_WEIGHT = 1.0
SUMMARY_NAME = "train_summary.json"


class TrainVariant(BaseModel):
    """One training configuration compared on val."""

    name: str
    pretrained_backbone: bool
    lr: float
    epochs: int = 14
    batch_size: int = 8
    weight_decay: float = 1e-4
    seed: int = 7


VARIANTS: tuple[TrainVariant, ...] = (
    TrainVariant(name="lraspp_imagenet_lr1e-3", pretrained_backbone=True, lr=1e-3),
    TrainVariant(name="lraspp_imagenet_lr3e-4", pretrained_backbone=True, lr=3e-4),
)


class EpochResult(BaseModel):
    """Val metrics after one epoch; `selection` is what model choice maximises."""

    variant: str
    epoch: int
    train_loss: float
    val_auroc: float
    val_tpr_at_5fpr: float
    val_mean_iou: float
    selection: float


class TrainSummary(BaseModel):
    """Every epoch's val result and the checkpoint chosen on val."""

    selected_variant: str
    selected_epoch: int
    checkpoint: str
    checkpoint_sha256: str
    history: list[EpochResult]
    gpu_seconds: float
    peak_vram_gb: float


def _augment(images: torch.Tensor, masks: torch.Tensor, rng: np.random.Generator) -> tuple:
    size = images.shape[-1]
    top, left = (int(v) for v in rng.integers(0, size - CROP + 1, size=2))
    images = images[..., top : top + CROP, left : left + CROP]
    masks = masks[..., top : top + CROP, left : left + CROP]
    if rng.uniform() < 0.5:
        images, masks = images.flip(-1), masks.flip(-1)

    return images, masks


def _loss(logits: torch.Tensor, masks: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    weight = torch.tensor(POS_WEIGHT, device=logits.device)
    bce = F.binary_cross_entropy_with_logits(logits, masks, pos_weight=weight)
    positive = labels > 0.5
    if not positive.any():
        return bce

    probs = torch.sigmoid(logits[positive]).flatten(1)
    truth = masks[positive].flatten(1)
    dice = 1.0 - (2 * (probs * truth).sum(1) + 1.0) / (probs.sum(1) + truth.sum(1) + 1.0)

    return bce + DICE_WEIGHT * dice.mean()


def _loader(dataset: FitDataset, batch_size: int, seed: int) -> DataLoader:
    labels = np.array([record.label for record in dataset.records])
    weights = np.where(labels == 1, 0.5 / labels.sum(), 0.5 / (1 - labels).sum())
    generator = torch.Generator().manual_seed(seed)
    sampler = WeightedRandomSampler(weights.tolist(), len(labels), generator=generator)

    return DataLoader(dataset, batch_size=batch_size, sampler=sampler, num_workers=4)


@torch.no_grad()
def evaluate_val(model: PatchSegNet, val: FitDataset, device: str) -> tuple[float, float, float]:
    """Val image AUROC, TPR at 5% FPR, and mean pixel IoU (prob >= 0.5) on positives."""
    model.eval()
    scores: list[float] = []
    labels: list[int] = []
    ious: list[float] = []
    for images, masks, batch_labels in DataLoader(val, batch_size=8, num_workers=4):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            probs = torch.sigmoid(model(images.to(device)).float())
        scores += topk_score(probs).cpu().tolist()
        labels += [int(v) for v in batch_labels.tolist()]
        predicted = (probs >= 0.5).cpu().numpy()
        for index in torch.nonzero(batch_labels > 0.5).flatten().tolist():
            ious.append(mask_iou(predicted[index], masks[index].numpy() > 0.5))

    negatives = [s for s, label in zip(scores, labels, strict=True) if label == 0]
    positives = [s for s, label in zip(scores, labels, strict=True) if label == 1]
    tpr = rate_at_threshold(positives, threshold_at_fpr(negatives, 0.05)) or 0.0

    return auroc(scores, labels) or 0.0, tpr, float(np.mean(ious)) if ious else 0.0


def _train_variant(
    variant: TrainVariant, cache_dir: Path, out_dir: Path, device: str
) -> list[tuple[EpochResult, Path]]:
    torch.manual_seed(variant.seed)
    rng = np.random.default_rng(variant.seed)
    train, val = FitDataset("train", cache_dir), FitDataset("val", cache_dir)
    model = PatchSegNet(pretrained_backbone=variant.pretrained_backbone).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=variant.lr, weight_decay=variant.weight_decay
    )
    steps = variant.epochs * len(_loader(train, variant.batch_size, variant.seed))
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, variant.lr, total_steps=steps)
    results: list[tuple[EpochResult, Path]] = []
    for epoch in range(variant.epochs):
        model.train()
        losses: list[float] = []
        for images, masks, labels in _loader(train, variant.batch_size, variant.seed + epoch):
            images, masks = _augment(images, masks, rng)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(images.to(device)).float()
            loss = _loss(logits, masks.to(device), labels.to(device))
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            schedule.step()
            losses.append(loss.item())

        val_auroc, val_tpr, val_iou = evaluate_val(model, val, device)
        selection = 0.5 * val_auroc + 0.25 * val_tpr + 0.25 * val_iou
        checkpoint = out_dir / f"segnet_{variant.name}_e{epoch:02d}.pt"
        torch.save(model.state_dict(), checkpoint)
        result = EpochResult(
            variant=variant.name,
            epoch=epoch,
            train_loss=float(np.mean(losses)),
            val_auroc=val_auroc,
            val_tpr_at_5fpr=val_tpr,
            val_mean_iou=val_iou,
            selection=selection,
        )
        print(result.model_dump_json(), flush=True)
        results.append((result, checkpoint))

    return results


def train_segnet(cache_dir: Path, device: str, defense_dir: Path = DEFENSE_DIR) -> TrainSummary:
    """Train every variant, keep the val-best checkpoint, and delete the others."""
    read_fit_index("train", cache_dir)
    out_dir = defense_dir / "checkpoints"
    out_dir.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    runs = [
        item for variant in VARIANTS for item in _train_variant(variant, cache_dir, out_dir, device)
    ]
    best, best_path = max(runs, key=lambda item: item[0].selection)
    for _, path in runs:
        if path != best_path:
            path.unlink()

    summary = TrainSummary(
        selected_variant=best.variant,
        selected_epoch=best.epoch,
        checkpoint=best_path.as_posix(),
        checkpoint_sha256=sha256_file(best_path),
        history=[result for result, _ in runs],
        gpu_seconds=time.perf_counter() - started,
        peak_vram_gb=torch.cuda.max_memory_allocated() / 2**30,
    )
    (defense_dir / SUMMARY_NAME).write_text(summary.model_dump_json(indent=2) + "\n")

    return summary


def load_train_summary(defense_dir: Path = DEFENSE_DIR) -> TrainSummary:
    """The summary written by `train_segnet`."""
    return TrainSummary.model_validate(json.loads((defense_dir / SUMMARY_NAME).read_text()))
