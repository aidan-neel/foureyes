"""Train patch segmenter variants on train and choose the checkpoint and inference on val only.

`train_variants` trains named variants; after every epoch it scores val and keeps each variant's
best checkpoint by the grouped val selection score (`val_metrics`). `select_checkpoint` then
compares the kept checkpoints under every inference setting (test-time upscale, top-k score) on
val and writes `train_summary.json`. Test suites are never read here.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from pydantic import BaseModel

from yolo_patch_forge.defense.data import FitDataset, read_fit_index
from yolo_patch_forge.defense.detectors.segnet import (
    PatchSegNet,
    SegArch,
    SegnetInference,
    load_segnet,
    save_segnet,
)
from yolo_patch_forge.defense.lineage import sha256_file
from yolo_patch_forge.defense.records import DEFENSE_DIR
from yolo_patch_forge.defense.train_data import DEFAULT_SHARES, AugmentedTrainSet, train_loader
from yolo_patch_forge.defense.train_variants import VARIANTS, TrainVariant
from yolo_patch_forge.defense.val_metrics import ValReport, report_lines, score_val, val_report

SUMMARY_NAME = "train_summary.json"
RUNS_DIR_NAME = "train_runs"
SELECT_UPSCALES = (1.0, 1.5, 2.0)
SELECT_TOPKS = (64, 256)


class EpochResult(BaseModel):
    """Val metrics after one epoch; `selection` is what model choice maximises."""

    variant: str
    epoch: int
    train_loss: float
    selection: float
    val: ValReport


class SelectionCandidate(BaseModel):
    """One kept checkpoint under one inference setting, scored on val."""

    variant: str
    epoch: int
    checkpoint: str
    inference: SegnetInference
    selection: float


class TrainSummary(BaseModel):
    """The checkpoint and inference setting chosen on val, and everything compared."""

    selected_variant: str
    selected_epoch: int
    checkpoint: str
    checkpoint_sha256: str
    inference: SegnetInference = SegnetInference()
    history: list[EpochResult] = []
    candidates: list[SelectionCandidate] = []
    val: ValReport | None = None
    gpu_seconds: float
    peak_vram_gb: float


def _loss(logits: torch.Tensor, masks: torch.Tensor, variant: TrainVariant) -> torch.Tensor:
    weight = torch.tensor(variant.pos_weight, device=logits.device)
    bce = F.binary_cross_entropy_with_logits(logits, masks, pos_weight=weight)
    has_patch = masks.flatten(1).amax(dim=1) > 0.5
    if not has_patch.any():
        return bce

    probs = torch.sigmoid(logits[has_patch]).flatten(1)
    truth = masks[has_patch].flatten(1)
    dice = 1.0 - (2 * (probs * truth).sum(1) + 1.0) / (probs.sum(1) + truth.sum(1) + 1.0)

    return bce + variant.dice_weight * dice.mean()


def _run_dir(defense_dir: Path, name: str) -> Path:
    return defense_dir / RUNS_DIR_NAME / name


def _model(variant: TrainVariant, device: str) -> PatchSegNet:
    if variant.init_from is None:
        return PatchSegNet(variant.arch, pretrained_backbone=True).to(device)

    return load_segnet(Path(variant.init_from), device).train()


def train_variant(
    variant: TrainVariant, cache_dir: Path, device: str, defense_dir: Path = DEFENSE_DIR
) -> list[EpochResult]:
    """Train one variant; keep its val-best checkpoint as `<run dir>/best.pt`."""
    torch.manual_seed(variant.seed)
    run_dir = _run_dir(defense_dir, variant.name)
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "history.jsonl").unlink(missing_ok=True)
    train = AugmentedTrainSet(cache_dir, variant.crop, variant.zoom, variant.photometric)
    val = FitDataset("val", cache_dir)
    model = _model(variant, device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=variant.lr, weight_decay=variant.weight_decay
    )
    steps = variant.epochs * (variant.samples_per_epoch // variant.batch_size)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, variant.lr, total_steps=steps)
    shares = variant.shares or DEFAULT_SHARES
    inference = SegnetInference(arch=variant.arch)
    results: list[EpochResult] = []
    for epoch in range(variant.epochs):
        model.train()
        losses: list[float] = []
        loader = train_loader(
            train,
            shares,
            variant.hard_weight,
            variant.samples_per_epoch,
            variant.batch_size,
            variant.seed + epoch,
        )
        for images, masks, _ in loader:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(images.to(device, non_blocking=True)).float()
            loss = _loss(logits, masks.to(device, non_blocking=True), variant)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            schedule.step()
            losses.append(loss.item())

        report = val_report(val.records, score_val(model, val, device, inference))
        result = EpochResult(
            variant=variant.name,
            epoch=epoch,
            train_loss=float(np.mean(losses)),
            selection=report.selection,
            val=report,
        )
        if not results or result.selection > max(r.selection for r in results):
            save_segnet(model, run_dir / "best.pt")

        results.append(result)
        with (run_dir / "history.jsonl").open("a") as handle:
            handle.write(result.model_dump_json() + "\n")
        print(f"[{variant.name} e{epoch}] loss {result.train_loss:.4f}", flush=True)
        print("\n".join(report_lines(report)), flush=True)

    return results


def train_variants(
    names: list[str], cache_dir: Path, device: str, defense_dir: Path = DEFENSE_DIR
) -> None:
    """Train the named variants one after another."""
    read_fit_index("train", cache_dir)
    unknown = sorted(set(names) - set(VARIANTS))
    if unknown:
        raise ValueError(f"unknown variants {unknown}; choose from {sorted(VARIANTS)}")

    for name in names:
        started = time.perf_counter()
        torch.cuda.reset_peak_memory_stats()
        train_variant(VARIANTS[name], cache_dir, device, defense_dir)
        meta = {
            "gpu_seconds": time.perf_counter() - started,
            "peak_vram_gb": torch.cuda.max_memory_allocated() / 2**30,
        }
        (_run_dir(defense_dir, name) / "meta.json").write_text(json.dumps(meta) + "\n")


def _history(run_dir: Path) -> list[EpochResult]:
    lines = (run_dir / "history.jsonl").read_text().splitlines()

    return [EpochResult.model_validate_json(line) for line in lines if line.strip()]


def select_checkpoint(
    names: list[str], cache_dir: Path, device: str, defense_dir: Path = DEFENSE_DIR
) -> TrainSummary:
    """Score each named variant's best checkpoint under every inference setting on val; keep
    the best, and write `train_summary.json`."""
    val = FitDataset("val", cache_dir)
    candidates: list[tuple[SelectionCandidate, ValReport]] = []
    history: list[EpochResult] = []
    seconds, peak = 0.0, 0.0
    for name in names:
        run_dir = _run_dir(defense_dir, name)
        runs = _history(run_dir)
        history += runs
        best = max(runs, key=lambda result: result.selection)
        meta = json.loads((run_dir / "meta.json").read_text())
        seconds, peak = seconds + meta["gpu_seconds"], max(peak, meta["peak_vram_gb"])
        model = load_segnet(run_dir / "best.pt", device)
        arch: SegArch = model.arch
        for upscale in SELECT_UPSCALES:
            for topk in SELECT_TOPKS:
                inference = SegnetInference(arch=arch, upscale=upscale, topk=topk)
                report = val_report(val.records, score_val(model, val, device, inference))
                candidate = SelectionCandidate(
                    variant=name,
                    epoch=best.epoch,
                    checkpoint=(run_dir / "best.pt").as_posix(),
                    inference=inference,
                    selection=report.selection,
                )
                print(candidate.model_dump_json(), flush=True)
                candidates.append((candidate, report))

    chosen, report = max(candidates, key=lambda item: item[0].selection)
    summary = TrainSummary(
        selected_variant=chosen.variant,
        selected_epoch=chosen.epoch,
        checkpoint=chosen.checkpoint,
        checkpoint_sha256=sha256_file(Path(chosen.checkpoint)),
        inference=chosen.inference,
        history=history,
        candidates=[candidate for candidate, _ in candidates],
        val=report,
        gpu_seconds=seconds,
        peak_vram_gb=peak,
    )
    (defense_dir / SUMMARY_NAME).write_text(summary.model_dump_json(indent=2) + "\n")

    return summary


def load_train_summary(defense_dir: Path = DEFENSE_DIR) -> TrainSummary:
    """The summary written by `select_checkpoint`."""
    return TrainSummary.model_validate(json.loads((defense_dir / SUMMARY_NAME).read_text()))
