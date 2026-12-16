"""Lineage-balanced v3 training with train-only replay and validation-selected EMA."""

from __future__ import annotations

import json
import logging
import math
import time
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Literal, Self

import cv2
import numpy as np
import torch
from pydantic import BaseModel, Field, NonNegativeFloat, PositiveFloat, PositiveInt, model_validator
from torch import Tensor, nn
from torch.optim.swa_utils import AveragedModel
from torch.utils.data import DataLoader, Dataset

from yolo_patch_forge.defense.detectors.segnet_v3 import (
    PatchSegNetV3,
    ScoreRule,
    V3DetectorEngine,
    V3InferenceConfig,
    V3SegArch,
    load_v3_checkpoint,
    pool_peaks,
    save_v3_checkpoint,
)
from yolo_patch_forge.defense.train_data import augment
from yolo_patch_forge.defense.v3_losses import V3LossConfig, compute_v3_loss
from yolo_patch_forge.defense.v3_metrics import evaluate_v3, format_v3_val_report
from yolo_patch_forge.defense.v3_photoreal_bridge import read_photoreal_index
from yolo_patch_forge.defense.v3_schema import (
    DEFENSE_V3_DIR,
    V3_CACHE_DIR,
    V3SampleRecord,
    load_v3_sample,
    read_v3_fit_index,
)

_LOG = logging.getLogger(__name__)

DEFAULT_SHARES = {
    "v1_render:1": 0.09,
    "synth_2d:1": 0.08,
    "dust2_shirt:1": 0.11,
    "dust2_poster:1": 0.07,
    "photoreal:1": 0.09,
    "cross_arch:1": 0.06,
    "v1_render:0": 0.06,
    "synth_2d:0": 0.05,
    "dust2_shirt:0": 0.12,
    "dust2_poster:0": 0.06,
    "photoreal:0": 0.07,
    "cross_arch:0": 0.05,
    "clean_coco:0": 0.09,
}

_LUMA = np.array([0.299, 0.587, 0.114], dtype=np.float32)
_PR_OTHER_MODES = ("v4", "poster_handheld", "poster_wall", "cloth_v2")


class V3TrainConfig(BaseModel, extra="forbid", allow_inf_nan=False):
    name: str = Field(pattern=r"^[a-zA-Z0-9][a-zA-Z0-9_.-]{0,95}$")
    arch: V3SegArch = "convnext_tiny_fpn"
    pretrained_backbone: bool = True
    use_highpass: bool = False
    use_forensics: bool = False
    use_yolo_anomaly: bool = False
    use_recon_ae: bool = False
    recon_ae_checkpoint: Path | None = None
    aux_dropout_prob: float = Field(default=0.45, ge=0, le=1)
    epochs: PositiveInt = 8
    samples_per_epoch: PositiveInt = 4096
    micro_batch_size: PositiveInt = 2
    grad_accum_steps: PositiveInt = 4
    crop_size: int = Field(default=512, ge=32)
    full_frame_prob: float = Field(default=0.40, ge=0, le=1)
    full_frame_size: int = Field(default=640, ge=32)
    zoom: tuple[PositiveFloat, PositiveFloat] = (0.7, 1.5)
    photometric: float = Field(default=0.5, ge=0, le=1)
    backbone_lr: PositiveFloat = 1e-4
    decoder_lr: PositiveFloat = 5e-4
    weight_decay: NonNegativeFloat = 0.02
    warmup_frac: float = Field(default=0.05, ge=0, lt=1)
    grad_clip: PositiveFloat = 1.0
    ema_decay: float = Field(default=0.999, ge=0, lt=1)
    loss: V3LossConfig = V3LossConfig()
    domain_shares: dict[str, NonNegativeFloat] = DEFAULT_SHARES
    hard_neg_replay_frac: float = Field(default=0.20, ge=0, le=0.25)
    hard_neg_mining: Literal["pixel", "spatial"] = "spatial"
    hard_neg_max_repeats: PositiveInt = 4
    grayscale_prob: float = Field(default=0.0, ge=0.0, le=1.0)
    tiny_neg_boost: float = Field(default=1.0, ge=1.0)
    tiny_pos_boost: float = Field(default=1.0, ge=1.0)
    down_up_prob: float = Field(default=0.0, ge=0.0, le=1.0)
    photoreal_real_pos_share: float = Field(default=0.0, ge=0.0, le=0.25)
    photoreal_real_neg_share: float = Field(default=0.0, ge=0.0, le=0.25)
    photoreal_real_v5_frac: float = Field(default=0.5, ge=0.0, le=1.0)
    score_rule: ScoreRule = ScoreRule()
    pixel_threshold: float = Field(default=0.5, gt=0, lt=1)
    init_from: Path | None = None
    extra_train_index: Path | None = None
    seed: int = Field(default=7, ge=0)
    num_workers: int = Field(default=4, ge=0)

    @model_validator(mode="after")
    def check_sampling(self) -> Self:
        if self.use_recon_ae and self.recon_ae_checkpoint is None:
            raise ValueError("supply recon_ae_checkpoint when use_recon_ae is enabled")

        if self.zoom[0] > self.zoom[1]:
            raise ValueError("zoom bounds must be in ascending order")

        shares = self.domain_shares
        if shares.keys() - DEFAULT_SHARES.keys() or sum(shares.values()) <= 0:
            raise ValueError(f"use positive total weight across groups {sorted(DEFAULT_SHARES)}")

        return self


def sample_weights(
    records: Sequence[V3SampleRecord],
    shares: Mapping[str, float],
    tiny_pos_boost: float = 1.0,
    tiny_neg_boost: float = 1.0,
    photoreal_real_v5_frac: float = 0.5,
) -> np.ndarray:
    if any(r.suite != "train" for r in records):
        raise ValueError("training sampler accepts train records only")

    real = shares.get("photoreal_real:1", 0) > 0 or shares.get("photoreal_real:0", 0) > 0
    views = [(r.view_id or "").removeprefix("photoreal_real:") for r in records]
    hits = [real and (r.view_id or "").startswith("photoreal_real:") for r in records]
    groups = [
        f"photoreal_real:{r.label}" if hit else f"{r.domain}:{r.label}"
        for r, hit in zip(records, hits, strict=True)
    ]
    keys = [
        ("photoreal_real", view, r.lineage_id or r.sample_id)
        if g == "photoreal_real:1"
        else (r.domain, r.lineage_id or r.sample_id)
        for r, view, g in zip(records, views, groups, strict=True)
    ]
    counts = Counter(key for key, r in zip(keys, records, strict=True) if r.label)
    weights = np.array(
        [1.0 / counts.get(k, 1) if r.label else 1.0 for k, r in zip(keys, records, strict=True)]
    )
    for i, record in enumerate(records):
        if not 0 < record.visible_pixels < 1024:
            continue
        if record.label:
            weights[i] *= tiny_pos_boost
        elif record.kind == "benign":
            weights[i] *= tiny_neg_boost
    totals: dict[tuple[str, str], float] = defaultdict(float)
    for g, view, weight in zip(groups, views, weights, strict=True):
        totals[(g, view if g == "photoreal_real:1" else "")] += weight

    other = (1.0 - photoreal_real_v5_frac) / len(_PR_OTHER_MODES)
    targets = {"v5": photoreal_real_v5_frac, **dict.fromkeys(_PR_OTHER_MODES, other)}
    for i, (g, view) in enumerate(zip(groups, views, strict=True)):
        total = totals[(g, view if g == "photoreal_real:1" else "")]
        extra = targets.get(view, 0.0) if g == "photoreal_real:1" else 1.0
        weights[i] *= shares.get(g, 0.0) * extra / total if total else 0.0

    if not weights.sum():
        raise ValueError("no training records match the configured domain shares")

    return weights / weights.sum()


def _cap_negative_repeats(
    draws: np.ndarray,
    records: Sequence[V3SampleRecord],
    weights: np.ndarray,
    max_repeats: int,
    rng: np.random.Generator,
) -> np.ndarray:
    counts = np.bincount(draws, minlength=len(records))
    negative = np.array([not record.label for record in records])
    excess = np.flatnonzero(negative & (counts > max_repeats))
    if not excess.size:
        return draws

    draws = draws.copy()
    slots: dict[int, list[int]] = defaultdict(list)
    for slot, index in enumerate(draws.tolist()):
        slots[index].append(slot)

    for index in excess.tolist():
        for slot in slots[index][max_repeats:]:
            available = negative & (counts < max_repeats)
            if not available.any():
                return draws
            probability = weights * available
            total = probability.sum()
            if total <= 0:
                return draws
            replacement = int(rng.choice(len(records), p=probability / total))
            draws[slot] = replacement
            counts[index] -= 1
            counts[replacement] += 1

    return draws


def draw_epoch(
    records: Sequence[V3SampleRecord],
    cfg: V3TrainConfig,
    hardness: Mapping[int, float],
    rng: np.random.Generator,
) -> np.ndarray:
    pos, neg = cfg.photoreal_real_pos_share, cfg.photoreal_real_neg_share
    shares = dict(cfg.domain_shares)
    if pos > 0 or neg > 0:
        rest = 1.0 - pos - neg
        total = sum(shares.values())
        shares = {name: value / total * rest for name, value in shares.items()}
        shares["photoreal_real:1"], shares["photoreal_real:0"] = pos, neg

    weights = sample_weights(
        records, shares, cfg.tiny_pos_boost, cfg.tiny_neg_boost, cfg.photoreal_real_v5_frac
    )
    draws = rng.choice(len(records), size=cfg.samples_per_epoch, p=weights)
    slots = [i for i, index in enumerate(draws) if not records[int(index)].label]
    quota = int(len(slots) * cfg.hard_neg_replay_frac)

    if not hardness or not quota:
        return _cap_negative_repeats(draws, records, weights, cfg.hard_neg_max_repeats, rng)

    hardest: dict[str, list[int]] = defaultdict(list)
    for i in sorted(hardness, key=hardness.__getitem__, reverse=True):
        if not records[i].label:
            hardest[records[i].domain].append(i)

    used = Counter()
    for slot in rng.choice(slots, size=quota, replace=False):
        domain = records[draws[slot]].domain
        if used[domain] < len(hardest[domain]):
            draws[slot] = hardest[domain][used[domain]]
            used[domain] += 1

    return _cap_negative_repeats(draws, records, weights, cfg.hard_neg_max_repeats, rng)


class V3TrainSet(Dataset):
    def __init__(
        self,
        records: list[V3SampleRecord],
        cfg: V3TrainConfig,
        cache_dir: Path,
        epoch: int,
        hardness: Mapping[int, float],
    ) -> None:
        self.cfg = cfg
        self.records = records
        self.cache_dir = cache_dir
        self.epoch = epoch
        rng = np.random.default_rng([cfg.seed, epoch])
        self.draws = draw_epoch(records, cfg, hardness, rng)
        batches = math.ceil(len(self.draws) / cfg.micro_batch_size)
        self.full = rng.random(batches) < cfg.full_frame_prob

    def __len__(self) -> int:
        return len(self.draws)

    def __getitem__(self, index: int) -> tuple[Tensor, Tensor, int]:
        cfg = self.cfg
        slot, index = index, int(self.draws[index])
        record = self.records[index]
        sample = load_v3_sample(record, self.cache_dir)
        rng = np.random.default_rng([cfg.seed, self.epoch, slot])
        full = self.full[slot // cfg.micro_batch_size]
        size = cfg.full_frame_size if full else cfg.crop_size
        zoom = cfg.zoom

        if full:
            scale = size / min(sample.image.shape[:2])
            zoom = (scale, scale * 1.06)

        pristine = record.domain == "clean_coco" and rng.random() < 0.70
        image, mask = augment(
            sample.image,
            sample.mask & bool(record.label),
            rng,
            size,
            zoom,
            positive=bool(record.label) and not full,
            strength=0.0 if pristine else cfg.photometric,
        )
        if cfg.grayscale_prob > 0:
            gray_rng = np.random.default_rng([cfg.seed, self.epoch, slot, 1])
            if gray_rng.random() < cfg.grayscale_prob:
                luma = image @ _LUMA
                image = np.ascontiguousarray(np.repeat(luma[:, :, None], 3, axis=2))

        if cfg.down_up_prob > 0 and rng.uniform() < cfg.down_up_prob:
            scale = float(rng.uniform(0.4, 0.9))
            height, width = image.shape[:2]
            small = (max(1, round(width * scale)), max(1, round(height * scale)))
            image = cv2.resize(image, small, interpolation=cv2.INTER_AREA)
            image = cv2.resize(image, (width, height), interpolation=cv2.INTER_LINEAR)

        return torch.from_numpy(image).permute(2, 0, 1), torch.from_numpy(mask)[None], index


def _initial_model(cfg: V3TrainConfig, device: str) -> PatchSegNetV3:
    target = PatchSegNetV3(
        cfg.arch,
        pretrained_backbone=cfg.init_from is None and cfg.pretrained_backbone,
        use_highpass=cfg.use_highpass,
        use_forensics=cfg.use_forensics,
        use_yolo_anomaly=cfg.use_yolo_anomaly,
        use_recon_ae=cfg.use_recon_ae,
        recon_ae_checkpoint=cfg.recon_ae_checkpoint,
        aux_dropout_prob=cfg.aux_dropout_prob,
    )

    if cfg.init_from is not None:
        model = load_v3_checkpoint(cfg.init_from, "cpu")
        if not isinstance(model, PatchSegNetV3) or model.arch != cfg.arch:
            raise ValueError("init_from must match the configured architecture")
        state = target.state_dict()
        state.update({k: v for k, v in model.state_dict().items() if k in state})
        target.load_state_dict(state)

    return target.to(device)


def _schedule(
    cfg: V3TrainConfig, optimizer: torch.optim.Optimizer
) -> torch.optim.lr_scheduler.LambdaLR:
    samples_per_step = cfg.micro_batch_size * cfg.grad_accum_steps
    steps = cfg.epochs * math.ceil(cfg.samples_per_epoch / samples_per_step)
    warmup = round(cfg.warmup_frac * steps)

    def multiplier(step: int) -> float:
        if step < warmup:
            return (step + 1) / warmup
        fraction = (step - warmup) / max(1, steps - warmup)
        return (1 + math.cos(math.pi * fraction)) / 2

    return torch.optim.lr_scheduler.LambdaLR(optimizer, multiplier)


def _train_epoch(
    model: PatchSegNetV3,
    ema: AveragedModel,
    optimizer: torch.optim.Optimizer,
    schedule: torch.optim.lr_scheduler.LambdaLR,
    dataset: V3TrainSet,
    hardness: dict[int, float],
    device: str,
) -> dict[str, float]:
    model.train()
    cfg = dataset.cfg
    cuda = torch.device(device).type == "cuda"
    loader = DataLoader(
        dataset, batch_size=cfg.micro_batch_size, num_workers=cfg.num_workers, pin_memory=cuda
    )
    totals: dict[str, float] = defaultdict(float)
    optimizer.zero_grad(set_to_none=True)
    step_size = cfg.micro_batch_size * cfg.grad_accum_steps

    for batch, (images, masks, indices) in enumerate(loader):
        images = images.to(device, memory_format=torch.channels_last, non_blocking=True)
        masks = masks.to(device, non_blocking=True)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=cuda):
            logits = model(images)

        loss, components = compute_v3_loss(logits, masks, cfg.loss)
        start = (batch // cfg.grad_accum_steps) * step_size
        count = min(step_size, len(dataset) - start)
        (loss * (len(images) / count)).backward()

        if (batch + 1) % cfg.grad_accum_steps == 0 or batch + 1 == len(loader):
            nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip, error_if_nonfinite=True)
            optimizer.step()
            schedule.step()
            optimizer.zero_grad(set_to_none=True)
            ema.update_parameters(model)

        for name, value in components.items():
            totals[name] += value * len(images)

        detached = logits.detach()
        if cfg.hard_neg_mining == "spatial":
            peaks = pool_peaks(detached, (8, 16)).amax(dim=1)
        else:
            peaks = detached.amax((1, 2, 3))
        for index, peak in zip(indices.tolist(), peaks.tolist(), strict=True):
            if not dataset.records[index].label:
                hardness[index] = peak

    return {name: value / len(dataset) for name, value in totals.items()}


def _ema_avg_fn(decay: float):
    @torch.no_grad()
    def update(averaged: list[Tensor], current: list[Tensor], num_averaged: Tensor | int) -> None:
        step = int(num_averaged)
        alpha = min(decay, (1.0 + step) / (10.0 + step))
        torch._foreach_lerp_(averaged, current, 1.0 - alpha)

    return update


def load_train_records(
    cache_dir: Path = V3_CACHE_DIR, extra_train_index: Path | None = None
) -> list[V3SampleRecord]:
    records = read_v3_fit_index("train", cache_dir)
    if extra_train_index is None:
        return records
    return [*records, *read_photoreal_index(extra_train_index, suite="train")]


def train_v3(
    cfg: V3TrainConfig,
    cache_dir: Path = V3_CACHE_DIR,
    device: str = "cuda",
    defense_dir: Path = DEFENSE_V3_DIR,
) -> Path:
    torch.manual_seed(cfg.seed)
    records = load_train_records(cache_dir, cfg.extra_train_index)
    folder = defense_dir / "train_runs" / cfg.name
    folder.mkdir(parents=True, exist_ok=False)
    (folder / "config.json").write_text(cfg.model_dump_json(indent=2) + "\n")
    cuda = torch.device(device).type == "cuda"
    if cuda:
        torch.cuda.reset_peak_memory_stats(device)

    started = time.perf_counter()
    model = _initial_model(cfg, device)
    nn.utils.convert_conv2d_weight_memory_format(model, torch.channels_last)
    ema = AveragedModel(model, multi_avg_fn=_ema_avg_fn(cfg.ema_decay))
    assert isinstance(ema.module, PatchSegNetV3)
    param_groups = [
        {"params": model.backbone_parameters(), "lr": cfg.backbone_lr},
        {"params": model.decoder_parameters(), "lr": cfg.decoder_lr},
    ]
    optimizer = torch.optim.AdamW(param_groups, weight_decay=cfg.weight_decay)
    schedule = _schedule(cfg, optimizer)
    inference = V3InferenceConfig(
        score_rule=cfg.score_rule,
        use_recon_ae=cfg.use_recon_ae,
        recon_ae_checkpoint=cfg.recon_ae_checkpoint,
    )
    engine = V3DetectorEngine(inference, device, models=[ema.module])
    hardness = {}
    best = -math.inf
    for epoch in range(1, cfg.epochs + 1):
        dataset = V3TrainSet(records, cfg, cache_dir, epoch, hardness)
        losses = _train_epoch(model, ema, optimizer, schedule, dataset, hardness, device)
        report = evaluate_v3(
            engine,
            "val",
            cache_dir,
            max(8, cfg.micro_batch_size * 2),
            cfg.pixel_threshold,
            num_workers=cfg.num_workers,
        )
        metadata: dict[str, object] = {
            "epoch": epoch,
            "J": report.J,
            "score_rule": report.score_rule.model_dump() if report.score_rule else None,
            "pixel_threshold": cfg.pixel_threshold,
            "thr_at_1": report.thr_at_1,
            "thr_at_5": report.thr_at_5,
        }

        if best < report.J:
            best = report.J
            save_v3_checkpoint(folder / "best_ema.pt", ema.module, metadata)

        save_v3_checkpoint(folder / "last_ema.pt", ema.module, metadata)
        save_v3_checkpoint(folder / "last.pt", model, {"epoch": epoch})
        entry = {"epoch": epoch, "loss": losses, "val": report.model_dump()}
        with (folder / "history.jsonl").open("a") as history:
            history.write(json.dumps(entry, allow_nan=False) + "\n")

        elapsed = time.perf_counter() - started
        meta = {
            "epoch": epoch,
            "best_J": best,
            "elapsed_seconds": elapsed,
            "gpu_seconds": elapsed if cuda else 0.0,
            "peak_vram_gb": torch.cuda.max_memory_allocated(device) / 2**30 if cuda else 0.0,
        }
        (folder / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
        _LOG.info(
            "[%s e%d] loss %.4f\n%s", cfg.name, epoch, losses["total"], format_v3_val_report(report)
        )

    return folder
