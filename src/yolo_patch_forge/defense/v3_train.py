"""Lineage-balanced v3 training with train-only replay and validation-selected EMA."""

from __future__ import annotations

import json
import logging
import math
import time
from collections import defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Literal, Self

import cv2
import numpy as np
import torch
import torch.nn.functional as F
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
from yolo_patch_forge.defense.v3_schema import (
    DEFENSE_V3_DIR,
    V3_CACHE_DIR,
    V3LoadedSample,
    V3SampleRecord,
    load_v3_sample,
)
from yolo_patch_forge.defense.v3_train_data import (
    DEFAULT_SHARES,
    check_init_keys,
    draw_epoch,
    epoch_shares,
    extra_shares,
    is_unblurred_motion,
    load_train_records,
    realized_group_shares,
    sample_weights,  # noqa: F401
)
from yolo_patch_forge.defense.v6_motion_comp import apply_active_online_motion_blur

_LOG = logging.getLogger(__name__)

_LUMA = np.array([0.299, 0.587, 0.114], dtype=np.float32)
_CRUSHED_RESAMPLES = 4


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
    forensics_dropout_prob: float = Field(default=0.0, ge=0, le=1)
    epochs: PositiveInt = 8
    samples_per_epoch: PositiveInt = 4096
    micro_batch_size: PositiveInt = 2
    grad_accum_steps: PositiveInt = 4
    crop_size: int = Field(default=512, ge=32)
    full_frame_prob: float = Field(default=0.40, ge=0, le=1)
    full_frame_size: int = Field(default=640, ge=32)
    full_frame_sizes: tuple[int, ...] = ()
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
    v4_train_pos_share: float = Field(default=0.0, ge=0.0, le=0.45)
    v4_train_neg_share: float = Field(default=0.0, ge=0.0, le=0.45)
    v5_webcam_pos_share: float = Field(default=0.0, ge=0.0, le=0.45)
    v5_webcam_neg_share: float = Field(default=0.0, ge=0.0, le=0.45)
    v6_motion_pos_share: float = Field(default=0.0, ge=0.0, le=0.45)
    v6_motion_neg_share: float = Field(default=0.0, ge=0.0, le=0.45)
    v9_train_pos_share: float = Field(default=0.0, ge=0.0, le=0.45)
    v9_train_neg_share: float = Field(default=0.0, ge=0.0, le=0.45)
    save_epoch_emas: bool = False
    strict_init_keys: bool = False
    motion_blur_prob: float = Field(default=0.0, ge=0.0, le=1.0)
    min_pos_mask_std: float = Field(default=0.0, ge=0.0, lt=1.0)
    score_rule: ScoreRule = ScoreRule()
    pixel_threshold: float = Field(default=0.5, gt=0, lt=1)
    distill_teachers: str = ""
    distill_weight: NonNegativeFloat = 0.0
    distill_temp: PositiveFloat = 2.0
    distill_fusion: Literal["mean", "soft_or"] = "mean"
    init_from: Path | None = None
    extra_train_index: Path | str | None = None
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
        if sum(pos + neg for pos, neg in extra_shares(self).values()) >= 1.0:
            raise ValueError("extra dataset shares must sum to < 1.0")

        return self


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
        self.group_shares = realized_group_shares(records, self.draws, epoch_shares(cfg))
        batches = math.ceil(len(self.draws) / cfg.micro_batch_size)
        self.full = rng.random(batches) < cfg.full_frame_prob
        choices = cfg.full_frame_sizes or (cfg.full_frame_size,)
        self.full_sizes = [int(choices[int(i)]) for i in rng.integers(len(choices), size=batches)]
        self.pos_draws = [int(i) for i in self.draws if records[int(i)].label]

    def __len__(self) -> int:
        return len(self.draws)

    def __getitem__(self, index: int) -> tuple[Tensor, Tensor, int]:
        cfg = self.cfg
        slot, index = index, int(self.draws[index])
        sample = load_v3_sample(self.records[index], self.cache_dir)
        if cfg.min_pos_mask_std > 0 and self.records[index].label:
            index, sample = self._uncrushed(slot, index, sample)
        record = self.records[index]
        rng = np.random.default_rng([cfg.seed, self.epoch, slot])
        batch_idx = slot // cfg.micro_batch_size
        full = self.full[batch_idx]
        size = self.full_sizes[batch_idx] if full else cfg.crop_size
        zoom = cfg.zoom

        if full:
            scale = size / min(sample.image.shape[:2])
            zoom = (scale, scale * 1.06)

        pristine = record.domain == "clean_coco" and rng.random() < 0.70
        baked_motion = is_unblurred_motion(record.view_id)
        image, mask = augment(
            sample.image,
            sample.mask & bool(record.label),
            rng,
            size,
            zoom,
            positive=bool(record.label) and not full,
            strength=0.0 if pristine else cfg.photometric,
        )
        if cfg.motion_blur_prob > 0 and not pristine and not baked_motion:
            blur_rng = np.random.default_rng([cfg.seed, self.epoch, slot, 2])
            if blur_rng.random() < cfg.motion_blur_prob:
                image, mask = apply_active_online_motion_blur(image, mask, blur_rng)
        if cfg.grayscale_prob > 0:
            gray_rng = np.random.default_rng([cfg.seed, self.epoch, slot, 1])
            if gray_rng.random() < cfg.grayscale_prob:
                luma = image @ _LUMA
                image = np.ascontiguousarray(np.repeat(luma[:, :, None], 3, axis=2))

        if cfg.down_up_prob > 0 and not baked_motion and rng.uniform() < cfg.down_up_prob:
            scale = float(rng.uniform(0.4, 0.9))
            height, width = image.shape[:2]
            small = (max(1, round(width * scale)), max(1, round(height * scale)))
            image = cv2.resize(image, small, interpolation=cv2.INTER_AREA)
            image = cv2.resize(image, (width, height), interpolation=cv2.INTER_LINEAR)

        return torch.from_numpy(image).permute(2, 0, 1), torch.from_numpy(mask)[None], index

    def _uncrushed(
        self, slot: int, index: int, sample: V3LoadedSample
    ) -> tuple[int, V3LoadedSample]:
        """Swap a positive whose in-mask pixels are crushed flat for another drawn positive.

        Replacements come from this epoch's positive draws, so domain shares are preserved, and
        are seeded by slot, so batches keep their size and stay deterministic. After
        `_CRUSHED_RESAMPLES` swaps the last draw is kept as-is.
        """
        rng = np.random.default_rng([self.cfg.seed, self.epoch, slot, 3])
        for _ in range(_CRUSHED_RESAMPLES):
            pixels = sample.image[sample.mask]
            if not pixels.size or pixels.std() / 255.0 >= self.cfg.min_pos_mask_std:
                break
            index = self.pos_draws[int(rng.integers(len(self.pos_draws)))]
            sample = load_v3_sample(self.records[index], self.cache_dir)

        return index, sample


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
        forensics_dropout_prob=cfg.forensics_dropout_prob,
    )

    if cfg.init_from is not None:
        model = load_v3_checkpoint(cfg.init_from, "cpu")
        if not isinstance(model, PatchSegNetV3) or model.arch != cfg.arch:
            raise ValueError("init_from must match the configured architecture")
        state, source = target.state_dict(), model.state_dict()
        if cfg.strict_init_keys:
            check_init_keys(state, source)
        state.update({k: v for k, v in source.items() if k in state})
        target.load_state_dict(state)
        target.forensics_dropout_prob = cfg.forensics_dropout_prob

    return target.to(device)


def _load_distill_teachers(cfg: V3TrainConfig, device: str) -> list[nn.Module]:
    if not cfg.distill_teachers or cfg.distill_weight <= 0:
        return []

    teachers: list[nn.Module] = []
    for raw in cfg.distill_teachers.split(","):
        name = raw.strip()
        if not name:
            continue

        teacher = load_v3_checkpoint(Path(name), device).to(device)
        teachers.append(teacher.eval().requires_grad_(False))
    if not teachers:
        raise ValueError("distill_teachers must name at least one checkpoint")

    return teachers


def teacher_probability(
    teachers: Sequence[nn.Module],
    images: Tensor,
    temp: float,
    size: Sequence[int],
    fusion: Literal["mean", "soft_or"] = "mean",
) -> Tensor:
    with torch.inference_mode():
        probs = []
        for teacher in teachers:
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=images.is_cuda):
                logits = teacher(images)
            logits = logits.float()
            if logits.shape[-2:] != tuple(size):
                logits = F.interpolate(
                    logits, size=list(size), mode="bilinear", align_corners=False
                )
            probs.append((logits / temp).sigmoid().clamp(1e-6, 1.0 - 1e-6))

    if fusion == "soft_or" and len(probs) > 1:
        comp = torch.ones_like(probs[0])
        for prob in probs:
            comp = comp * (1.0 - prob)
        return (1.0 - comp).clamp(1e-6, 1.0 - 1e-6)
    return torch.stack(probs).mean(0)


def distillation_loss(
    student_logits: Tensor,
    teachers: Sequence[nn.Module],
    images: Tensor,
    weight: float,
    temp: float,
    fusion: Literal["mean", "soft_or"] = "mean",
) -> Tensor:
    if not teachers or weight <= 0:
        return student_logits.new_zeros(())

    target = teacher_probability(teachers, images, temp, student_logits.shape[-2:], fusion=fusion)
    loss = F.binary_cross_entropy_with_logits(student_logits.float() / temp, target)

    return weight * (temp * temp) * loss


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
    teachers: Sequence[nn.Module] = (),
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
    loss_cfg = cfg.loss
    if cfg.score_rule.kind == "pool12" and "image_pool_sizes" not in cfg.loss.model_fields_set:
        loss_cfg = cfg.loss.model_copy(update={"image_pool_sizes": (12,)})

    for batch, (images, masks, indices) in enumerate(loader):
        memory = torch.channels_last if cuda else torch.contiguous_format
        images = images.to(device, memory_format=memory, non_blocking=True)
        masks = masks.to(device, non_blocking=True)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=cuda):
            logits = model(images)

        loss, components = compute_v3_loss(logits, masks, loss_cfg)
        if teachers and cfg.distill_weight > 0:
            distill = distillation_loss(
                logits, teachers, images, cfg.distill_weight, cfg.distill_temp, cfg.distill_fusion
            )
            loss = loss + distill
            components["distill"] = float(distill.detach())
            components["total"] += components["distill"]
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
            if cfg.score_rule.kind == "pool12":
                peaks = pool_peaks(detached, (12,))[:, 0]
            else:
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
    if cuda:
        nn.utils.convert_conv2d_weight_memory_format(model, torch.channels_last)
    teachers = _load_distill_teachers(cfg, device)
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
        losses = _train_epoch(
            model, ema, optimizer, schedule, dataset, hardness, device, teachers=teachers
        )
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
        if cfg.save_epoch_emas:
            save_v3_checkpoint(folder / f"epoch_{epoch:02d}_ema.pt", ema.module, metadata)
        save_v3_checkpoint(folder / "last.pt", model, {"epoch": epoch})
        shares = dataset.group_shares
        entry = {"epoch": epoch, "loss": losses, "val": report.model_dump(), "draw_shares": shares}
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
        _LOG.info("[%s e%d] draws %s", cfg.name, epoch, {k: f"{v:.2%}" for k, v in shares.items()})

    return folder
