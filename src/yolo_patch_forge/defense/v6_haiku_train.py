"""Dedicated Haiku distillation trainer and single-teacher-pass bakeoff runner."""

from __future__ import annotations

import json
import math
import time
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Literal

import numpy as np
import torch
import torch.nn.functional as F
from pydantic import BaseModel, Field, NonNegativeFloat, PositiveFloat, PositiveInt
from torch import Tensor, nn
from torch.optim.swa_utils import AveragedModel
from torch.utils.data import DataLoader

from yolo_patch_forge.defense.detectors.segnet_v3 import (
    PatchSegNetV3,
    ScoreRule,
    V3DetectorEngine,
    V3InferenceConfig,
    load_v3_checkpoint,
    pool_peaks,
    save_v3_checkpoint,
)
from yolo_patch_forge.defense.detectors.v6_haiku import recalibrate_bn
from yolo_patch_forge.defense.v3_losses import V3LossConfig, compute_v3_loss
from yolo_patch_forge.defense.v3_metrics import evaluate_v3, format_v3_val_report
from yolo_patch_forge.defense.v3_train import V3TrainConfig, V3TrainSet
from yolo_patch_forge.defense.v3_train_data import DEFAULT_SHARES, load_train_records

HaikuArch = Literal["resnet18_tinyfpn", "turbo_512"]


class HaikuTrainConfig(BaseModel, extra="forbid", allow_inf_nan=False):
    name: str = Field(pattern=r"^[a-zA-Z0-9][a-zA-Z0-9_.-]{0,95}$")
    arch: HaikuArch = "resnet18_tinyfpn"
    pretrained_backbone: bool = True
    input_size: int = Field(default=512, ge=128)
    teacher_input_size: int = Field(default=512, ge=128)
    teachers: tuple[Path, ...] = ()
    init_from: Path | None = None
    epochs: PositiveInt = 10
    samples_per_epoch: PositiveInt = 8192
    micro_batch_size: PositiveInt = 16
    crop_size: int = Field(default=448, ge=32)
    full_frame_prob: float = Field(default=0.85, ge=0, le=1)
    zoom: tuple[PositiveFloat, PositiveFloat] = (0.75, 1.15)
    photometric: float = Field(default=0.18, ge=0, le=1)
    backbone_lr: PositiveFloat = 1.5e-4
    decoder_lr: PositiveFloat = 1e-3
    weight_decay: NonNegativeFloat = 0.02
    warmup_frac: float = Field(default=0.05, ge=0, lt=1)
    grad_clip: PositiveFloat = 1.0
    ema_decay: float = Field(default=0.999, ge=0, lt=1)
    kd_weight: NonNegativeFloat = 0.5
    kd_temp: PositiveFloat = 2.0
    score_l1_weight: NonNegativeFloat = 0.05
    tiny_pos_boost: float = Field(default=3.5, ge=1.0)
    tiny_neg_boost: float = Field(default=1.1, ge=1.0)
    hard_neg_replay_frac: float = Field(default=0.15, ge=0, le=0.25)
    hard_neg_max_repeats: PositiveInt = 3
    grayscale_prob: float = Field(default=0.08, ge=0.0, le=1.0)
    down_up_prob: float = Field(default=0.05, ge=0.0, le=1.0)
    photoreal_real_pos_share: float = Field(default=0.08, ge=0.0, le=0.25)
    photoreal_real_neg_share: float = Field(default=0.08, ge=0.0, le=0.25)
    photoreal_real_v5_frac: float = Field(default=0.35, ge=0.0, le=1.0)
    v4_train_pos_share: float = Field(default=0.08, ge=0.0, le=0.45)
    v4_train_neg_share: float = Field(default=0.08, ge=0.0, le=0.45)
    v5_webcam_pos_share: float = Field(default=0.16, ge=0.0, le=0.45)
    v5_webcam_neg_share: float = Field(default=0.16, ge=0.0, le=0.45)
    v6_motion_pos_share: float = Field(default=0.0, ge=0.0, le=0.45)
    v6_motion_neg_share: float = Field(default=0.0, ge=0.0, le=0.45)
    motion_blur_prob: float = Field(default=0.0, ge=0.0, le=1.0)
    extra_train_index: str | None = None
    domain_shares: dict[str, NonNegativeFloat] = DEFAULT_SHARES
    pixel_threshold: float = Field(default=0.3, gt=0, lt=1)
    eval_every: PositiveInt = 2
    bn_recal_batches: PositiveInt = 100
    seed: int = Field(default=1201, ge=0)
    num_workers: int = Field(default=4, ge=0)


def _to_v3_cfg(cfg: HaikuTrainConfig) -> V3TrainConfig:
    return V3TrainConfig(
        name=cfg.name,
        arch=cfg.arch,
        pretrained_backbone=cfg.pretrained_backbone,
        use_forensics=False,
        use_yolo_anomaly=False,
        epochs=cfg.epochs,
        samples_per_epoch=cfg.samples_per_epoch,
        micro_batch_size=cfg.micro_batch_size,
        grad_accum_steps=1,
        crop_size=cfg.crop_size,
        full_frame_prob=cfg.full_frame_prob,
        full_frame_size=cfg.teacher_input_size,
        full_frame_sizes=(cfg.teacher_input_size,),
        zoom=cfg.zoom,
        photometric=cfg.photometric,
        backbone_lr=cfg.backbone_lr,
        decoder_lr=cfg.decoder_lr,
        weight_decay=cfg.weight_decay,
        warmup_frac=cfg.warmup_frac,
        grad_clip=cfg.grad_clip,
        ema_decay=cfg.ema_decay,
        loss=V3LossConfig(
            pos_weight=3.0,
            dice_weight=0.8,
            hard_neg_weight=0.25,
            hard_neg_topk=512,
            image_weight=0.2,
            image_pool_sizes=(12,),
            tiny_image_weight=1.15,
        ),
        domain_shares=cfg.domain_shares,
        hard_neg_replay_frac=cfg.hard_neg_replay_frac,
        hard_neg_max_repeats=cfg.hard_neg_max_repeats,
        grayscale_prob=cfg.grayscale_prob,
        tiny_neg_boost=cfg.tiny_neg_boost,
        tiny_pos_boost=cfg.tiny_pos_boost,
        down_up_prob=cfg.down_up_prob,
        photoreal_real_pos_share=cfg.photoreal_real_pos_share,
        photoreal_real_neg_share=cfg.photoreal_real_neg_share,
        photoreal_real_v5_frac=cfg.photoreal_real_v5_frac,
        v4_train_pos_share=cfg.v4_train_pos_share,
        v4_train_neg_share=cfg.v4_train_neg_share,
        v5_webcam_pos_share=cfg.v5_webcam_pos_share,
        v5_webcam_neg_share=cfg.v5_webcam_neg_share,
        v6_motion_pos_share=cfg.v6_motion_pos_share,
        v6_motion_neg_share=cfg.v6_motion_neg_share,
        motion_blur_prob=cfg.motion_blur_prob,
        score_rule=ScoreRule(kind="pool12"),
        pixel_threshold=cfg.pixel_threshold,
        extra_train_index=cfg.extra_train_index,
        seed=cfg.seed,
        num_workers=cfg.num_workers,
    )


def haiku_kd_loss(
    student_logits: Tensor,
    teacher_logits: Sequence[Tensor],
    masks: Tensor,
    *,
    temp: float = 2.0,
    kd_weight: float = 0.5,
    score_l1_weight: float = 0.05,
) -> tuple[Tensor, dict[str, float]]:
    """Balanced patch-max / bg-mean soft BCE with contradiction masking + pool12 SmoothL1."""
    if not teacher_logits or (kd_weight <= 0 and score_l1_weight <= 0):
        zero = student_logits.new_zeros(())
        return zero, {"kd_bce": 0.0, "kd_l1": 0.0}

    s_logits = student_logits.float()
    size = s_logits.shape[-2:]
    aligned = [
        t.float()
        if t.shape[-2:] == size
        else F.interpolate(t.float(), size=list(size), mode="bilinear", align_corners=False)
        for t in teacher_logits
    ]
    m_aligned = masks.float()
    if m_aligned.ndim == 3:
        m_aligned = m_aligned[:, None]
    if m_aligned.shape[-2:] != size:
        m_aligned = F.interpolate(m_aligned, size=list(size), mode="nearest")
    is_pos = m_aligned > 0.5

    t_mean = torch.stack(aligned, dim=0).mean(dim=0)
    t_max = torch.stack(aligned, dim=0).amax(dim=0)
    t_fused = torch.where(is_pos, t_max, t_mean)

    # Mask out pixels where teachers contradict ground-truth label.
    valid_pos = is_pos & (t_fused >= 0.0)
    valid_neg = (~is_pos) & (t_fused <= 0.0)

    t_prob = (t_fused / temp).sigmoid().clamp(1e-6, 1.0 - 1e-6)
    bce_map = F.binary_cross_entropy_with_logits(s_logits / temp, t_prob, reduction="none") * (
        temp * temp
    )

    neg_count = valid_neg.sum().clamp_min(1)
    neg_bce = (bce_map * valid_neg).sum() / neg_count
    pos_count = valid_pos.sum()
    if pos_count > 0:
        pos_bce = (bce_map * valid_pos).sum() / pos_count
        kd_bce = 0.5 * (pos_bce + neg_bce)
    else:
        kd_bce = neg_bce

    s_score = pool_peaks(s_logits, (12,))[:, 0].clamp(-8.0, 8.0)
    t_score = pool_peaks(t_fused, (12,))[:, 0].clamp(-8.0, 8.0)
    kd_l1 = F.smooth_l1_loss(s_score, t_score)

    total = kd_weight * kd_bce + score_l1_weight * kd_l1
    return total, {
        "kd_bce": float((kd_weight * kd_bce).detach()),
        "kd_l1": float((score_l1_weight * kd_l1).detach()),
    }


def _build_student(
    cfg: HaikuTrainConfig, device: str
) -> tuple[PatchSegNetV3, AveragedModel, torch.optim.Optimizer, torch.optim.lr_scheduler.LambdaLR]:
    model = PatchSegNetV3(
        cfg.arch,
        pretrained_backbone=cfg.pretrained_backbone and cfg.init_from is None,
        use_forensics=False,
        use_yolo_anomaly=False,
    ).to(device)
    if cfg.init_from is not None:
        loaded = load_v3_checkpoint(cfg.init_from, "cpu")
        if not isinstance(loaded, PatchSegNetV3) or loaded.arch != cfg.arch:
            raise ValueError(f"init_from {cfg.init_from} does not match arch {cfg.arch}")
        model.load_state_dict(loaded.state_dict())
    if torch.device(device).type == "cuda":
        model = nn.utils.convert_conv2d_weight_memory_format(model, torch.channels_last)

    bb_ids = {id(p) for p in model.backbone_parameters()}
    groups = [
        {"params": [], "lr": cfg.backbone_lr, "weight_decay": cfg.weight_decay},
        {"params": [], "lr": cfg.backbone_lr, "weight_decay": 0.0},
        {"params": [], "lr": cfg.decoder_lr, "weight_decay": cfg.weight_decay},
        {"params": [], "lr": cfg.decoder_lr, "weight_decay": 0.0},
    ]
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        is_bb = id(param) in bb_ids
        no_decay = param.ndim <= 1 or name.endswith(".bias") or "bn" in name.lower()
        idx = (0 if is_bb else 2) + (1 if no_decay else 0)
        groups[idx]["params"].append(param)
    groups = [g for g in groups if g["params"]]
    optimizer = torch.optim.AdamW(groups)

    steps = cfg.epochs * math.ceil(cfg.samples_per_epoch / cfg.micro_batch_size)
    warmup = max(1, round(cfg.warmup_frac * steps))

    def lr_mult(step: int) -> float:
        if step < warmup:
            return (step + 1) / warmup
        frac = (step - warmup) / max(1, steps - warmup)
        return 0.5 * (1.0 + math.cos(math.pi * frac))

    schedule = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_mult)

    def _ema_avg(avg: Tensor, cur: Tensor, n: Tensor) -> Tensor:
        decay = min(cfg.ema_decay, (1.0 + float(n)) / (10.0 + float(n)))
        return decay * avg + (1.0 - decay) * cur

    ema = AveragedModel(model, avg_fn=_ema_avg)
    return model, ema, optimizer, schedule


def _load_teachers(paths: Sequence[Path], device: str) -> list[nn.Module]:
    out: list[nn.Module] = []
    cuda = torch.device(device).type == "cuda"
    for path in paths:
        model = load_v3_checkpoint(path, device).eval().requires_grad_(False)
        if cuda:
            model = nn.utils.convert_conv2d_weight_memory_format(model, torch.channels_last)
        out.append(model)
    return out


def _eval_and_save(
    cfg: HaikuTrainConfig,
    model: PatchSegNetV3,
    ema: AveragedModel,
    recal_loader: DataLoader,
    cache_dir: Path,
    run_dir: Path,
    device: str,
    best_pre_p: float,
    epoch: int,
    losses: dict[str, float],
) -> tuple[float, dict]:
    recalibrate_bn(
        ema.module,
        recal_loader,
        device,
        max_batches=cfg.bn_recal_batches,
        only_decoder=(cfg.arch == "resnet18_tinyfpn"),
        input_size=cfg.input_size,
    )
    engine = V3DetectorEngine(
        V3InferenceConfig(
            score_rule=ScoreRule(kind="pool12"),
            input_size=cfg.input_size,
            roi_refine=None,
        ),
        device,
        models=[ema.module],
    )
    report = evaluate_v3(
        engine,
        suite="val",
        cache_dir=cache_dir,
        batch_size=8,
        num_workers=cfg.num_workers,
        pixel_threshold=cfg.pixel_threshold,
        flagged_pixel_threshold=0.15,
    )
    pre_p = float(report.J + report.P)
    print(f"[{cfg.name} e{epoch}] loss={losses['total']:.4f} kd={losses['kd']:.4f}", flush=True)
    print(format_v3_val_report(report), flush=True)
    meta = {
        "epoch": epoch,
        "input_size": cfg.input_size,
        "J": float(report.J),
        "preP": pre_p,
        "thr_at_1": float(report.thr_at_1),
        "thr_at_5": float(report.thr_at_5),
        "clean_coco_fpr_at_5": float(report.clean_coco.fpr_at_5),
    }
    save_v3_checkpoint(run_dir / "last.pt", model, meta)
    save_v3_checkpoint(run_dir / "last_ema.pt", ema.module, meta)
    if pre_p > best_pre_p:
        best_pre_p = pre_p
        save_v3_checkpoint(run_dir / "best_ema.pt", ema.module, meta)
    with (run_dir / "history.jsonl").open("a", encoding="utf-8") as fh:
        fh.write(json.dumps({**meta, "losses": losses}) + "\n")
    return best_pre_p, meta


def _step_student(
    cfg: HaikuTrainConfig,
    model: PatchSegNetV3,
    ema: AveragedModel,
    optimizer: torch.optim.Optimizer,
    schedule: torch.optim.lr_scheduler.LambdaLR,
    images: Tensor,
    masks: Tensor,
    t_logits: Sequence[Tensor],
    loss_cfg: V3LossConfig,
    cuda: bool,
) -> tuple[dict[str, float], Tensor]:
    inp = images
    tgt_masks = masks
    if inp.shape[-2:] != (cfg.input_size, cfg.input_size):
        inp = F.interpolate(
            inp, size=(cfg.input_size, cfg.input_size), mode="bilinear", align_corners=False
        )
        m4 = masks.float()[:, None] if masks.ndim == 3 else masks.float()
        resized = F.interpolate(m4, size=(cfg.input_size, cfg.input_size), mode="nearest")
        tgt_masks = resized[:, 0] if masks.ndim == 3 else resized
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=cuda):
        logits = model(inp)
    sup_loss, comps = compute_v3_loss(logits, tgt_masks, loss_cfg)
    kd_loss, kd_comps = haiku_kd_loss(
        logits,
        t_logits,
        tgt_masks,
        temp=cfg.kd_temp,
        kd_weight=cfg.kd_weight,
        score_l1_weight=cfg.score_l1_weight,
    )
    total = sup_loss + kd_loss
    optimizer.zero_grad(set_to_none=True)
    total.backward()
    nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip, error_if_nonfinite=True)
    optimizer.step()
    schedule.step()
    ema.update_parameters(model)
    comps["kd"] = kd_comps["kd_bce"] + kd_comps["kd_l1"]
    comps["total"] = float(total.detach())
    return comps, logits.detach()


def _run_students(
    cfgs: Sequence[HaikuTrainConfig],
    cache_dir: Path,
    defense_dir: Path,
    device: str,
) -> dict[str, dict]:
    lead = cfgs[0]
    torch.manual_seed(lead.seed)
    np.random.seed(lead.seed)
    v3_cfg = _to_v3_cfg(lead)
    records = load_train_records(cache_dir, lead.extra_train_index)
    teachers = _load_teachers(lead.teachers, device)
    cuda = torch.device(device).type == "cuda"
    memory = torch.channels_last if cuda else torch.contiguous_format
    started = time.perf_counter()

    states = []
    for cfg in cfgs:
        run_dir = defense_dir / "train_runs" / cfg.name
        run_dir.mkdir(parents=True, exist_ok=True)
        (run_dir / "config.json").write_text(cfg.model_dump_json(indent=2) + "\n", encoding="utf-8")
        model, ema, opt, sched = _build_student(cfg, device)
        states.append([cfg, run_dir, model, ema, opt, sched, -1e9, {}])

    hardness: dict[int, float] = {}
    recal_cfg = v3_cfg.model_copy(
        update={
            "samples_per_epoch": lead.bn_recal_batches * lead.micro_batch_size,
            "hard_neg_replay_frac": 0.0,
        }
    )
    for epoch in range(1, lead.epochs + 1):
        dataset = V3TrainSet(records, v3_cfg, cache_dir, epoch, hardness)
        loader = DataLoader(
            dataset, batch_size=lead.micro_batch_size, num_workers=lead.num_workers, pin_memory=cuda
        )
        totals = [defaultdict(float) for _ in states]
        seen = 0
        for st in states:
            st[2].train()
        for images, masks, indices in loader:
            images = images.to(device, memory_format=memory, non_blocking=True)
            masks = masks.to(device, non_blocking=True)
            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=cuda):
                t_logits = [teacher(images).float() for teacher in teachers]
            bsz = len(images)
            seen += bsz
            for idx_s, st in enumerate(states):
                comps, detached = _step_student(
                    st[0], st[2], st[3], st[4], st[5], images, masks, t_logits, v3_cfg.loss, cuda
                )
                for k, v in comps.items():
                    totals[idx_s][k] += v * bsz
                if idx_s == 0:
                    peaks = pool_peaks(detached, (12,))[:, 0]
                    for r_idx, peak in zip(indices.tolist(), peaks.tolist(), strict=True):
                        if not records[r_idx].label:
                            hardness[r_idx] = float(peak)
        if epoch % lead.eval_every == 0 or epoch == lead.epochs:
            recal_ds = V3TrainSet(records, recal_cfg, cache_dir, epoch + 900, {})
            recal_loader = DataLoader(
                recal_ds,
                batch_size=lead.micro_batch_size,
                num_workers=lead.num_workers,
                pin_memory=cuda,
            )
            for idx_s, st in enumerate(states):
                avg = {k: v / max(1, seen) for k, v in totals[idx_s].items()}
                st[6], st[7] = _eval_and_save(
                    st[0], st[2], st[3], recal_loader, cache_dir, st[1], device, st[6], epoch, avg
                )

    elapsed = round(time.perf_counter() - started, 1)
    for st in states:
        (st[1] / "meta.json").write_text(
            json.dumps({"seconds": elapsed, "best_pre_p": st[6]}, indent=2) + "\n"
        )
    return {st[0].name: st[7] for st in states}


def train_haiku(
    cfg: HaikuTrainConfig, cache_dir: Path, defense_dir: Path, device: str = "cuda"
) -> Path:
    """Train one Haiku student distilled from frozen teachers with train-only BN recalibration."""
    _run_students((cfg,), cache_dir, defense_dir, device)
    return defense_dir / "train_runs" / cfg.name


def run_haiku_bakeoff(
    cfg_a: HaikuTrainConfig,
    cfg_b: HaikuTrainConfig,
    cache_dir: Path,
    defense_dir: Path,
    device: str = "cuda",
) -> dict[str, dict]:
    """Train two Haiku candidates simultaneously on identical batches with a single teacher pass."""
    if cfg_a.epochs != cfg_b.epochs or cfg_a.samples_per_epoch != cfg_b.samples_per_epoch:
        raise ValueError("bakeoff configs must share epochs and samples_per_epoch")
    summary = _run_students((cfg_a, cfg_b), cache_dir, defense_dir, device)
    (defense_dir / "bakeoff_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary
