"""Defense v14 continuation training loop with frozen v12 teacher anchor & paired batches."""

from __future__ import annotations

import json
import logging
import math
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from pydantic import BaseModel, Field, NonNegativeFloat, PositiveFloat, PositiveInt
from torch import Tensor, nn
from torch.optim.swa_utils import AveragedModel
from torch.utils.data import DataLoader

from yolo_patch_forge.defense.detectors.segnet_v3 import (
    ScoreRule,
    V3DetectorEngine,
    V3InferenceConfig,
)
from yolo_patch_forge.defense.detectors.segnet_v11 import (
    PatchSegNetV11,
    V11SegArch,
    save_v11_checkpoint,
    warm_start_full_from_checkpoint,
)
from yolo_patch_forge.defense.detectors.v3_signals import pool_peaks
from yolo_patch_forge.defense.v3_metrics import evaluate_v3, format_v3_val_report
from yolo_patch_forge.defense.v3_schema import V3_CACHE_DIR
from yolo_patch_forge.defense.v3_train_data import DEFAULT_SHARES, load_train_records
from yolo_patch_forge.defense.v11_train import _modality_inputs
from yolo_patch_forge.defense.v14_losses import (
    NegativeScoreQueue,
    V14LossConfig,
    compute_v14_loss,
)
from yolo_patch_forge.defense.v14_train_data import V14TrainSet, load_mined_hardness

_LOG = logging.getLogger(__name__)


class V14TrainConfig(BaseModel, extra="forbid", allow_inf_nan=False):
    name: str = Field(pattern=r"^[a-zA-Z0-9][a-zA-Z0-9_.-]{0,95}$")
    arch: V11SegArch = "convnext_small_fpn"
    use_v11_yolo: bool = True
    use_v11_forensics: bool = True
    fusion_bound: PositiveFloat = 4.0
    neg_residual_scale: float = Field(default=0.25, ge=0.0, le=1.0)
    init_full_from: Path
    teacher_ckpt: Path | None = None
    epochs: PositiveInt = 3
    samples_per_epoch: PositiveInt = 4096
    micro_batch_size: PositiveInt = 2
    grad_accum_steps: PositiveInt = 4
    crop_size: int = Field(default=448, ge=32)
    full_frame_prob: float = Field(default=0.70, ge=0.0, le=1.0)
    full_frame_sizes: tuple[int, ...] = (512, 576, 576, 640)
    zoom: tuple[PositiveFloat, PositiveFloat] = (0.75, 1.45)
    photometric: float = Field(default=0.18, ge=0.0, le=1.0)
    backbone_lr: PositiveFloat = 3e-6
    decoder_lr: PositiveFloat = 2e-5
    evidence_lr: PositiveFloat = 5e-5
    weight_decay: NonNegativeFloat = 0.02
    warmup_frac: float = Field(default=0.08, ge=0.0, lt=1.0)
    grad_clip: PositiveFloat = 1.0
    ema_decay: float = Field(default=0.996, ge=0.0, lt=1.0)
    loss: V14LossConfig = Field(default_factory=V14LossConfig)
    domain_shares: dict[str, NonNegativeFloat] = Field(default_factory=lambda: dict(DEFAULT_SHARES))
    shirt_pos_boost: float = Field(default=2.0, ge=1.0)
    photoreal_real_pos_share: float = Field(default=0.06, ge=0.0, le=0.35)
    photoreal_real_neg_share: float = Field(default=0.05, ge=0.0, le=0.35)
    photoreal_real_v5_frac: float = Field(default=0.35, ge=0.0, le=1.0)
    v4_train_pos_share: float = Field(default=0.03, ge=0.0, le=0.35)
    v4_train_neg_share: float = Field(default=0.03, ge=0.0, le=0.35)
    v5_webcam_pos_share: float = Field(default=0.13, ge=0.0, le=0.35)
    v5_webcam_neg_share: float = Field(default=0.12, ge=0.0, le=0.35)
    v11_motion_pos_share: float = Field(default=0.08, ge=0.0, le=0.35)
    v11_motion_neg_share: float = Field(default=0.08, ge=0.0, le=0.35)
    v14_phys_pos_share: float = Field(default=0.07, ge=0.0, le=0.35)
    v14_tail_neg_share: float = Field(default=0.06, ge=0.0, le=0.35)
    hard_neg_replay_frac: float = Field(default=0.30, ge=0.0, le=0.50)
    hard_neg_top_frac: float = Field(default=0.10, gt=0.0, le=1.0)
    hard_neg_max_repeats: PositiveInt = 3
    neg_queue_capacity: PositiveInt = 128
    mined_hardness_path: Path | None = None
    motion_blur_prob: float = Field(default=0.06, ge=0.0, le=1.0)
    motion_blur_max_len: int = Field(default=68, ge=3)
    pristine_clean_coco_prob: float = Field(default=0.35, ge=0.0, le=1.0)
    grayscale_prob: float = Field(default=0.06, ge=0.0, le=1.0)
    down_up_prob: float = Field(default=0.05, ge=0.0, le=1.0)
    rgb_lowpass_prob: float = Field(default=0.05, ge=0.0, le=1.0)
    yolo_drop_prob: float = Field(default=0.15, ge=0.0, le=1.0)
    forensic_drop_prob: float = Field(default=0.15, ge=0.0, le=1.0)
    rgb_bypass_prob: float = Field(default=0.10, ge=0.0, le=0.5)
    tiny_pos_boost: float = Field(default=1.6, ge=1.0)
    tiny_neg_boost: float = Field(default=1.35, ge=1.0)
    score_rule: ScoreRule = Field(default_factory=lambda: ScoreRule(kind="pool12"))
    pixel_threshold: float = Field(default=0.25, gt=0.0, lt=1.0)
    extra_train_index: Path | str | None = None
    seed: int = Field(default=1401, ge=0)
    num_workers: int = Field(default=4, ge=0)


def _build_teacher(cfg: V14TrainConfig, device: str) -> PatchSegNetV11 | None:
    if cfg.loss.teacher_anchor_weight <= 0 or cfg.teacher_ckpt is None:
        return None
    teacher = PatchSegNetV11(
        arch=cfg.arch,
        pretrained_backbone=False,
        use_v11_yolo=cfg.use_v11_yolo,
        use_v11_forensics=cfg.use_v11_forensics,
        fusion_bound=cfg.fusion_bound,
        neg_residual_scale=cfg.neg_residual_scale,
    )
    warm_start_full_from_checkpoint(teacher, cfg.teacher_ckpt)
    teacher = teacher.to(device).eval()
    for p in teacher.parameters():
        p.requires_grad_(False)
    return teacher


def train_v14_run(
    cfg: V14TrainConfig,
    out_dir: Path,
    *,
    cache_dir: Path = V3_CACHE_DIR,
    device: str = "cuda",
    save_epoch_emas: bool = True,
) -> Path:
    """Train one Defense v14 continuation model from frozen v12 weights."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.json").write_text(cfg.model_dump_json(indent=2))
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)

    model = PatchSegNetV11(
        arch=cfg.arch,
        pretrained_backbone=False,
        use_v11_yolo=cfg.use_v11_yolo,
        use_v11_forensics=cfg.use_v11_forensics,
        fusion_bound=cfg.fusion_bound,
        neg_residual_scale=cfg.neg_residual_scale,
    )
    n_keys = warm_start_full_from_checkpoint(model, cfg.init_full_from)
    _LOG.info("[%s] warm-started %d keys from %s", cfg.name, n_keys, cfg.init_full_from)
    model = model.to(device)
    teacher = _build_teacher(cfg, device)

    records = load_train_records(cache_dir, cfg.extra_train_index)
    hardness = load_mined_hardness(records, cfg.mined_hardness_path)
    _LOG.info(
        "[%s] loaded %d train records (%d pre-mined negs)", cfg.name, len(records), len(hardness)
    )

    bb_ids = {id(p) for p in model.backbone_parameters()}
    ev_ids = {id(p) for p in model.evidence_parameters()}
    dec_params = [p for p in model.rgb_parameters() if id(p) not in bb_ids]
    groups = [
        {"params": list(model.backbone_parameters()), "lr": cfg.backbone_lr},
        {"params": dec_params, "lr": cfg.decoder_lr},
    ]
    ev_list = [p for p in model.parameters() if id(p) in ev_ids]
    if ev_list:
        groups.append({"params": ev_list, "lr": cfg.evidence_lr})
    optimizer = torch.optim.AdamW(groups, weight_decay=cfg.weight_decay)

    steps_per_ep = math.ceil(cfg.samples_per_epoch / (cfg.micro_batch_size * cfg.grad_accum_steps))
    total_steps = cfg.epochs * steps_per_ep
    warmup_steps = max(1, round(cfg.warmup_frac * total_steps))

    def _lr_mult(step: int) -> float:
        if step < warmup_steps:
            return (step + 1) / warmup_steps
        prog = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1.0 + math.cos(math.pi * prog))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, _lr_mult)

    def _ema_avg(avg: Tensor, cur: Tensor, num: Tensor | int) -> Tensor:
        if not avg.is_floating_point():
            return cur.clone()
        step = int(num)
        alpha = min(cfg.ema_decay, (1.0 + step) / (10.0 + step))
        return avg * alpha + cur * (1.0 - alpha)

    ema = AveragedModel(model, avg_fn=_ema_avg, use_buffers=True)
    neg_queue = NegativeScoreQueue(capacity=cfg.neg_queue_capacity)
    history: list[dict] = []
    best_tpr1 = -1.0
    best_path = out_dir / "best_ema.pt"
    cuda = torch.device(device).type == "cuda"
    t0 = time.perf_counter()

    for epoch in range(cfg.epochs):
        ep_t0 = time.perf_counter()
        ds = V14TrainSet(records, cfg, cache_dir, epoch=epoch, hardness=hardness)
        loader = DataLoader(
            ds, batch_size=cfg.micro_batch_size, num_workers=cfg.num_workers, pin_memory=cuda
        )
        model.train()
        optimizer.zero_grad(set_to_none=True)
        totals: dict[str, float] = defaultdict(float)
        n_batches = 0
        for bidx, (images, masks, indices) in enumerate(loader):
            images = images.to(device, non_blocking=True).float()
            masks = masks.to(device, non_blocking=True)
            rgb_in, y_drop, f_drop, bypass = _modality_inputs(images, cfg, model)  # type: ignore[arg-type]
            t_scores: Tensor | None = None
            if teacher is not None:
                pos_b = masks.float().flatten(1).sum(1) >= 8.0
                if pos_b.any():
                    with (
                        torch.no_grad(),
                        torch.autocast("cuda", dtype=torch.bfloat16, enabled=cuda),
                    ):
                        t_logits = teacher(images[pos_b]).float()
                    t_scores = torch.zeros(images.shape[0], device=device, dtype=torch.float32)
                    t_scores[pos_b] = pool_peaks(t_logits, (12,)).amax(1)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=cuda):
                out = model.forward_with_aux(
                    images,
                    rgb_images=rgb_in,
                    yolo_drop_mask=y_drop,
                    forensic_drop_mask=f_drop,
                    rgb_bypass_mask=bypass,
                )
                loss, mdict = compute_v14_loss(
                    out, masks, cfg.loss, neg_queue=neg_queue, teacher_scores=t_scores
                )
            (loss / cfg.grad_accum_steps).backward()
            for k, v in mdict.items():
                totals[k] += v
            n_batches += 1
            with torch.no_grad():
                neg_scores = pool_peaks(out.logits.detach().float(), (12,)).amax(1).cpu().tolist()
                for idx_val, sc in zip(indices.tolist(), neg_scores, strict=True):
                    if not records[idx_val].label:
                        hardness[idx_val] = float(sc)
            if (bidx + 1) % cfg.grad_accum_steps == 0 or (bidx + 1) == len(loader):
                nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                ema.update_parameters(model)

        ema_mod: PatchSegNetV11 = ema.module  # type: ignore[assignment]
        ema_mod.eval()
        if save_epoch_emas:
            save_v11_checkpoint(
                out_dir / f"epoch_{epoch + 1:02d}_ema.pt", ema_mod, {"epoch": epoch + 1}
            )
        save_v11_checkpoint(out_dir / "last_ema.pt", ema_mod, {"epoch": epoch + 1})

        eng = V3DetectorEngine(
            V3InferenceConfig(score_rule=cfg.score_rule, input_size=576),
            device=device,
            models=(ema_mod,),
        )
        val_rep = evaluate_v3(eng, "val", cache_dir=cache_dir, pixel_threshold=cfg.pixel_threshold)
        sw = val_rep.sample_weighted
        tot_pos = max(1, sum(m.positives for m in sw.values()))
        val_tpr5 = float(sum(m.tpr_at_5 * m.positives for m in sw.values()) / tot_pos)
        val_tpr1 = float(sum(m.tpr_at_1 * m.positives for m in sw.values()) / tot_pos)
        shirt_tpr1 = float(sw["dust2_shirt"].tpr_at_1) if "dust2_shirt" in sw else 0.0
        coco_fpr = float(val_rep.clean_coco.fpr_at_5) if val_rep.clean_coco is not None else 0.0
        if val_tpr1 > best_tpr1:
            best_tpr1 = val_tpr1
            save_v11_checkpoint(
                best_path, ema_mod, {"epoch": epoch + 1, "val_tpr1": val_tpr1, "val_tpr5": val_tpr5}
            )

        avg_m = {k: round(v / max(1, n_batches), 4) for k, v in totals.items()}
        ep_s = time.perf_counter() - ep_t0
        _LOG.info(
            "[%s] ep %d/%d (%.1fs) loss=%s val@5=%.2f%% val@1=%.2f%% "
            "thr=%.2f/%.2f coco=%.2f%% shirt@1=%.1f%%",
            cfg.name,
            epoch + 1,
            cfg.epochs,
            ep_s,
            avg_m.get("total"),
            val_tpr5 * 100,
            val_tpr1 * 100,
            val_rep.thr_at_5,
            val_rep.thr_at_1,
            coco_fpr * 100,
            shirt_tpr1 * 100,
        )
        print(format_v3_val_report(val_rep), flush=True)
        history.append(
            {
                "epoch": epoch + 1,
                "seconds": round(ep_s, 1),
                "train": avg_m,
                "val": val_rep.model_dump(mode="json"),
            }
        )
        (out_dir / "history.json").write_text(json.dumps(history, indent=2))

    _LOG.info(
        "[%s] finished in %.1fs; best val_tpr@1=%.2f%%",
        cfg.name,
        time.perf_counter() - t0,
        best_tpr1 * 100,
    )
    return out_dir / "last_ema.pt"
