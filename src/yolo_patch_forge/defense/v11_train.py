"""Defense v11/v12 multimodal training loop: evidence warmup + joint continuation."""

from __future__ import annotations

import json
import logging
import math
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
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
    warm_start_rgb_from_checkpoint,
)
from yolo_patch_forge.defense.detectors.v3_signals import pool_peaks
from yolo_patch_forge.defense.v3_metrics import evaluate_v3, format_v3_val_report
from yolo_patch_forge.defense.v3_schema import V3_CACHE_DIR, V3SampleRecord
from yolo_patch_forge.defense.v3_train_data import DEFAULT_SHARES, load_train_records
from yolo_patch_forge.defense.v11_losses import V11LossConfig, compute_v11_loss
from yolo_patch_forge.defense.v11_train_data import V11TrainSet

_LOG = logging.getLogger(__name__)


class V11TrainConfig(BaseModel, extra="forbid", allow_inf_nan=False):
    name: str = Field(pattern=r"^[a-zA-Z0-9][a-zA-Z0-9_.-]{0,95}$")
    arch: V11SegArch = "convnext_small_fpn"
    pretrained_backbone: bool = True
    use_v11_yolo: bool = True
    use_v11_forensics: bool = True
    fusion_bound: PositiveFloat = 4.0
    neg_residual_scale: float = Field(default=1.0, ge=0.0, le=1.0)
    init_rgb_from: Path | None = None
    init_full_from: Path | None = None
    epochs: PositiveInt = 6
    samples_per_epoch: PositiveInt = 8192
    micro_batch_size: PositiveInt = 2
    grad_accum_steps: PositiveInt = 4
    warmup_evidence_steps: int = Field(default=500, ge=0)
    warmup_evidence_lr: PositiveFloat = 1e-3
    crop_size: int = Field(default=448, ge=32)
    full_frame_prob: float = Field(default=0.80, ge=0.0, le=1.0)
    full_frame_sizes: tuple[int, ...] = (512, 576, 640)
    zoom: tuple[PositiveFloat, PositiveFloat] = (0.75, 1.15)
    photometric: float = Field(default=0.22, ge=0.0, le=1.0)
    backbone_lr: PositiveFloat = 1.5e-5
    decoder_lr: PositiveFloat = 8e-5
    evidence_lr: PositiveFloat = 3e-4
    weight_decay: NonNegativeFloat = 0.02
    warmup_frac: float = Field(default=0.06, ge=0.0, lt=1.0)
    grad_clip: PositiveFloat = 1.0
    ema_decay: float = Field(default=0.998, ge=0.0, lt=1.0)
    loss: V11LossConfig = Field(default_factory=V11LossConfig)
    domain_shares: dict[str, NonNegativeFloat] = Field(default_factory=lambda: dict(DEFAULT_SHARES))
    photoreal_real_pos_share: float = Field(default=0.06, ge=0.0, le=0.35)
    photoreal_real_neg_share: float = Field(default=0.06, ge=0.0, le=0.35)
    photoreal_real_v5_frac: float = Field(default=0.35, ge=0.0, le=1.0)
    v4_train_pos_share: float = Field(default=0.06, ge=0.0, le=0.35)
    v4_train_neg_share: float = Field(default=0.06, ge=0.0, le=0.35)
    v5_webcam_pos_share: float = Field(default=0.08, ge=0.0, le=0.35)
    v5_webcam_neg_share: float = Field(default=0.08, ge=0.0, le=0.35)
    v11_motion_start_share: float = Field(default=0.24, ge=0.0, le=0.60)
    v11_motion_end_share: float = Field(default=0.36, ge=0.0, le=0.60)
    hard_neg_replay_frac: float = Field(default=0.18, ge=0.0, le=0.25)
    hard_neg_max_repeats: PositiveInt = 3
    motion_blur_prob: float = Field(default=0.12, ge=0.0, le=1.0)
    pristine_clean_coco_prob: float = Field(default=0.35, ge=0.0, le=1.0)
    grayscale_prob: float = Field(default=0.08, ge=0.0, le=1.0)
    down_up_prob: float = Field(default=0.08, ge=0.0, le=1.0)
    rgb_lowpass_prob: float = Field(default=0.15, ge=0.0, le=1.0)
    yolo_drop_prob: float = Field(default=0.10, ge=0.0, le=1.0)
    forensic_drop_prob: float = Field(default=0.25, ge=0.0, le=1.0)
    rgb_bypass_prob: float = Field(default=0.0, ge=0.0, le=0.5)
    tiny_pos_boost: float = Field(default=1.15, ge=1.0)
    tiny_neg_boost: float = Field(default=1.10, ge=1.0)
    score_rule: ScoreRule = Field(default_factory=lambda: ScoreRule(kind="pool12"))
    pixel_threshold: float = Field(default=0.25, gt=0.0, lt=1.0)
    extra_train_index: Path | str | None = None
    seed: int = Field(default=1101, ge=0)
    num_workers: int = Field(default=4, ge=0)


def _modality_inputs(
    images: Tensor, cfg: V11TrainConfig, model: PatchSegNetV11
) -> tuple[Tensor, Tensor | None, Tensor | None, Tensor | None]:
    bsz = images.shape[0]
    rgb_images = images
    if cfg.rgb_lowpass_prob > 0 and model.use_v11_yolo:
        lp_mask = torch.rand(bsz, device=images.device) < cfg.rgb_lowpass_prob
        if lp_mask.any():
            h, w = images.shape[-2:]
            down = F.interpolate(images[lp_mask], size=(h // 3, w // 3), mode="area")
            up = F.interpolate(down, size=(h, w), mode="bilinear", align_corners=False)
            rgb_images = images.clone()
            rgb_images[lp_mask] = up
    y_drop = None
    f_drop = None
    bypass = None
    if cfg.rgb_bypass_prob > 0 and (model.use_v11_yolo or model.use_v11_forensics):
        draw = torch.rand((bsz, 1, 1, 1), device=images.device)
        bypass = (draw < cfg.rgb_bypass_prob).float()
        if model.use_v11_yolo:
            y_drop = (
                (draw >= cfg.rgb_bypass_prob) & (draw >= cfg.rgb_bypass_prob + cfg.yolo_drop_prob)
            ).float()
        if model.use_v11_forensics:
            cut_hi = cfg.rgb_bypass_prob + cfg.yolo_drop_prob + cfg.forensic_drop_prob
            f_drop = (
                (draw < cfg.rgb_bypass_prob + cfg.yolo_drop_prob) | (draw >= cut_hi)
            ).float() * (1.0 - bypass)
        return rgb_images, y_drop, f_drop, bypass
    if model.use_v11_yolo and cfg.yolo_drop_prob > 0:
        y_drop = (torch.rand((bsz, 1, 1, 1), device=images.device) >= cfg.yolo_drop_prob).float()
    if model.use_v11_forensics and cfg.forensic_drop_prob > 0:
        f_drop = (
            torch.rand((bsz, 1, 1, 1), device=images.device) >= cfg.forensic_drop_prob
        ).float()
    if y_drop is not None and f_drop is not None:
        both_off = (y_drop == 0) & (f_drop == 0)
        y_drop = torch.where(both_off, torch.ones_like(y_drop), y_drop)
    return rgb_images, y_drop, f_drop, bypass


def _run_evidence_warmup(
    model: PatchSegNetV11,
    records: list[V3SampleRecord],
    cfg: V11TrainConfig,
    cache_dir: Path,
    device: str,
) -> None:
    if cfg.warmup_evidence_steps <= 0 or (not model.use_v11_yolo and not model.use_v11_forensics):
        return
    ev_params = list(model.evidence_parameters())
    if not ev_params:
        return
    for p in model.rgb_parameters():
        p.requires_grad_(False)
    opt = torch.optim.AdamW(ev_params, lr=cfg.warmup_evidence_lr, weight_decay=cfg.weight_decay)
    ds = V11TrainSet(records, cfg, cache_dir, epoch=0, hardness={})
    cuda = torch.device(device).type == "cuda"
    loader = DataLoader(
        ds, batch_size=cfg.micro_batch_size, num_workers=cfg.num_workers, pin_memory=cuda
    )
    model.train()
    model.net.eval()
    opt.zero_grad(set_to_none=True)
    step, accum_loss = 0, 0.0
    for bidx, (images, masks, _) in enumerate(loader):
        images = images.to(device, non_blocking=True).float()
        if bidx == 0 and float(images.max()) <= 0.02:
            raise ValueError(f"v11 warmup input appears double-scaled: max={float(images.max())}")
        masks = masks.to(device, non_blocking=True)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=cuda):
            out = model.forward_with_aux(images)
            loss, _ = compute_v11_loss(out, masks, cfg.loss, warmup_evidence_only=True)
        (loss / cfg.grad_accum_steps).backward()
        accum_loss += float(loss.detach().item())
        if (bidx + 1) % cfg.grad_accum_steps == 0:
            nn.utils.clip_grad_norm_(ev_params, cfg.grad_clip)
            opt.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            if step % 100 == 0 or step == cfg.warmup_evidence_steps:
                avg_l = accum_loss / (100 * cfg.grad_accum_steps)
                _LOG.info(
                    "[v11 warmup %s] step %d/%d loss=%.4f",
                    cfg.name,
                    step,
                    cfg.warmup_evidence_steps,
                    avg_l,
                )
                accum_loss = 0.0
            if step >= cfg.warmup_evidence_steps:
                break
    for p in model.rgb_parameters():
        p.requires_grad_(True)


def train_v11_run(
    cfg: V11TrainConfig,
    out_dir: Path,
    *,
    cache_dir: Path = V3_CACHE_DIR,
    device: str = "cuda",
    save_epoch_emas: bool = True,
) -> Path:
    """Train one Defense v11/v12 model with optional warmup, joint training, and EMA eval."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.json").write_text(cfg.model_dump_json(indent=2))
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)

    model = PatchSegNetV11(
        arch=cfg.arch,
        pretrained_backbone=(
            cfg.init_rgb_from is None and cfg.init_full_from is None and cfg.pretrained_backbone
        ),
        use_v11_yolo=cfg.use_v11_yolo,
        use_v11_forensics=cfg.use_v11_forensics,
        fusion_bound=cfg.fusion_bound,
        neg_residual_scale=cfg.neg_residual_scale,
    )
    if cfg.init_full_from is not None:
        n_keys = warm_start_full_from_checkpoint(model, cfg.init_full_from)
        _LOG.info("[%s] warm-started %d full keys from %s", cfg.name, n_keys, cfg.init_full_from)
    elif cfg.init_rgb_from is not None:
        n_keys = warm_start_rgb_from_checkpoint(model, cfg.init_rgb_from)
        _LOG.info("[%s] warm-started %d RGB keys from %s", cfg.name, n_keys, cfg.init_rgb_from)
    model = model.to(device)

    records = load_train_records(cache_dir, cfg.extra_train_index)
    _LOG.info("[%s] loaded %d train records", cfg.name, len(records))
    t0 = time.perf_counter()
    _run_evidence_warmup(model, records, cfg, cache_dir, device)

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
    hardness: dict[int, float] = {}
    history: list[dict] = []
    best_score = -1.0
    best_path = out_dir / "best_ema.pt"
    cuda = torch.device(device).type == "cuda"

    for epoch in range(cfg.epochs):
        ep_t0 = time.perf_counter()
        ds = V11TrainSet(records, cfg, cache_dir, epoch=epoch, hardness=hardness)
        loader = DataLoader(
            ds, batch_size=cfg.micro_batch_size, num_workers=cfg.num_workers, pin_memory=cuda
        )
        model.train()
        optimizer.zero_grad(set_to_none=True)
        totals: dict[str, float] = defaultdict(float)
        n_batches = 0
        for bidx, (images, masks, indices) in enumerate(loader):
            images = images.to(device, non_blocking=True).float()
            if epoch == 0 and bidx == 0 and float(images.max()) <= 0.02:
                raise ValueError(
                    f"v11 train input appears double-scaled: max={float(images.max())}"
                )
            masks = masks.to(device, non_blocking=True)
            rgb_in, y_drop, f_drop, bypass = _modality_inputs(images, cfg, model)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=cuda):
                out = model.forward_with_aux(
                    images,
                    rgb_images=rgb_in,
                    yolo_drop_mask=y_drop,
                    forensic_drop_mask=f_drop,
                    rgb_bypass_mask=bypass,
                )
                loss, mdict = compute_v11_loss(out, masks, cfg.loss)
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
            V3InferenceConfig(score_rule=cfg.score_rule), device=device, models=(ema_mod,)
        )
        val_rep = evaluate_v3(eng, "val", cache_dir=cache_dir, pixel_threshold=cfg.pixel_threshold)
        sw = val_rep.sample_weighted
        tot_pos = max(1, sum(m.positives for m in sw.values()))
        val_tpr5 = float(sum(m.tpr_at_5 * m.positives for m in sw.values()) / tot_pos)
        val_auroc = float(sum(m.auroc * m.positives for m in sw.values()) / tot_pos)
        if val_tpr5 > best_score:
            best_score = val_tpr5
            save_v11_checkpoint(best_path, ema_mod, {"epoch": epoch + 1, "val_tpr5": val_tpr5})

        avg_m = {k: round(v / max(1, n_batches), 4) for k, v in totals.items()}
        ep_s = time.perf_counter() - ep_t0
        _LOG.info(
            "[%s] ep %d/%d (%.1fs) loss=%s val_tpr@5=%.2f%% auroc=%.4f",
            cfg.name,
            epoch + 1,
            cfg.epochs,
            ep_s,
            avg_m.get("total"),
            val_tpr5 * 100,
            val_auroc,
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
        "[%s] finished in %.1fs; best val_tpr@5=%.2f%%",
        cfg.name,
        time.perf_counter() - t0,
        best_score * 100,
    )
    return out_dir / "last_ema.pt"
