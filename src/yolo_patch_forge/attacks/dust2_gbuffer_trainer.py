"""High-throughput batched GPU Dust II Person-FNI trainer over baked 3D OptiX G-buffers."""

from __future__ import annotations

import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch

from yolo_patch_forge.attacks.losses import compute_nps_loss, compute_tv_loss
from yolo_patch_forge.attacks.patch_io import load_patch_tensor, patch_to_image, save_patch_pngs
from yolo_patch_forge.attacks.pyramid import PatchParameterization, init_patch
from yolo_patch_forge.config import (
    Dust2CharacterType,
    ForgeSettings,
    InitMode,
    ParamStyle,
    PrinterConfig,
)
from yolo_patch_forge.models.yolo_adapter import YOLOEnsemble
from yolo_patch_forge.sim3d.dust2_gbuffer import (
    Dust2GBufferEoT,
    Dust2GBufferView,
    composite_gbuffer_batch,
)
from yolo_patch_forge.sim3d.epson_matte import compute_epson_gamut_loss, epson_soft_proof_srgb


@dataclass(frozen=True)
class Dust2GBufferTrainConfig:
    """Configuration for batched 3D G-buffer Dust II Person-FNI optimization."""

    name: str = "dust2_fni_gbuffer"
    models: tuple[str, ...] = ("yolo11n.pt", "yolov8n.pt", "yolo11s.pt", "yolov8s.pt")
    target_class_id: int = 0
    steps: int = 1200
    batch_size: int = 12
    patch_resolution: int = 256
    param_style: ParamStyle = "pyramid"
    init_mode: InitMode = "spectral_noise"
    init_patch_path: str | None = None
    lr: float = 0.14
    min_lr_ratio: float = 0.05
    warmup_steps: int = 30
    ema_decay: float = 0.985
    attack_weight: float = 1.0
    tv_weight: float = 0.35
    nps_weight: float = 0.12
    gamut_weight: float = 0.20
    lse_beta: float = 6.0
    topk_anchors: int = 64
    worst_model_weight: float = 0.0
    use_bf16: bool = True
    seed: int = 42
    eot: Dust2GBufferEoT = Dust2GBufferEoT()


def compute_all_anchor_fni_loss(
    class_probs: torch.Tensor,
    target_class_id: int = 0,
    *,
    lse_beta: float = 6.0,
    topk: int = 64,
) -> torch.Tensor:
    """Smooth all-anchor Person-FNI suppression loss `(B, N, C) -> scalar`.

    Combines hard-max BCE, smooth LogSumExp BCE (crushes competing head/torso/leg sub-boxes
    simultaneously), and top-k anchor mean BCE so gradients stay strong below the 0.25 threshold.
    """
    probs = class_probs[:, :, target_class_id].clamp(0.0, 0.9999)
    bce = -torch.log((1.0 - probs).clamp_min(1e-4))
    hard_max = bce.max(dim=1).values
    soft_max = torch.logsumexp(lse_beta * bce, dim=1) / lse_beta
    k = min(topk, bce.shape[1])
    topk_mean = bce.topk(k, dim=1).values.mean(dim=1)

    return (0.35 * hard_max + 0.35 * soft_max + 0.30 * topk_mean).mean()


def _cosine_lr(step: int, total: int, peak: float, warmup: int, min_ratio: float) -> float:
    if step < warmup:
        return peak * float(step + 1) / float(max(warmup, 1))
    frac = float(step - warmup) / float(max(total - warmup, 1))

    return peak * (min_ratio + (1.0 - min_ratio) * 0.5 * (1.0 + math.cos(math.pi * frac)))


def _sample_stratified_indices(
    by_agent: dict[Dust2CharacterType, list[int]],
    batch_size: int,
    rng: np.random.Generator,
) -> list[int]:
    agents = list(by_agent.keys())
    picked: list[int] = []
    for i in range(batch_size):
        pool = by_agent[agents[i % len(agents)]]
        picked.append(pool[int(rng.integers(len(pool)))])

    return picked


def _stack_batch(
    views: list[Dust2GBufferView], indices: list[int]
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    l_black = torch.stack([views[i].l_black for i in indices], dim=0)
    e_irrad = torch.stack([views[i].e_irrad for i in indices], dim=0)
    uv_grid = torch.stack([views[i].uv_grid for i in indices], dim=0)

    return l_black, e_irrad, uv_grid


def _forward_ensemble_step(
    ensemble: YOLOEnsemble,
    frames: torch.Tensor,
    cfg: Dust2GBufferTrainConfig,
    use_amp: bool,
) -> tuple[torch.Tensor, float, dict[str, float]]:
    """Accumulate `dL/dframes` across all ensemble models one at a time for low peak VRAM."""
    frames_det = frames.detach().requires_grad_(True)
    n_models = len(ensemble.models)
    per_model_losses: list[float] = []
    per_model_peaks: dict[str, float] = {}

    if cfg.worst_model_weight > 0.0 and n_models > 1:
        # First pass (no grad) to measure per-model loss for softmax worst-model weighting.
        with torch.no_grad():
            raw_vals: list[float] = []
            for model in ensemble.models:
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                    _, probs = model.forward_raw(frames_det)
                raw_vals.append(
                    float(
                        compute_all_anchor_fni_loss(
                            probs.float(),
                            cfg.target_class_id,
                            lse_beta=cfg.lse_beta,
                            topk=cfg.topk_anchors,
                        ).item()
                    )
                )
        t_vals = torch.tensor(raw_vals, dtype=torch.float32)
        soft_w = torch.softmax(t_vals * 2.0, dim=0)
        unif_w = torch.full_like(soft_w, 1.0 / n_models)
        weights = (
            (1.0 - cfg.worst_model_weight) * unif_w + cfg.worst_model_weight * soft_w
        ).tolist()
    else:
        weights = [1.0 / n_models] * n_models

    for model, w, name in zip(ensemble.models, weights, cfg.models, strict=True):
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            _, probs = model.forward_raw(frames_det)
        probs_f = probs.float()
        loss_m = compute_all_anchor_fni_loss(
            probs_f,
            cfg.target_class_id,
            lse_beta=cfg.lse_beta,
            topk=cfg.topk_anchors,
        )
        (loss_m * (w * cfg.attack_weight)).backward()
        per_model_losses.append(float(loss_m.detach().item()))
        peak_m = float(probs_f[:, :, cfg.target_class_id].detach().amax(dim=1).mean().item())
        per_model_peaks[name] = peak_m

    assert frames_det.grad is not None
    mean_loss = float(np.mean(per_model_losses))

    return frames_det.grad, mean_loss, per_model_peaks


def train_dust2_gbuffer_patch(
    cfg: Dust2GBufferTrainConfig,
    views: list[Dust2GBufferView],
    output_dir: Path,
    settings: ForgeSettings,
    *,
    log_every: int = 100,
) -> dict[str, object]:
    """Train a CS2 agent T-shirt Person-FNI patch at high throughput on baked 3D G-buffers."""
    if not views:
        raise ValueError("views must be non-empty")

    output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(settings.device)
    torch.manual_seed(cfg.seed)
    np_rng = np.random.default_rng(cfg.seed)
    torch_rng = torch.Generator(device="cpu").manual_seed(cfg.seed)

    printer = PrinterConfig(profile="epson_enhanced_matte")
    ensemble = YOLOEnsemble(list(cfg.models), weights_dir=settings.weights_dir, device=str(device))

    if cfg.init_patch_path is not None:
        init = load_patch_tensor(Path(cfg.init_patch_path), cfg.patch_resolution, str(device))
    else:
        init = init_patch(cfg.patch_resolution, cfg.init_mode, cfg.seed, device)

    pyramid = PatchParameterization(init, param_style=cfg.param_style).to(device)
    optimizer = torch.optim.Adam(pyramid.parameters(), lr=cfg.lr)
    ema = pyramid.render().detach().clone()
    ema_start = max(cfg.steps // 6, 1)

    by_agent: dict[Dust2CharacterType, list[int]] = {}
    for i, view in enumerate(views):
        by_agent.setdefault(view.agent_id, []).append(i)

    use_amp = cfg.use_bf16 and device.type == "cuda"
    history: list[dict[str, object]] = []
    started = time.perf_counter()

    for step in range(cfg.steps):
        lr = _cosine_lr(step, cfg.steps, cfg.lr, cfg.warmup_steps, cfg.min_lr_ratio)
        for group in optimizer.param_groups:
            group["lr"] = lr

        indices = _sample_stratified_indices(by_agent, cfg.batch_size, np_rng)
        l_black, e_irrad, uv_grid = _stack_batch(views, indices)

        optimizer.zero_grad(set_to_none=True)
        patch = pyramid.render()
        frames = composite_gbuffer_batch(
            patch, l_black, e_irrad, uv_grid, printer, cfg.eot, torch_rng
        )
        grad_frames, atk_loss, peaks = _forward_ensemble_step(ensemble, frames, cfg, use_amp)
        frames.backward(grad_frames)

        patch_reg = pyramid.render()
        tv = compute_tv_loss(patch_reg)
        nps = compute_nps_loss(patch_reg)
        gamut = compute_epson_gamut_loss(patch_reg)
        reg_loss = cfg.tv_weight * tv + cfg.nps_weight * nps + cfg.gamut_weight * gamut
        reg_loss.backward()

        torch.nn.utils.clip_grad_norm_(pyramid.parameters(), max_norm=2.5)
        optimizer.step()
        pyramid.clamp_if_raw()

        with torch.no_grad():
            current = pyramid.render().detach()
            if step <= ema_start:
                ema.copy_(current)
            else:
                ema.mul_(cfg.ema_decay).add_(current, alpha=1.0 - cfg.ema_decay)

        if step % max(log_every, 1) == 0 or step == cfg.steps - 1:
            mean_peak = float(np.mean(list(peaks.values())))
            rec: dict[str, object] = {
                "step": step,
                "lr": round(lr, 5),
                "atk": round(atk_loss, 4),
                "mean_peak": round(mean_peak, 4),
                "peaks": {k: round(v, 3) for k, v in peaks.items()},
                "tv": round(float(tv.detach().item()), 4),
                "nps": round(float(nps.detach().item()), 4),
                "gamut": round(float(gamut.detach().item()), 4),
                "elapsed_s": round(time.perf_counter() - started, 1),
            }
            history.append(rec)
            peak_str = " ".join(f"{k.replace('.pt', '')}={v:.3f}" for k, v in peaks.items())
            print(
                f"[gbuffer {cfg.name}] step {step:4d}/{cfg.steps} | atk={atk_loss:.3f} "
                f"{peak_str} | tv={rec['tv']:.3f} nps={rec['nps']:.3f} t={rec['elapsed_s']:.0f}s",
                flush=True,
            )

    final_patch = ema.detach().clamp(0.0, 1.0)
    raw_path = output_dir / "patch_raw.png"
    print_path = output_dir / "patch_print_ready.png"
    soft_path = output_dir / "patch_epson_softproof.png"
    save_patch_pngs(final_patch, raw_path, print_path, printer)
    patch_to_image(epson_soft_proof_srgb(final_patch)).save(soft_path)

    elapsed = round(time.perf_counter() - started, 1)
    summary: dict[str, object] = {
        "config": asdict(cfg),
        "views_count": len(views),
        "elapsed_s": elapsed,
        "steps_per_sec": round(cfg.steps / max(elapsed, 0.1), 2),
        "raw_path": str(raw_path),
        "print_ready_path": str(print_path),
        "soft_proof_path": str(soft_path),
        "final_tv": round(float(compute_tv_loss(final_patch).item()), 4),
        "final_nps": round(float(compute_nps_loss(final_patch).item()), 4),
        "final_gamut": round(float(compute_epson_gamut_loss(final_patch).item()), 4),
        "history": history,
    }
    (output_dir / "train_metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    return summary
