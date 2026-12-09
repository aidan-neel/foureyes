"""End-to-end differentiable Mitsuba 3 Dust II character T-shirt patch trainer."""

from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from yolo_patch_forge.attacks.losses import (
    compute_fni_loss,
    compute_fpi_loss,
    compute_nps_loss,
    compute_tv_loss,
)
from yolo_patch_forge.attacks.patch_io import patch_to_image, save_patch_pngs
from yolo_patch_forge.attacks.pyramid import PatchParameterization, init_patch
from yolo_patch_forge.config import (
    CameraCalibrationProfile,
    Dust2CharacterType,
    Dust2WorldSceneType,
    ForgeSettings,
    TrainConfig,
)
from yolo_patch_forge.models.yolo_adapter import YOLOEnsemble
from yolo_patch_forge.sim3d.dust2_world import (
    DEFAULT_ASSETS_DIR,
    DUST2_CALLOUTS,
    DUST2_WORLD_SCENES,
    Dust2WorldSimulator,
)
from yolo_patch_forge.sim3d.epson_matte import compute_epson_gamut_loss, epson_soft_proof_srgb
from yolo_patch_forge.sim3d.mitsuba_world import SceneSample, sample_scene_params


def _sample_dust2_scene(
    cfg: TrainConfig,
    rng: np.random.Generator,
    progress: float,
    callout: Dust2WorldSceneType | None = None,
) -> SceneSample:
    scene_id = callout or DUST2_WORLD_SCENES[int(rng.integers(len(DUST2_WORLD_SCENES)))]
    info = DUST2_CALLOUTS[scene_id]
    base = sample_scene_params(
        cfg.sim3d, rng, force_world_scene=scene_id, force_surface="cloth_fold"
    )
    spread = 0.45 + 0.55 * min(max(progress, 0.0), 1.0)
    return base.model_copy(
        update={
            "distance_m": float(rng.uniform(2.8, 3.8 + 2.0 * spread)),
            "azimuth_deg": float(rng.uniform(-34.0 * spread, 34.0 * spread)),
            "elevation_deg": float(rng.uniform(-3.0, 14.0 * spread + 4.0)),
            "roll_deg": float(rng.uniform(-6.0 * spread, 6.0 * spread)),
            "fov_deg": float(rng.uniform(46.0, 58.0)),
            "sun_irradiance": float(rng.uniform(1.6, 3.0)),
            "color_temp_kelvin": float(rng.uniform(4000.0, 7000.0)),
            "deform_strength": float(rng.uniform(0.15, 0.85 * spread + 0.15)),
            "sun_elevation_deg": float(rng.uniform(30.0, 72.0)),
            "sun_azimuth_deg": float(rng.uniform(-180.0, 180.0)),
            "world_scene": info.scene_id,
        }
    )


def _select_character(rng: np.random.Generator) -> Dust2CharacterType:
    return "cs2_agent" if float(rng.random()) < 0.78 else "ct_vanguard"


def _cosine_lr(step: int, total: int, peak: float, warmup: int = 12) -> float:
    if step < warmup:
        return peak * float(step + 1) / float(max(warmup, 1))

    frac = float(step - warmup) / float(max(total - warmup, 1))

    return peak * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * frac)))


def train_dust2_tshirt_patch(
    cfg: TrainConfig,
    output_dir: Path,
    settings: ForgeSettings,
    calibration: CameraCalibrationProfile | None = None,
    assets_dir: Path = DEFAULT_ASSETS_DIR,
    characters: tuple[Dust2CharacterType, ...] = ("cs2_agent", "ct_vanguard"),
    log_every: int = 15,
) -> dict[str, object]:
    """Train a differentiable 3D T-shirt patch directly inside Mitsuba 3 Dust II."""
    output_dir.mkdir(parents=True, exist_ok=True)
    device = settings.device
    torch.manual_seed(cfg.seed)
    np_rng = np.random.default_rng(cfg.seed)
    torch_rng = torch.Generator(device="cpu").manual_seed(cfg.seed)

    ensemble = YOLOEnsemble(cfg.models, weights_dir=settings.weights_dir, device=device)
    sim = Dust2WorldSimulator(cfg.sim3d, device=device, assets_dir=assets_dir)

    init = init_patch(cfg.patch_resolution, cfg.init_mode, cfg.seed, torch.device(device))
    pyramid = PatchParameterization(init, param_style="pyramid")
    ema = pyramid.render().detach().clone()
    optimizer = torch.optim.Adam(pyramid.parameters(), lr=cfg.lr)

    history: list[dict[str, float]] = []
    started = time.perf_counter()

    for step in range(cfg.steps):
        progress = step / max(cfg.steps - 1, 1)
        lr = _cosine_lr(step, cfg.steps, cfg.lr)
        for group in optimizer.param_groups:
            group["lr"] = lr

        optimizer.zero_grad(set_to_none=True)
        attack_accum = 0.0
        max_conf_accum = 0.0

        for view_idx in range(cfg.batch_size):
            patch = pyramid.render()
            callout = DUST2_WORLD_SCENES[
                (step * cfg.batch_size + view_idx) % len(DUST2_WORLD_SCENES)
            ]
            sample = _sample_dust2_scene(cfg, np_rng, progress, callout=callout)
            char_id: Dust2CharacterType = (
                characters[0] if len(characters) == 1 else _select_character(np_rng)
            )
            frame, char_box, patch_box = sim.render_character_world(
                patch,
                sample,
                character_id=char_id,
                img_size=cfg.img_size,
                calibration=calibration,
                rng=torch_rng,
                spp=cfg.sim3d.spp_train,
                deterministic_isp=False,
                device=device,
            )

            view_losses: list[torch.Tensor] = []
            for model in ensemble.models:
                boxes, probs = model.forward_raw(frame)
                if cfg.mode == "fni":
                    loss_m = compute_fni_loss(
                        boxes,
                        probs,
                        cfg.target_class_id,
                        [[char_box]],
                        margin=cfg.losses.fni_margin,
                        decoy_class_id=cfg.decoy_class_id,
                        decoy_weight=cfg.decoy_weight,
                        patch_boxes_per_img=[patch_box],
                    )
                else:
                    loss_m = compute_fpi_loss(
                        boxes,
                        probs,
                        cfg.target_class_id,
                        [patch_box],
                        iou_weight=cfg.losses.fpi_iou_weight,
                    )
                view_losses.append(loss_m)
                max_conf_accum += float(probs[0, :, cfg.target_class_id].detach().max().item())

            view_attack = torch.stack(view_losses).mean() * (
                cfg.losses.attack_weight / float(cfg.batch_size)
            )
            view_attack.backward()
            attack_accum += float(view_attack.detach().item())

        # Regularization step on the same patch parameters
        patch_reg = pyramid.render()
        tv = compute_tv_loss(patch_reg)
        nps = compute_nps_loss(patch_reg)
        gamut = (
            compute_epson_gamut_loss(patch_reg)
            if cfg.sim3d.printer.profile == "epson_enhanced_matte"
            else torch.zeros((), device=device)
        )
        reg_loss = (
            cfg.losses.tv_weight * tv
            + cfg.losses.nps_weight * nps
            + cfg.phys3d.gamut_loss_weight * gamut
        )
        reg_loss.backward()
        torch.nn.utils.clip_grad_norm_(pyramid.parameters(), max_norm=2.0)
        optimizer.step()
        with torch.no_grad():
            ema.mul_(cfg.ema_decay).add_(pyramid.render().detach(), alpha=1.0 - cfg.ema_decay)

        if step % max(log_every, 1) == 0 or step == cfg.steps - 1:
            mean_peak = max_conf_accum / float(cfg.batch_size * len(ensemble.models))
            record = {
                "step": float(step),
                "attack_loss": round(attack_accum, 4),
                "tv_loss": round(float(tv.detach().item()), 4),
                "nps_loss": round(float(nps.detach().item()), 4),
                "gamut_loss": round(float(gamut.detach().item()), 4),
                "mean_peak_conf": round(mean_peak, 4),
                "elapsed_s": round(time.perf_counter() - started, 1),
            }
            history.append(record)
            print(
                f"[dust2 {cfg.name}] step {step:3d}/{cfg.steps} | "
                f"atk={record['attack_loss']:.3f} peak={mean_peak:.3f} "
                f"tv={record['tv_loss']:.3f} nps={record['nps_loss']:.3f} "
                f"t={record['elapsed_s']:.0f}s",
                flush=True,
            )

    final_patch = ema.detach().clamp(0.0, 1.0)
    raw_path = output_dir / "patch_raw.png"
    print_path = output_dir / "patch_print_ready.png"
    soft_path = output_dir / "patch_epson_softproof.png"
    save_patch_pngs(final_patch, raw_path, print_path, cfg.sim3d.printer)
    patch_to_image(epson_soft_proof_srgb(final_patch)).save(soft_path)
    (output_dir / "train_config.json").write_text(cfg.model_dump_json(indent=2), encoding="utf-8")

    summary: dict[str, object] = {
        "name": cfg.name,
        "mode": cfg.mode,
        "steps": cfg.steps,
        "batch_size": cfg.batch_size,
        "elapsed_s": round(time.perf_counter() - started, 1),
        "raw_path": str(raw_path),
        "print_ready_path": str(print_path),
        "soft_proof_path": str(soft_path),
        "final_tv": round(float(compute_tv_loss(final_patch).item()), 4),
        "final_nps": round(float(compute_nps_loss(final_patch).item()), 4),
        "history": history,
    }
    (output_dir / "train_metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    return summary
