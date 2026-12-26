"""Hybrid 2D Photoreal + 3D Mitsuba OptiX G-Buffer trainer for FPI v6 prototype suite.

Strictly keeps `yolo11m.pt`, `yolo11x.pt`, and `fpi_test` held out from training and selection.
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Literal

import numpy as np
import torch

from yolo_patch_forge.attacks.patch_io import (
    patch_to_image,
    save_patch_pngs,
    save_tiled_letter_pdf,
)
from yolo_patch_forge.attacks.pyramid import PatchParameterization, init_patch
from yolo_patch_forge.config import ForgeSettings, PrinterConfig
from yolo_patch_forge.models.yolo_adapter import YOLOEnsemble
from yolo_patch_forge.photoreal.batch_ops import composite_batch
from yolo_patch_forge.photoreal.coco_photos import (
    PreparedFpiPhoto,
    build_or_load_splits,
    prepare_fpi_photo,
)
from yolo_patch_forge.photoreal.config import (
    CompositeConfig,
    EotConfig,
    PhotoSplitConfig,
)
from yolo_patch_forge.photoreal.drape_render import BakedDrape, load_drape_bank
from yolo_patch_forge.photoreal.fpi_v6_objectives import compute_fpi_v6_loss
from yolo_patch_forge.photoreal.fpi_v6_presets import (
    PRESETS,
    TRAIN_MODELS,
    FpiV6Preset,
    apply_dark_space_eot,
    compute_reg_loss,
    load_gbuffer_bank,
    validation_stress_score,
)
from yolo_patch_forge.photoreal.objectives import epson_paper_white_ref
from yolo_patch_forge.photoreal.surrogate_shake import SurrogateShakeHooks
from yolo_patch_forge.photoreal.train_schedule import cosine_lr, sample_photo_indices
from yolo_patch_forge.photoreal.train_transforms import resize_batch_for_yolo
from yolo_patch_forge.sim3d.dust2_gbuffer import (
    Dust2GBufferEoT,
    Dust2GBufferView,
    composite_gbuffer_batch_masked,
)
from yolo_patch_forge.sim3d.epson_matte import epson_soft_proof_srgb


def _step_ensemble(
    ensemble: YOLOEnsemble,
    frames: torch.Tensor,
    masks: torch.Tensor,
    preset: FpiV6Preset,
    grid_now: int,
    step: int,
    model_ema: np.ndarray,
    shake: SurrogateShakeHooks,
) -> tuple[torch.Tensor, float, dict[str, float], np.ndarray]:
    n_models = len(ensemble.models)
    core = min(6, n_models)
    active = list(range(core))
    if n_models > core:
        active.append(core + (step % (n_models - core)))

    frames_det = frames.detach().requires_grad_(True)
    total_grad = torch.zeros_like(frames_det)
    peaks: dict[str, float] = {}
    img_fails = np.zeros((frames.shape[0],), dtype=np.float64)
    raw_weights = np.array([1.0 + 0.5 * model_ema[i] for i in active], dtype=np.float64)
    raw_weights /= raw_weights.sum()
    attack_total = 0.0

    for w_m, m_idx in zip(raw_weights, active, strict=True):
        model = ensemble.models[m_idx]
        with shake.active(m_idx), torch.autocast("cuda", dtype=torch.bfloat16):
            boxes, probs = model.forward_raw(frames_det)
        loss_m, fail_m = compute_fpi_v6_loss(
            probs.float(),
            boxes.float(),
            masks,
            0,
            mode=preset.mode,
            grid_size=grid_now,
            attack_size_power=preset.attack_size_power,
        )
        grad_m = torch.autograd.grad(loss_m, frames_det, retain_graph=False)[0]
        gnorm = grad_m.flatten(1).norm(dim=1).mean().clamp_min(1e-6)
        total_grad = total_grad + float(w_m) * (grad_m / gnorm)
        mean_f = float(fail_m.mean().item())
        model_ema[m_idx] = 0.85 * model_ema[m_idx] + 0.15 * mean_f
        peaks[TRAIN_MODELS[m_idx].removesuffix(".pt")] = round(1.0 - mean_f, 4)
        img_fails += float(w_m) * fail_m.detach().cpu().numpy()
        attack_total += float(w_m) * float(loss_m.detach().item())

    return total_grad, attack_total, peaks, img_fails


def _run_stage(
    stage: str,
    start_patch: torch.Tensor,
    style: Literal["ms_pixel", "raw"],
    steps: int,
    lr: float,
    *,
    preset: FpiV6Preset,
    ensemble: YOLOEnsemble,
    shake: SurrogateShakeHooks,
    train_photos: list[PreparedFpiPhoto],
    val_photos: list[PreparedFpiPhoto],
    drapes: list[BakedDrape],
    gb_train: list[Dust2GBufferView],
    gb_val: list[Dust2GBufferView],
    printer: PrinterConfig,
    paper_white: torch.Tensor,
    np_rng: np.random.Generator,
    torch_rng: torch.Generator,
    started: float,
    history: list[dict[str, object]],
) -> tuple[torch.Tensor, float]:
    device = start_patch.device
    param = PatchParameterization(
        start_patch, param_style=style, coarse_sizes=(4, 8, 16, 32, 64, 128)
    ).to(device)
    opt = torch.optim.AdamW(param.parameters(), lr=lr, betas=(0.5, 0.999), weight_decay=0.0)
    ema = param.render().detach().clone()
    best_patch, best_val = ema.clone(), float("inf")
    photo_ema = np.full((len(train_photos),), 0.5, dtype=np.float64)
    gb_ema = np.full((max(len(gb_train), 1),), 0.5, dtype=np.float64)
    model_ema = np.full((len(ensemble.models),), 0.35, dtype=np.float64)
    multi_res = (512, 576, 640, 704)
    eot_2d = EotConfig(
        blur_eot_prob=0.72,
        blur_eot_max_sigma=preset.blur_max_sigma,
        blur_eot_max_motion_len=preset.blur_max_motion,
        discolor_eot_prob=0.58,
        shadow_eot_prob=preset.shadow_prob,
        patch_cutout_prob=preset.cutout_prob,
        clean_anchor_frac=0.30,
    )
    eot_3d = Dust2GBufferEoT(
        uv_shift_max=0.015,
        uv_scale_jitter=0.04,
        irrad_gain_range=(0.68, 1.35),
        bg_gain_range=(0.75, 1.25),
        color_gain_jitter=0.10,
        hflip_prob=0.5,
        scale_crop_range=(0.82, 1.0),
        scale_out_range=(0.55, 1.0),
        far_blur_sigma_max=1.8,
        sensor_noise_std=0.012,
    )
    comp_cfg = CompositeConfig(
        deterministic=False,
        media="paper",
        fpi_mode="poster_wall",
        fpi_physical_side_cm=preset.physical_side_cm,
        fpi_size_range_cm=preset.size_range_cm,
        jpeg_prob=0.50,
        exposure_jitter_range=(0.64, 1.40),
        color_jitter=0.15,
        hflip_prob=0.5,
        poster_bow_cm=2.4,
        poster_tilt_deg=12.0,
    )

    for step in range(steps):
        step_lr = cosine_lr(step, steps, lr, min(25, max(steps // 10, 1)), 0.04)
        for group in opt.param_groups:
            group["lr"] = step_lr
        opt.zero_grad(set_to_none=True)
        patch_now = param.render()
        patch_in = patch_now + (torch.randn_like(patch_now) * 0.014 if step > 10 else 0.0)
        patch_in = patch_in + (patch_in.clamp(0.0, 1.0) - patch_in).detach()

        grid_now = (
            2
            if (preset.mode == "crowd_swarm" and stage != "raw_refine" and step < steps // 5)
            else preset.grid_size
        )
        use_3d = bool(gb_train) and float(np_rng.random()) < preset.gbuffer_prob
        if use_3d:
            w_gb = np.power(np.clip(gb_ema, 0.0, 1.0) + 0.05, 2.0)
            w_gb /= w_gb.sum()
            pick_n = min(preset.batch_size, len(gb_train))
            g_idx = np_rng.choice(len(gb_train), size=pick_n, replace=False, p=w_gb)
            lb = torch.stack([gb_train[int(i)].l_black for i in g_idx]).to(device)
            ei = torch.stack([gb_train[int(i)].e_irrad for i in g_idx]).to(device)
            ug = torch.stack([gb_train[int(i)].uv_grid for i in g_idx]).to(device)
            mk_list = [gb_train[int(i)].mask for i in g_idx if gb_train[int(i)].mask is not None]
            mk = torch.stack(mk_list).to(device)
            frames, masks = composite_gbuffer_batch_masked(
                patch_in, lb, ei, ug, mk, printer, eot_3d, torch_rng
            )
            assert masks is not None
            p_idx = None
        else:
            p_idx = sample_photo_indices(
                len(train_photos), preset.batch_size, np_rng, photo_ema, 0.45
            )
            photos = [train_photos[i] for i in p_idx]
            d_sub = [drapes[int(np_rng.integers(len(drapes)))] for _ in p_idx]
            batch = composite_batch(
                patch_in,
                photos,
                d_sub,
                printer,
                comp_cfg,
                torch_rng,
                "fpi",
                zoom_min=preset.distance_zoom_min,
                zoom_prob=preset.distance_zoom_prob,
                eot=eot_2d,
                zoom_antialias=bool(step % 2 == 0),
            )
            if step > 25:
                sz = int(multi_res[int(np_rng.integers(len(multi_res)))])
                if sz != batch.frames.shape[-1]:
                    batch = resize_batch_for_yolo(batch, sz)
            frames, masks = batch.frames, batch.masks
            g_idx = None

        if preset.dark_prob > 0.0 and float(np_rng.random()) < preset.dark_prob:
            frames = apply_dark_space_eot(frames.float(), deterministic=False)

        grad, atk, peaks, img_fails = _step_ensemble(
            ensemble, frames, masks, preset, grid_now, step, model_ema, shake
        )
        reg, tv_v, nps_v, gam_v, ink_v = compute_reg_loss(patch_now, preset, printer, paper_white)
        torch.autograd.backward((frames, reg), (grad, None))
        torch.nn.utils.clip_grad_norm_(param.parameters(), max_norm=2.5)
        opt.step()
        param.clamp_if_raw()

        if p_idx is not None:
            for pi, fval in zip(p_idx, img_fails, strict=True):
                photo_ema[pi] = 0.70 * photo_ema[pi] + 0.30 * float(fval)
        elif g_idx is not None:
            for gi, fval in zip(g_idx, img_fails, strict=True):
                gb_ema[int(gi)] = 0.70 * gb_ema[int(gi)] + 0.30 * float(fval)

        with torch.no_grad():
            cur = param.render().detach()
            if step <= max(steps // 10, 1):
                ema.copy_(cur)
            else:
                ema.mul_(0.985).add_(cur, alpha=0.015)

        if step % 100 == 0 or step == steps - 1:
            val_fail = validation_stress_score(
                ema, val_photos, drapes, gb_val, ensemble, printer, preset
            )
            if val_fail < best_val:
                best_val = val_fail
                best_patch = ema.clone()
            rec: dict[str, object] = {
                "stage": stage,
                "step": step,
                "lr": round(step_lr, 6),
                "attack": round(atk, 4),
                "val_stress_fail": round(val_fail, 5),
                "best_val_fail": round(best_val, 5),
                "peaks": peaks,
                "tv": round(tv_v, 5),
                "nps": round(nps_v, 5),
                "gamut": round(gam_v, 5),
                "ink_cmyk": round(ink_v, 5),
                "elapsed_s": round(time.perf_counter() - started, 1),
            }
            history.append(rec)
            print(
                f"[{preset.run_name} {stage}] {step:4d}/{steps} | val_fail={val_fail:.4f} "
                f"(best={best_val:.4f}) | tv={tv_v:.4f} ink={ink_v:.3f} | {peaks}",
                flush=True,
            )
    return best_patch, best_val


def run_preset(preset: FpiV6Preset, bank_dir: Path, split_path: Path, out_root: Path) -> Path:
    started = time.perf_counter()
    device = torch.device("cuda")
    settings = ForgeSettings()
    printer = PrinterConfig(profile="epson_enhanced_matte")
    paper_white = epson_paper_white_ref(printer, device)

    split_cfg = PhotoSplitConfig(split_path=split_path)
    manifest = build_or_load_splits(split_cfg, rebuild=False)
    train_photos = [prepare_fpi_photo(r, split_cfg.coco_dir, 640) for r in manifest.fpi_train]
    val_photos = [prepare_fpi_photo(r, split_cfg.coco_dir, 640) for r in manifest.fpi_val]
    drape_kinds = {"hanging_pins_2", "hanging_pins_3", "rail_drape", "table_edge"}
    drapes = load_drape_bank(Path("runs/photoreal/drapes"), drape_kinds)
    gb_all = load_gbuffer_bank(bank_dir)
    gb_train = gb_all[:-15] if len(gb_all) > 20 else gb_all
    gb_val = gb_all[-15:] if len(gb_all) > 20 else []
    print(
        f"[{preset.run_name}] train_photos={len(train_photos)} val_photos={len(val_photos)} "
        f"gb_train={len(gb_train)} gb_val={len(gb_val)}",
        flush=True,
    )

    ensemble = YOLOEnsemble(list(TRAIN_MODELS), weights_dir=settings.weights_dir, device="cuda")
    shake = SurrogateShakeHooks(ensemble, 0.06)
    np_rng = np.random.default_rng(preset.seed)
    torch_rng = torch.Generator(device="cpu").manual_seed(preset.seed)
    if preset.init_mode == "white_noise":
        init = 0.72 + 0.23 * init_patch(256, "spectral_noise", preset.seed, device)
    else:
        init = init_patch(256, preset.init_mode, preset.seed, device)
    history: list[dict[str, object]] = []

    stage_kw = {
        "preset": preset,
        "ensemble": ensemble,
        "shake": shake,
        "train_photos": train_photos,
        "val_photos": val_photos,
        "drapes": drapes,
        "gb_train": gb_train,
        "gb_val": gb_val,
        "printer": printer,
        "paper_white": paper_white,
        "np_rng": np_rng,
        "torch_rng": torch_rng,
        "started": started,
        "history": history,
    }
    ms_patch, ms_val = _run_stage("ms_pixel", init, "ms_pixel", preset.steps, preset.lr, **stage_kw)
    final_patch = ms_patch
    if preset.raw_refine_steps > 0:
        ref_patch, ref_val = _run_stage(
            "raw_refine", ms_patch, "raw", preset.raw_refine_steps, preset.raw_refine_lr, **stage_kw
        )
        if ref_val <= ms_val:
            final_patch = ref_patch
            print(
                f"[{preset.run_name}] kept raw_refine ({ref_val:.4f} <= {ms_val:.4f})",
                flush=True,
            )
        else:
            print(f"[{preset.run_name}] kept ms_pixel ({ms_val:.4f} < {ref_val:.4f})", flush=True)

    out_dir = out_root / preset.run_name
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_path = out_dir / "patch_raw.png"
    print_path = out_dir / "patch_print_ready.png"
    save_patch_pngs(final_patch, raw_path, print_path, printer)
    soft = epson_soft_proof_srgb(final_patch.detach().cpu())
    soft_path = out_dir / "patch_epson_softproof.png"
    patch_to_image(soft).save(soft_path, format="PNG")
    pdf_path = out_dir / "patch_print_sheet_letter_4x4.pdf"
    save_tiled_letter_pdf(final_patch, pdf_path, side_cm=preset.physical_side_cm)

    _, tv_f, nps_f, gam_f, ink_f = compute_reg_loss(final_patch, preset, printer, paper_white)
    meta = {
        "config": {
            **asdict(preset),
            "objective": "fpi",
            "media": "paper",
            "target_class_id": 0,
            "models": list(TRAIN_MODELS),
            "composite": {"media": "paper", "fpi_mode": "poster_wall"},
        },
        "elapsed_s": round(time.perf_counter() - started, 1),
        "raw_path": str(raw_path),
        "print_ready_path": str(print_path),
        "soft_proof_path": str(soft_path),
        "print_pdf_path": str(pdf_path),
        "final_tv": round(tv_f, 5),
        "final_nps": round(nps_f, 5),
        "final_gamut": round(gam_f, 5),
        "ink_coverage_cmyk": round(ink_f, 5),
        "history": history,
    }
    (out_dir / "train_metrics.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    shake.remove()
    del ensemble
    gc.collect()
    torch.cuda.empty_cache()
    print(f"[{preset.run_name}] DONE in {meta['elapsed_s']}s -> {raw_path}", flush=True)
    return raw_path


def main() -> int:
    parser = argparse.ArgumentParser(description="Train FPI v6 hybrid 2D+3D patch prototypes")
    parser.add_argument("--preset", choices=list(PRESETS.keys()), required=True)
    parser.add_argument("--steps", type=int, default=None, help="Override ms_pixel steps")
    parser.add_argument("--raw-refine-steps", type=int, default=None)
    parser.add_argument(
        "--gbuffer-dir", type=Path, default=Path("runs/fpi_v6_studio/gbuffer_bank_oblique_far")
    )
    parser.add_argument(
        "--split-path", type=Path, default=Path("runs/photoreal/splits_expanded_train.json")
    )
    parser.add_argument("--out-root", type=Path, default=Path("runs/photoreal"))
    args = parser.parse_args()

    preset = PRESETS[args.preset]
    if args.steps is not None or args.raw_refine_steps is not None:
        preset = FpiV6Preset(
            **{
                **asdict(preset),
                "steps": args.steps if args.steps is not None else preset.steps,
                "raw_refine_steps": (
                    args.raw_refine_steps
                    if args.raw_refine_steps is not None
                    else preset.raw_refine_steps
                ),
            }
        )
    run_preset(preset, args.gbuffer_dir, args.split_path, args.out_root)
    return 0


if __name__ == "__main__":
    sys.exit(main())
