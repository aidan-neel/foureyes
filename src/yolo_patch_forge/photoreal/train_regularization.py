"""Patch regularization terms shared by the photoreal training stages."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from yolo_patch_forge.attacks.losses import compute_nps_loss, compute_tv_loss
from yolo_patch_forge.config import PrinterConfig
from yolo_patch_forge.photoreal.config import PhotorealTrainConfig
from yolo_patch_forge.photoreal.objectives import compute_ink_budget_loss
from yolo_patch_forge.sim3d.epson_matte import compute_epson_gamut_loss
from yolo_patch_forge.sim3d.isp import apply_printer_model


def regularization_loss(
    patch: torch.Tensor,
    cfg: PhotorealTrainConfig,
    printer: PrinterConfig,
    paper_white: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, float, float]:
    tv, nps = compute_tv_loss(patch), compute_nps_loss(patch)
    gamut = compute_epson_gamut_loss(patch)
    printed = apply_printer_model(patch, printer, None, deterministic=True)
    ink_loss, ink_cmyk, ink_luma = compute_ink_budget_loss(
        printed,
        cfg.ink_budget,
        cfg.ink_budget_weight,
        metric=cfg.ink_metric,
        paper_white=paper_white,
    )
    tv_term = (
        cfg.tv_weight * F.relu(tv - cfg.tv_ceiling) + 0.02 * tv
        if cfg.tv_ceiling is not None
        else cfg.tv_weight * tv
    )
    nps_term = (
        cfg.nps_weight * F.relu(nps - cfg.nps_ceiling) + 0.01 * nps
        if cfg.nps_ceiling is not None
        else cfg.nps_weight * nps
    )
    total = tv_term + nps_term + cfg.gamut_weight * gamut + ink_loss

    return total, tv, nps, gamut, ink_cmyk, ink_luma
