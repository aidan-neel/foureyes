"""Unit tests for the agent-free Dust II poster FPI geometry, objective, and print export."""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import torch

from yolo_patch_forge.attacks.gbuffer_objectives import (
    compute_region_fpi_loss,
    fpi_failure_scores,
    region_weights,
)
from yolo_patch_forge.attacks.patch_io import save_tiled_letter_pdf
from yolo_patch_forge.config import PrinterConfig
from yolo_patch_forge.sim3d.dust2_callouts import DUST2_CALLOUTS
from yolo_patch_forge.sim3d.dust2_gbuffer import Dust2GBufferEoT, composite_gbuffer_batch_masked
from yolo_patch_forge.sim3d.dust2_poster import (
    FROZEN_POSTER_MOUNTS,
    POSTER_BOTTOM_M,
    POSTER_SIDE_M,
    TRAIN_POSTER_MOUNTS,
    build_poster_parts,
)
from yolo_patch_forge.sim3d.dust2_poster_gbuffer import poster_mask_from_irradiance


def _mask_left_half(size: int = 64) -> torch.Tensor:
    mask = torch.zeros((1, 1, size, size))
    mask[..., : size // 2] = 1.0
    return mask


def _boxes(centers: list[tuple[float, float]]) -> torch.Tensor:
    return torch.tensor([[[cx - 4.0, cy - 4.0, cx + 4.0, cy + 4.0] for cx, cy in centers]])


def test_region_weights_are_one_on_patch_and_zero_off_patch() -> None:
    weights = region_weights(_boxes([(10.0, 30.0), (54.0, 30.0)]), _mask_left_half())

    assert weights[0, 0].item() > 0.99
    assert weights[0, 1].item() < 0.01


def test_region_fpi_loss_ignores_off_patch_anchors_and_rewards_on_patch_target() -> None:
    boxes = _boxes([(10.0, 30.0), (54.0, 30.0)])
    mask = _mask_left_half()
    low_on = torch.tensor([[[0.1, 0.0], [0.99, 0.0]]])
    high_on = torch.tensor([[[0.9, 0.0], [0.99, 0.0]]])

    loss_low = compute_region_fpi_loss(low_on, boxes, mask, 0, topk=1)
    loss_high = compute_region_fpi_loss(high_on, boxes, mask, 0, topk=1)

    assert loss_high < loss_low
    assert fpi_failure_scores(high_on, boxes, mask, 0).item() < 0.15
    assert fpi_failure_scores(low_on, boxes, mask, 0).item() > 0.85


def test_fpi_failure_scores_are_detached_when_the_mask_carries_grad() -> None:
    boxes = _boxes([(10.0, 30.0)])
    mask = _mask_left_half().requires_grad_(True)
    probs = torch.tensor([[[0.5, 0.0]]], requires_grad=True)

    scores = fpi_failure_scores(probs, boxes, mask, 0)

    assert not scores.requires_grad
    assert scores.numpy().shape == (1,)


def test_region_fpi_loss_penalizes_rival_class_winning_the_anchor() -> None:
    boxes = _boxes([(10.0, 30.0)])
    mask = _mask_left_half()
    target_wins = torch.tensor([[[0.6, 0.1]]])
    rival_wins = torch.tensor([[[0.6, 0.9]]])

    assert compute_region_fpi_loss(rival_wins, boxes, mask, 0, topk=1) > compute_region_fpi_loss(
        target_wins, boxes, mask, 0, topk=1
    )


def test_poster_parts_stand_at_callout_with_unit_uvs_and_eval_train_mounts_disjoint() -> None:
    mount = FROZEN_POSTER_MOUNTS[0]
    sheet, frame = build_poster_parts("dust2_a_site", mount)
    spot = np.asarray(DUST2_CALLOUTS["dust2_a_site"].position)
    center = sheet.vertices.mean(axis=0)

    assert sheet.uvs is not None
    assert sheet.uvs.min() >= 0.0 and sheet.uvs.max() <= 1.0
    assert abs(center[1] - spot[1] - (POSTER_BOTTOM_M + 0.5 * POSTER_SIDE_M)) < 0.05
    assert np.ptp(sheet.vertices[:, 1]) <= POSTER_SIDE_M + 1e-3
    assert frame.vertices[:, 1].min() >= spot[1] - 0.05
    frozen = {(m.bow_m, m.tilt_back_deg, m.yaw_offset_deg) for m in FROZEN_POSTER_MOUNTS}
    train = {(m.bow_m, m.tilt_back_deg, m.yaw_offset_deg) for m in TRAIN_POSTER_MOUNTS}
    assert not frozen & train


def test_poster_mask_marks_texture_dependent_pixels_only() -> None:
    e_irrad = torch.full((3, 32, 32), 0.002)
    e_irrad[:, 8:24, 8:24] = 1.0

    mask = poster_mask_from_irradiance(e_irrad)

    assert mask.shape == (1, 32, 32)
    assert mask[0, 16, 16].item() == 1.0
    assert mask[0, 2, 2].item() == 0.0


def test_masked_composite_carries_mask_through_random_zoom() -> None:
    batch, size = 2, 64
    l_black = torch.zeros((batch, 3, size, size), dtype=torch.float16)
    e_irrad = torch.ones((batch, 3, size, size), dtype=torch.float16)
    uv_grid = torch.zeros((batch, size, size, 2), dtype=torch.float16)
    mask = _mask_left_half(size).expand(batch, -1, -1, -1)
    eot = Dust2GBufferEoT(scale_crop_range=(0.7, 0.7), scale_out_range=(1.0, 1.0))
    printer = PrinterConfig(profile="epson_enhanced_matte")

    frames, out_mask = composite_gbuffer_batch_masked(
        torch.rand((1, 3, 16, 16)),
        l_black,
        e_irrad,
        uv_grid,
        mask,
        printer,
        eot,
        torch.Generator().manual_seed(0),
    )

    assert frames.shape == (batch, 3, size, size)
    assert out_mask is not None and out_mask.shape == (batch, 1, size, size)
    assert 0.0 < out_mask.mean().item() < 1.0


def test_tiled_letter_pdf_uses_four_by_four_grid_for_24_inch_poster(tmp_path: Path) -> None:
    out = tmp_path / "poster.pdf"

    save_tiled_letter_pdf(torch.rand((1, 3, 32, 32)), out, side_cm=61.0, dpi=60)

    pages = re.findall(rb"/Type\s*/Page[^s]", out.read_bytes())
    assert len(pages) == 16
