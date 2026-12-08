"""Tests for the differentiable 2D EoT compositing baseline."""

from __future__ import annotations

import pytest
import torch

from yolo_patch_forge.sim3d.eot2d import apply_2d_eot, fit_box


def _inputs() -> tuple[torch.Tensor, torch.Tensor]:
    generator = torch.Generator().manual_seed(0)
    patch = torch.rand((1, 3, 48, 48), generator=generator)
    bg = torch.rand((1, 3, 120, 160), generator=generator)

    return patch, bg


def test_fit_box_preserves_aspect_and_stays_inside_target() -> None:
    box = fit_box((10.0, 20.0, 110.0, 60.0), 2.0, (100, 200))

    width, height = box[2] - box[0], box[3] - box[1]
    assert width / height == pytest.approx(2.0)
    assert box[0] >= 10.0 and box[2] <= 110.0
    assert box[1] >= 20.0 and box[3] <= 60.0


def test_eot_returns_bounded_frame_and_box_near_target() -> None:
    patch, bg = _inputs()
    out, box = apply_2d_eot(patch, bg, (40.0, 30.0, 100.0, 90.0), torch.Generator().manual_seed(1))

    assert out.shape == bg.shape
    assert out.min().item() >= 0.0 and out.max().item() <= 1.0
    assert 0.0 <= box[0] < box[2] <= 160.0
    assert 0.0 <= box[1] < box[3] <= 120.0
    assert abs((box[0] + box[2]) / 2.0 - 70.0) < 10.0
    assert abs((box[1] + box[3]) / 2.0 - 60.0) < 10.0


def test_eot_is_deterministic_with_seeded_generator() -> None:
    patch, bg = _inputs()
    first = apply_2d_eot(patch, bg, (40.0, 30.0, 100.0, 90.0), torch.Generator().manual_seed(2))
    second = apply_2d_eot(patch, bg, (40.0, 30.0, 100.0, 90.0), torch.Generator().manual_seed(2))

    assert torch.equal(first[0], second[0])
    assert first[1] == second[1]


def test_eot_propagates_finite_nonzero_gradients_to_patch() -> None:
    patch, bg = _inputs()
    patch.requires_grad_(True)
    out, _ = apply_2d_eot(patch, bg, (40.0, 30.0, 100.0, 90.0), torch.Generator().manual_seed(3))
    out.mean().backward()

    assert patch.grad is not None
    assert torch.isfinite(patch.grad).all()
    assert patch.grad.abs().sum().item() > 0.0


def test_eot_rejects_batched_inputs() -> None:
    patch, bg = _inputs()

    with pytest.raises(ValueError, match="batch size 1"):
        apply_2d_eot(patch.repeat(2, 1, 1, 1), bg, (40.0, 30.0, 100.0, 90.0))
