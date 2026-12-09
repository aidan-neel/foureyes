"""Tests for the training-free patch detectors."""

from __future__ import annotations

import pytest
import torch

from yolo_patch_forge.defense.detectors.baselines import BASELINES, BaselineName, peak_score


def _scene(region: torch.Tensor) -> torch.Tensor:
    image = torch.full((1, 3, 128, 128), 0.5)
    image[..., 40:88, 40:88] = region

    return image


def _noise_patch() -> torch.Tensor:
    generator = torch.Generator().manual_seed(0)

    return torch.rand((1, 3, 48, 48), generator=generator)


def _saturated_patch() -> torch.Tensor:
    patch = torch.zeros((1, 3, 48, 48))
    patch[:, 0, :, :24] = 1.0
    patch[:, 2, :, 24:] = 1.0

    return patch


@pytest.mark.parametrize("name", sorted(BASELINES))
def test_baseline_map_keeps_the_input_size(name: BaselineName) -> None:
    maps = BASELINES[name](_scene(_noise_patch()))

    assert maps.shape == (1, 1, 128, 128)


@pytest.mark.parametrize("name", ["gradient_energy", "local_entropy"])
def test_texture_baselines_score_a_noisy_patch_above_a_flat_scene(name: BaselineName) -> None:
    flat = peak_score(BASELINES[name](torch.full((1, 3, 128, 128), 0.5)))
    patched = peak_score(BASELINES[name](_scene(_noise_patch())))

    assert patched.item() > flat.item()


@pytest.mark.parametrize("name", ["gradient_energy", "local_entropy"])
def test_texture_baseline_map_peaks_inside_the_patch(name: BaselineName) -> None:
    maps = BASELINES[name](_scene(_noise_patch()))[0, 0]
    inside = maps[48:80, 48:80].mean()
    outside = maps[:24, :24].mean()

    assert inside > outside


def test_colourfulness_scores_saturated_colour_above_gray() -> None:
    gray = peak_score(BASELINES["colourfulness"](torch.full((1, 3, 128, 128), 0.5)))
    colourful = peak_score(BASELINES["colourfulness"](_scene(_saturated_patch())))

    assert gray.item() == pytest.approx(0.0, abs=1e-4)
    assert colourful.item() > 0.3
