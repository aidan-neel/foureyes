"""Tests for the patch pyramid, the EoT curriculum, EMA export, and misclassify training."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
from PIL import Image
from pydantic import TypeAdapter

from yolo_patch_forge.attacks import (
    PatchParameterization,
    PatchTrainer,
    TrainStepMetrics,
    curriculum_progress,
    curriculum_sim3d,
    init_patch,
    load_patch_tensor,
)
from yolo_patch_forge.config import ForgeSettings, Sim3DConfig, TrainConfig
from yolo_patch_forge.data.datasets import SceneSampleImage

CPU = torch.device("cpu")
IMG_SIZE = 320
GRID = 4


@pytest.mark.parametrize(
    ("resolution", "sizes"), [(256, (16, 32, 64, 128, 256)), (64, (16, 32, 64))]
)
def test_pyramid_starts_at_init_patch_with_expected_levels(
    resolution: int, sizes: tuple[int, ...]
) -> None:
    initial = init_patch(resolution, "spectral_noise", 3, CPU)

    param = PatchParameterization(initial, "pyramid")
    rendered = param.render()

    assert param.level_sizes == sizes
    assert rendered.shape == (1, 3, resolution, resolution)
    assert torch.allclose(rendered, initial, atol=1e-4)


def test_pyramid_output_stays_in_train_range_for_extreme_logits() -> None:
    param = PatchParameterization(init_patch(64, "uniform", 1, CPU), "pyramid")
    with torch.no_grad():
        for sign, level in zip((1.0, -1.0, 1.0), param.levels, strict=True):
            level.fill_(sign * 1e3)

    rendered = param.render()

    assert rendered.min().item() >= 0.02
    assert rendered.max().item() <= 0.98


def test_pyramid_sends_gradient_to_every_level() -> None:
    param = PatchParameterization(init_patch(128, "spectral_noise", 2, CPU), "pyramid")

    param.render()[..., :8, :8].mean().backward()

    for level in param.levels:
        assert level.grad is not None
        assert level.grad.abs().sum().item() > 0.0


def test_raw_render_is_the_parameter_and_clamp_projects_into_range() -> None:
    param = PatchParameterization(init_patch(32, "gray", 0, CPU), "raw")
    raw = param.render()
    with torch.no_grad():
        raw[0, 0, 0, 0] = 2.0
        raw[0, 1, 0, 0] = -1.0

    param.clamp_if_raw()

    assert list(param.parameters()) == [raw]
    assert raw.max().item() == pytest.approx(0.98)
    assert raw.min().item() == pytest.approx(0.02)


@pytest.mark.parametrize(("step", "progress"), [(1, 0.0), (23, 22 / 45), (46, 1.0), (100, 1.0)])
def test_curriculum_progress_ramps_over_first_45_percent(step: int, progress: float) -> None:
    assert curriculum_progress(step, 100) == pytest.approx(progress)


def test_curriculum_progress_handles_single_step_runs() -> None:
    assert curriculum_progress(1, 1) == 0.0


def test_curriculum_eases_hardening_early_without_mutating_source() -> None:
    sim = Sim3DConfig()
    before = sim.model_dump()

    easy = curriculum_sim3d(sim, 0.0)
    full = curriculum_sim3d(sim, 1.0)

    assert sim.model_dump() == before
    assert full.model_dump() == before
    assert easy.camera.azimuth_deg_range == pytest.approx((-42.0 * 0.35, 42.0 * 0.35))
    assert easy.camera.roll_deg_range == pytest.approx((-15.0 * 0.35, 15.0 * 0.35))
    assert easy.material.fold_amplitude_m == pytest.approx(0.025 * 0.30)
    assert easy.lighting.occluder_shadow_prob == 0.0
    assert easy.isp.defocus_sigma_range == pytest.approx((0.0, 1.35 * 0.25))
    assert easy.isp.jpeg_prob == pytest.approx(0.45 * 0.25)
    assert easy.camera.distance_m_range == sim.camera.distance_m_range


class _GridDetector:
    """Toy detector: each grid cell is an anchor whose class-c score is its channel-c mean."""

    def __init__(self) -> None:
        cell = IMG_SIZE / GRID
        anchors = [
            (col * cell, row * cell, (col + 1) * cell, (row + 1) * cell)
            for row in range(GRID)
            for col in range(GRID)
        ]
        self.boxes = torch.tensor([anchors])

    def forward_all(self, images: torch.Tensor) -> list[tuple[torch.Tensor, torch.Tensor]]:
        pooled = torch.nn.functional.adaptive_avg_pool2d(images, GRID)
        probs = torch.sigmoid(8.0 * (pooled - 0.5)).flatten(2).transpose(1, 2)

        return [(self.boxes, probs)]


class _OneSceneDataset:
    def __init__(self, image_path: Path) -> None:
        self.scene = SceneSampleImage(
            image_path=image_path,
            image_id="scene",
            target_boxes=[(0.15, 0.15, 0.85, 0.85)],
            split="train",
        )

    def load_fni_samples(self, class_id: int, split: str) -> list[SceneSampleImage]:
        return [self.scene]


def _train(tmp_path: Path, name: str, **overrides: object) -> tuple[torch.Tensor, list[float]]:
    image_path = tmp_path / "scene.png"
    Image.new("RGB", (96, 96), (230, 40, 40)).save(image_path)
    cfg = TrainConfig.model_validate(
        {
            "name": name,
            "mode": "misclassify",
            "target_class_id": 0,
            "decoy_class_id": 2,
            "decoy_weight": 1.0,
            "backend": "2d_eot",
            "patch_resolution": 64,
            "img_size": IMG_SIZE,
            "steps": 16,
            "batch_size": 2,
            "lr": 0.2,
            "lr_min": 0.02,
            "param_style": "pyramid",
            "curriculum": True,
            "output_dir": tmp_path / name,
        }
        | overrides
    )
    settings = ForgeSettings(device="cpu", weights_dir=tmp_path)
    trainer = PatchTrainer(cfg, settings)

    result = trainer.train(
        dataset=_OneSceneDataset(image_path),  # ty: ignore[invalid-argument-type]
        ensemble=_GridDetector(),  # ty: ignore[invalid-argument-type]
    )
    steps = TypeAdapter(list[TrainStepMetrics]).validate_json(result.history_path.read_bytes())

    return load_patch_tensor(result.patch_raw_path), [step.attack_loss for step in steps]


def test_misclassify_training_lowers_attack_loss_on_cpu(tmp_path: Path) -> None:
    _, history = _train(tmp_path, "plain")

    assert sum(history[-4:]) < sum(history[:4])


def test_ema_changes_only_the_exported_patch(tmp_path: Path) -> None:
    plain_patch, plain_history = _train(tmp_path, "plain")
    ema_patch, ema_history = _train(tmp_path, "ema", ema_decay=0.9)

    assert ema_history == plain_history
    assert not torch.allclose(ema_patch, plain_patch, atol=2.0 / 255.0)


def test_misclassify_without_decoy_is_rejected(tmp_path: Path) -> None:
    cfg = TrainConfig(name="bad", mode="misclassify", output_dir=tmp_path)

    with pytest.raises(ValueError, match="decoy_class_id"):
        PatchTrainer(cfg, ForgeSettings(device="cpu"))
