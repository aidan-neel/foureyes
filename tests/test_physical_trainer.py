"""Tests for the background pool, the Epson matte presets, and physical 3D EoT training."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image
from pydantic import TypeAdapter

from yolo_patch_forge.attacks import (
    ALL_PRESET_NAMES,
    PHYSICAL_MATTE_PRESETS,
    PRESET_NAMES,
    BackgroundPool,
    PatchTrainer,
    TrainStepMetrics,
    build_preset_config,
    load_patch_tensor,
)
from yolo_patch_forge.config import ForgeSettings, Phys3DEoTConfig, TrainConfig
from yolo_patch_forge.data.datasets import SceneSampleImage

CPU = torch.device("cpu")
IMG_SIZE = 320
GRID = 20


def _scene(tmp_path: Path, name: str, boxes: list[tuple[float, float, float, float]]):
    path = tmp_path / f"{name}.png"
    Image.new("RGB", (64, 32), (60, 120, 180)).save(path)

    return SceneSampleImage(image_path=path, image_id=name, target_boxes=boxes, split="train")


def test_pool_caches_scenes_and_procedural_backdrops_up_to_the_limit(tmp_path: Path) -> None:
    scenes = [_scene(tmp_path, f"s{index}", []) for index in range(6)]

    pool = BackgroundPool(scenes, img_size=IMG_SIZE, max_cached=7, procedural=3, seed=1)

    assert len(pool) == 7
    assert pool.images.dtype == torch.uint8
    assert pool.images.shape == (7, 3, IMG_SIZE, IMG_SIZE)
    assert pool.images[4:].float().std(dim=(1, 2, 3)).min().item() > 1.0


def test_pool_samples_from_memory_after_the_files_are_gone(tmp_path: Path) -> None:
    scene = _scene(tmp_path, "only", [])
    pool = BackgroundPool([scene], img_size=IMG_SIZE)
    scene.image_path.unlink()

    batch, targets = pool.sample(3, CPU, np.random.default_rng(0))

    assert batch.shape == (3, 3, IMG_SIZE, IMG_SIZE)
    assert batch.dtype == torch.float32
    assert batch[0, :, IMG_SIZE // 2, IMG_SIZE // 2].tolist() == pytest.approx(
        [60 / 255, 120 / 255, 180 / 255]
    )
    assert targets is None


def test_pool_returns_letterboxed_target_boxes_and_mirrors_them_with_the_image(
    tmp_path: Path,
) -> None:
    pool = BackgroundPool([_scene(tmp_path, "car", [(0.0, 0.0, 0.25, 1.0)])], img_size=IMG_SIZE)
    pool.images[..., : IMG_SIZE // 4] = 255

    batch, targets = pool.sample(16, CPU, np.random.default_rng(0), hflip=True)

    assert targets is not None
    assert set(targets) == {(0.0, 80.0, 80.0, 240.0), (240.0, 80.0, 320.0, 240.0)}
    for image, box in zip(batch, targets, strict=True):
        assert image[0, 160, int(box[0]) + 5].item() == 1.0


def test_pool_without_any_background_is_rejected() -> None:
    with pytest.raises(ValueError, match="at least one scene"):
        BackgroundPool([])


@pytest.mark.parametrize("preset_name", PHYSICAL_MATTE_PRESETS)
def test_matte_preset_prints_on_letter_paper_and_trains_the_four_model_ensemble(
    preset_name: str, tmp_path: Path
) -> None:
    cfg = build_preset_config(preset_name, output_root=tmp_path)
    printer = cfg.sim3d.printer

    assert cfg.backend == "phys3d_eot"
    assert cfg.name == f"{preset_name}_phys3d_eot"
    assert printer.profile == "epson_enhanced_matte"
    assert (printer.physical_width_cm, printer.physical_height_cm) == (21.0, 21.0)
    assert (printer.print_dpi, printer.black_floor, printer.white_ceil) == (300, 0.16, 0.94)
    assert cfg.models == ["yolov8n.pt", "yolo11n.pt", "yolov8s.pt", "yolo11s.pt"]
    assert (cfg.batch_size, cfg.steps, cfg.lr, cfg.lr_min) == (12, 1200, 0.14, 0.008)
    assert (cfg.param_style, cfg.curriculum, cfg.ema_decay) == ("pyramid", True, 0.99)
    assert (cfg.losses.tv_weight, cfg.losses.print_fidelity_weight) == (0.22, 0.10)


def test_all_preset_names_extends_the_reference_presets_without_changing_them() -> None:
    assert PRESET_NAMES == ("person_fni", "car_fni", "person_fpi", "stop_sign_fpi")
    assert (*PRESET_NAMES, *PHYSICAL_MATTE_PRESETS) == ALL_PRESET_NAMES
    assert build_preset_config("person_fpi").backend == "3d_world"
    assert build_preset_config("person_fpi").sim3d.printer.profile == "generic"


@pytest.mark.parametrize("backend", ["3d_world", "2d_eot"])
def test_matte_preset_respects_an_explicit_backend(backend: str) -> None:
    cfg = build_preset_config("car_fni_matte", backend=backend)  # ty: ignore[invalid-argument-type]

    assert cfg.backend == backend


class _GridDetector:
    """Toy detector: each grid cell is an anchor whose class-c score is its channel-c mean."""

    def __init__(self) -> None:
        cell = IMG_SIZE / GRID
        anchors = [
            (col * cell, row * cell, (col + 1) * cell, (row + 1) * cell)
            for row in range(GRID)
            for col in range(GRID)
        ]
        self.boxes = torch.tensor(anchors)
        self.batch_sizes: list[int] = []

    def forward_raw(self, images: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        self.batch_sizes.append(images.shape[0])
        pooled = torch.nn.functional.adaptive_avg_pool2d(images, GRID)
        probs = torch.sigmoid(8.0 * (pooled - 0.5)).flatten(2).transpose(1, 2)

        return self.boxes.expand(images.shape[0], -1, -1), probs


class _ToyEnsemble:
    def __init__(self) -> None:
        self.models = [_GridDetector(), _GridDetector()]


class _TinyDataset:
    def __init__(self, tmp_path: Path) -> None:
        self.scene = _scene(tmp_path, "scene", [(0.15, 0.15, 0.85, 0.85)])

    def load_fni_samples(self, class_id: int, split: str) -> list[SceneSampleImage]:
        return [self.scene]

    def load_fpi_backgrounds(self, class_id: int, split: str) -> list[SceneSampleImage]:
        return [self.scene.model_copy(update={"target_boxes": []})]


def _steady_views() -> Phys3DEoTConfig:
    # One fixed pose and camera, so three steps can only differ through the patch and placement.
    fixed = dict.fromkeys(
        ("yaw_deg_range", "pitch_deg_range", "roll_deg_range", "bend_amplitude_range"),
        (0.0, 0.0),
    )
    off = dict.fromkeys(
        (
            "paper_border_prob",
            "partial_cutoff_prob",
            "occlusion_prob",
            "mixed_lighting_prob",
            "shadow_band_prob",
            "specular_glare_prob",
            "motion_blur_prob",
            "jpeg_prob",
            "wb_cast_strength",
        ),
        0.0,
    )
    still = dict.fromkeys(
        (
            "lens_k1_range",
            "chromatic_aberration_px_range",
            "veiling_flare_range",
            "defocus_sigma_range",
            "exposure_ev_range",
        ),
        (0.0, 0.0),
    )

    return Phys3DEoTConfig.model_validate(
        fixed | off | still | {"scale_range": (0.6, 0.6), "fov_deg_range": (55.0, 55.0)}
    )


@pytest.mark.parametrize("mode", ["fpi", "fni", "misclassify"])
def test_three_physical_steps_lower_the_loss_and_write_the_print_artifacts(
    mode: str, tmp_path: Path
) -> None:
    preset = "person_fpi_matte" if mode == "fpi" else "car_fni_matte"
    cfg = TrainConfig.model_validate(
        build_preset_config(preset, steps=3, output_root=tmp_path).model_dump()
        | {
            "mode": mode,
            "target_class_id": 0,
            "decoy_class_id": 2 if mode == "misclassify" else None,
            "decoy_weight": 1.0 if mode == "misclassify" else 0.0,
            "patch_resolution": 64,
            "img_size": IMG_SIZE,
            "batch_size": 4,
            "curriculum": False,
            "ema_decay": 0.0,
            "save_every": 2,
            "phys3d": _steady_views(),
        }
    )
    ensemble = _ToyEnsemble()
    trainer = PatchTrainer(cfg, ForgeSettings(device="cpu", weights_dir=tmp_path))

    result = trainer.train(
        dataset=_TinyDataset(tmp_path),  # ty: ignore[invalid-argument-type]
        ensemble=ensemble,  # ty: ignore[invalid-argument-type]
    )
    history = TypeAdapter(list[TrainStepMetrics]).validate_json(result.history_path.read_bytes())

    assert result.backend == "phys3d_eot"
    assert history[-1].attack_loss < history[0].attack_loss
    assert [detector.batch_sizes for detector in ensemble.models] == [[4, 4, 4]] * 2
    assert result.config_path.is_file()
    assert (cfg.output_dir / "checkpoints" / "patch_step_00002.png").is_file()
    assert load_patch_tensor(result.patch_raw_path).shape == (1, 3, 64, 64)
    with Image.open(result.patch_print_path) as printed:
        assert printed.size == (2480, 2480)
        assert printed.info["dpi"] == pytest.approx((300, 300), abs=0.1)
    proof = load_patch_tensor(cfg.output_dir / "patch_epson_softproof.png")
    assert proof.shape == (1, 3, 64, 64)
    assert not torch.allclose(proof, load_patch_tensor(result.patch_raw_path), atol=2 / 255)
