"""Unit tests for Pydantic configuration models and validation rules."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from yolo_patch_forge.config import (
    CameraConfig,
    ForgeSettings,
    MaterialConfig,
    PrinterConfig,
    Sim3DConfig,
    TrainConfig,
)


def test_default_train_config_is_valid() -> None:
    cfg = TrainConfig(name="smoke", mode="fni")

    assert cfg.backend == "3d_world"
    assert cfg.models == ["yolo11n.pt"]
    assert cfg.sim3d.spp_train == 4


def test_invalid_range_raises_validation_error() -> None:
    with pytest.raises(ValidationError, match="distance_m_range"):
        CameraConfig(distance_m_range=(10.0, 2.0))


def test_printer_black_floor_must_be_below_white_ceil() -> None:
    cfg = PrinterConfig(black_floor=0.25, white_ceil=0.5)
    assert cfg.black_floor < cfg.white_ceil

    with pytest.raises(ValidationError):
        PrinterConfig(black_floor=0.6, white_ceil=0.5)


def test_material_invalid_roughness_range_rejected() -> None:
    with pytest.raises(ValidationError, match="roughness_range"):
        MaterialConfig(roughness_range=(0.9, 0.2))


def test_train_config_rejects_empty_models_and_inverted_lr() -> None:
    with pytest.raises(ValidationError, match="models"):
        TrainConfig(name="bad", mode="fpi", models=[])

    with pytest.raises(ValidationError, match="lr_min"):
        TrainConfig(name="bad", mode="fpi", lr=0.01, lr_min=0.05)


def test_settings_and_sim3d_round_trip_json() -> None:
    sim = Sim3DConfig()
    restored = Sim3DConfig.model_validate_json(sim.model_dump_json())

    assert restored == sim
    settings = ForgeSettings()
    assert settings.coco_dir.name == "coco_val2017_clean"
