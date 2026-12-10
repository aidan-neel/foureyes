"""Preset cloth drape simulation configs and studio lighting rigs for FNI and FPI."""

from __future__ import annotations

from typing import Any

from yolo_patch_forge.photoreal.config import ClothSimConfig, LightPreset


def _torso(drape_id: str, slack_frac: float, wind_strength: float, seed: int) -> ClothSimConfig:
    return ClothSimConfig(
        drape_id=drape_id,
        kind="torso",
        bend_stiffness=0.28,
        slack_frac=slack_frac,
        wind_strength=wind_strength,
        seed=seed,
    )


def _banner(
    drape_id: str, kind: Any, slack_frac: float, wind_strength: float, seed: int
) -> ClothSimConfig:
    return ClothSimConfig(
        drape_id=drape_id,
        kind=kind,
        width_m=0.61,
        height_m=0.61,
        slack_frac=slack_frac,
        wind_strength=wind_strength,
        seed=seed,
    )


DRAPE_BANK_PRESETS: tuple[ClothSimConfig, ...] = (
    # FNI: 6 distinct T-shirt chest panel drapes with interior compression wrinkles & diagonal folds
    _torso("torso_00", 0.06, 0.35, 101),
    _torso("torso_01", 0.08, 0.45, 102),
    _torso("torso_02", 0.10, 0.55, 103),
    _torso("torso_03", 0.05, 0.28, 104),
    _torso("torso_04", 0.11, 0.60, 105),
    _torso("torso_05", 0.07, 0.40, 106),
    # FPI: 6 draped banners across 2-pin hanging, 3-pin hanging, rail/chair drape, and table edge
    _banner("hang2_00", "hanging_pins_2", 0.09, 0.35, 201),
    _banner("hang2_01", "hanging_pins_2", 0.14, 0.45, 202),
    _banner("hang3_00", "hanging_pins_3", 0.11, 0.35, 203),
    _banner("hang3_01", "hanging_pins_3", 0.15, 0.50, 204),
    _banner("rail_00", "rail_drape", 0.14, 0.35, 205),
    _banner("table_00", "table_edge", 0.12, 0.28, 206),
)

LIGHT_RIGS: dict[LightPreset, dict[str, Any]] = {
    "soft_front": {
        "key_dir": [-0.25, -0.35, -0.90],
        "key_rgb": [2.0, 1.96, 1.90],
        "fill_rgb": [0.48, 0.50, 0.55],
    },
    "left_key": {
        "key_dir": [0.78, -0.42, -0.46],
        "key_rgb": [3.0, 2.86, 2.65],
        "fill_rgb": [0.28, 0.31, 0.38],
    },
    "right_key": {
        "key_dir": [-0.78, -0.42, -0.46],
        "key_rgb": [3.0, 2.86, 2.65],
        "fill_rgb": [0.28, 0.31, 0.38],
    },
    "top_diffuse": {
        "key_dir": [0.05, -0.90, -0.43],
        "key_rgb": [2.6, 2.58, 2.52],
        "fill_rgb": [0.36, 0.38, 0.42],
    },
}
