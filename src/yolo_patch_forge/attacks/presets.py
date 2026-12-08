"""Ready-made training configurations for the four reference attacks."""

from __future__ import annotations

from pathlib import Path
from typing import NamedTuple

from yolo_patch_forge.config import (
    LossWeights,
    MaterialConfig,
    PatchMode,
    PrinterConfig,
    Sim3DConfig,
    SimBackend,
    TrainConfig,
)


class _Preset(NamedTuple):
    mode: PatchMode
    target_class_name: str
    target_class_id: int
    material: MaterialConfig
    printer: PrinterConfig
    patch_scale_range: tuple[float, float]
    full_world_prob: float | None = None
    decoy_class_id: int | None = None
    decoy_weight: float = 0.0


# print_dpi is lowered on larger patches so the print PNG stays within 4096 px per side.
_PRESETS: dict[str, _Preset] = {
    "person_fni": _Preset(
        mode="fni",
        target_class_name="person",
        target_class_id=0,
        material=MaterialConfig(
            surface_type="cloth_fold",
            roughness_range=(0.65, 0.95),
            sheen_range=(0.10, 0.35),
            fold_amplitude_m=0.03,
        ),
        printer=PrinterConfig(physical_width_cm=38.0, physical_height_cm=38.0, print_dpi=250),
        patch_scale_range=(0.58, 0.74),
        decoy_class_id=77,
        decoy_weight=0.08,
    ),
    "car_fni": _Preset(
        mode="fni",
        target_class_name="car",
        target_class_id=2,
        material=MaterialConfig(
            surface_type="curved_panel",
            roughness_range=(0.25, 0.65),
            clearcoat_range=(0.10, 0.45),
            curvature_radius_m=1.6,
        ),
        printer=PrinterConfig(physical_width_cm=50.0, physical_height_cm=40.0, print_dpi=200),
        patch_scale_range=(0.58, 0.74),
    ),
    "person_fpi": _Preset(
        mode="fpi",
        target_class_name="person",
        target_class_id=0,
        material=MaterialConfig(surface_type="cloth_fold", fold_amplitude_m=0.022),
        printer=PrinterConfig(physical_width_cm=35.0, physical_height_cm=45.0, print_dpi=200),
        patch_scale_range=(0.24, 0.42),
        full_world_prob=0.35,
    ),
    "stop_sign_fpi": _Preset(
        mode="fpi",
        target_class_name="stop_sign",
        target_class_id=11,
        material=MaterialConfig(
            surface_type="rigid_board",
            roughness_range=(0.38, 0.78),
            specular_range=(0.15, 0.40),
        ),
        printer=PrinterConfig(physical_width_cm=40.0, physical_height_cm=40.0, print_dpi=250),
        patch_scale_range=(0.22, 0.40),
        full_world_prob=0.35,
    ),
}

PRESET_NAMES = ("person_fni", "car_fni", "person_fpi", "stop_sign_fpi")


def build_preset_config(
    preset_name: str,
    backend: SimBackend = "3d_world",
    steps: int | None = None,
    output_root: Path = Path("runs"),
    models: list[str] | None = None,
    seed: int = 42,
) -> TrainConfig:
    """Build the `TrainConfig` for a named preset; the run is named `<preset>_<backend>`."""
    preset = _PRESETS.get(preset_name)
    if preset is None:
        raise ValueError(f"unknown preset {preset_name!r}; choose one of {', '.join(PRESET_NAMES)}")

    sim3d = Sim3DConfig(
        material=preset.material.model_copy(deep=True),
        printer=preset.printer.model_copy(deep=True),
    )
    if preset.full_world_prob is not None:
        sim3d.full_world_prob = preset.full_world_prob

    name = f"{preset_name}_{backend}"
    cfg = TrainConfig(
        name=name,
        mode=preset.mode,
        target_class_name=preset.target_class_name,
        target_class_id=preset.target_class_id,
        backend=backend,
        patch_scale_range=preset.patch_scale_range,
        sim3d=sim3d,
        losses=LossWeights(tv_weight=0.15, nps_weight=0.05, print_fidelity_weight=0.08),
        lr=0.12,
        lr_min=0.01,
        output_dir=output_root / name,
        seed=seed,
        param_style="pyramid",
        curriculum=True,
        ema_decay=0.985,
        decoy_class_id=preset.decoy_class_id,
        decoy_weight=preset.decoy_weight,
    )
    overrides: dict[str, object] = {}
    if steps is not None:
        overrides["steps"] = steps
    if models is not None:
        overrides["models"] = list(models)

    return TrainConfig.model_validate(cfg.model_dump() | overrides)
