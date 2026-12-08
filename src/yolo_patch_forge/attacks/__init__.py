"""Adversarial patch losses, parameterization, optimization, print export, and presets."""

from yolo_patch_forge.attacks.losses import (
    PRINTABLE_RGB_30,
    box_iou_1_to_n,
    compute_fni_loss,
    compute_fpi_loss,
    compute_misclassify_loss,
    compute_nps_loss,
    compute_print_fidelity_loss,
    compute_tv_loss,
)
from yolo_patch_forge.attacks.optimizer import (
    PatchTrainer,
    TrainResult,
    TrainStepMetrics,
    load_patch_tensor,
    save_patch_pngs,
)
from yolo_patch_forge.attacks.physical_trainer import BackgroundPool, run_physical_3d_training
from yolo_patch_forge.attacks.presets import (
    ALL_PRESET_NAMES,
    PHYSICAL_MATTE_PRESETS,
    PRESET_NAMES,
    build_preset_config,
)
from yolo_patch_forge.attacks.pyramid import (
    PatchParameterization,
    curriculum_progress,
    curriculum_sim3d,
    init_patch,
)

__all__ = [
    "ALL_PRESET_NAMES",
    "PHYSICAL_MATTE_PRESETS",
    "PRESET_NAMES",
    "PRINTABLE_RGB_30",
    "BackgroundPool",
    "PatchParameterization",
    "PatchTrainer",
    "TrainResult",
    "TrainStepMetrics",
    "box_iou_1_to_n",
    "build_preset_config",
    "compute_fni_loss",
    "compute_fpi_loss",
    "compute_misclassify_loss",
    "compute_nps_loss",
    "compute_print_fidelity_loss",
    "compute_tv_loss",
    "curriculum_progress",
    "curriculum_sim3d",
    "init_patch",
    "load_patch_tensor",
    "run_physical_3d_training",
    "save_patch_pngs",
]
