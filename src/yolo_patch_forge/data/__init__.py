"""Scene datasets and real-camera calibration."""

from yolo_patch_forge.data.calibration import calibrate_from_recorded_sessions
from yolo_patch_forge.data.datasets import (
    LetterboxInfo,
    SceneDataset,
    SceneSampleImage,
    load_image_tensor,
    sample_placement_box,
    transform_norm_boxes,
)

__all__ = [
    "LetterboxInfo",
    "SceneDataset",
    "SceneSampleImage",
    "calibrate_from_recorded_sessions",
    "load_image_tensor",
    "sample_placement_box",
    "transform_norm_boxes",
]
