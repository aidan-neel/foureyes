"""Diverse, physically rendered adversarial patch datasets for training patch detectors."""

from yolo_patch_forge.dataset_gen.benign import (
    BENIGN_FAMILIES,
    generate_benign_textures,
    render_benign_texture,
)
from yolo_patch_forge.dataset_gen.builder import PatchDatasetBuilder, default_diverse_recipes
from yolo_patch_forge.dataset_gen.schema import (
    DatasetManifest,
    DatasetSplit,
    PatchRecipe,
    PatchRecord,
    RenderedSampleRecord,
    SceneLabel,
    TvRegime,
    verify_split_disjoint,
)

__all__ = [
    "BENIGN_FAMILIES",
    "DatasetManifest",
    "DatasetSplit",
    "PatchDatasetBuilder",
    "PatchRecipe",
    "PatchRecord",
    "RenderedSampleRecord",
    "SceneLabel",
    "TvRegime",
    "default_diverse_recipes",
    "generate_benign_textures",
    "render_benign_texture",
    "verify_split_disjoint",
]
