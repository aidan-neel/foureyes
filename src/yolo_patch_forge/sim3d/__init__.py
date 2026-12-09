"""Differentiable 3D world simulation, printer and camera ISP models, and the 2D EoT baseline."""

from yolo_patch_forge.sim3d.dust2_world import (
    DUST2_CALLOUTS,
    DUST2_CHARACTERS,
    DUST2_WORLD_SCENES,
    Dust2WorldSimulator,
    is_dust2_world,
)
from yolo_patch_forge.sim3d.eot2d import apply_2d_eot
from yolo_patch_forge.sim3d.epson_matte import (
    apply_epson_enhanced_matte,
    compute_epson_gamut_loss,
    epson_soft_proof_srgb,
)
from yolo_patch_forge.sim3d.isp import (
    apply_camera_isp,
    apply_printer_model,
    kelvin_to_rgb_gains,
    linear_to_srgb,
    srgb_to_linear,
)
from yolo_patch_forge.sim3d.meshes import MeshGeometry, build_patch_mesh, compute_vertex_normals
from yolo_patch_forge.sim3d.mitsuba_world import (
    MitsubaWorldSimulator,
    SceneSample,
    sample_scene_params,
)
from yolo_patch_forge.sim3d.physical_eot import Physical3DEoT

__all__ = [
    "DUST2_CALLOUTS",
    "DUST2_CHARACTERS",
    "DUST2_WORLD_SCENES",
    "Dust2WorldSimulator",
    "MeshGeometry",
    "MitsubaWorldSimulator",
    "Physical3DEoT",
    "SceneSample",
    "apply_2d_eot",
    "apply_camera_isp",
    "apply_epson_enhanced_matte",
    "apply_printer_model",
    "build_patch_mesh",
    "compute_epson_gamut_loss",
    "compute_vertex_normals",
    "epson_soft_proof_srgb",
    "is_dust2_world",
    "kelvin_to_rgb_gains",
    "linear_to_srgb",
    "sample_scene_params",
    "srgb_to_linear",
]
