"""Differentiable 3D world simulation, printer and camera ISP models, and the 2D EoT baseline."""

from yolo_patch_forge.sim3d.eot2d import apply_2d_eot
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

__all__ = [
    "MeshGeometry",
    "MitsubaWorldSimulator",
    "SceneSample",
    "apply_2d_eot",
    "apply_camera_isp",
    "apply_printer_model",
    "build_patch_mesh",
    "compute_vertex_normals",
    "kelvin_to_rgb_gains",
    "linear_to_srgb",
    "sample_scene_params",
    "srgb_to_linear",
]
