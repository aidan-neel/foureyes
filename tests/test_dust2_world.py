"""Unit tests for the Dust II GLB loader, torso-patch conformer, and world configuration."""

from __future__ import annotations

import numpy as np
import pytest

from yolo_patch_forge.config import MaterialConfig, Sim3DConfig
from yolo_patch_forge.sim3d.dust2_world import (
    DUST2_CALLOUTS,
    DUST2_CHARACTERS,
    DUST2_WORLD_SCENES,
    is_dust2_world,
)
from yolo_patch_forge.sim3d.glb_loader import (
    axis_angle_quat,
    fit_torso_patch_mesh,
    quat_multiply,
    quat_to_matrix,
    trs_matrix,
)
from yolo_patch_forge.sim3d.glb_math import (
    GLBMeshPart,
    MaterialSpec,
    wrap_square_on_shirt_meshes,
)
from yolo_patch_forge.web.schemas import SimRenderRequest


def test_quaternion_helpers_produce_orthonormal_rotations() -> None:
    q = axis_angle_quat((0.0, 1.0, 0.0), 90.0)
    mat = quat_to_matrix(q)
    np.testing.assert_allclose(mat[:3, :3] @ mat[:3, :3].T, np.eye(3), atol=1e-6)
    rotated = mat[:3, :3] @ np.array([1.0, 0.0, 0.0])
    np.testing.assert_allclose(rotated, np.array([0.0, 0.0, -1.0]), atol=1e-6)

    q_half = axis_angle_quat((1.0, 0.0, 0.0), 45.0)
    q_full = quat_multiply(q_half, q_half)
    np.testing.assert_allclose(
        quat_to_matrix(q_full), quat_to_matrix(axis_angle_quat((1.0, 0.0, 0.0), 90.0)), atol=1e-6
    )


def test_trs_matrix_applies_scale_rotation_and_translation() -> None:
    mat = trs_matrix(
        np.array([1.0, 2.0, 3.0]),
        axis_angle_quat((0.0, 0.0, 1.0), 90.0),
        np.array([2.0, 3.0, 4.0]),
    )
    point = mat @ np.array([1.0, 0.0, 0.0, 1.0])
    np.testing.assert_allclose(point[:3], np.array([1.0, 4.0, 3.0]), atol=1e-6)


def test_fit_torso_patch_mesh_hugs_curved_cylinder_front() -> None:
    theta = np.linspace(-np.pi / 2.0, np.pi / 2.0, 40)
    ys = np.linspace(0.95, 1.50, 30)
    tg, yg = np.meshgrid(theta, ys)
    radius = 0.16
    torso = np.stack([radius * np.sin(tg), yg, radius * np.cos(tg)], axis=-1).reshape(-1, 3)

    geom = fit_torso_patch_mesh(
        torso.astype(np.float32),
        width_m=0.28,
        height_m=0.32,
        chest_center_y=1.22,
        surface_type="cloth_fold",
        material_cfg=MaterialConfig(mesh_resolution=12),
        rng=np.random.default_rng(42),
        deform_strength=0.5,
        standoff_m=0.01,
    )
    assert geom.vertices.shape == (13 * 13, 3)
    assert geom.faces.shape == (12 * 12 * 2, 3)
    assert geom.uvs.min() == pytest.approx(0.0)
    assert geom.uvs.max() == pytest.approx(1.0)
    # Center of chest (x≈0) sits strictly further +Z than curved flanks (|x|≈0.14).
    center_z = geom.vertices[np.abs(geom.vertices[:, 0]) < 0.02, 2].mean()
    flank_z = geom.vertices[np.abs(geom.vertices[:, 0]) > 0.12, 2].mean()
    assert center_z > flank_z + 0.05


def test_dust2_callouts_and_request_schema_validate() -> None:
    assert set(DUST2_CALLOUTS) == set(DUST2_WORLD_SCENES)
    assert is_dust2_world("dust2_a_site")
    assert not is_dust2_world("outdoor_street")
    assert "t_phoenix" in DUST2_CHARACTERS

    req = SimRenderRequest(
        patch_id="suite_v4_dust2_fni:dust2_person_fni_3d_world",
        world_scene="dust2_catwalk",
        character="ct_sas",
        model="yolo11m.pt",
    )
    assert req.world_scene == "dust2_catwalk"
    assert req.character == "ct_sas"
    assert req.model == "yolo11m.pt"
    assert Sim3DConfig().max_depth >= 2


def test_wrap_square_on_shirt_meshes_clips_flush_to_cylinder() -> None:
    radius = 0.17
    n_u, n_v = 48, 32
    thetas = np.linspace(-np.pi, np.pi, n_u, endpoint=False)
    ys = np.linspace(0.95, 1.55, n_v)
    tg, yg = np.meshgrid(thetas, ys)
    verts = np.stack([radius * np.sin(tg), yg, radius * np.cos(tg)], axis=-1).reshape(-1, 3)
    norms = np.stack([np.sin(tg), np.zeros_like(yg), np.cos(tg)], axis=-1).reshape(-1, 3)
    uvs = np.stack([(tg + np.pi) / (2 * np.pi), (yg - 0.95) / 0.6], axis=-1).reshape(-1, 2)
    faces = []
    for j in range(n_v - 1):
        for i in range(n_u):
            ni = (i + 1) % n_u
            a, b, c, d = j * n_u + i, j * n_u + ni, (j + 1) * n_u + i, (j + 1) * n_u + ni
            faces.append((a, c, b))
            faces.append((b, c, d))
    part = GLBMeshPart(
        "shirt",
        verts.astype(np.float32),
        np.asarray(faces, dtype=np.uint32),
        uvs.astype(np.float32),
        norms.astype(np.float32),
        MaterialSpec(material_key="shirt_mat"),
    )
    surround, patch = wrap_square_on_shirt_meshes([part], verts.astype(np.float32), "test_agent")
    assert len(surround) == 1
    assert len(surround[0].faces) > 0
    assert len(patch.faces) > 0
    assert patch.uvs is not None
    assert patch.uvs.min() >= 0.0 and patch.uvs.max() <= 1.0
    # Every clipped patch vertex lies flush on the cylindrical shirt surface (zero standoff).
    radii = np.hypot(patch.vertices[:, 0], patch.vertices[:, 2])
    assert radii.min() >= radius - 0.005
    assert radii.max() <= radius + 0.005
