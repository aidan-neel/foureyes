"""Tests for procedural patch meshes and the differentiable Mitsuba world simulator."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from yolo_patch_forge.config import MaterialConfig, Sim3DConfig, SurfaceType
from yolo_patch_forge.sim3d.meshes import (
    build_patch_mesh,
    compute_vertex_normals,
    look_at_matrix,
    project_points,
)
from yolo_patch_forge.sim3d.mitsuba_world import (
    MitsubaWorldSimulator,
    SceneSample,
    sample_scene_params,
)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
SURFACES: list[SurfaceType] = ["rigid_board", "cloth_fold", "curved_panel"]


def _cfg() -> Sim3DConfig:
    cfg = Sim3DConfig(spp_train=2)
    cfg.camera.render_size = 64

    return cfg


def _frontal(cfg: Sim3DConfig, world: str = "composite_world") -> SceneSample:
    sample = sample_scene_params(cfg, np.random.default_rng(0), force_surface="rigid_board")
    update = {
        "world_scene": world,
        "azimuth_deg": 0.0,
        "elevation_deg": 0.0,
        "roll_deg": 0.0,
        "distance_m": 2.0,
        "sun_azimuth_deg": 0.0,
        "sun_elevation_deg": 30.0,
        "has_occluder_shadow": False,
        "fov_deg": 40.0,
    }

    return sample.model_copy(update=update)


def _quadrant_patch() -> torch.Tensor:
    patch = torch.zeros((1, 3, 32, 32), device=DEVICE)
    patch[:, 0, :16] = 1.0
    patch[:, 1, 16:, :16] = 1.0
    patch[:, 2, 16:, 16:] = 1.0

    return patch


@pytest.fixture(scope="module")
def sim() -> MitsubaWorldSimulator:
    return MitsubaWorldSimulator(_cfg(), device=DEVICE)


@pytest.mark.parametrize("surface", SURFACES)
def test_patch_mesh_has_consistent_shapes_and_unit_normals(surface: SurfaceType) -> None:
    cfg = MaterialConfig(mesh_resolution=8)
    mesh = build_patch_mesh(surface, 0.3, 0.2, cfg, np.random.default_rng(1))

    assert mesh.vertices.shape == (81, 3) and mesh.vertices.dtype == np.float32
    assert mesh.faces.shape == (128, 3) and mesh.faces.dtype == np.uint32
    assert mesh.uvs.shape == (81, 2) and mesh.uvs.dtype == np.float32
    assert np.allclose(np.linalg.norm(mesh.normals, axis=1), 1.0, atol=1e-5)
    assert (mesh.normals[:, 2] > 0.0).mean() > 0.9


def test_patch_mesh_uv_origin_is_top_left_when_viewed_from_positive_z() -> None:
    mesh = build_patch_mesh("rigid_board", 0.3, 0.2, MaterialConfig(), np.random.default_rng(0))
    origin = mesh.vertices[np.argmin(mesh.uvs.sum(axis=1))]
    far = mesh.vertices[np.argmax(mesh.uvs.sum(axis=1))]

    assert origin[0] == pytest.approx(-0.15) and origin[1] == pytest.approx(0.1)
    assert far[0] == pytest.approx(0.15) and far[1] == pytest.approx(-0.1)
    assert np.all(mesh.vertices[:, 2] == 0.0)


def test_cloth_fold_displacement_respects_amplitude_bound() -> None:
    cfg = MaterialConfig(fold_amplitude_m=0.03)
    mesh = build_patch_mesh("cloth_fold", 0.3, 0.3, cfg, np.random.default_rng(2), 0.5)

    assert 0.0 < np.abs(mesh.vertices[:, 2]).max() <= 0.015 + 1e-6


def test_curved_panel_bends_out_of_plane() -> None:
    cfg = MaterialConfig(curvature_radius_m=0.5)
    mesh = build_patch_mesh("curved_panel", 0.4, 0.3, cfg, np.random.default_rng(3))

    assert np.ptp(mesh.vertices[:, 2]) > 0.01


def test_compute_vertex_normals_of_flat_quad_points_up_z() -> None:
    vertices = np.array([[0, 1, 0], [0, 0, 0], [1, 1, 0], [1, 0, 0]], dtype=np.float32)
    faces = np.array([[0, 1, 2], [2, 1, 3]], dtype=np.uint32)

    assert np.allclose(compute_vertex_normals(vertices, faces), [[0.0, 0.0, 1.0]] * 4)


def test_project_points_maps_look_at_target_to_image_center() -> None:
    to_world = look_at_matrix(np.array([0.0, 0.0, 3.0]), np.zeros(3), np.array([0.0, 1.0, 0.0]))
    projected = project_points(np.array([[0.0, 0.0, 0.0], [0.1, 0.1, 0.0]]), to_world, 40.0, 100)

    assert projected[0, :2] == pytest.approx([50.0, 50.0])
    assert projected[1, 0] > 50.0 and projected[1, 1] < 50.0


def test_sample_scene_params_is_seeded_and_honors_forced_values() -> None:
    cfg = _cfg()
    first = sample_scene_params(cfg, np.random.default_rng(7), "courtyard", "curved_panel")
    second = sample_scene_params(cfg, np.random.default_rng(7), "courtyard", "curved_panel")

    assert first == second
    assert first.world_scene == "courtyard" and first.surface_type == "curved_panel"
    low, high = cfg.camera.distance_m_range
    assert low <= first.distance_m <= high
    indoor = sample_scene_params(cfg, np.random.default_rng(7), "indoor_office")
    assert indoor.indoor


def test_render_patch_rgba_is_upright_unmirrored_and_differentiable(
    sim: MitsubaWorldSimulator,
) -> None:
    patch = _quadrant_patch().requires_grad_(True)
    rgb, alpha = sim.render_patch_rgba(patch, _frontal(sim.cfg), spp=4)

    assert rgb.shape == (1, 3, 64, 64) and alpha.shape == (1, 1, 64, 64)
    assert alpha.min().item() >= 0.0 and alpha.max().item() <= 1.0 + 1e-5
    top = rgb[0, :, 20, 32]
    bottom_left = rgb[0, :, 44, 20]
    bottom_right = rgb[0, :, 44, 44]
    assert top.argmax().item() == 0
    assert bottom_left.argmax().item() == 1
    assert bottom_right.argmax().item() == 2

    rgb.sum().backward()
    assert patch.grad is not None
    assert torch.isfinite(patch.grad).all() and patch.grad.abs().sum().item() > 0.0


def test_composite_onto_background_is_bounded_seeded_and_differentiable(
    sim: MitsubaWorldSimulator,
) -> None:
    sample = sample_scene_params(sim.cfg, np.random.default_rng(1), "composite_world", "cloth_fold")
    bg = torch.full((1, 3, 96, 128), 0.4, device=DEVICE)
    patch = _quadrant_patch().requires_grad_(True)
    target = (30.0, 20.0, 90.0, 80.0)

    out, box = sim.composite_onto_background(
        patch, bg, target, sample, rng=torch.Generator().manual_seed(0)
    )
    again, again_box = sim.composite_onto_background(
        patch, bg, target, sample, rng=torch.Generator().manual_seed(0)
    )

    assert out.shape == (1, 3, 96, 128)
    assert out.min().item() >= 0.0 and out.max().item() <= 1.0
    assert target[0] <= box[0] < box[2] <= target[2]
    assert target[1] <= box[1] < box[3] <= target[3]
    assert box == again_box
    assert torch.allclose(out, again, atol=2.0 / 255.0)
    assert (out - again).abs().mean().item() < 1e-4

    out.mean().backward()
    assert patch.grad is not None
    assert torch.isfinite(patch.grad).all() and patch.grad.abs().sum().item() > 0.0


@pytest.mark.parametrize("world", ["outdoor_street", "indoor_office", "courtyard"])
def test_render_full_world_box_covers_visible_patch(sim: MitsubaWorldSimulator, world: str) -> None:
    sample = _frontal(sim.cfg, world)
    white = torch.ones((1, 3, 32, 32), device=DEVICE)
    lit, box = sim.render_full_world(white, sample, img_size=128, deterministic_isp=True)
    dark, _ = sim.render_full_world(white * 0.0, sample, img_size=128, deterministic_isp=True)

    assert lit.shape == (1, 3, 128, 128)
    assert 0.0 <= box[0] < box[2] <= 128.0 and 0.0 <= box[1] < box[3] <= 128.0
    changed = ((lit - dark).abs().amax(dim=1)[0] > 0.25).nonzero().cpu().numpy()
    assert len(changed) > 0
    assert changed[:, 1].min() >= box[0] - 1 and changed[:, 1].max() <= box[2] + 1
    assert changed[:, 0].min() >= box[1] - 1 and changed[:, 0].max() <= box[3] + 1


def test_render_full_world_propagates_gradients_to_patch(sim: MitsubaWorldSimulator) -> None:
    sample = sample_scene_params(sim.cfg, np.random.default_rng(4), "outdoor_street", "cloth_fold")
    sample = sample.model_copy(update={"distance_m": 1.5})
    patch = _quadrant_patch().requires_grad_(True)
    out, _ = sim.render_full_world(
        patch, sample, img_size=128, rng=torch.Generator().manual_seed(0)
    )

    assert out.min().item() >= 0.0 and out.max().item() <= 1.0
    out.mean().backward()
    assert patch.grad is not None
    assert torch.isfinite(patch.grad).all() and patch.grad.abs().sum().item() > 0.0


def test_batched_renders_backpropagate_into_each_render_scene_state(
    sim: MitsubaWorldSimulator,
) -> None:
    rng = np.random.default_rng(5)
    first = sample_scene_params(sim.cfg, rng, "composite_world", "cloth_fold")
    second = sample_scene_params(sim.cfg, rng, "composite_world", "curved_panel")
    patch = torch.rand((1, 3, 32, 32), device=DEVICE)

    separate = []
    for sample in (first, second):
        leaf = patch.clone().requires_grad_(True)
        sim.render_patch_rgba(leaf, sample)[0].sum().backward()
        assert leaf.grad is not None
        separate.append(leaf.grad)

    joint = patch.clone().requires_grad_(True)
    loss = (
        sim.render_patch_rgba(joint, first)[0].sum() + sim.render_patch_rgba(joint, second)[0].sum()
    )
    loss.backward()

    assert joint.grad is not None
    assert torch.allclose(joint.grad, separate[0] + separate[1], rtol=1e-3, atol=1e-4)


def test_world_backward_after_composite_backward_succeeds(sim: MitsubaWorldSimulator) -> None:
    composite = _frontal(sim.cfg)
    world = _frontal(sim.cfg, "courtyard")
    patch = _quadrant_patch().requires_grad_(True)

    sim.render_patch_rgba(patch, composite)[0].sum().backward()
    sim.render_full_world(patch, world, img_size=128)[0].mean().backward()

    assert patch.grad is not None
    assert torch.isfinite(patch.grad).all()


def test_world_layout_side_wall_never_blocks_far_camera() -> None:
    from yolo_patch_forge.sim3d.meshes import world_layout

    patch_center = np.array([0.0, 1.35, 0.0])
    sun = np.array([0.3, 0.7, 0.6])
    for cam_x in (-6.5, 6.5):
        camera_origin = np.array([cam_x, 1.4, 6.5])
        for seed in range(20):
            layout = world_layout("indoor_office", sun, patch_center, camera_origin, seed)
            wall_x = float(layout.side_wall[0, 3])
            assert wall_x * cam_x <= 0.0
