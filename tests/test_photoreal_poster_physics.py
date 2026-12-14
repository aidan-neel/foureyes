"""CPU-only physics tests for poster anti-aliasing, keystone geometry, and mounting."""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
import pytest
import torch
from test_photoreal_paper_poster import SIZE, _fni_photo

from yolo_patch_forge.photoreal.config import CompositeConfig
from yolo_patch_forge.photoreal.paper_geometry import (
    _analytic_poster_alpha,
    _project_poster_quad,
    compute_handheld_poster_quad,
    compute_homography_grid_torch,
    wall_plane_yaw_pitch_deg,
)
from yolo_patch_forge.photoreal.paper_mounts import (
    _render_mount_hardware,
    find_best_poster_wall_mount,
)
from yolo_patch_forge.photoreal.photo_analysis import compute_homography_grid


def _axis_aligned_quad(side: float = 31.2, x0: float = 32.4) -> np.ndarray:
    return np.array(
        ((x0, x0), (x0 + side, x0), (x0 + side, x0 + side), (x0, x0 + side)), dtype=np.float32
    )


def test_analytic_alpha_ramps_one_pixel_and_leaks_no_translucent_halo() -> None:
    grid_np, _ = compute_homography_grid(_axis_aligned_quad(), SIZE, SIZE)
    alpha = _analytic_poster_alpha(torch.from_numpy(grid_np).unsqueeze(0))[0, 0].numpy()
    row = alpha[48]

    assert float(row[20]) == 0.0
    assert float(row[48]) == pytest.approx(1.0)
    partial = np.flatnonzero((row > 0.02) & (row < 0.98))
    assert partial.size == 2
    assert row[partial].tolist() == pytest.approx([0.6, 0.6], abs=0.08)
    assert float(alpha[35:61, 35:61].min()) == pytest.approx(1.0)
    assert float(alpha[:, 30].max()) == 0.0
    assert float(alpha[:, 66].max()) == 0.0
    assert float(alpha[30, :].max()) == 0.0
    assert int(((alpha > 0.02) & (alpha < 0.98)).sum()) < 260


def test_wall_plane_yaw_pitch_follows_the_fitted_depth_gradient() -> None:
    focal = 0.9 * 640.0
    yaw, pitch = wall_plane_yaw_pitch_deg((0.9, 0.0, 3.0), 3.0, 640, 640, focal)

    assert yaw < 0.0
    assert pitch == pytest.approx(0.0, abs=1e-9)
    quad, _ = _project_poster_quad(320.0, 320.0, 200.0, (640, 640), focal, (yaw, pitch, 0.0))
    right_edge = float(np.linalg.norm(quad[1] - quad[2]))
    left_edge = float(np.linalg.norm(quad[0] - quad[3]))
    top_edge = float(np.linalg.norm(quad[0] - quad[1]))
    bottom_edge = float(np.linalg.norm(quad[3] - quad[2]))

    assert right_edge < left_edge - 5.0
    assert bottom_edge == pytest.approx(top_edge, rel=1e-4)

    mirrored, _ = wall_plane_yaw_pitch_deg((-0.9, 0.0, 3.0), 3.0, 640, 640, focal)
    flipped, _ = _project_poster_quad(320.0, 320.0, 200.0, (640, 640), focal, (mirrored, 0.0, 0.0))

    assert mirrored > 0.0
    assert float(np.linalg.norm(flipped[1] - flipped[2])) > float(
        np.linalg.norm(flipped[0] - flipped[3])
    )


def test_wall_plane_pitch_sign_matches_a_wall_receding_downward() -> None:
    focal = 0.9 * 640.0
    _, pitch = wall_plane_yaw_pitch_deg((0.0, 0.6, 3.0), 3.0, 640, 640, focal)
    quad, _ = _project_poster_quad(320.0, 320.0, 200.0, (640, 640), focal, (0.0, pitch, 0.0))

    assert pitch > 0.0
    assert float(np.linalg.norm(quad[3] - quad[2])) < float(np.linalg.norm(quad[0] - quad[1]))


def test_wall_plane_angles_clamp_noisy_monocular_depth() -> None:
    yaw, pitch = wall_plane_yaw_pitch_deg((-40.0, 30.0, 3.0), 3.0, 640, 640, 576.0)
    mild_yaw, _ = wall_plane_yaw_pitch_deg((-0.4, 0.0, 3.0), 3.0, 640, 640, 576.0)
    raw_yaw = math.degrees(0.4 * 576.0 / (640.0 * 3.0))

    assert yaw == pytest.approx(0.78 * 30.0)
    assert pitch == pytest.approx(0.78 * 12.0)
    assert mild_yaw == pytest.approx(0.78 * raw_yaw)
    assert abs(mild_yaw) < raw_yaw
    assert wall_plane_yaw_pitch_deg((0.0, 0.0, 3.0), 0.0, 640, 640, 576.0) == (0.0, 0.0)


def test_torch_homography_grid_matches_the_numpy_grid() -> None:
    quad = np.array(((30.0, 26.0), (70.0, 34.0), (66.0, 74.0), (34.0, 70.0)), dtype=np.float32)
    grid_np, inside_np = compute_homography_grid(quad, SIZE, SIZE)
    grid_t, inside_t = compute_homography_grid_torch(quad, SIZE, SIZE, torch.device("cpu"))

    assert torch.allclose(grid_t, torch.from_numpy(grid_np), atol=1e-5)
    mismatched = int((inside_t.view(SIZE, SIZE) > 0.5).ne(torch.from_numpy(inside_np)).sum())
    assert mismatched <= 12
    assert int(inside_np.sum()) > 1000


def test_poster_roll_follows_a_leaning_person() -> None:
    kp = np.zeros((17, 3), dtype=np.float32)
    level = _fni_photo()
    leaning = np.asarray(level.keypoints_lb, dtype=np.float32).reshape(17, 3)
    leaning[5], leaning[6] = (36.0, 25.0, 2.0), (60.0, 37.0, 2.0)
    kp[:] = leaning
    photo = replace(level, keypoints_lb=tuple(float(v) for v in kp.reshape(-1)))
    cfg = CompositeConfig(deterministic=True, fni_mode="poster_handheld")

    _, level_meta = compute_handheld_poster_quad(level, SIZE, SIZE, cfg=cfg)
    _, tilt_meta = compute_handheld_poster_quad(photo, SIZE, SIZE, cfg=cfg)
    expected = 0.65 * math.degrees(math.atan2(12.0, 24.0))

    assert abs(level_meta["roll"]) < 1.4
    assert tilt_meta["roll"] - level_meta["roll"] == pytest.approx(expected, abs=0.3)
    assert tilt_meta["roll"] == pytest.approx(expected, abs=1.4)


def test_far_small_board_renders_at_its_true_physical_pixel_scale() -> None:
    photo = replace(_fni_photo(), torso_depth_m=9.0)
    cfg = CompositeConfig(deterministic=True, fni_mode="poster_handheld")
    focal, span = 0.85 * 640.0, 24.0

    _, medium = compute_handheld_poster_quad(photo, 640, 640, side_cm=45.72, cfg=cfg)
    _, tiny = compute_handheld_poster_quad(photo, 640, 640, side_cm=30.48, cfg=cfg)
    medium_expected = 0.58 * focal * 0.4572 / 9.0 + 0.42 * span * (45.72 / 42.0)

    assert medium["side_px_clamped_min"] == 0.0
    assert medium["side_px"] == pytest.approx(medium_expected, rel=1e-6)
    assert 24.0 < medium["side_px"] < 32.0
    assert tiny["side_px_clamped_min"] == 1.0
    assert tiny["side_px"] == pytest.approx(max(12.0, 0.04 * 640.0), rel=1e-6)


@pytest.mark.parametrize("style", ["tape", "pins"])
def test_mount_hardware_locks_onto_keystoned_quad_corners(style: str) -> None:
    composite = torch.full((1, 3, SIZE, SIZE), 0.5)
    box = (20.0, 20.0, 76.0, 76.0)
    quad, _ = _project_poster_quad(48.0, 48.0, 56.0, (SIZE, SIZE), 0.9 * SIZE, (28.0, 0.0, 0.0))
    out = _render_mount_hardware(
        composite,
        box,
        style,
        torch.ones(1, 3, 1, 1),
        (-0.3, -0.8),
        1.0,
        None,
        quad=quad,
    )
    delta = (out - composite).abs().sum(dim=1)[0].numpy()
    ys, xs = np.nonzero(delta > 0.01)
    points = np.stack((xs, ys), axis=1).astype(np.float32)

    assert points.shape[0] > 8
    for corner in quad:
        dist = np.linalg.norm(points - corner[None, :], axis=1)
        assert float(dist.min()) < 4.0
    nearest = np.min(
        np.stack([np.linalg.norm(points - corner[None, :], axis=1) for corner in quad]), axis=0
    )
    assert float(nearest.max()) < 8.0


def test_mount_hardware_falls_back_to_the_box_corners() -> None:
    composite = torch.full((1, 3, SIZE, SIZE), 0.5)
    box = (20.0, 20.0, 76.0, 76.0)
    out = _render_mount_hardware(
        composite, box, "pins", torch.ones(1, 3, 1, 1), (-0.3, -0.8), 1.0, None
    )
    delta = (out - composite).abs().sum(dim=1)[0].numpy()
    ys, xs = np.nonzero(delta > 0.01)
    points = np.stack((xs, ys), axis=1).astype(np.float32)
    corners = np.array(((20.0, 20.0), (76.0, 20.0), (76.0, 76.0), (20.0, 76.0)), dtype=np.float32)
    nearest = np.min(
        np.stack([np.linalg.norm(points - corner[None, :], axis=1) for corner in corners]), axis=0
    )

    assert ys.size > 8
    assert float(nearest.max()) < 8.0


def test_tape_is_translucent_so_the_print_shows_through() -> None:
    box = (20.0, 20.0, 76.0, 76.0)
    light = torch.ones(1, 3, 1, 1)
    dark = torch.full((1, 3, SIZE, SIZE), 0.2)
    pale = torch.full((1, 3, SIZE, SIZE), 0.8)
    over_dark = _render_mount_hardware(dark, box, "tape", light, (-0.3, -0.8), 1.0, None)
    over_pale = _render_mount_hardware(pale, box, "tape", light, (-0.3, -0.8), 1.0, None)
    covered = (over_dark - dark).abs().sum(dim=1)[0].numpy() > 0.01
    through = (over_pale - over_dark).abs().mean(dim=1)[0].numpy()

    assert int(covered.sum()) < 160
    assert float(through[covered].min()) > 0.4


def test_pins_are_small_hardware_not_flat_plates() -> None:
    box = (20.0, 20.0, 76.0, 76.0)
    composite = torch.full((1, 3, SIZE, SIZE), 0.5)
    out = _render_mount_hardware(
        composite, box, "pins", torch.ones(1, 3, 1, 1), (-0.3, -0.8), 1.0, None
    )
    changed = (out - composite).abs().sum(dim=1)[0].numpy() > 0.01

    assert int(changed.sum()) < 96
    assert float((out - composite).abs().max()) < 0.45


def test_wall_mount_prefers_clean_plaster_over_a_cabinet_grid() -> None:
    depth = np.full((512, 512), 3.5, dtype=np.float32)
    rgb = np.full((512, 512, 3), 150, dtype=np.uint8)
    for x in range(0, 256, 30):
        rgb[:, x : x + 2] = 60
    for y in range(0, 512, 30):
        rgb[y : y + 2, :256] = 60

    mount = find_best_poster_wall_mount(depth, 512, 512, side_cm=101.6, rgb_u8=rgb, anns=[])

    assert mount is not None
    assert mount.box_norm[0] > 0.45
