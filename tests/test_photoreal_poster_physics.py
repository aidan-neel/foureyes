"""CPU-only physics tests for poster anti-aliasing, keystone geometry, and mounting."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from test_photoreal_paper_poster import SIZE

from yolo_patch_forge.photoreal.paper_geometry import (
    _analytic_poster_alpha,
    _project_poster_quad,
    wall_plane_yaw_pitch_deg,
)
from yolo_patch_forge.photoreal.paper_mounts import _render_mount_hardware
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

    assert yaw == pytest.approx(40.0)
    assert pitch == pytest.approx(16.0)
    assert wall_plane_yaw_pitch_deg((0.0, 0.0, 3.0), 0.0, 640, 640, 576.0) == (0.0, 0.0)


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
