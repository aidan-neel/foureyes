"""Classic differentiable 2D Expectation-over-Transformation (EoT) patch compositing baseline."""

from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F

from yolo_patch_forge.sim3d.isp import randn_like, sample_uniform

BoxXYXY = tuple[float, float, float, float]


def fit_box(
    target_box: BoxXYXY, aspect: float, image_hw: tuple[int, int]
) -> tuple[float, float, float, float]:
    """Largest box with ``aspect`` (width / height) centered inside ``target_box``, in-image."""
    height, width = image_hw
    x0 = min(max(target_box[0], 0.0), width - 1.0)
    y0 = min(max(target_box[1], 0.0), height - 1.0)
    x1 = min(max(target_box[2], x0 + 1.0), float(width))
    y1 = min(max(target_box[3], y0 + 1.0), float(height))

    box_w, box_h = x1 - x0, y1 - y0
    fit_w = min(box_w, box_h * aspect)
    fit_h = fit_w / aspect
    cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0

    return cx - fit_w / 2.0, cy - fit_h / 2.0, cx + fit_w / 2.0, cy + fit_h / 2.0


def _homography(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    rows = []
    rhs = []
    for (u, v), (x, y) in zip(src, dst, strict=True):
        rows.append([u, v, 1.0, 0.0, 0.0, 0.0, -u * x, -v * x])
        rows.append([0.0, 0.0, 0.0, u, v, 1.0, -u * y, -v * y])
        rhs.extend([x, y])

    solution = np.linalg.solve(np.array(rows), np.array(rhs))

    return np.append(solution, 1.0).reshape(3, 3)


def _destination_corners(box: BoxXYXY, rng: torch.Generator | None) -> np.ndarray:
    x0, y0, x1, y1 = box
    cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0
    half_w, half_h = (x1 - x0) / 2.0, (y1 - y0) / 2.0

    angle = math.radians(sample_uniform(rng, -20.0, 20.0))
    scale = sample_uniform(rng, 0.9, 1.1)
    shift_x = sample_uniform(rng, -0.05, 0.05) * 2.0 * half_w
    shift_y = sample_uniform(rng, -0.05, 0.05) * 2.0 * half_h

    corners = np.array([[-1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]])
    jitter = np.array([[sample_uniform(rng, -0.08, 0.08) for _ in range(2)] for _ in range(4)])
    local = (corners + jitter) * np.array([half_w, half_h]) * scale

    cos_a, sin_a = math.cos(angle), math.sin(angle)
    rotation = np.array([[cos_a, -sin_a], [sin_a, cos_a]])
    rotated = local @ rotation.T

    return rotated + np.array([cx + shift_x, cy + shift_y])


def _sampling_grid(
    homography: np.ndarray, image_hw: tuple[int, int], device: torch.device
) -> torch.Tensor:
    height, width = image_hw
    inverse = torch.from_numpy(np.linalg.inv(homography)).to(device=device, dtype=torch.float32)
    ys, xs = torch.meshgrid(
        torch.arange(height, device=device, dtype=torch.float32) + 0.5,
        torch.arange(width, device=device, dtype=torch.float32) + 0.5,
        indexing="ij",
    )
    pixels = torch.stack([xs, ys, torch.ones_like(xs)], dim=-1)
    source = pixels @ inverse.T
    grid = source[..., :2] / source[..., 2:].clamp_min(1e-8)

    return grid.unsqueeze(0)


def apply_2d_eot(
    patch_srgb: torch.Tensor,
    bg_srgb: torch.Tensor,
    target_box: BoxXYXY,
    rng: torch.Generator | None = None,
) -> tuple[torch.Tensor, BoxXYXY]:
    """Warp a ``(1, 3, h, w)`` patch with random 2D EoT jitter into ``target_box``."""
    if patch_srgb.shape[0] != 1 or bg_srgb.shape[0] != 1:
        raise ValueError("apply_2d_eot expects batch size 1 for both patch_srgb and bg_srgb")

    image_hw = (bg_srgb.shape[-2], bg_srgb.shape[-1])
    aspect = patch_srgb.shape[-1] / patch_srgb.shape[-2]
    box = fit_box(target_box, aspect, image_hw)

    contrast = sample_uniform(rng, 0.8, 1.2)
    brightness = sample_uniform(rng, -0.1, 0.1)
    noise_std = sample_uniform(rng, 0.0, 0.03)
    patch = (patch_srgb - 0.5) * contrast + 0.5 + brightness
    patch = (patch + noise_std * randn_like(patch, rng)).clamp(0.0, 1.0)

    destination = _destination_corners(box, rng)
    source = np.array([[-1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]])
    grid = _sampling_grid(_homography(source, destination), image_hw, patch.device)

    alpha_src = torch.ones_like(patch[:, :1])
    warped = F.grid_sample(patch, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
    alpha = F.grid_sample(
        alpha_src, grid, mode="bilinear", padding_mode="zeros", align_corners=False
    )
    composited = (bg_srgb * (1.0 - alpha) + warped).clamp(0.0, 1.0)

    height, width = image_hw
    xs = np.clip(destination[:, 0], 0.0, float(width))
    ys = np.clip(destination[:, 1], 0.0, float(height))
    actual = (float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max()))

    return composited, actual
