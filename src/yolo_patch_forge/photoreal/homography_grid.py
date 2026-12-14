"""Device-side poster homography grids with cached base pixel coordinates."""

from __future__ import annotations

import cv2
import numpy as np
import torch

_BASE_COORD_CACHE: dict[tuple[int, int, str], tuple[torch.Tensor, torch.Tensor]] = {}
_BASE_COORD_CACHE_MAX = 32


def _base_pixel_grid(
    img_h: int, img_w: int, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    """Cached `(ys, xs)` pixel-centre coordinates, so a step allocates no meshgrid."""
    key = (img_h, img_w, str(device))
    cached = _BASE_COORD_CACHE.get(key)
    if cached is None:
        if len(_BASE_COORD_CACHE) >= _BASE_COORD_CACHE_MAX:
            _BASE_COORD_CACHE.clear()
        ys = torch.arange(img_h, device=device, dtype=torch.float32) + 0.5
        xs = torch.arange(img_w, device=device, dtype=torch.float32) + 0.5
        cached = (ys, xs)
        _BASE_COORD_CACHE[key] = cached

    return cached


def compute_homography_grid_torch(
    quad_px: np.ndarray, img_h: int, img_w: int, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    """`compute_homography_grid` evaluated on `device`: `(H, W, 2)` grid and `(1, 1, H, W)` mask.

    Only the 4-point solve runs on the host; the whole UV grid is then computed from cached base
    coordinates on `device`, so no NumPy meshgrid is allocated and nothing is copied per step.
    """
    src = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]], dtype=np.float32)
    h_inv = cv2.getPerspectiveTransform(np.asarray(quad_px, dtype=np.float32).reshape(4, 2), src)
    h = torch.from_numpy(h_inv).to(device=device, dtype=torch.float32)
    ys, xs = _base_pixel_grid(img_h, img_w, device)
    row, col = ys.view(-1, 1), xs.view(1, -1)

    def _plane(index: int) -> torch.Tensor:
        return h[index, 0] * col + h[index, 1] * row + h[index, 2]

    w = _plane(2)
    safe_w = torch.where(w.abs() > 1e-6, w, torch.full_like(w, 1e-6))
    u, v = _plane(0) / safe_w, _plane(1) / safe_w
    inside = (u >= 0.0) & (u <= 1.0) & (v >= 0.0) & (v <= 1.0)
    grid = torch.stack((u.clamp(-0.05, 1.05), v.clamp(-0.05, 1.05)), dim=-1) * 2.0 - 1.0
    mask = inside.to(torch.float32).view(1, 1, img_h, img_w)

    return grid.contiguous(), mask
