"""Wall-surface fitting and mounting hardware for metric paper posters."""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np
import torch

from yolo_patch_forge.photoreal import depth_surface as ds
from yolo_patch_forge.photoreal.config import DEFAULT_POSTER_SIDE_CM

BoxXYXY = tuple[float, float, float, float]
_TAPE_OPACITY = 0.24
_TAPE_ADHESIVE = 0.06


def _candidate_poster_box(
    center_x_n: float,
    center_y_n: float,
    side_px: float,
    img_h: int,
    img_w: int,
) -> tuple[BoxXYXY, tuple[int, int, int, int]] | None:
    x1_n, x2_n = (
        (center_x_n * img_w - 0.5 * side_px) / img_w,
        (center_x_n * img_w + 0.5 * side_px) / img_w,
    )
    y1_n, y2_n = (
        (center_y_n * img_h - 0.5 * side_px) / img_h,
        (center_y_n * img_h + 0.5 * side_px) / img_h,
    )
    if min(x1_n, y1_n) < 0.04 or max(x2_n, y2_n) > 0.96:
        return None
    ix1, ix2 = max(0, int(round(x1_n * img_w))), min(img_w, int(round(x2_n * img_w)))
    iy1, iy2 = max(0, int(round(y1_n * img_h))), min(img_h, int(round(y2_n * img_h)))
    if ix2 <= ix1 + 10 or iy2 <= iy1 + 10:
        return None

    return (x1_n, y1_n, x2_n, y2_n), (ix1, ix2, iy1, iy2)


def _poster_covered_frac(box: BoxXYXY, targets: list[BoxXYXY]) -> float:
    x1, y1, x2, y2 = box
    area = max((x2 - x1) * (y2 - y1), 1e-6)
    covered = 0.0
    for tx1, ty1, tx2, ty2 in targets:
        width = max(0.0, min(x2, tx2) - max(x1, tx1))
        height = max(0.0, min(y2, ty2) - max(y1, ty1))
        covered += width * height / area
    return min(covered, 1.0)


def _interior_structure(gradient_box: np.ndarray, lap_box: np.ndarray) -> float:
    """Hard structured detail in a candidate box: cabinet grids, mullions, shower frames, tiles.

    A flat painted wall has a low 75th-percentile gradient and almost no Laplacian edges; a
    fixture grid or a tiled shower has both, and a poster hung over it reads as pasted-on.
    """
    if gradient_box.size == 0:
        return 0.0
    p75_grad = float(np.percentile(gradient_box, 75))
    edge_frac = float((np.abs(lap_box) > 0.05).mean())

    return 2.0 * p75_grad + 3.5 * edge_frac


def _poster_mount_score(
    depth: np.ndarray,
    wall_mask: np.ndarray,
    box: tuple[int, int, int, int],
    z_wall: float,
    x_norm: np.ndarray,
    y_norm: np.ndarray,
) -> tuple[tuple[float, float, float], float, float] | None:
    ix1, ix2, iy1, iy2 = box
    z_box = depth[iy1:iy2, ix1:ix2]
    vertical_box = wall_mask[iy1:iy2, ix1:ix2]
    if float(vertical_box.mean()) < 0.28:
        return None
    tolerance = max(0.10 * z_wall, 0.18)
    support = np.abs(z_box - z_wall) <= tolerance
    if int(support.sum()) < 36:
        return None
    x_box, y_box = x_norm[iy1:iy2, ix1:ix2], y_norm[iy1:iy2, ix1:ix2]
    plane = ds._fit_plane_abc(x_box[support], y_box[support], z_box[support])
    if abs(plane[0]) > 1.6 * z_wall or abs(plane[1]) > 0.55 * z_wall:
        return None
    z_plane = ds._eval_plane(plane, x_box, y_box)
    inliers = np.abs(z_box - z_plane) <= tolerance
    if int(inliers.sum()) < 36:
        return None
    plane = ds._fit_plane_abc(x_box[inliers], y_box[inliers], z_box[inliers])
    z_plane = ds._eval_plane(plane, x_box, y_box)
    inliers = np.abs(z_box - z_plane) <= tolerance
    strip_h = max(1, int(round(0.08 * (iy2 - iy1))))
    strip_w = max(1, int(round(0.08 * (ix2 - ix1))))
    strips = (
        (inliers[:strip_h, :], vertical_box[:strip_h, :]),
        (inliers[-strip_h:, :], vertical_box[-strip_h:, :]),
        (inliers[:, :strip_w], vertical_box[:, :strip_w]),
        (inliers[:, -strip_w:], vertical_box[:, -strip_w:]),
    )
    inlier_frac = float(inliers.mean())
    border_ok = all(
        float(strip.mean()) >= 0.68 and float(valid.mean()) >= 0.30 for strip, valid in strips
    )
    if inlier_frac < 0.72 or not border_ok:
        return None
    foreground = z_box < z_plane - max(0.10 * z_wall, 0.14)
    foreground_frac = float(foreground.mean())
    if foreground_frac > 0.30:
        return None
    rmse = float(np.sqrt(np.mean((z_box[inliers] - z_plane[inliers]) ** 2)))

    return plane, inlier_frac - 1.5 * (rmse / z_wall) - 0.35 * foreground_frac, foreground_frac


def find_best_poster_wall_mount(
    depth_m: np.ndarray,
    img_w: int,
    img_h: int,
    *,
    side_cm: float = DEFAULT_POSTER_SIDE_CM,
    rgb_u8: np.ndarray | None = None,
    anns: list[dict[str, Any]] | None = None,
    focal_px: float | None = None,
) -> ds.SurfaceMount | None:
    """Find a non-overhanging flat wall area that can physically hold a square poster."""
    depth = np.asarray(depth_m, dtype=np.float32)
    if depth.shape[:2] != (img_h, img_w):
        depth = cv2.resize(depth, (img_w, img_h), interpolation=cv2.INTER_LINEAR)
    focal = float(focal_px) if focal_px is not None else 0.9 * float(max(img_h, img_w))
    normals = ds.estimate_normals_from_depth(depth, focal_px=focal)
    wall_mask = (
        (np.abs(normals[..., 1]) < 0.34)
        & (normals[..., 2] > 0.58)
        & (depth >= 1.4)
        & (depth <= 8.5)
    )
    if float(wall_mask.mean()) < 0.04:
        return None
    gray = (
        cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
        if rgb_u8 is not None
        else None
    )
    gradient = (
        np.hypot(
            cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3),
            cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3),
        )
        if gray is not None
        else None
    )
    laplacian = np.abs(cv2.Laplacian(gray, cv2.CV_32F, ksize=3)) if gray is not None else None
    x_norm, y_norm = ds._norm_grid(img_h, img_w)
    furniture, avoid, _ = ds._parse_coco_boxes(anns, img_w, img_h)
    centers = [
        (float(cx), float(cy))
        for cy in np.linspace(0.16, 0.80, 9)
        for cx in np.linspace(0.16, 0.84, 11)
    ]
    centers.extend(
        (float(np.clip(0.5 * (x1 + x2), 0.16, 0.84)), float(np.clip(y1 - 0.22, 0.16, 0.78)))
        for x1, y1, x2, _ in furniture
    )
    wall_y, wall_x = np.nonzero(wall_mask)
    if len(wall_x):
        centers.append((float(np.mean(wall_x) / img_w), float(np.mean(wall_y) / img_h)))
    best: ds.SurfaceMount | None = None
    min_dim = float(min(img_h, img_w))
    for center_x, center_y in centers:
        cx, cy = int(round(center_x * img_w)), int(round(center_y * img_h))
        radius = max(min(img_h, img_w) // 18, 6)
        seed = wall_mask[
            max(0, cy - radius) : min(img_h, cy + radius),
            max(0, cx - radius) : min(img_w, cx + radius),
        ]
        if int(seed.sum()) < 16:
            continue
        z_wall = float(
            np.median(
                depth[
                    max(0, cy - radius) : min(img_h, cy + radius),
                    max(0, cx - radius) : min(img_w, cx + radius),
                ][seed]
            )
        )
        mount_box: BoxXYXY | None = None
        pixel_box: tuple[int, int, int, int] | None = None
        for _ in range(2):
            side_px = focal * (side_cm / 100.0) / max(z_wall, 1e-3)
            if not (1.4 <= z_wall <= 8.5) or not (0.15 * min_dim <= side_px <= 0.78 * min_dim):
                mount_box = None
                break
            candidate = _candidate_poster_box(center_x, center_y, side_px, img_h, img_w)
            if candidate is None:
                mount_box = None
                break
            mount_box, pixel_box = candidate
            ix1, ix2, iy1, iy2 = pixel_box
            box_valid = wall_mask[iy1:iy2, ix1:ix2]
            if float(box_valid.mean()) < 0.10:
                mount_box = None
                break
            z_wall = float(np.median(depth[iy1:iy2, ix1:ix2][box_valid]))
        if mount_box is None or pixel_box is None:
            continue
        scored = _poster_mount_score(depth, wall_mask, pixel_box, z_wall, x_norm, y_norm)
        if scored is None:
            continue
        plane, base_score, foreground_frac = scored
        ix1, ix2, iy1, iy2 = pixel_box
        mean_gradient = float(gradient[iy1:iy2, ix1:ix2].mean()) if gradient is not None else 0.02
        mean_luma = float(gray[iy1:iy2, ix1:ix2].mean()) if gray is not None else 0.5
        if mean_luma < 0.06 or (mount_box[1] < 0.30 and mean_gradient < 0.030 and mean_luma > 0.78):
            continue
        structure = (
            _interior_structure(gradient[iy1:iy2, ix1:ix2], laplacian[iy1:iy2, ix1:ix2])
            if gradient is not None and laplacian is not None
            else 0.0
        )
        overlap = _poster_covered_frac(mount_box, [*furniture, *avoid])
        score = 1.60 * base_score - 0.45 * mean_gradient - 1.20 * overlap - structure
        if score >= 0.62 and (best is None or score > best.score):
            best = ds.SurfaceMount(
                ds._round_box(mount_box),
                "wall",
                round(z_wall, 4),
                ds._round_plane(plane),
                round(score, 4),
                True,
            )
    return best


def _corner_frames(
    box: BoxXYXY, quad: np.ndarray | None
) -> list[tuple[float, float, float, float]]:
    """Corner centres with their outward bisector, from the projected quad or the box."""
    if quad is None:
        x1, y1, x2, y2 = box
        return [
            (x1, y1, -0.7071, -0.7071),
            (x2, y1, 0.7071, -0.7071),
            (x2, y2, 0.7071, 0.7071),
            (x1, y2, -0.7071, 0.7071),
        ]

    corners = np.asarray(quad, dtype=np.float64).reshape(4, 2)
    frames: list[tuple[float, float, float, float]] = []
    for index in range(4):
        center = corners[index]
        next_vec = corners[(index + 1) % 4] - center
        prev_vec = corners[(index - 1) % 4] - center
        inward = next_vec / max(float(np.linalg.norm(next_vec)), 1e-6)
        inward += prev_vec / max(float(np.linalg.norm(prev_vec)), 1e-6)
        norm = float(np.linalg.norm(inward))
        out_x, out_y = (-inward[0] / norm, -inward[1] / norm) if norm > 1e-6 else (0.0, 0.0)
        frames.append((float(center[0]), float(center[1]), out_x, out_y))

    return frames


def _axis_grids(img_h: int, img_w: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    xs = torch.arange(img_w, device=device, dtype=torch.float32).view(1, 1, 1, img_w) + 0.5
    ys = torch.arange(img_h, device=device, dtype=torch.float32).view(1, 1, img_h, 1) + 0.5

    return xs, ys


def _render_tape_mounts(
    composite: torch.Tensor,
    corners: list[tuple[float, float, float, float]],
    side: float,
    light_rgb: torch.Tensor,
    light_xy: tuple[float, float],
    exposure: float,
    visibility: torch.Tensor | None,
) -> torch.Tensor:
    """Translucent matte tape strips: the ink and wall grain stay visible through them."""
    _, _, img_h, img_w = composite.shape
    xs, ys = _axis_grids(img_h, img_w, composite.device)
    tape_len = max(0.085 * side, 4.0)
    tape_w = max(0.022 * side, 1.5)
    half_w = 0.5 * tape_w
    tint = (light_rgb.new_tensor((0.90, 0.88, 0.84)).view(1, 3, 1, 1) * light_rgb * exposure).clamp(
        0.06, 1.0
    )
    sheen = (light_rgb * exposure).clamp(0.02, 0.85)
    lx, ly = light_xy
    out = composite
    for cx, cy, out_x, out_y in corners:
        ux, uy = -out_y, out_x
        vx, vy = -uy, ux
        up = (xs - cx) * ux + (ys - cy) * uy
        vp = (xs - cx) * vx + (ys - cy) * vy
        tape_a = (1.0 - (up.abs() - 0.5 * tape_len) / 0.9).clamp(0.0, 1.0)
        tape_a = tape_a * (1.0 - (vp.abs() - half_w) / 0.9).clamp(0.0, 1.0)
        lit_side = (vp * (lx * vx + ly * vy) / max(half_w, 0.5)).clamp(0.0, 1.0)
        spec = 0.26 * tape_a * lit_side.square()
        if visibility is not None:
            tape_a, spec = tape_a * visibility, spec * visibility
        frosting = _TAPE_OPACITY * tape_a
        out = out * (1.0 - _TAPE_ADHESIVE * tape_a) * (1.0 - frosting) + tint * frosting
        out = out + spec * sheen

    return out.clamp(0.0, 1.0)


def _render_pin_mounts(
    composite: torch.Tensor,
    corners: list[tuple[float, float, float, float]],
    side: float,
    light_rgb: torch.Tensor,
    light_xy: tuple[float, float],
    exposure: float,
    visibility: torch.Tensor | None,
) -> torch.Tensor:
    """Small metallic pushpin heads with a crisp directional drop shadow."""
    _, _, img_h, img_w = composite.shape
    xs, ys = _axis_grids(img_h, img_w, composite.device)
    radius, inset = min(max(0.010 * side, 1.3), 3.6), 0.022 * side
    metal = (
        light_rgb.new_tensor((0.30, 0.29, 0.28)).view(1, 3, 1, 1) * light_rgb * exposure
    ).clamp(0.05, 0.92)
    lx, ly = light_xy
    out = composite
    for cx, cy, out_x, out_y in corners:
        px, py = cx - out_x * 1.4142 * inset, cy - out_y * 1.4142 * inset
        dist = torch.sqrt((xs - px).pow(2) + (ys - py).pow(2) + 1e-6)
        pin_a = (1.0 - (dist - 0.72 * radius) / 0.55).clamp(0.0, 1.0)
        spec = torch.exp(
            -((xs - px - 0.30 * lx * radius).pow(2) + (ys - py - 0.30 * ly * radius).pow(2))
            / max(0.30 * radius * radius, 0.45)
        )
        shadow_dist = torch.sqrt(
            (xs - px + 0.55 * lx * radius).pow(2)
            + (ys - py - max(-ly, 0.3) * 0.55 * radius).pow(2)
            + 1e-6
        )
        shadow_a = (1.0 - shadow_dist / (1.45 * radius)).clamp(0.0, 1.0) * 0.42
        if visibility is not None:
            pin_a, shadow_a = pin_a * visibility, shadow_a * visibility
        pin_rgb = (metal * 0.82 + spec * 0.50 * light_rgb * exposure).clamp(0.0, 1.0)
        out = out * (1.0 - shadow_a) * (1.0 - pin_a) + pin_rgb * pin_a

    return out.clamp(0.0, 1.0)


def _render_mount_hardware(
    composite: torch.Tensor,
    box: BoxXYXY,
    style: str,
    light_rgb: torch.Tensor,
    light_xy: tuple[float, float],
    exposure: float,
    visibility: torch.Tensor | None,
    quad: np.ndarray | None = None,
) -> torch.Tensor:
    x1, y1, x2, y2 = box
    side = max(x2 - x1, y2 - y1, 4.0)
    corners = _corner_frames(box, quad)
    if style == "tape":
        return _render_tape_mounts(
            composite, corners, side, light_rgb, light_xy, exposure, visibility
        )

    return _render_pin_mounts(composite, corners, side, light_rgb, light_xy, exposure, visibility)
