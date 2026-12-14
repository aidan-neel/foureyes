"""Monocular metric-depth support surface detection, 61 cm scaling, and foreground occlusion."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

import cv2
import numpy as np

MountKind = Literal["wall", "rail", "table"]

_FURNITURE_IDS = frozenset((15, 62, 63, 65, 67))
_FOCAL_AVOID_IDS = frozenset((2, 3, 4, 6, 7, 8, 11, 13, 44, 47, 51, 72, 73, 74, 76, 77, 78, 84))
_SEAT_IDS = frozenset((62, 63, 65))


@dataclass(frozen=True)
class SurfaceMount:
    """Detected physical support mount for placing a metric-scaled FPI banner."""

    box_norm: tuple[float, float, float, float]
    mount_kind: MountKind
    wall_depth_m: float
    plane_abc: tuple[float, float, float]
    score: float
    valid: bool


def estimate_normals_from_depth(depth_m: np.ndarray, focal_px: float | None = None) -> np.ndarray:
    """Back-project metric depth `(H, W)` into 3D and return camera-facing unit normals `(H, W, 3)`.

    Camera axes are `(X right, Y down, Z forward)`. Any normal with `N_z < 0` is flipped so all
    returned unit normals satisfy `N_z >= 0` (facing toward the camera).
    """
    z_raw = np.asarray(depth_m, dtype=np.float32)
    if z_raw.ndim != 2 or z_raw.shape[0] < 4 or z_raw.shape[1] < 4:
        raise ValueError(f"depth_m must be 2D with shape >= (4, 4), got {z_raw.shape}")

    h, w = z_raw.shape
    f = float(focal_px) if focal_px is not None else 0.9 * float(max(h, w))
    z_smooth = cv2.bilateralFilter(np.maximum(z_raw, 0.05), d=5, sigmaColor=0.18, sigmaSpace=2.5)

    xs = np.arange(w, dtype=np.float32) + 0.5 - 0.5 * w
    ys = np.arange(h, dtype=np.float32) + 0.5 - 0.5 * h
    xg, yg = np.meshgrid(xs, ys)
    pts = np.stack((xg * z_smooth / f, yg * z_smooth / f, z_smooth), axis=-1)

    dp_dy = np.gradient(pts, axis=0)
    dp_dx = np.gradient(pts, axis=1)
    normals = np.cross(dp_dx, dp_dy)
    norms = np.linalg.norm(normals, axis=-1, keepdims=True)
    normals = normals / np.maximum(norms, 1e-8)

    flip = normals[..., 2] < 0.0
    normals[flip] *= -1.0

    return normals.astype(np.float32)


def _round_plane(p: tuple[float, float, float]) -> tuple[float, float, float]:
    return (round(p[0], 5), round(p[1], 5), round(p[2], 5))


def _round_box(b: tuple[float, float, float, float]) -> tuple[float, float, float, float]:
    return (round(b[0], 4), round(b[1], 4), round(b[2], 4), round(b[3], 4))


def _fit_plane_abc(x_n: np.ndarray, y_n: np.ndarray, z: np.ndarray) -> tuple[float, float, float]:
    coef, _, _, _ = np.linalg.lstsq(np.stack((x_n, y_n, np.ones_like(x_n)), axis=-1), z, rcond=None)
    return (float(coef[0]), float(coef[1]), float(coef[2]))


def _eval_plane(p: tuple[float, float, float], x_n: np.ndarray, y_n: np.ndarray) -> np.ndarray:
    return p[0] * x_n + p[1] * y_n + p[2]


def _norm_box_indices(
    cx_n: float, y1_px: float, side_px: float, w: int, h: int, *, center_y: bool
) -> tuple[tuple[float, float, float, float], tuple[int, int, int, int]] | None:
    x1_n, x2_n = (cx_n * w - 0.5 * side_px) / w, (cx_n * w + 0.5 * side_px) / w
    y1_n = (y1_px - 0.5 * side_px) / h if center_y else y1_px / h
    y2_n = y1_n + side_px / h
    if min(x1_n, y1_n) < 0.04 or max(x2_n, y2_n) > 0.96:
        return None
    ix1, ix2 = max(0, int(round(x1_n * w))), min(w, int(round(x2_n * w)))
    iy1, iy2 = max(0, int(round(y1_n * h))), min(h, int(round(y2_n * h)))
    if ix2 <= ix1 + 6 or iy2 <= iy1 + 6:
        return None
    return (x1_n, y1_n, x2_n, y2_n), (ix1, ix2, iy1, iy2)


def _norm_grid(h: int, w: int) -> tuple[np.ndarray, np.ndarray]:
    xs = (np.arange(w, dtype=np.float32) + 0.5) / float(w)
    ys = (np.arange(h, dtype=np.float32) + 0.5) / float(h)

    return np.meshgrid(xs, ys)


def _box_overlap_frac(
    box: tuple[float, float, float, float], targets: list[tuple[float, float, float, float]]
) -> float:
    if not targets:
        return 0.0
    x1, y1, x2, y2 = box
    area = max((x2 - x1) * (y2 - y1), 1e-6)
    worst = 0.0
    for tx1, ty1, tx2, ty2 in targets:
        iw = max(0.0, min(x2, tx2) - max(x1, tx1))
        ih = max(0.0, min(y2, ty2) - max(y1, ty1))
        t_area = max((tx2 - tx1) * (ty2 - ty1), 1e-6)
        worst = max(worst, (iw * ih) / min(area, t_area))

    return worst


_BoxList = list[tuple[float, float, float, float]]


def _parse_coco_boxes(
    anns: list[dict[str, Any]] | None, w: int, h: int
) -> tuple[_BoxList, _BoxList, _BoxList]:
    furniture, avoid, seats = [], [], []
    for ann in anns or ():
        raw = ann.get("bbox")
        if not isinstance(raw, list) or len(raw) < 4:
            continue
        bx, by, bw, bh = (float(v) for v in raw[:4])
        box, cid = (bx / w, by / h, (bx + bw) / w, (by + bh) / h), int(ann.get("category_id", -1))
        if cid in _FURNITURE_IDS:
            furniture.append(box)
        if cid in _FOCAL_AVOID_IDS:
            avoid.append(box)
        if cid in _SEAT_IDS:
            seats.append(box)
    return furniture, avoid, seats


def _candidate_centers(
    vert_mask: np.ndarray, furniture: list[tuple[float, float, float, float]]
) -> list[tuple[float, float]]:
    centers = [
        (float(cx_n), float(cy_n))
        for cy_n in np.linspace(0.14, 0.80, 9)
        for cx_n in np.linspace(0.14, 0.86, 11)
    ]
    for fx1, fy1, fx2, _ in furniture:
        fcx = 0.5 * (fx1 + fx2)
        for off in (-0.10, 0.0, 0.10):
            centers.append(
                (float(np.clip(fcx + off, 0.14, 0.86)), float(np.clip(fy1 - 0.18, 0.14, 0.78)))
            )

    ys, xs = np.nonzero(vert_mask)
    if len(xs) >= 64:
        h, w = vert_mask.shape
        centers.append((float(np.mean(xs) / w), float(np.mean(ys) / h)))

    return centers


def _eval_vertical_candidate(
    cx_n: float,
    cy_n: float,
    *,
    depth_m: np.ndarray,
    vert_mask: np.ndarray,
    gray: np.ndarray,
    grad: np.ndarray,
    xn: np.ndarray,
    yn: np.ndarray,
    side_cm: float,
    f: float,
    furniture: list[tuple[float, float, float, float]],
    avoid: list[tuple[float, float, float, float]],
    seats: list[tuple[float, float, float, float]],
) -> SurfaceMount | None:
    h, w = depth_m.shape
    cx, cy = int(round(cx_n * w)), int(round(cy_n * h))
    r = max(min(h, w) // 18, 8)
    patch_v = vert_mask[max(0, cy - r) : min(h, cy + r), max(0, cx - r) : min(w, cx + r)]
    if int(patch_v.sum()) < 16:
        return None

    patch_z = depth_m[max(0, cy - r) : min(h, cy + r), max(0, cx - r) : min(w, cx + r)][patch_v]
    z_wall = float(np.percentile(patch_z, 65))

    for _ in range(2):
        if not (1.0 <= z_wall <= 6.8):
            return None
        side_px = f * (side_cm / 100.0) / z_wall
        if not (0.14 * h <= side_px <= 0.55 * h) or side_px > 0.88 * w:
            return None
        boxed = _norm_box_indices(cx_n, cy_n * h, side_px, w, h, center_y=True)
        if boxed is None:
            return None
        cand_box, (ix1, ix2, iy1, iy2) = boxed
        v_box = vert_mask[iy1:iy2, ix1:ix2]
        if float(v_box.mean()) < 0.34 or int(v_box.sum()) < 48:
            return None
        z_wall = float(np.percentile(depth_m[iy1:iy2, ix1:ix2][v_box], 65))
    x1_n, y1_n, x2_n, y2_n = cand_box

    z_box = depth_m[iy1:iy2, ix1:ix2]
    xn_box, yn_box = xn[iy1:iy2, ix1:ix2], yn[iy1:iy2, ix1:ix2]
    support = v_box & (np.abs(z_box - z_wall) <= max(0.18 * z_wall, 0.22))
    if int(support.sum()) < 36:
        return None
    plane_abc = _fit_plane_abc(xn_box[support], yn_box[support], z_box[support])
    z_plane = _eval_plane(plane_abc, xn_box, yn_box)
    in_plane = v_box & (np.abs(z_box - z_plane) < 0.14 * z_wall)
    if int(in_plane.sum()) < 36:
        return None
    plane_abc = _fit_plane_abc(xn_box[in_plane], yn_box[in_plane], z_box[in_plane])
    if abs(plane_abc[0]) > 1.8 * z_wall or abs(plane_abc[1]) > 0.65 * z_wall:
        return None

    z_plane = _eval_plane(plane_abc, xn_box, yn_box)
    in_plane = v_box & (np.abs(z_box - z_plane) < 0.14 * z_wall)
    inlier_frac = float(in_plane.mean())
    if inlier_frac < 0.44:
        return None

    fg_occ = z_box < (z_plane - max(0.10 * z_wall, 0.14))
    fg_frac = float(fg_occ.mean())
    bot_fg = float(fg_occ[fg_occ.shape[0] // 2 :, :].mean())
    behind_frac = float((z_box > (z_plane + 0.18 * z_wall)).mean())
    if fg_frac > 0.45 or behind_frac > 0.25:
        return None

    mean_grad = float(grad[iy1:iy2, ix1:ix2].mean())
    mean_luma = float(gray[iy1:iy2, ix1:ix2].mean())
    if mean_luma < 0.06 or (y1_n < 0.32 and mean_grad < 0.032 and mean_luma > 0.78):
        return None

    rmse = float(np.sqrt(np.mean((z_box[in_plane] - z_plane[in_plane]) ** 2)))
    fg_bonus = (
        0.12 if (0.03 <= fg_frac <= 0.30 and bot_fg <= 0.38) else -0.25 * max(0.0, fg_frac - 0.30)
    )
    furn_bonus = (
        0.10
        if any(
            x2_n > fx1 and x1_n < fx2 and abs(y2_n - fy1) < 0.14 for fx1, fy1, fx2, _ in furniture
        )
        else 0.0
    )
    avoid_pen = 0.65 * _box_overlap_frac(cand_box, avoid)
    if y1_n > 0.42:
        avoid_pen += 0.55 * _box_overlap_frac(cand_box, seats)
    if cy_n > 0.74:
        avoid_pen += 0.35

    surround_v = float(
        vert_mask[max(0, iy1 - 12) : min(h, iy2 + 12), max(0, ix1 - 12) : min(w, ix2 + 12)].mean()
    )
    mount_kind: MountKind = "rail" if (behind_frac > 0.08 or surround_v < 0.42) else "wall"
    score = (
        1.6 * inlier_frac
        - 1.4 * (rmse / z_wall)
        - 1.8 * mean_grad
        + fg_bonus
        + furn_bonus
        - avoid_pen
    )
    if score < 0.55:
        return None

    return SurfaceMount(
        box_norm=_round_box(cand_box),
        mount_kind=mount_kind,
        wall_depth_m=round(z_wall, 4),
        plane_abc=_round_plane(plane_abc),
        score=round(score, 4),
        valid=True,
    )


def _find_table_edge_mounts(
    depth_m: np.ndarray,
    normals: np.ndarray,
    gray: np.ndarray,
    grad: np.ndarray,
    xn: np.ndarray,
    yn: np.ndarray,
    side_cm: float,
    f: float,
    furniture: list[tuple[float, float, float, float]],
) -> list[SurfaceMount]:
    h, w = depth_m.shape
    horiz_top = (np.abs(normals[..., 1]) > 0.65) & (depth_m >= 1.0) & (depth_m <= 4.5)
    if float(horiz_top.mean()) < 0.02 and not furniture:
        return []

    mounts: list[SurfaceMount] = []
    x_centers = [float(v) for v in np.linspace(0.20, 0.80, 7)] + [
        0.5 * (a + c) for a, _, c, _ in furniture
    ]
    for cx_n in x_centers:
        col = int(np.clip(round(cx_n * w), 4, w - 5))
        c0, c1 = max(0, col - 8), min(w, col + 8)
        ys = np.nonzero(horiz_top[:, c0:c1].any(axis=1))[0]
        if len(ys) < 8:
            continue
        y_edge = int(np.percentile(ys, 90))
        y0 = max(0, y_edge - 8)
        top_m = horiz_top[y0 : y_edge + 1, c0:c1]
        if not top_m.any():
            continue
        z_edge = float(np.median(depth_m[y0 : y_edge + 1, c0:c1][top_m]))
        side_px = f * (side_cm / 100.0) / max(z_edge, 1e-3)
        if (
            not (1.0 <= z_edge <= 4.5)
            or not (0.14 * h <= side_px <= 0.55 * h)
            or side_px > 0.88 * w
        ):
            continue
        boxed = _norm_box_indices(cx_n, y_edge - 0.14 * side_px, side_px, w, h, center_y=False)
        if boxed is None:
            continue
        cand_box, (ix1, ix2, iy1, iy2) = boxed
        y_drop = min(h, max(iy1 + 4, y_edge + 2))
        if iy2 <= y_drop + 6:
            continue

        top_cov = float(horiz_top[iy1:y_drop, ix1:ix2].mean())
        z_below, n_below = depth_m[y_drop:iy2, ix1:ix2], normals[y_drop:iy2, ix1:ix2]
        front_or_drop = (z_below >= z_edge - 0.14) & (
            (np.abs(n_below[..., 1]) < 0.55) | (z_below > z_edge + 0.05)
        )
        if (
            top_cov < 0.25
            or float(front_or_drop.mean()) < 0.55
            or float((z_below < z_edge - max(0.10 * z_edge, 0.14)).mean()) > 0.35
            or float(gray[iy1:iy2, ix1:ix2].mean()) < 0.06
        ):
            continue

        vf = (np.abs(n_below[..., 1]) < 0.45) & (n_below[..., 2] > 0.50)
        plane_abc = (
            _fit_plane_abc(xn[y_drop:iy2, ix1:ix2][vf], yn[y_drop:iy2, ix1:ix2][vf], z_below[vf])
            if int(vf.sum()) >= 24
            else (0.0, 0.0, z_edge)
        )
        in_furn = any(
            fx1 <= cx_n <= fx2 and fy1 <= y_edge / h <= fy2 for fx1, fy1, fx2, fy2 in furniture
        )
        score = (
            0.72
            + (0.18 if in_furn else 0.0)
            + 0.25 * min(top_cov, 0.8)
            - 1.2 * float(grad[iy1:iy2, ix1:ix2].mean())
        )
        if score >= 0.50:
            mounts.append(
                SurfaceMount(
                    box_norm=_round_box(cand_box),
                    mount_kind="table",
                    wall_depth_m=round(z_edge, 4),
                    plane_abc=_round_plane(plane_abc),
                    score=round(score, 4),
                    valid=True,
                )
            )

    return mounts


def find_best_support_mount(
    rgb_u8: np.ndarray,
    depth_m: np.ndarray,
    anns: list[dict[str, Any]] | None = None,
    *,
    side_cm: float = 61.0,
    focal_px: float | None = None,
) -> SurfaceMount | None:
    """Find the best physically plausible vertical/table mount for a `side_cm` banner, or None."""
    z_map = np.asarray(depth_m, dtype=np.float32)
    h, w = z_map.shape[:2]
    f = float(focal_px) if focal_px is not None else 0.9 * float(max(h, w))
    normals = estimate_normals_from_depth(z_map, focal_px=f)
    vert_mask = (
        (np.abs(normals[..., 1]) < 0.36)
        & (normals[..., 2] > 0.55)
        & (z_map >= 1.0)
        & (z_map <= 6.8)
    )
    gray = cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    grad = np.hypot(
        cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    )
    xn, yn = _norm_grid(h, w)
    furniture, avoid, seats = _parse_coco_boxes(anns, w, h)

    cands: list[SurfaceMount] = []
    if float(vert_mask.mean()) >= 0.03:
        for cx_n, cy_n in _candidate_centers(vert_mask, furniture):
            m = _eval_vertical_candidate(
                cx_n,
                cy_n,
                depth_m=z_map,
                vert_mask=vert_mask,
                gray=gray,
                grad=grad,
                xn=xn,
                yn=yn,
                side_cm=side_cm,
                f=f,
                furniture=furniture,
                avoid=avoid,
                seats=seats,
            )
            if m is not None:
                cands.append(m)

    cands.extend(_find_table_edge_mounts(z_map, normals, gray, grad, xn, yn, side_cm, f, furniture))
    return max(cands, key=lambda m: m.score) if cands else None


def compute_foreground_occlusion_mask(
    depth_m: np.ndarray, plane_abc: tuple[float, float, float], wall_depth_m: float
) -> np.ndarray:
    """Return a crisp soft `[0, 1]` float32 mask of foreground objects in front of `plane_abc`."""
    z_map = np.asarray(depth_m, dtype=np.float32)
    h, w = z_map.shape
    xn, yn = _norm_grid(h, w)
    z_plane = _eval_plane(plane_abc, xn, yn)
    margin = max(0.10 * float(wall_depth_m), 0.14)
    fg = np.clip((z_plane - margin - z_map) / 0.08, 0.0, 1.0).astype(np.float32)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, kernel)
    fg = cv2.GaussianBlur(fg, (3, 3), 0.7)

    return np.clip(fg, 0.0, 1.0).astype(np.float32)


def compute_fni_foreground_occluder_mask(
    depth_m: np.ndarray,
    torso_depth_m: float,
    torso_mask: np.ndarray,
    *,
    margin_frac: float = 0.14,
    margin_m: float = 0.22,
    dilation_frac: float = 0.18,
) -> np.ndarray:
    """Soft `[0, 1]` mask of everything strictly nearer to the camera than a person's torso.

    Metric depth on a walking person puts an adjacent person, a bicycle, or a raised phone in
    front of the torso plane. Those pixels have to occlude a held board instead of sitting
    behind it. Speckle from monocular depth is dropped by an area filter, and the result is
    limited to a dilated torso region so distant background never becomes an occluder.
    """
    z_map = np.asarray(depth_m, dtype=np.float32)
    h, w = z_map.shape
    torso_depth = float(torso_depth_m)
    margin = max(margin_frac * torso_depth, margin_m)
    near = np.clip((torso_depth - margin - z_map) / 0.10, 0.0, 1.0)
    region = np.asarray(torso_mask, dtype=np.float32) > 0.5
    if region.shape != (h, w):
        resized = cv2.resize(region.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST)
        region = resized > 0
    if region.any():
        ys, xs = np.nonzero(region)
        span = max(float(xs.max() - xs.min()), float(ys.max() - ys.min()), 4.0)
        rad = max(int(round(dilation_frac * span)), 2)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * rad + 1, 2 * rad + 1))
        region = cv2.dilate(region.astype(np.uint8), kernel) > 0
    near = near * region
    count, labels, stats, _ = cv2.connectedComponentsWithStats(
        (near > 0.5).astype(np.uint8), connectivity=8
    )
    keep = np.zeros_like(near)
    min_area = max(int(0.002 * h * w), 24)
    for index in range(1, count):
        if int(stats[index, cv2.CC_STAT_AREA]) >= min_area:
            keep[labels == index] = 1.0
    near = cv2.GaussianBlur(near * keep, (3, 3), 0.8)

    return np.clip(near, 0.0, 1.0).astype(np.float32)
