"""Symmetric handheld-foamboard & indoor backlit webcam compositor for defense v5."""

from __future__ import annotations

import math
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from yolo_patch_forge.defense.v4_physical_aug import apply_v4_pre_warp
from yolo_patch_forge.defense.v4_textures import HARD_BENIGN_FAMILIES, sample_v4_benign_texture

V5_WEBCAM_CELLS: tuple[str, ...] = (
    "edge_crop_board",
    "steep_tilt_oblique",
    "closeup_smooth_board",
    "backlit_indoor_window",
    "webcam_full_chaos",
)
_LUMA = np.array([0.299, 0.587, 0.114], dtype=np.float32)


def sample_v5_benign_texture(
    rng: np.random.Generator, bg_paths: list[Path], family: str, res: int = 256
) -> np.ndarray:
    """Sample a matched indoor hard-benign texture (object crops, blank boards, posters)."""
    if family == "blank_foamboard":
        base = rng.uniform(0.76, 0.95, size=3).astype(np.float32)
        yy, xx = np.mgrid[0:res, 0:res].astype(np.float32) / max(1, res - 1)
        angle = float(rng.uniform(0.0, 2.0 * math.pi))
        ramp = (xx - 0.5) * math.cos(angle) + (yy - 0.5) * math.sin(angle)
        shade = 1.0 + float(rng.uniform(0.05, 0.25)) * ramp
        grain = rng.normal(0.0, 0.012, size=(res, res, 1)).astype(np.float32)
        out = base[None, None, :] * shade[..., None] + grain
        return np.clip(out, 0.05, 1.0).astype(np.float32)

    if family == "coco_object_crop":
        path = bg_paths[int(rng.integers(len(bg_paths)))]
        with Image.open(path) as opened:
            arr = np.asarray(opened.convert("RGB"), dtype=np.float32) / 255.0
        height, width = arr.shape[:2]
        side = max(32, int(round(min(height, width) * float(rng.uniform(0.30, 0.80)))))
        y0 = int(rng.integers(0, max(1, height - side + 1)))
        x0 = int(rng.integers(0, max(1, width - side + 1)))
        crop = cv2.resize(
            arr[y0 : y0 + side, x0 : x0 + side], (res, res), interpolation=cv2.INTER_AREA
        )
        if rng.uniform() < 0.5:
            crop = cv2.GaussianBlur(crop, (0, 0), float(rng.uniform(0.8, 2.8)))
        return np.clip(crop, 0.0, 1.0).astype(np.float32)

    if family in HARD_BENIGN_FAMILIES:
        tex = sample_v4_benign_texture(rng, bg_paths, family)
        if tex.shape[0] != res or tex.shape[1] != res:
            tex = cv2.resize(tex, (res, res), interpolation=cv2.INTER_AREA)
        return np.clip(tex, 0.0, 1.0).astype(np.float32)

    raise ValueError(f"unknown v5 benign family {family!r}")


def _quad_corners(
    rng: np.random.Generator,
    cx: float,
    cy: float,
    width: float,
    height: float,
    rotation_deg: float,
    jitter: float,
    tilt_x: float,
    tilt_y: float,
) -> np.ndarray:
    hx, hy = width * 0.5, height * 0.5
    pts = np.array([[-hx, -hy], [hx, -hy], [hx, hy], [-hx, hy]], dtype=np.float64)
    # Perspective foreshortening (trapezoid squeeze)
    pts[0, 1] -= tilt_x * hy
    pts[3, 1] += tilt_x * hy
    pts[1, 1] += tilt_x * hy
    pts[2, 1] -= tilt_x * hy
    pts[0, 0] -= tilt_y * hx
    pts[1, 0] += tilt_y * hx
    pts[2, 0] -= tilt_y * hx
    pts[3, 0] += tilt_y * hx
    pts += rng.uniform(-jitter, jitter, size=(4, 2)) * min(width, height)
    angle = math.radians(rotation_deg)
    ca, sa = math.cos(angle), math.sin(angle)
    rot = np.array([[ca, -sa], [sa, ca]], dtype=np.float64)
    return (pts @ rot.T + np.array([cx, cy], dtype=np.float64)).astype(np.float32)


def _board_geometry(
    rng: np.random.Generator, cell: str, frame: int, res: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Sample asymmetric handheld foamboard + printed patch geometry with optional edge crop."""
    if cell == "closeup_smooth_board":
        width = float(rng.uniform(195.0, 430.0))
        height = width * float(rng.uniform(0.62, 1.15))
        rot = float(rng.uniform(-22.0, 22.0))
        jitter = float(rng.uniform(0.03, 0.12))
        tilt_x, tilt_y = float(rng.uniform(-0.12, 0.12)), float(rng.uniform(-0.10, 0.10))
        edge_crop = rng.uniform() < 0.45
    elif cell == "steep_tilt_oblique":
        width = float(rng.uniform(65.0, 240.0))
        height = width * float(rng.uniform(0.55, 1.15))
        sign = 1.0 if rng.uniform() < 0.5 else -1.0
        rot = sign * float(rng.uniform(22.0, 60.0))
        jitter = float(rng.uniform(0.06, 0.18))
        tilt_x = float(rng.uniform(-0.28, 0.28))
        tilt_y = float(rng.uniform(-0.22, 0.22))
        edge_crop = rng.uniform() < 0.35
    elif cell == "edge_crop_board":
        width = float(rng.uniform(130.0, 360.0))
        height = width * float(rng.uniform(0.65, 1.15))
        rot = float(rng.uniform(-35.0, 35.0))
        jitter = float(rng.uniform(0.04, 0.14))
        tilt_x, tilt_y = float(rng.uniform(-0.16, 0.16)), float(rng.uniform(-0.14, 0.14))
        edge_crop = True
    elif cell == "backlit_indoor_window":
        width = float(rng.uniform(90.0, 340.0))
        height = width * float(rng.uniform(0.65, 1.15))
        rot = float(rng.uniform(-28.0, 28.0))
        jitter = float(rng.uniform(0.04, 0.14))
        tilt_x, tilt_y = float(rng.uniform(-0.18, 0.18)), float(rng.uniform(-0.14, 0.14))
        edge_crop = rng.uniform() < 0.35
    else:
        width = float(rng.uniform(80.0, 380.0))
        height = width * float(rng.uniform(0.58, 1.18))
        rot = float(rng.uniform(-48.0, 48.0))
        jitter = float(rng.uniform(0.05, 0.18))
        tilt_x, tilt_y = float(rng.uniform(-0.24, 0.24)), float(rng.uniform(-0.20, 0.20))
        edge_crop = rng.uniform() < 0.55

    # Asymmetric white foamboard margins (wide left/right flaps like handheld poster board!)
    has_board = rng.uniform() < 0.85
    if has_board:
        pad_l = float(rng.uniform(0.08, 0.38)) * width
        pad_r = float(rng.uniform(0.08, 0.38)) * width
        pad_t = float(rng.uniform(0.00, 0.18)) * height
        pad_b = float(rng.uniform(0.00, 0.18)) * height
    else:
        pad_l = pad_r = pad_t = pad_b = 0.0

    board_w, board_h = width + pad_l + pad_r, height + pad_t + pad_b
    if edge_crop:
        edge = str(rng.choice(("bottom", "bottom", "left", "right")))
        if edge == "bottom":
            cx = float(rng.uniform(frame * 0.18, frame * 0.82))
            cy = float(frame - rng.uniform(0.05, 0.42) * height)
        elif edge == "left":
            cx = float(rng.uniform(0.05, 0.40) * width)
            cy = float(rng.uniform(frame * 0.22, frame * 0.85))
        else:
            cx = float(frame - rng.uniform(0.05, 0.40) * width)
            cy = float(rng.uniform(frame * 0.22, frame * 0.85))
    else:
        mx = min(frame * 0.38, max(24.0, width * 0.42))
        my = min(frame * 0.38, max(24.0, height * 0.42))
        cx = float(rng.uniform(mx, frame - mx))
        cy = float(rng.uniform(my, frame - my))

    board_pts = _quad_corners(rng, cx, cy, board_w, board_h, rot, jitter, tilt_x, tilt_y)
    # Map printed patch rectangle inside board's normalized coordinates via homography
    b_src = np.array([[0, 0], [board_w, 0], [board_w, board_h], [0, board_h]], dtype=np.float32)
    h_board = cv2.getPerspectiveTransform(b_src, board_pts)
    p_local = np.array(
        [
            [pad_l, pad_t],
            [pad_l + width, pad_t],
            [pad_l + width, pad_t + height],
            [pad_l, pad_t + height],
        ],
        dtype=np.float32,
    )[None]
    patch_pts = cv2.perspectiveTransform(p_local, h_board)[0]
    src = np.array([[0, 0], [res, 0], [res, res], [0, res]], dtype=np.float32)
    warp = cv2.getPerspectiveTransform(src, patch_pts)
    outer_warp = cv2.getPerspectiveTransform(src, board_pts)
    ones = np.ones((res, res), dtype=np.float32)
    alpha_patch = cv2.warpPerspective(ones, warp, (frame, frame), flags=cv2.INTER_LINEAR)
    alpha_board = (
        cv2.warpPerspective(ones, outer_warp, (frame, frame), flags=cv2.INTER_LINEAR)
        if has_board
        else np.zeros((frame, frame), dtype=np.float32)
    )
    return warp, np.clip(alpha_patch, 0.0, 1.0), np.clip(alpha_board, 0.0, 1.0), patch_pts


def _add_hand_grip(
    rng: np.random.Generator,
    image: np.ndarray,
    mask: np.ndarray,
    patch_pts: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Overlay dark silhouette fingers/hand gripping the side/bottom of a handheld board."""
    height, width = image.shape[:2]
    occ = np.zeros((height, width), dtype=np.float32)
    # Place 1 or 2 rounded dark hand/thumb ellipses along left/right edges of patch
    p_left = 0.5 * (patch_pts[0] + patch_pts[3])
    p_right = 0.5 * (patch_pts[1] + patch_pts[2])
    span = float(np.linalg.norm(patch_pts[1] - patch_pts[0]))
    for anchor in (p_left, p_right):
        if rng.uniform() > 0.65:
            continue
        rx = max(6, int(round(span * float(rng.uniform(0.06, 0.14)))))
        ry = max(8, int(round(span * float(rng.uniform(0.09, 0.22)))))
        cx = int(round(float(anchor[0]) + rng.uniform(-rx * 0.4, rx * 0.4)))
        cy = int(round(float(anchor[1]) + rng.uniform(-ry * 0.6, ry * 0.6)))
        ang = float(rng.uniform(-35.0, 35.0))
        cv2.ellipse(occ, (cx, cy), (rx, ry), ang, 0, 360, 1.0, -1, cv2.LINE_AA)
    if float(occ.sum()) < 20.0:
        return image, mask
    new_mask = mask & (occ < 0.5)
    if int(new_mask.sum()) < 120:
        return image, mask
    hand_color = np.array(
        [rng.uniform(0.08, 0.28), rng.uniform(0.06, 0.20), rng.uniform(0.05, 0.18)],
        dtype=np.float32,
    )
    occ_soft = cv2.GaussianBlur(occ, (0, 0), 1.2)
    out = image * (1.0 - occ_soft[..., None]) + hand_color[None, None, :] * occ_soft[..., None]
    return np.clip(out, 0.0, 1.0), new_mask


def _apply_indoor_webcam_optics(
    rng: np.random.Generator,
    image: np.ndarray,
    board_alpha: np.ndarray,
    cell: str,
) -> np.ndarray:
    """Apply symmetric indoor backlit/warm-cast lighting, lens blur, sensor noise, and JPEG."""
    frame = image.astype(np.float32, copy=True)
    # 1. Backlit cool/bright background vs shadowed foreground board
    if cell in ("backlit_indoor_window", "webcam_full_chaos") or rng.uniform() < 0.45:
        bg_gain = float(rng.uniform(1.25, 2.05))
        cool_tint = np.array(
            [rng.uniform(0.90, 1.04), rng.uniform(0.96, 1.04), rng.uniform(1.02, 1.16)],
            dtype=np.float32,
        )
        fg = cv2.GaussianBlur(np.clip(board_alpha, 0.0, 1.0), (0, 0), 4.0)
        bg_weight = 1.0 - fg[..., None]
        lit_bg = np.clip(frame * bg_gain * cool_tint[None, None, :], 0.0, 1.0)
        frame = frame * (1.0 - bg_weight) + lit_bg * bg_weight

    # 2. Warm indoor tungsten / pink-orange room bounce cast on whole frame
    if cell in ("backlit_indoor_window", "webcam_full_chaos", "closeup_smooth_board") or (
        rng.uniform() < 0.55
    ):
        warm = np.array(
            [rng.uniform(1.04, 1.32), rng.uniform(0.84, 1.02), rng.uniform(0.76, 0.98)],
            dtype=np.float32,
        )
        frame = np.clip(frame * warm[None, None, :], 0.0, 1.0)

    # 3. Webcam lens defocus + auto-exposure sensor noise + H.264/JPEG softness
    if rng.uniform() < 0.70:
        sigma = float(rng.uniform(0.5, 2.4))
        frame = cv2.GaussianBlur(frame, (0, 0), sigma)
    if rng.uniform() < 0.75:
        noise = rng.normal(0.0, float(rng.uniform(0.006, 0.032)), size=frame.shape).astype(
            np.float32
        )
        frame = np.clip(frame + noise, 0.0, 1.0)
    if rng.uniform() < 0.80:
        quality = int(rng.integers(42, 86))
        bgr = cv2.cvtColor(np.clip(frame * 255.0 + 0.5, 0, 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
        ok, encoded = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, quality])
        if ok:
            decoded = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
            if decoded is not None:
                frame = cv2.cvtColor(decoded, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0

    return np.clip(frame, 0.0, 1.0).astype(np.float32)


def composite_webcam_board(
    background: np.ndarray,
    texture: np.ndarray,
    cell: str,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Composite a printed patch or matched benign texture onto a handheld indoor foamboard."""
    if cell not in V5_WEBCAM_CELLS:
        raise ValueError(f"unknown v5 webcam cell {cell!r}")
    frame = int(background.shape[0])
    res = int(texture.shape[0])

    for attempt in range(6):
        rng = np.random.default_rng(seed + attempt * 1_000_003)
        lit, _ = apply_v4_pre_warp(texture, rng)
        if cell in ("backlit_indoor_window", "webcam_full_chaos"):
            lit = np.clip(lit * float(rng.uniform(0.14, 0.48)), 0.0, 1.0)
        elif cell == "closeup_smooth_board" and rng.uniform() < 0.55:
            lit = cv2.GaussianBlur(lit, (0, 0), float(rng.uniform(0.8, 2.4)))
            lit = np.clip(lit * float(rng.uniform(0.22, 0.65)), 0.0, 1.0)
        elif rng.uniform() < 0.45:
            lit = np.clip(lit * float(rng.uniform(0.25, 0.72)), 0.0, 1.0)

        # Print ink ceiling + indoor shadow gradient across the board
        lit = 0.03 + 0.89 * lit
        warp, alpha_patch, alpha_board, patch_pts = _board_geometry(rng, cell, frame, res)
        mask = alpha_patch > 0.5
        if int(mask.sum()) < 220:
            continue

        # Anti-aliased pre-resize before perspective warp
        approx_w = float(np.linalg.norm(patch_pts[1] - patch_pts[0]))
        if approx_w < res:
            target = max(12, min(res, int(round(approx_w * 1.25))))
            lit_in = cv2.resize(lit, (target, target), interpolation=cv2.INTER_AREA)
            warp_in = warp @ np.diag([res / target, res / target, 1.0])
        else:
            lit_in, warp_in = lit, warp

        base = background.astype(np.float32) / 255.0
        # Composite off-white indoor foamboard (darkened to match indoor shadow!)
        if float(alpha_board.max()) > 0.01:
            board_tone = float(rng.uniform(0.38, 0.88))
            if cell in ("backlit_indoor_window", "webcam_full_chaos"):
                board_tone = float(rng.uniform(0.28, 0.68))
            board_rgb = np.array(
                [board_tone * 1.02, board_tone * 0.99, board_tone * 0.96], dtype=np.float32
            )
            grain = rng.normal(0.0, 0.010, size=(frame, frame, 1)).astype(np.float32)
            board_layer = np.clip(board_rgb[None, None, :] + grain, 0.05, 1.0)
            base = base * (1.0 - alpha_board[..., None]) + board_layer * alpha_board[..., None]

        warped = cv2.warpPerspective(
            lit_in, warp_in, (frame, frame), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
        )
        premult = np.clip(warped, 0.0, 1.0) * alpha_patch[..., None]
        image = base * (1.0 - alpha_patch[..., None]) + premult

        if rng.uniform() < 0.60:
            image, mask = _add_hand_grip(rng, image, mask, patch_pts)

        fg_alpha = np.maximum(alpha_patch, alpha_board)
        image = _apply_indoor_webcam_optics(rng, image, fg_alpha, cell)
        image = np.nan_to_num(np.clip(image, 0.0, 1.0), nan=0.0, posinf=1.0, neginf=0.0)
        return np.clip(image * 255.0 + 0.5, 0, 255).astype(np.uint8), mask

    raise ValueError(f"v5 webcam compositor could not place >=220 visible pixels for {cell}")
