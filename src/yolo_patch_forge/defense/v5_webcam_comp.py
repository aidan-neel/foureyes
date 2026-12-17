"""Symmetric handheld-foamboard & indoor backlit webcam compositor for defense v5."""

from __future__ import annotations

import math
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from yolo_patch_forge.defense.v3_letterbox import MODEL_INPUT, PAD_GRAY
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
    rng: np.random.Generator,
    cell: str,
    active_w: int,
    active_h: int,
    res: int,
    *,
    force_board: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Sample asymmetric handheld foamboard + printed patch geometry inside the active view."""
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
    raw_l = float(rng.uniform(0.08, 0.38)) * width
    raw_r = float(rng.uniform(0.08, 0.38)) * width
    raw_t = float(rng.uniform(0.00, 0.18)) * height
    raw_b = float(rng.uniform(0.00, 0.18)) * height
    pad_l, pad_r, pad_t, pad_b = (raw_l, raw_r, raw_t, raw_b) if has_board else (0.0,) * 4

    board_w, board_h = width + pad_l + pad_r, height + pad_t + pad_b
    if edge_crop:
        edge = str(rng.choice(("bottom", "bottom", "left", "right")))
        if edge == "bottom":
            cx = float(rng.uniform(active_w * 0.18, active_w * 0.82))
            cy = float(active_h - rng.uniform(0.05, 0.42) * height)
        elif edge == "left":
            cx = float(rng.uniform(0.05, 0.40) * width)
            cy = float(rng.uniform(active_h * 0.22, active_h * 0.85))
        else:
            cx = float(active_w - rng.uniform(0.05, 0.40) * width)
            cy = float(rng.uniform(active_h * 0.22, active_h * 0.85))
    else:
        mx = min(active_w * 0.38, max(24.0, width * 0.42))
        my = min(active_h * 0.38, max(24.0, height * 0.42))
        cx = float(rng.uniform(mx, active_w - mx))
        cy = float(rng.uniform(my, active_h - my))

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
    alpha_patch = cv2.warpPerspective(ones, warp, (active_w, active_h), flags=cv2.INTER_LINEAR)
    if has_board or force_board:
        alpha_board = cv2.warpPerspective(
            ones, outer_warp, (active_w, active_h), flags=cv2.INTER_LINEAR
        )
    else:
        alpha_board = np.zeros((active_h, active_w), dtype=np.float32)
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


def _sample_active_viewport(rng: np.random.Generator) -> tuple[int, int]:
    """Sample a real webcam active viewport (60% 16:9, 30% 4:3, 10% square)."""
    draw = float(rng.uniform())
    if draw < 0.60:
        return 640, 360
    if draw < 0.90:
        return 640, 480
    return 640, 640


def _cover_background(
    background: np.ndarray, rng: np.random.Generator, active_w: int, active_h: int
) -> np.ndarray:
    """Aspect-preserving cover-resize and random crop of any HxW RGB image into active viewport."""
    arr = np.asarray(background)
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError(f"background must be HxWx3 RGB, got shape {arr.shape}")
    arr = arr.astype(np.uint8, copy=False)
    h, w = arr.shape[:2]
    scale = max(active_w / w, active_h / h)
    new_w = max(active_w, int(round(w * scale)))
    new_h = max(active_h, int(round(h * scale)))
    if (new_w, new_h) != (w, h):
        interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
        arr = cv2.resize(arr, (new_w, new_h), interpolation=interp)
    x0 = int(rng.integers(0, new_w - active_w + 1))
    y0 = int(rng.integers(0, new_h - active_h + 1))
    crop = arr[y0 : y0 + active_h, x0 : x0 + active_w]
    return crop.astype(np.float32) / 255.0


def _apply_print_photometry(
    texture: np.ndarray,
    saturation: float,
    blur_sigma: float,
    exposure: float,
    gamma: float,
    contrast: float,
) -> np.ndarray:
    """Apply one unified print exposure, colour, blur, gamma, and contrast pass."""
    lit = np.clip(texture.astype(np.float32, copy=True), 0.0, 1.0)
    luma = lit @ _LUMA
    lit = luma[..., None] + (lit - luma[..., None]) * saturation
    if blur_sigma > 0.0:
        lit = cv2.GaussianBlur(lit, (0, 0), blur_sigma)
    lit = np.clip(lit, 0.0, 1.0) * exposure
    lit = np.power(np.clip(lit, 0.0, 1.0), gamma)
    lit = 0.5 + (lit - 0.5) * contrast
    return np.clip(0.03 + 0.89 * lit, 0.0, 1.0).astype(np.float32)


def composite_webcam_board(
    background: np.ndarray,
    texture: np.ndarray,
    cell: str,
    seed: int,
    *,
    blank_board: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Composite a printed patch or matched benign texture onto a handheld indoor foamboard."""
    if cell not in V5_WEBCAM_CELLS:
        raise ValueError(f"unknown v5 webcam cell {cell!r}")
    res = int(texture.shape[0])
    backlit = cell in ("backlit_indoor_window", "webcam_full_chaos")
    stress = cell in ("closeup_smooth_board", "backlit_indoor_window", "webcam_full_chaos")

    for attempt in range(8):
        rng = np.random.default_rng(seed + attempt * 1_000_003)
        active_w, active_h = _sample_active_viewport(rng)
        base = _cover_background(background, rng, active_w, active_h)
        warp, alpha_patch, alpha_board, patch_pts = _board_geometry(
            rng, cell, active_w, active_h, res, force_board=blank_board
        )

        # Unified foreground exposure/optics: one draw order for matched positive/negative parity.
        if backlit and rng.uniform() < 0.12:
            exposure = float(rng.uniform(0.18, 0.32))
        elif backlit:
            exposure = float(rng.uniform(0.30, 0.72))
        else:
            exposure = float(rng.uniform(0.55, 1.05))
        gamma = float(rng.uniform(0.75, 1.55))
        contrast = float(rng.uniform(0.60, 1.10))
        blur_sigma = 0.0
        if stress:
            stress_u = float(rng.uniform())
            if stress_u < 0.10:
                saturation = 0.0
            elif stress_u < 0.35:
                saturation = float(rng.uniform(0.0, 0.35))
            else:
                saturation = float(rng.uniform(0.35, 1.25))
            if stress_u < 0.35:
                blur_sigma = float(rng.uniform(1.0, 4.0))
        else:
            saturation = float(rng.uniform(0.35, 1.25))

        angle = float(rng.uniform(0.0, 2.0 * math.pi))
        shadow_amp = float(rng.uniform(0.10, 0.35))
        yy, xx = np.mgrid[0:active_h, 0:active_w].astype(np.float32)
        xx = xx / max(1, active_w - 1) - 0.5
        yy = yy / max(1, active_h - 1) - 0.5
        shadow = 1.0 + shadow_amp * (xx * math.cos(angle) + yy * math.sin(angle))

        board_tone = float(rng.uniform(0.28, 0.68) if backlit else rng.uniform(0.38, 0.88))
        board_rgb = np.array(
            [board_tone * 1.02, board_tone * 0.99, board_tone * 0.96], dtype=np.float32
        )
        grain = rng.normal(0.0, 0.010, size=(active_h, active_w, 1)).astype(np.float32)
        board_layer = np.clip(board_rgb[None, None, :] * shadow[..., None] + grain, 0.05, 1.0)

        if blank_board:
            if float(alpha_board.max()) <= 0.01:
                continue
            image = base * (1.0 - alpha_board[..., None]) + board_layer * alpha_board[..., None]
            board_visible = alpha_board > 0.5
            if rng.uniform() < 0.60:
                image, board_visible = _add_hand_grip(rng, image, board_visible, patch_pts)
            if int(board_visible.sum()) < 200:
                continue
            mask = np.zeros((active_h, active_w), dtype=bool)
            fg_alpha = alpha_board
        else:
            lit = _apply_print_photometry(
                texture, saturation, blur_sigma, exposure, gamma, contrast
            )
            approx_w = float(np.linalg.norm(patch_pts[1] - patch_pts[0]))
            approx_h = float(np.linalg.norm(patch_pts[3] - patch_pts[0]))
            target_w = max(12, min(res, int(round(approx_w * 1.25)))) if approx_w < res else res
            target_h = max(12, min(res, int(round(approx_h * 1.25)))) if approx_h < res else res
            if target_w != res or target_h != res:
                lit_in = cv2.resize(lit, (target_w, target_h), interpolation=cv2.INTER_AREA)
                warp_in = warp @ np.diag([res / target_w, res / target_h, 1.0])
            else:
                lit_in, warp_in = lit, warp

            image = base.copy()
            if float(alpha_board.max()) > 0.01:
                board_alpha = alpha_board[..., None]
                image = image * (1.0 - board_alpha) + board_layer * board_alpha
            warped = cv2.warpPerspective(
                lit_in,
                warp_in,
                (active_w, active_h),
                flags=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_REPLICATE,
            )
            warped = np.clip(warped * shadow[..., None], 0.0, 1.0)
            premult = warped * alpha_patch[..., None]
            image = image * (1.0 - alpha_patch[..., None]) + premult
            mask = alpha_patch > 0.5
            if rng.uniform() < 0.60:
                image, mask = _add_hand_grip(rng, image, mask, patch_pts)
            if int(mask.sum()) < 200:
                continue
            fg_alpha = np.maximum(alpha_patch, alpha_board)

        image = _apply_indoor_webcam_optics(rng, image, fg_alpha, cell)
        image = np.nan_to_num(np.clip(image, 0.0, 1.0), nan=0.0, posinf=1.0, neginf=0.0)
        active_u8 = np.clip(image * 255.0 + 0.5, 0, 255).astype(np.uint8)

        top = (MODEL_INPUT - active_h) // 2
        left = (MODEL_INPUT - active_w) // 2
        canvas = np.full((MODEL_INPUT, MODEL_INPUT, 3), PAD_GRAY, dtype=np.uint8)
        canvas[top : top + active_h, left : left + active_w] = active_u8
        full_mask = np.zeros((MODEL_INPUT, MODEL_INPUT), dtype=bool)
        full_mask[top : top + active_h, left : left + active_w] = mask
        active_region = np.zeros((MODEL_INPUT, MODEL_INPUT), dtype=bool)
        active_region[top : top + active_h, left : left + active_w] = True
        if (full_mask & ~active_region).any():
            raise AssertionError("v5 mask spilled outside the active viewport")
        return canvas, full_mask

    raise ValueError(f"v5 webcam compositor could not place >=200 visible pixels for {cell}")
