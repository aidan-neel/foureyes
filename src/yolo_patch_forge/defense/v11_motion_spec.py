"""Immutable scene spec & sampling helpers for Defense v11 linear-light motion compositor."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any

import cv2
import numpy as np

from yolo_patch_forge.defense import v5_webcam_comp as v5c
from yolo_patch_forge.defense.v6_motion_comp import _rand_vec, _sample_hand, _sample_silhouette

V11_MOTION_CELLS: tuple[str, ...] = (
    "cam_shake_linear",
    "cam_pan_rolling",
    "handheld_fast_linear",
    "handheld_rot_curved",
    "closeup_smooth_motion",
    "dark_lowlight_motion",
)
PAD = 88


@dataclass(frozen=True)
class V11MotionSpec:
    cell: str
    viewport: tuple[int, int]
    bg_crop: tuple[int, int, int, int]
    board_pts: tuple[tuple[float, float], ...]
    patch_pts: tuple[tuple[float, float], ...]
    hand_spec: tuple[tuple[float, ...], ...]
    shadow_angle: float
    motion_params: Mapping[str, Any]
    optics_params: Mapping[str, Any]
    jpeg_q: int | None
    chroma_420: bool = False
    irregular_crop: bool = False
    silhouette_pts: tuple[tuple[float, float], ...] = ()
    clean_scene: bool = False


def _freeze(val: Any) -> Any:
    if isinstance(val, Mapping):
        return MappingProxyType({str(k): _freeze(v) for k, v in val.items()})
    return tuple(_freeze(v) for v in val) if isinstance(val, (list, tuple)) else val


def _sample_v11_board(
    cell: str, rng: np.random.Generator, aw: int, ah: int
) -> tuple[np.ndarray, np.ndarray]:
    if cell == "closeup_smooth_motion":
        width = float(rng.uniform(300.0, min(600.0, aw * 0.94)))
        height = width * float(rng.uniform(0.58, 1.08))
        rot, jitter = float(rng.uniform(-24.0, 24.0)), float(rng.uniform(0.03, 0.11))
        tx, ty, edge_prob = float(rng.uniform(-0.14, 0.14)), float(rng.uniform(-0.12, 0.12)), 0.58
    else:
        width = float(rng.uniform(115.0, min(420.0, aw * 0.72)))
        height = width * float(rng.uniform(0.62, 1.14))
        rot, jitter = float(rng.uniform(-42.0, 42.0)), float(rng.uniform(0.03, 0.14))
        tx, ty, edge_prob = float(rng.uniform(-0.20, 0.20)), float(rng.uniform(-0.16, 0.16)), 0.45
    if rng.uniform() < edge_prob:
        edge = str(rng.choice(("bottom", "bottom", "left", "right")))
        if edge == "bottom":
            cx = float(rng.uniform(aw * 0.18, aw * 0.82))
            cy = ah - float(rng.uniform(0.04, 0.36)) * height
        else:
            side = float(rng.uniform(0.04, 0.36)) * width
            cx = side if edge == "left" else aw - side
            cy = float(rng.uniform(ah * 0.22, ah * 0.84))
    else:
        mx = min(aw * 0.34, max(20.0, width * 0.36))
        my = min(ah * 0.34, max(20.0, height * 0.36))
        cx = float(rng.uniform(mx, max(mx + 1.0, aw - mx)))
        cy = float(rng.uniform(my, max(my + 1.0, ah - my)))
    has_board = rng.uniform() < 0.88
    pl = float(rng.uniform(0.05, 0.32)) * width if has_board else 0.0
    pr = float(rng.uniform(0.05, 0.32)) * width if has_board else 0.0
    pt = float(rng.uniform(0.02, 0.16)) * height if has_board else 0.0
    pb = float(rng.uniform(0.02, 0.16)) * height if has_board else 0.0
    bw, bh = width + pl + pr, height + pt + pb
    board = v5c._quad_corners(rng, cx, cy, bw, bh, rot, jitter, tx, ty)
    src = np.array([[0, 0], [bw, 0], [bw, bh], [0, bh]], dtype=np.float32)
    hmat = cv2.getPerspectiveTransform(src, board)
    inner = np.array([[pl, pt], [pl + width, pt], [pl + width, pt + height], [pl, pt + height]])
    return board, cv2.perspectiveTransform(inner.astype(np.float32)[None], hmat)[0]


def _sample_blur_length(rng: np.random.Generator, *, fast: bool) -> float:
    d = float(rng.uniform())
    if fast:
        span = (15.0, 27.0) if d < 0.30 else (27.0, 45.0) if d < 0.72 else (45.0, 65.0)
    else:
        span = (5.0, 18.0) if d < 0.35 else (18.0, 38.0) if d < 0.75 else (38.0, 62.0)
    return float(rng.uniform(*span))


def _sample_v11_motion(
    cell: str,
    rng: np.random.Generator,
    board: np.ndarray,
    *,
    fixed_length: float | None = None,
    force_camera_shake: bool | None = None,
) -> dict[str, Any]:
    if fixed_length is not None:
        length, angle = max(0.0, float(fixed_length)), float(rng.uniform(0.0, 2.0 * math.pi))
        shake = bool(rng.uniform() < 0.55) if force_camera_shake is None else force_camera_shake
        return {
            "mode": "linear",
            "len": length,
            "ang": angle,
            "cam_len": length if shake else 0.0,
            "cam_ang": angle,
            "exposure_disp_px": length,
        }
    if cell == "cam_shake_linear":
        cam_len = _sample_blur_length(rng, fast=False)
        cam_ang = float(rng.uniform(0.0, 2.0 * math.pi))
        drift = float(rng.uniform(0.0, 12.0)) if rng.uniform() < 0.55 else 0.0
        dang = float(rng.uniform(0.0, 2.0 * math.pi))
        dx = cam_len * math.cos(cam_ang) + drift * math.cos(dang)
        dy = cam_len * math.sin(cam_ang) + drift * math.sin(dang)
        fg_len = math.hypot(dx, dy)
        return {
            "mode": "linear",
            "len": fg_len,
            "ang": math.atan2(dy, dx),
            "cam_len": cam_len,
            "cam_ang": cam_ang,
            "exposure_disp_px": fg_len,
        }
    if cell == "cam_pan_rolling":
        vx = float(rng.uniform(12.0, 56.0)) * (1.0 if rng.uniform() < 0.5 else -1.0)
        vy = vx * float(rng.uniform(-0.35, 0.35))
        length, ratio = math.hypot(vx, vy), float(rng.uniform(0.30, 0.95))
        return {
            "mode": "rolling",
            "len": length,
            "ang": math.atan2(vy, vx),
            "shear": vx * ratio,
            "cam_bg": bool(rng.uniform() < 0.70),
            "exposure_disp_px": length,
        }
    if cell in ("handheld_fast_linear", "closeup_smooth_motion", "dark_lowlight_motion"):
        length = _sample_blur_length(rng, fast=cell == "handheld_fast_linear")
        angle = float(rng.uniform(0.0, 2.0 * math.pi))
        cam_ratio = float(rng.uniform(0.25, 1.0)) if rng.uniform() < 0.55 else 0.0
        return {
            "mode": "linear",
            "len": length,
            "ang": angle,
            "cam_len": length * cam_ratio,
            "cam_ang": angle + float(rng.uniform(-0.25, 0.25)),
            "exposure_disp_px": length,
        }
    pivot = (
        board.mean(axis=0)
        if rng.uniform() < 0.65
        else 0.5 * (board[0] + board[3] if rng.uniform() < 0.5 else board[1] + board[2])
    )
    radius = max(float(np.linalg.norm(corner - pivot)) for corner in board)
    twist = float(rng.uniform(3.0, 12.0)) * (1.0 if rng.uniform() < 0.5 else -1.0)
    tx, ty, mag = _rand_vec(rng, 10.0, 48.0)
    cx, cy, cam_mag = _rand_vec(rng, 4.0, 20.0) if rng.uniform() < 0.55 else (0.0, 0.0, 0.0)
    curve = float(rng.uniform(-14.0, 14.0))
    disp = 2.0 * radius * abs(math.radians(twist)) + mag + 0.5 * abs(curve)
    steps = max(9, min(35, int(math.ceil((disp + cam_mag) / 1.8))))
    return {
        "mode": "curved",
        "pivot": (float(pivot[0]), float(pivot[1])),
        "twist": twist,
        "shift": (float(tx), float(ty)),
        "curve": curve,
        "cam": (float(cx), float(cy)),
        "cam_mag": float(cam_mag),
        "steps": steps,
        "exposure_disp_px": disp,
    }


def _sample_v11_optics(cell: str, rng: np.random.Generator, seed: int) -> dict[str, Any]:
    dark = cell == "dark_lowlight_motion"
    backlit = bool(rng.uniform() < (0.48 if dark else 0.38))
    cool = tuple(float(rng.uniform(a, b)) for a, b in ((0.90, 1.04), (0.96, 1.04), (1.02, 1.15)))
    warm = tuple(float(rng.uniform(a, b)) for a, b in ((1.00, 1.18), (0.90, 1.02), (0.82, 0.98)))
    return {
        "saturation": float(rng.uniform(0.40, 1.15)),
        "print_blur": float(rng.uniform(0.25, 0.95)) if rng.uniform() < 0.28 else 0.0,
        "exposure": float(rng.uniform(0.28, 0.80)) if dark else float(rng.uniform(0.35, 1.10)),
        "gamma": float(rng.uniform(0.76, 1.38)),
        "contrast": float(rng.uniform(0.70, 1.12)),
        "gain": float(rng.uniform(1.15, 1.95)) if backlit else 1.0,
        "cool": cool if backlit else (1.0, 1.0, 1.0),
        "warm": warm,
        "shadow": float(rng.uniform(0.10, 0.32)),
        "tone": float(rng.uniform(0.28, 0.82)) if dark else float(rng.uniform(0.36, 0.90)),
        "defocus": float(rng.uniform(0.20, 1.35)) if rng.uniform() < 0.65 else 0.0,
        "noise": float(rng.uniform(0.012, 0.036)) if dark else float(rng.uniform(0.006, 0.026)),
        "render_seed": int(seed) & 0x7FFFFFFFFFFFFFFF,
    }


def sample_v11_motion_spec(
    cell: str,
    bg_shape: tuple[int, int],
    seed: int,
    *,
    irregular_crop: bool = False,
    clean_scene: bool = False,
    fixed_length: float | None = None,
    force_camera_shake: bool | None = None,
) -> V11MotionSpec:
    """Sample an immutable v11 scene spec for matched positive/negative twin rendering."""
    if cell not in V11_MOTION_CELLS:
        raise ValueError(f"unknown v11 motion cell {cell!r}")
    rng = np.random.default_rng(seed)
    aw, ah = v5c._sample_active_viewport(rng)
    ow, oh = aw + 2 * PAD, ah + 2 * PAD
    bh, bw = int(bg_shape[0]), int(bg_shape[1])
    scale = max(ow / bw, oh / bh)
    nw, nh = max(ow, int(round(bw * scale))), max(oh, int(round(bh * scale)))
    crop = (int(rng.integers(0, nw - ow + 1)), int(rng.integers(0, nh - oh + 1)), ow, oh)
    if irregular_crop:
        silhouette, hands = _sample_silhouette(rng, aw, ah), ()
        lo, hi = np.asarray(silhouette).min(0), np.asarray(silhouette).max(0)
        board = np.array([lo, (hi[0], lo[1]), hi, (lo[0], hi[1])], dtype=np.float32)
        patch = board
    else:
        board, patch = _sample_v11_board(cell, rng, aw, ah)
        silhouette, hands = (), _sample_hand(rng, patch)
    motion = _sample_v11_motion(
        cell, rng, board, fixed_length=fixed_length, force_camera_shake=force_camera_shake
    )
    optics = _sample_v11_optics(cell, rng, seed)
    jpeg_q = int(rng.integers(38, 89)) if rng.uniform() < 0.85 else None
    return V11MotionSpec(
        cell=cell,
        viewport=(aw, ah),
        bg_crop=crop,
        board_pts=tuple((float(x), float(y)) for x, y in board),
        patch_pts=tuple((float(x), float(y)) for x, y in patch),
        hand_spec=hands,
        shadow_angle=float(rng.uniform(0.0, 2.0 * math.pi)),
        motion_params=_freeze(motion),
        optics_params=_freeze(optics),
        jpeg_q=jpeg_q,
        chroma_420=bool(rng.uniform() < 0.35),
        irregular_crop=irregular_crop,
        silhouette_pts=silhouette,
        clean_scene=clean_scene,
    )
