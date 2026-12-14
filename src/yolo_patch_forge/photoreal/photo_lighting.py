"""Illumination, white balance, exposure, shadow floor, and grain estimates for real photos."""

from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np

_GAIN_FLOOR = 0.15
_GAIN_RANGE = 1.0 - 0.15
_WB_R = (0.65, 1.65)
_WB_B = (0.42, 1.55)
_CLIP_LEVEL = 0.96
_EXPOSURE = (0.30, 1.25)
_SUBJECT_EXPOSURE = (0.24, 1.25)
_BLACK_FLOOR = (0.002, 0.065)
_REL_CHROMA_MAX = 0.14


@dataclass(frozen=True)
class PhotoLightingStats:
    """Estimated illumination, floor, blur, noise, JPEG quality, and gamut of a real photo."""

    light_rgb: tuple[float, float, float]
    light_dir_xy: tuple[float, float]
    exposure_scale: float
    black_floor: float
    blur_sigma: float
    noise_std: float
    jpeg_quality: int = 88
    local_sat_mean: float = 0.22
    white_ceiling: float = 0.95
    shadow_rgb: tuple[float, float, float] = (1.0, 1.0, 1.0)


def srgb_np_to_linear(rgb: np.ndarray) -> np.ndarray:
    """IEC sRGB `[0, 1]` float32 array to linear RGB."""
    x = np.clip(rgb, 0.0, 1.0).astype(np.float32)

    return np.where(x <= 0.04045, x / 12.92, ((np.maximum(x, 0.04045) + 0.055) / 1.055) ** 2.4)


def _clip_box(
    box: tuple[float, float, float, float], w: int, h: int, pad: float
) -> tuple[int, int, int, int]:
    x1, y1, x2, y2 = box
    bw, bh = x2 - x1, y2 - y1
    rx1, ry1 = max(0, int(round(x1 - pad * bw))), max(0, int(round(y1 - pad * bh)))
    rx2, ry2 = min(w, int(round(x2 + pad * bw))), min(h, int(round(y2 + pad * bh)))
    return (rx1, ry1, rx2, ry2) if (rx2 > rx1 + 4 and ry2 > ry1 + 4) else (0, 0, w, h)


def _fit_masked_light_dir(roi_l: np.ndarray, subj_roi: np.ndarray) -> tuple[float, float]:
    """Fit a linear luminance plane inside `subj_roi` to estimate `(lx, ly)` without mask edges."""
    ys, xs = np.nonzero(subj_roi)
    if len(xs) < 32:
        return -0.25, -0.75
    rh, rw = roi_l.shape
    xn = (xs.astype(np.float32) + 0.5) / max(float(rw), 1.0) * 2.0 - 1.0
    yn = (ys.astype(np.float32) + 0.5) / max(float(rh), 1.0) * 2.0 - 1.0
    coef, _, _, _ = np.linalg.lstsq(
        np.stack((xn, yn, np.ones_like(xn)), axis=-1), roi_l[ys, xs], rcond=None
    )
    ax, ay = float(coef[0]), float(coef[1])
    norm = math.hypot(ax, ay)
    return (ax / norm, ay / norm) if norm > 0.02 else (-0.25, -0.75)


def _estimate_jpeg_quality(roi_g: np.ndarray) -> int:
    """Estimate JPEG quality in `[68, 95]` from 8x8 block-boundary vs interior gradient ratio."""
    rh, rw = roi_g.shape
    if rh < 24 or rw < 24:
        return 88
    dx = np.abs(roi_g[:, 1:] - roi_g[:, :-1])
    dy = np.abs(roi_g[1:, :] - roi_g[:-1, :])
    bx, by = (np.arange(rw - 1) + 1) % 8 == 0, (np.arange(rh - 1) + 1) % 8 == 0
    b_diff = 0.5 * (float(dx[:, bx].mean()) + float(dy[by, :].mean()))
    i_diff = 0.5 * (float(dx[:, ~bx].mean()) + float(dy[~by, :].mean()))
    ratio = b_diff / max(i_diff, 1e-4)
    return int(np.clip(round(95.0 - max(0.0, ratio - 1.01) * 75.0), 68, 95))


def _white_balance_gain(ratio: float) -> float:
    """Map an illuminant channel ratio onto its 85 %-strength white-balance gain."""
    return _GAIN_FLOOR + _GAIN_RANGE * ratio


def _dominant_chromaticity(pixels: np.ndarray) -> tuple[float, float]:
    """Median `(R/G, B/G)` of a pixel set, so a few off-colour highlights cannot win."""
    total = pixels.sum(axis=1)
    px = pixels[total > 1e-3]
    if len(px) < 8:
        return 1.0, 1.0
    chroma = px / px.sum(axis=1, keepdims=True)
    red, blue = float(np.median(chroma[:, 0])), float(np.median(chroma[:, 2]))
    green = max(1.0 - red - blue, 1e-3)
    return red / green, blue / green


def _bright_mask(roi_l: np.ndarray, roi: np.ndarray, quantile: float) -> np.ndarray:
    """Bright, unclipped ROI pixels; blown highlights carry no colour and must not vote."""
    return (roi_l >= float(np.percentile(roi_l, quantile))) & (roi.max(axis=-1) < _CLIP_LEVEL)


def _neutral_bright_mask(bright: np.ndarray, roi: np.ndarray) -> np.ndarray:
    """Bright pixels that are achromatic in *relative* terms, i.e. real white surfaces."""
    top = roi.max(axis=-1)
    rel_chroma = (top - roi.min(axis=-1)) / np.maximum(top, 0.04)
    return bright & (rel_chroma <= _REL_CHROMA_MAX)


def _illuminant_ratios(
    roi: np.ndarray, roi_l: np.ndarray, lin: np.ndarray, luma: np.ndarray
) -> tuple[float, float]:
    """Full-range `(R/G, B/G)` of the scene illuminant from bright neutral highlights."""
    bright = _bright_mask(roi_l, roi, 75.0)
    neutral = _neutral_bright_mask(bright, roi)
    neutral_frac = float(neutral.sum()) / max(float(bright.sum()), 1.0)
    has_neutral = bool(neutral.sum() >= 24 and neutral_frac >= 0.10)
    local_px = roi[neutral] if has_neutral else roi[bright]
    red, blue = _dominant_chromaticity(local_px.reshape(-1, 3))
    keep = (lin.max(axis=-1) < _CLIP_LEVEL).ravel()
    frame_px, frame_l = lin.reshape(-1, 3)[keep], luma.ravel()[keep]
    if frame_l.size >= 32:
        top = frame_px[frame_l >= float(np.percentile(frame_l, 92))]
        g_red, g_blue = _dominant_chromaticity(top)
        local_w = 0.65 if has_neutral else 0.25
        red = local_w * red + (1.0 - local_w) * g_red
        blue = local_w * blue + (1.0 - local_w) * g_blue

    return float(np.clip(red, *_WB_R)), float(np.clip(blue, *_WB_B))


def _local_lit_ratio(roi_l: np.ndarray, luma: np.ndarray) -> float:
    """How lit the placement area is next to the frame's typical lit surface."""
    frame_p75 = float(np.percentile(luma, 75))

    return float(np.clip(float(np.percentile(roi_l, 75)) / max(frame_p75, 1e-3), 0.25, 1.0))


def _diffuse_white_anchor(roi_l: np.ndarray, luma: np.ndarray) -> float:
    """Incident irradiance: the room's brightest diffuse white, not the wall's own albedo."""
    p90 = float(np.percentile(roi_l, 90))
    p82 = float(np.percentile(roi_l, 82))
    frame_p88 = float(np.percentile(luma, 88))
    diffuse = max(p90 * 1.02, 0.78 * frame_p88 * _local_lit_ratio(roi_l, luma))

    return 0.72 * diffuse + 0.28 * max(p82, 0.5 * diffuse)


def _shadow_floor(roi_l: np.ndarray, luma: np.ndarray) -> float:
    """The photo's real black floor, so lifted hazy frames give a matching lifted print."""
    local_p1 = float(np.percentile(roi_l, 1))

    return float(np.clip(0.35 * local_p1 + 0.65 * float(np.percentile(luma, 1)), *_BLACK_FLOOR))


def _shadow_chromaticity(roi: np.ndarray, roi_l: np.ndarray) -> tuple[float, float, float]:
    """Chromaticity of the darkest ROI pixels, as a relative shadow tint around neutral."""
    dark = roi_l <= float(np.percentile(roi_l, 10))
    px = roi[dark].reshape(-1, 3)
    if len(px) < 16:
        return (1.0, 1.0, 1.0)
    mean_rgb = px.mean(axis=0)
    green = max(float(mean_rgb[1]), 1e-4)
    red = float(np.clip(mean_rgb[0] / green, 0.85, 1.18))
    blue = float(np.clip(mean_rgb[2] / green, 0.85, 1.18))

    return (red, 1.0, blue)


def _sensor_grain(roi_g: np.ndarray) -> float:
    """Sensor grain from the flat-image tail of the high-pass, not from textured edges."""
    lap = cv2.Laplacian(roi_g, cv2.CV_32F, ksize=3)
    flat_tail = float(np.percentile(np.abs(lap - np.median(lap)), 12))

    return float(np.clip(flat_tail * 0.62, 0.002, 0.020))


def estimate_photo_lighting(
    rgb_u8: np.ndarray,
    region_box: tuple[float, float, float, float] | None = None,
    *,
    subject_mask: np.ndarray | None = None,
) -> PhotoLightingStats:
    """Estimate local illumination tint, light direction, floor, blur, noise, JPEG, and gamut."""
    h, w = rgb_u8.shape[:2]
    rgb_lin = srgb_np_to_linear(rgb_u8.astype(np.float32) / 255.0)
    luma = 0.2126 * rgb_lin[..., 0] + 0.7152 * rgb_lin[..., 1] + 0.0722 * rgb_lin[..., 2]
    rx1, ry1, rx2, ry2 = _clip_box(region_box, w, h, 0.30) if region_box else (0, 0, w, h)
    bx1, by1, bx2, by2 = _clip_box(region_box, w, h, 0.0) if region_box else (0, 0, w, h)

    roi, roi_l, box_l = rgb_lin[ry1:ry2, rx1:rx2], luma[ry1:ry2, rx1:rx2], luma[by1:by2, bx1:bx2]
    subj = np.asarray(subject_mask, dtype=np.float32) > 0.35 if subject_mask is not None else None
    subj_roi = subj[ry1:ry2, rx1:rx2] if subj is not None else np.zeros(roi_l.shape, dtype=bool)
    subj_box = subj[by1:by2, bx1:bx2] if subj is not None else np.zeros(box_l.shape, dtype=bool)
    has_subj = int(subj_roi.sum()) >= 32

    red, blue = _illuminant_ratios(roi, roi_l, rgb_lin, luma)
    gains = (_white_balance_gain(red), 1.0, _white_balance_gain(blue))
    anchor = _diffuse_white_anchor(roi_l, luma)
    if has_subj:
        p_exp = max(float(np.percentile(roi_l[subj_roi], 88)) * 1.22, anchor)
        s_vals = box_l[subj_box] if int(subj_box.sum()) >= 16 else roi_l[subj_roi]
        raw_exp = 0.68 * p_exp + 0.32 * float(np.percentile(s_vals, 85)) * 1.38
        # Black clothing drags the subject percentile far below the light the print sits in,
        # so keep a floor at the surrounding scene's exposure unless the whole scene is dim.
        chroma = roi.max(axis=-1) - roi.min(axis=-1)
        ctx_n = (roi_l >= float(np.percentile(roi_l, 70))) & (chroma <= 0.28)
        ctx_l = roi_l[ctx_n] if int(ctx_n.sum()) >= 16 else roi_l.ravel()
        ctx_exp = float(np.clip(float(np.percentile(ctx_l, 88)) * 1.12, _SUBJECT_EXPOSURE[0], 1.18))
        exposure = float(np.clip(max(raw_exp, 0.72 * ctx_exp), *_SUBJECT_EXPOSURE))
        lx, ly = _fit_masked_light_dir(roi_l, subj_roi)
    else:
        exposure = float(np.clip(anchor, *_EXPOSURE))
        sm = cv2.resize(roi_l, (32, 32), interpolation=cv2.INTER_AREA)
        gx = float(cv2.Sobel(sm, cv2.CV_32F, 1, 0, ksize=3).mean())
        gy = float(cv2.Sobel(sm, cv2.CV_32F, 0, 1, ksize=3).mean())
        norm = math.hypot(gx, gy)
        lx, ly = (gx / norm, gy / norm) if norm > 1e-4 else (-0.25, -0.75)

    black_floor = _shadow_floor(roi_l, luma)
    shadow_rgb = _shadow_chromaticity(roi, roi_l)
    roi_u8 = rgb_u8[ry1:ry2, rx1:rx2]
    roi_g = cv2.cvtColor(roi_u8, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    noise_std = _sensor_grain(roi_g)
    e_raw = float(np.mean(np.abs(roi_g - cv2.GaussianBlur(roi_g, (3, 3), 0.8))))
    blur_sigma = float(np.clip(0.95 - e_raw * 22.0, 0.25, 0.90))
    roi_f = roi_u8.astype(np.float32) / 255.0
    sat_px = (roi_f.max(-1) - roi_f.min(-1)) / np.maximum(roi_f.max(-1), 0.08)
    sat_vals = sat_px[subj_roi] if has_subj else sat_px.ravel()
    local_sat = float(np.clip(np.percentile(sat_vals, 65), 0.12, 0.65))
    p95 = float(np.percentile(roi_l, 95)) * 0.98
    white_ceil = float(np.clip(max(exposure * 0.96, p95), 0.38, 0.95))

    return PhotoLightingStats(
        (float(gains[0]), float(gains[1]), float(gains[2])),
        (float(lx), float(ly)),
        exposure,
        black_floor,
        blur_sigma,
        noise_std,
        _estimate_jpeg_quality(roi_g),
        local_sat,
        white_ceil,
        shadow_rgb,
    )
