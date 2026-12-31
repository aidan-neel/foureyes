"""Editorial optical heatmap, dashed iso-contours, reticle telemetry, and liquid temporal decay."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Literal

import cv2
import numpy as np

from yolo_patch_forge.defense.v6_temporal import TrackedPatchBox
from yolo_patch_forge.defense.v13_xray_viz import (
    XRayVisuals,
    build_lut,
    render_xray_maps,
    render_xray_strip,
    smoothstep,
)

__all__ = [
    "HEATMAP_STYLES",
    "HeatmapStyle",
    "VisualHeatDecay",
    "XRayVisuals",
    "draw_dashed_contour",
    "draw_rounded_pill",
    "render_heatmap",
    "render_xray_maps",
    "render_xray_strip",
]

HeatmapStyle = Literal["ember", "spectral", "contour", "phosphor"]
HEATMAP_STYLES: tuple[HeatmapStyle, ...] = ("ember", "spectral", "contour", "phosphor")

# Editorial perceptual optical ramps (RGB): rich luminous hues that stay crisp over real video.
_LUT_EMBER = build_lut(
    (
        (0.00, (36, 12, 34)),
        (0.22, (164, 26, 46)),
        (0.50, (232, 68, 22)),
        (0.78, (250, 144, 24)),
        (0.95, (255, 192, 62)),
        (1.00, (255, 214, 108)),
    )
)
_LUT_PHOSPHOR = build_lut(
    (
        (0.00, (3, 14, 17)),
        (0.20, (0, 72, 66)),
        (0.45, (12, 220, 199)),
        (0.68, (56, 255, 152)),
        (0.88, (174, 255, 86)),
        (1.00, (238, 255, 194)),
    )
)
_LUT_SPECTRAL = build_lut(
    (
        (0.00, (10, 34, 58)),
        (0.24, (14, 134, 174)),
        (0.52, (46, 212, 204)),
        (0.78, (246, 194, 58)),
        (0.95, (255, 128, 60)),
        (1.00, (255, 216, 138)),
    )
)


@dataclass
class VisualHeatDecay:
    """Visual-only asymmetric EMA (~0.15 ms) so live heat ignites crisply and cools smoothly.

    Never affects raw detection scores, flagging, or mitigation masks.
    """

    attack: float = 0.72
    release: float = 0.28
    floor: float = 0.008
    _state: np.ndarray | None = field(default=None, init=False, repr=False)
    _phase: int = field(default=0, init=False, repr=False)

    def reset(self) -> None:
        self._state = None
        self._phase = 0

    @property
    def phase(self) -> float:
        return float(self._phase)

    def update(self, prob: np.ndarray) -> tuple[np.ndarray, float]:
        p = np.clip(prob.astype(np.float32), 0.0, 1.0)
        self._phase = (self._phase + 1) % 10_000
        if self._state is None or self._state.shape != p.shape:
            self._state = p.copy()
            return self._state, float(self._phase)
        # Fast attack when rising, liquid exponential decay when cooling down
        rising = p >= self._state
        alpha = np.where(rising, self.attack, self.release).astype(np.float32)
        self._state = self._state + alpha * (p - self._state)
        self._state[self._state < self.floor] = 0.0
        return self._state, float(self._phase)


def draw_dashed_contour(
    canvas: np.ndarray,
    contour: np.ndarray,
    color: tuple[int, int, int],
    *,
    dash_px: float = 7.0,
    gap_px: float = 6.0,
    phase_px: float = 0.0,
    thickness: int = 1,
) -> None:
    """March exact arc-length along a closed contour to draw crisp anti-aliased dashes."""
    pts = contour.reshape(-1, 2).astype(np.float32)
    if len(pts) < 3:
        return
    closed = np.vstack([pts, pts[0:1]])
    diffs = np.diff(closed, axis=0)
    seg_lens = np.hypot(diffs[:, 0], diffs[:, 1])
    total = float(seg_lens.sum())
    if total < dash_px:
        return
    cum = np.concatenate([[0.0], np.cumsum(seg_lens)])
    period = dash_px + gap_px
    offset = phase_px % period

    def _sample(dist: float) -> tuple[int, int]:
        d = dist % total
        idx = int(np.searchsorted(cum, d, side="right")) - 1
        idx = max(0, min(idx, len(seg_lens) - 1))
        seg_l = seg_lens[idx]
        t = (d - cum[idx]) / seg_l if seg_l > 1e-6 else 0.0
        p = closed[idx] + t * diffs[idx]
        return int(round(float(p[0]))), int(round(float(p[1])))

    s = -offset
    while s < total:
        a = max(0.0, s)
        b = min(total, s + dash_px)
        if b - a >= 2.0:
            steps = max(2, int(math.ceil((b - a) / 3.0)) + 1)
            poly = np.asarray(
                [_sample(a + (b - a) * k / (steps - 1)) for k in range(steps)], dtype=np.int32
            )
            cv2.polylines(canvas, [poly], False, color, thickness, cv2.LINE_AA)
        s += period


def _draw_editorial_contours(
    canvas: np.ndarray,
    prob: np.ndarray,
    *,
    style: HeatmapStyle,
    pixel_threshold: float,
    dilation_px: int,
    core_color: tuple[int, int, int],
    halo_color: tuple[int, int, int],
    flagged: bool,
    phase: float,
) -> np.ndarray:
    """Draw luminous core iso-contour, dashed safety margin halo, and topo rings in contour mode."""
    core_mask = (prob >= pixel_threshold).astype(np.uint8)
    if not core_mask.any():
        return canvas

    out = canvas.copy()
    k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    clean_core = cv2.morphologyEx(core_mask, cv2.MORPH_OPEN, k_open)
    if not clean_core.any():
        clean_core = core_mask

    # 1. Dashed outer dilated safety-margin ring (+dilation_px) when flagged
    if flagged and dilation_px > 0:
        k_dil = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (2 * dilation_px + 1, 2 * dilation_px + 1)
        )
        dil = cv2.dilate(clean_core, k_dil)
        outer_cnts, _ = cv2.findContours(dil, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        big_outer = [c for c in outer_cnts if cv2.contourArea(c) >= 64.0]
        if big_outer:
            halo_layer = out.copy()
            for cnt in big_outer:
                draw_dashed_contour(
                    halo_layer,
                    cnt,
                    halo_color,
                    dash_px=7.5,
                    gap_px=5.5,
                    phase_px=phase * 1.4,
                    thickness=1,
                )
            cv2.addWeighted(halo_layer, 0.78, out, 0.22, 0.0, dst=out)

    # 2. Inner luminous iso-contour at pixel_threshold
    core_cnts, _ = cv2.findContours(clean_core, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    big_core = [c for c in core_cnts if cv2.contourArea(c) >= 48.0]
    if big_core:
        glow = out.copy()
        cv2.drawContours(glow, big_core, -1, halo_color, 4, cv2.LINE_AA)
        cv2.addWeighted(glow, 0.34, out, 0.66, 0.0, dst=out)
        cv2.drawContours(out, big_core, -1, core_color, 1, cv2.LINE_AA)

    # 3. Topographic inner elevation iso-lines in Contour style (50% and 85% ridges)
    if style == "contour":
        for level, col, alpha in ((0.50, (252, 168, 62), 0.70), (0.85, (255, 240, 188), 0.85)):
            lvl_mask = (prob >= level).astype(np.uint8)
            if not lvl_mask.any():
                continue
            lvl_cnts, _ = cv2.findContours(lvl_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            big_lvl = [c for c in lvl_cnts if cv2.contourArea(c) >= 48.0]
            if big_lvl:
                layer = out.copy()
                cv2.drawContours(layer, big_lvl, -1, col, 1, cv2.LINE_AA)
                cv2.addWeighted(layer, alpha, out, 1.0 - alpha, 0.0, dst=out)
    return out


def draw_rounded_pill(
    canvas: np.ndarray,
    x: int,
    y: int,
    text: str,
    dot_color: tuple[int, int, int],
    text_color: tuple[int, int, int],
) -> None:
    """Render a compact dark frosted pill tag with a colored state dot and crisp text."""
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.37
    (tw, th), _ = cv2.getTextSize(text, font, scale, 1)
    h, w = canvas.shape[:2]
    pad_x, pad_y, dot_w = 6, 4, 10
    pill_w = pad_x * 2 + dot_w + tw
    pill_h = th + pad_y * 2
    x1 = max(3, min(x, w - pill_w - 3))
    y1 = max(3, min(y - pill_h - 4, h - pill_h - 3))
    x2, y2 = x1 + pill_w, y1 + pill_h

    roi = canvas[y1 : y2 + 1, x1 : x2 + 1]
    if not roi.size:
        return
    overlay = roi.copy()
    x1, y1, x2, y2 = 0, 0, pill_w, pill_h
    r = min(5, pill_h // 2)
    cv2.rectangle(overlay, (x1 + r, y1), (x2 - r, y2), (14, 16, 22), -1)
    cv2.rectangle(overlay, (x1, y1 + r), (x2, y2 - r), (14, 16, 22), -1)
    for cx, cy in ((x1 + r, y1 + r), (x2 - r, y1 + r), (x1 + r, y2 - r), (x2 - r, y2 - r)):
        cv2.circle(overlay, (cx, cy), r, (14, 16, 22), -1, cv2.LINE_AA)
    cv2.addWeighted(overlay, 0.78, roi, 0.22, 0.0, dst=roi)

    cy_mid = (y1 + y2) // 2
    cv2.circle(roi, (x1 + pad_x + 2, cy_mid), 3, dot_color, -1, cv2.LINE_AA)
    cv2.putText(
        roi, text, (x1 + pad_x + dot_w, y2 - pad_y), font, scale, text_color, 1, cv2.LINE_AA
    )


def _fallback_boxes_from_prob(prob: np.ndarray, pixel_threshold: float) -> list[TrackedPatchBox]:
    """Synthesize unnumbered detection regions on static flagged frames without a live tracker."""
    mask = (prob >= pixel_threshold).astype(np.uint8)
    if not mask.any():
        return []
    n_lbl, _, stats, _ = cv2.connectedComponentsWithStats(mask)
    boxes: list[TrackedPatchBox] = []
    for lbl in range(1, n_lbl):
        x0, y0, bw, bh, area = (int(v) for v in stats[lbl])
        if area < 64:
            continue
        peak = float(prob[y0 : y0 + bh, x0 : x0 + bw].max())
        boxes.append(
            TrackedPatchBox(
                track_id=0,
                x1=float(x0),
                y1=float(y0),
                x2=float(x0 + bw),
                y2=float(y0 + bh),
                vx=0.0,
                vy=0.0,
                peak_prob=peak,
                area_px=area,
                state="confirmed",
            )
        )
    return sorted(boxes, key=lambda b: -b.area_px)[:3]


def _draw_corner_reticles(
    canvas: np.ndarray,
    boxes: list[TrackedPatchBox],
    style: HeatmapStyle,
) -> np.ndarray:
    """Render editorial corner reticles, state-colored frosted pills, and velocity vectors."""
    if not boxes:
        return canvas
    out = canvas.copy()
    h, w = out.shape[:2]
    for box in boxes:
        x1, y1 = max(3, int(round(box.x1))), max(3, int(round(box.y1)))
        x2, y2 = min(w - 4, int(round(box.x2))), min(h - 4, int(round(box.y2)))
        bw, bh = x2 - x1, y2 - y1
        if bw < 8 or bh < 8:
            continue
        arm = max(7, min(18, min(bw, bh) // 4))
        if box.state == "confirmed":
            bracket_col, dot_col = (255, 246, 228), (244, 63, 94)
            if style == "phosphor":
                bracket_col, dot_col = (231, 255, 201), (76, 255, 158)
            suffix = ""
        elif box.state == "coasting":
            bracket_col, dot_col = (250, 190, 56), (250, 190, 56)
            suffix = " COAST"
        else:
            bracket_col, dot_col = (182, 196, 214), (148, 163, 184)
            suffix = " LOCK"

        segs = (
            ((x1, y1), (x1 + arm, y1)),
            ((x1, y1), (x1, y1 + arm)),
            ((x2, y1), (x2 - arm, y1)),
            ((x2, y1), (x2, y1 + arm)),
            ((x1, y2), (x1 + arm, y2)),
            ((x1, y2), (x1, y2 - arm)),
            ((x2, y2), (x2 - arm, y2)),
            ((x2, y2), (x2, y2 - arm)),
        )
        # Subtle dark drop-outline behind brackets so they stay legible on bright patches
        for p1, p2 in segs:
            cv2.line(out, p1, p2, (16, 18, 24), 3, cv2.LINE_AA)
            cv2.line(out, p1, p2, bracket_col, 1, cv2.LINE_AA)

        pct = int(round(box.peak_prob * 100))
        tag = f"#{box.track_id} {pct}%{suffix}" if box.track_id > 0 else f"{pct}%"
        pill_y = y1 if y1 >= 26 else min(h - 4, y2 + 24)
        draw_rounded_pill(out, x1, pill_y, tag, dot_col, bracket_col)

        speed = math.hypot(box.vx, box.vy)
        if speed >= 2.0:
            cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
            scale = min(3.2, 28.0 / max(speed, 1e-3))
            ex = int(np.clip(round(cx + box.vx * scale), 4, w - 5))
            ey = int(np.clip(round(cy + box.vy * scale), 4, h - 5))
            cv2.arrowedLine(out, (cx, cy), (ex, ey), (16, 18, 24), 3, cv2.LINE_AA, tipLength=0.35)
            cv2.arrowedLine(out, (cx, cy), (ex, ey), bracket_col, 1, cv2.LINE_AA, tipLength=0.35)
    return out


def render_heatmap(
    display: np.ndarray,
    probability: np.ndarray,
    *,
    style: HeatmapStyle = "ember",
    pixel_threshold: float = 0.15,
    dilation_px: int = 12,
    flagged: bool = False,
    tracked_boxes: list[TrackedPatchBox] | None = None,
    phase: float = 0.0,
    callouts: bool = True,
) -> np.ndarray:
    """Render an alive, editorial optical heatmap that preserves clean video pixels identically."""
    if style == "phosphor" and not flagged:
        return display.copy()
    prob = np.clip(probability.astype(np.float32), 0.0, 1.0)
    if prob.shape != display.shape[:2]:
        prob = cv2.resize(
            prob, (display.shape[1], display.shape[0]), interpolation=cv2.INTER_LINEAR
        )

    # Zero-touch fast path: when there is no signal and not flagged, keep clean pixels exact.
    if not flagged and float(prob.max()) < 0.035 and not tracked_boxes:
        return display.copy()

    base = display.astype(np.float32)
    luma = cv2.cvtColor(display, cv2.COLOR_RGB2GRAY).astype(np.float32)

    # Subtle cool editorial desaturation outside active threats so hotspots emerge cleanly
    if flagged:
        bg_w = (1.0 - smoothstep(0.04, 0.24, prob))[..., None]
        cool_gray = np.stack([luma * 0.94, luma * 0.98, np.clip(luma * 1.05, 0.0, 255.0)], axis=-1)
        if style == "phosphor":
            cool_gray = np.stack((luma * 0.56, luma * 0.86 + 8, luma * 0.82 + 8), axis=-1)
        base = base * (1.0 - 0.34 * bg_w) + cool_gray * (0.34 * bg_w)

    # Soft optical bloom computed at quarter-res (~0.2 ms) radiating around active hotspots
    h, w = prob.shape
    small_w, small_h = max(16, w // 4), max(16, h // 4)
    small_p = cv2.resize(prob, (small_w, small_h), interpolation=cv2.INTER_AREA)
    bloom = cv2.resize(
        cv2.GaussianBlur(small_p, (0, 0), sigmaX=2.0, sigmaY=2.0),
        (w, h),
        interpolation=cv2.INTER_LINEAR,
    )
    bloom_w = smoothstep(0.05, 0.55, bloom)[..., None]

    # Fast high-pass micro-detail preservation so patch texture remains crisp inside hot core
    luma_smooth = cv2.GaussianBlur(luma, (5, 5), 1.4)
    detail = (luma - luma_smooth)[..., None] * 0.45

    idx = np.clip(np.rint(np.power(prob, 0.88) * 255.0), 0, 255).astype(np.uint8)
    if style == "contour":
        color_map = _LUT_EMBER[idx].astype(np.float32)
        alpha = (smoothstep(max(0.08, pixel_threshold * 0.8), 0.90, prob) * 0.20)[..., None]
        bloom_rgb = np.array([232.0, 92.0, 32.0], dtype=np.float32) * (bloom_w * 0.14)
        core_col, halo_col = (255, 228, 138), (249, 132, 56)
    elif style == "phosphor":
        color_map = _LUT_PHOSPHOR[idx].astype(np.float32)
        alpha = (smoothstep(0.035, 0.75, prob) * 0.72)[..., None]
        bloom_rgb = np.array([10, 250, 155], dtype=np.float32) * (bloom_w * 0.28)
        core_col, halo_col = (191, 255, 123), (44, 248, 171)
    elif style == "spectral":
        color_map = _LUT_SPECTRAL[idx].astype(np.float32)
        alpha = (smoothstep(0.04, 0.72, prob) * 0.58)[..., None]
        bloom_rgb = np.array([46.0, 212.0, 204.0], dtype=np.float32) * (bloom_w * 0.22)
        core_col, halo_col = (210, 255, 248), (52, 214, 202)
    else:  # "ember"
        color_map = _LUT_EMBER[idx].astype(np.float32)
        alpha = (smoothstep(0.04, 0.72, prob) * 0.58)[..., None]
        bloom_rgb = np.array([242.0, 96.0, 30.0], dtype=np.float32) * (bloom_w * 0.24)
        core_col, halo_col = (255, 232, 158), (248, 114, 42)

    # Blend optical LUT + subtle additive bloom + preserved patch micro-detail
    lit = base * (1.0 - alpha) + (color_map + detail) * alpha
    # Screen-like additive bloom capped smoothly so highlights feel luminous, never clipped
    lit = lit + bloom_rgb * (1.0 - lit / 255.0)
    blended = np.clip(lit, 0.0, 255.0).astype(np.uint8)

    blended = _draw_editorial_contours(
        blended,
        prob,
        style=style,
        pixel_threshold=pixel_threshold,
        dilation_px=dilation_px,
        core_color=core_col,
        halo_color=halo_col,
        flagged=flagged,
        phase=phase,
    )

    if not callouts:
        return blended
    reticles = (
        tracked_boxes
        if tracked_boxes
        else (_fallback_boxes_from_prob(prob, pixel_threshold) if flagged else [])
    )
    if reticles:
        blended = _draw_corner_reticles(blended, reticles, style)
    return blended
