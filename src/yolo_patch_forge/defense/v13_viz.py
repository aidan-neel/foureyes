"""High-craft optical heatmap and multi-branch X-Ray visualization for Defense v13."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import cv2
import numpy as np

from yolo_patch_forge.defense.v6_temporal import TrackedPatchBox

HeatmapStyle = Literal["ember", "spectral", "contour"]
HEATMAP_STYLES: tuple[HeatmapStyle, ...] = ("ember", "spectral", "contour")


def _build_lut(stops: tuple[tuple[float, tuple[int, int, int]], ...]) -> np.ndarray:
    """Interpolate a smooth 256x3 uint8 RGB lookup table from normalized control stops."""
    xs = np.linspace(0.0, 1.0, 256, dtype=np.float32)
    pts = np.asarray([s[0] for s in stops], dtype=np.float32)
    cols = np.asarray([s[1] for s in stops], dtype=np.float32)
    lut = np.empty((256, 3), dtype=np.uint8)
    for ch in range(3):
        lut[:, ch] = np.clip(np.rint(np.interp(xs, pts, cols[:, ch])), 0, 255).astype(np.uint8)
    return lut


# Curated perceptual optical ramps (RGB)
_LUT_EMBER = _build_lut(
    (
        (0.00, (28, 18, 56)),
        (0.18, (128, 34, 86)),
        (0.45, (218, 72, 38)),
        (0.74, (248, 146, 32)),
        (0.92, (254, 206, 98)),
        (1.00, (255, 236, 172)),
    )
)
_LUT_SPECTRAL = _build_lut(
    (
        (0.00, (12, 34, 54)),
        (0.22, (16, 132, 156)),
        (0.50, (52, 204, 188)),
        (0.76, (242, 192, 66)),
        (0.94, (248, 114, 78)),
        (1.00, (255, 224, 186)),
    )
)
# Distinct X-Ray channel optical signatures (Cyan = RGB, Amber = YOLO11n, Rose = Forensics)
_LUT_XRAY_RGB = _build_lut(
    (
        (0.00, (6, 28, 42)),
        (0.30, (14, 148, 196)),
        (0.65, (56, 216, 248)),
        (0.90, (186, 246, 255)),
        (1.00, (245, 253, 255)),
    )
)
_LUT_XRAY_YOLO = _build_lut(
    (
        (0.00, (42, 22, 6)),
        (0.30, (206, 118, 18)),
        (0.65, (250, 188, 38)),
        (0.90, (254, 234, 146)),
        (1.00, (255, 252, 234)),
    )
)
_LUT_XRAY_FORENSIC = _build_lut(
    (
        (0.00, (42, 10, 32)),
        (0.30, (186, 36, 124)),
        (0.65, (244, 88, 168)),
        (0.90, (255, 184, 222)),
        (1.00, (255, 244, 250)),
    )
)


def _smoothstep(edge0: float, edge1: float, x: np.ndarray) -> np.ndarray:
    t = np.clip((x - edge0) / max(edge1 - edge0, 1e-6), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _xray_base(display: np.ndarray, *, brightness: float = 0.62) -> np.ndarray:
    """Cool, crisp neutral-monochrome X-Ray plate so optical channel emissions pop cleanly."""
    gray = cv2.cvtColor(display, cv2.COLOR_RGB2GRAY).astype(np.float32) * brightness
    # Subtle cool optical plate tint (very slight, stays neutral)
    plate = np.empty_like(display, dtype=np.float32)
    plate[:, :, 0] = gray * 0.94
    plate[:, :, 1] = gray * 0.97
    plate[:, :, 2] = np.clip(gray * 1.03, 0.0, 255.0)
    return plate


def _draw_contours(
    canvas: np.ndarray,
    prob: np.ndarray,
    *,
    pixel_threshold: float,
    dilation_px: int,
    core_color: tuple[int, int, int],
    halo_color: tuple[int, int, int],
    flagged: bool,
) -> np.ndarray:
    """Draw crisp anti-aliased detection contour plus subtle outer dilated safety halo."""
    core_mask = (prob >= pixel_threshold).astype(np.uint8)
    if not core_mask.any():
        return canvas

    out = canvas.copy()
    # Soft outer safety margin contour (only when flagged & dilated)
    if flagged and dilation_px > 0:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * dilation_px + 1, 2 * dilation_px + 1))
        dil = cv2.dilate(core_mask, k)
        outer_cnts, _ = cv2.findContours(dil, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if outer_cnts:
            halo_layer = out.copy()
            cv2.drawContours(halo_layer, outer_cnts, -1, halo_color, 1, cv2.LINE_AA)
            cv2.addWeighted(halo_layer, 0.55, out, 0.45, 0.0, dst=out)

    # Crisp inner core contour with subtle glow
    core_cnts, _ = cv2.findContours(core_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if core_cnts:
        glow = out.copy()
        cv2.drawContours(glow, core_cnts, -1, core_color, 3, cv2.LINE_AA)
        cv2.addWeighted(glow, 0.35, out, 0.65, 0.0, dst=out)
        cv2.drawContours(out, core_cnts, -1, core_color, 1, cv2.LINE_AA)
    return out


def _draw_corner_brackets(
    canvas: np.ndarray,
    boxes: list[TrackedPatchBox],
) -> np.ndarray:
    """Render minimal optical corner brackets, velocity cue, and compact track tag."""
    if not boxes:
        return canvas
    out = canvas.copy()
    h, w = out.shape[:2]
    for box in boxes:
        x1, y1 = max(2, int(round(box.x1))), max(2, int(round(box.y1)))
        x2, y2 = min(w - 3, int(round(box.x2))), min(h - 3, int(round(box.y2)))
        bw, bh = x2 - x1, y2 - y1
        if bw < 6 or bh < 6:
            continue
        arm = max(6, min(18, min(bw, bh) // 4))
        if box.state == "confirmed":
            color = (255, 245, 224)
        elif box.state == "coasting":
            color = (250, 190, 62)
        else:
            color = (186, 198, 214)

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
        for p1, p2 in segs:
            cv2.line(out, p1, p2, color, 2, cv2.LINE_AA)

        # Compact track tag above top-left corner
        tag = f"#{box.track_id} {int(round(box.peak_prob * 100))}%"
        if box.state == "coasting":
            tag += " coast"
        (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.38, 1)
        tx = min(max(2, x1), max(2, w - tw - 10))
        ty = y1 - 6 if y1 - th - 10 >= 0 else min(h - 4, y2 + th + 8)
        bg = out.copy()
        cv2.rectangle(bg, (tx - 3, ty - th - 3), (tx + tw + 4, ty + 3), (14, 16, 20), -1)
        cv2.addWeighted(bg, 0.72, out, 0.28, 0.0, dst=out)
        cv2.putText(out, tag, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.38, color, 1, cv2.LINE_AA)

        # Velocity vector arrow when moving noticeably
        speed = math.hypot(box.vx, box.vy)
        if speed >= 2.0:
            cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
            scale = min(3.0, 26.0 / max(speed, 1e-3))
            ex = int(np.clip(round(cx + box.vx * scale), 4, w - 5))
            ey = int(np.clip(round(cy + box.vy * scale), 4, h - 5))
            cv2.arrowedLine(out, (cx, cy), (ex, ey), color, 1, cv2.LINE_AA, tipLength=0.35)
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
) -> np.ndarray:
    """Render an optical probability heatmap that keeps clean video crisp and un-darkened."""
    prob = np.clip(probability.astype(np.float32), 0.0, 1.0)
    if prob.shape != display.shape[:2]:
        prob = cv2.resize(
            prob, (display.shape[1], display.shape[0]), interpolation=cv2.INTER_LINEAR
        )

    base = display.astype(np.float32)
    # Subtle background desaturation only when a threat is active so hotspots pop cleanly
    if flagged:
        luma = cv2.cvtColor(display, cv2.COLOR_RGB2GRAY).astype(np.float32)[..., None]
        bg_weight = 1.0 - _smoothstep(0.04, 0.22, prob)[..., None]
        base = base * (1.0 - 0.24 * bg_weight) + luma * (0.24 * bg_weight)

    idx = np.clip(np.rint(np.power(prob, 0.85) * 255.0), 0, 255).astype(np.uint8)
    if style == "contour":
        color_map = _LUT_EMBER[idx].astype(np.float32)
        alpha = (_smoothstep(max(0.06, pixel_threshold * 0.7), 0.85, prob) * 0.26)[..., None]
        core_col, halo_col = (255, 224, 130), (249, 132, 62)
    elif style == "spectral":
        color_map = _LUT_SPECTRAL[idx].astype(np.float32)
        alpha = (_smoothstep(0.04, 0.72, prob) * 0.66)[..., None]
        core_col, halo_col = (196, 252, 245), (56, 206, 192)
    else:  # "ember"
        color_map = _LUT_EMBER[idx].astype(np.float32)
        alpha = (_smoothstep(0.04, 0.72, prob) * 0.66)[..., None]
        core_col, halo_col = (255, 236, 178), (249, 128, 56)

    blended = np.clip(base * (1.0 - alpha) + color_map * alpha, 0.0, 255.0).astype(np.uint8)
    blended = _draw_contours(
        blended,
        prob,
        pixel_threshold=pixel_threshold,
        dilation_px=dilation_px,
        core_color=core_col,
        halo_color=halo_col,
        flagged=flagged,
    )
    if tracked_boxes:
        blended = _draw_corner_brackets(blended, tracked_boxes)
    return blended


@dataclass
class XRayVisuals:
    """Rendered RGB uint8 optical plates for the Evidence X-Ray Inspector."""

    composite: np.ndarray
    rgb_map: np.ndarray
    yolo_map: np.ndarray | None
    forensic_map: np.ndarray | None


def _render_single_channel_xray(
    plate: np.ndarray,
    prob: np.ndarray,
    lut: np.ndarray,
    contour_color: tuple[int, int, int],
    *,
    lo: float,
    hi: float,
    contour_thr: float,
    relative_baseline: bool = False,
) -> np.ndarray:
    p = np.clip(prob.astype(np.float32), 0.0, 1.0)
    if p.shape != plate.shape[:2]:
        p = cv2.resize(p, (plate.shape[1], plate.shape[0]), interpolation=cv2.INTER_LINEAR)
    if relative_baseline:
        rel = np.clip((p - float(np.percentile(p, 55))) / max(1.0 - lo, 0.2), 0.0, 1.0)
        intensity = _smoothstep(0.10, 0.52, rel) * _smoothstep(lo, hi, p)
    else:
        intensity = _smoothstep(lo, hi, p)
    idx = np.clip(np.rint(np.power(intensity, 0.85) * 255.0), 0, 255).astype(np.uint8)
    emission = lut[idx].astype(np.float32)
    a = intensity[..., None]
    out = np.clip(plate * (1.0 - 0.55 * a) + emission * (0.96 * a), 0.0, 255.0)
    img = out.astype(np.uint8)
    mask = (p >= contour_thr).astype(np.uint8)
    if mask.any():
        # Suppress tiny speckle islands (< 40 px) so contours stay razor-clean
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        clean = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k)
        cnts, _ = cv2.findContours(clean, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        big = [c for c in cnts if cv2.contourArea(c) >= 64.0]
        if big:
            layer = img.copy()
            cv2.drawContours(layer, big, -1, contour_color, 1, cv2.LINE_AA)
            cv2.addWeighted(layer, 0.78, img, 0.22, 0.0, dst=img)
    return img


def render_xray_maps(
    display: np.ndarray,
    *,
    rgb_prob: np.ndarray,
    yolo_prob: np.ndarray | None,
    forensic_prob: np.ndarray | None,
    fused_prob: np.ndarray | None = None,
    fusion_delta: np.ndarray | None = None,
    pixel_threshold: float = 0.15,
) -> XRayVisuals:
    """Render distinct Cyan (RGB), Amber (YOLO11n), Rose (Forensics) plates + Tri-Channel fusion."""
    h, w = display.shape[:2]
    plate = _xray_base(display, brightness=0.54)

    def _fit(arr: np.ndarray | None) -> np.ndarray | None:
        if arr is None:
            return None
        p = arr.astype(np.float32)
        return cv2.resize(p, (w, h), interpolation=cv2.INTER_LINEAR) if p.shape != (h, w) else p

    r_p = np.clip(_fit(rgb_prob), 0.0, 1.0)
    y_p = np.clip(_fit(yolo_prob), 0.0, 1.0) if yolo_prob is not None else None
    f_p = np.clip(_fit(forensic_prob), 0.0, 1.0) if forensic_prob is not None else None
    fused_p = np.clip(_fit(fused_prob), 0.0, 1.0) if fused_prob is not None else r_p
    delta_p = _fit(fusion_delta)

    rgb_img = _render_single_channel_xray(
        plate,
        r_p,
        _LUT_XRAY_RGB,
        (148, 240, 255),
        lo=0.06,
        hi=0.68,
        contour_thr=max(pixel_threshold, 0.22),
    )
    yolo_img = (
        _render_single_channel_xray(
            plate, y_p, _LUT_XRAY_YOLO, (255, 224, 128), lo=0.30, hi=0.76, contour_thr=0.45
        )
        if y_p is not None
        else None
    )
    for_img = (
        _render_single_channel_xray(
            plate,
            f_p,
            _LUT_XRAY_FORENSIC,
            (255, 178, 224),
            lo=0.26,
            hi=0.62,
            contour_thr=0.38,
            relative_baseline=True,
        )
        if f_p is not None
        else None
    )

    # Tri-Channel additive optical composite: Cyan (RGB) + Amber (YOLO11n) + Rose (Forensics)
    r_e = _smoothstep(0.08, 0.72, r_p)
    y_e = _smoothstep(0.32, 0.78, y_p) if y_p is not None else np.zeros_like(r_e)
    if f_p is not None:
        f_rel = np.clip((f_p - float(np.percentile(f_p, 55))) / 0.55, 0.0, 1.0)
        f_e = _smoothstep(0.12, 0.55, f_rel) * _smoothstep(0.28, 0.50, f_p)
    else:
        f_e = np.zeros_like(r_e)
    if delta_p is not None:
        # Highlight genuine positive fusion boost where evidence branches rescued RGB
        boost_e = _smoothstep(0.25, 1.80, np.clip(delta_p, 0.0, 4.0)) * _smoothstep(
            0.14, 0.38, fused_p
        )
        f_e = np.maximum(f_e, boost_e * 0.85)

    comp = plate * 0.92
    comp[:, :, 0] += r_e * 26.0 + y_e * 238.0 + f_e * 230.0
    comp[:, :, 1] += r_e * 212.0 + y_e * 172.0 + f_e * 58.0
    comp[:, :, 2] += r_e * 246.0 + y_e * 28.0 + f_e * 172.0
    composite = np.clip(comp, 0.0, 255.0).astype(np.uint8)

    # Single crisp fused-patch perimeter contour (zero noisy background spaghetti)
    fused_mask = (fused_p >= max(pixel_threshold, 0.15)).astype(np.uint8)
    if fused_mask.any():
        cnts, _ = cv2.findContours(fused_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        big = [c for c in cnts if cv2.contourArea(c) >= 64.0]
        if big:
            glow = composite.copy()
            cv2.drawContours(glow, big, -1, (255, 250, 240), 3, cv2.LINE_AA)
            cv2.addWeighted(glow, 0.35, composite, 0.65, 0.0, dst=composite)
            cv2.drawContours(composite, big, -1, (255, 250, 240), 1, cv2.LINE_AA)

    return XRayVisuals(
        composite=composite,
        rgb_map=rgb_img,
        yolo_map=yolo_img,
        forensic_map=for_img,
    )


def render_xray_strip(
    visuals: XRayVisuals,
    *,
    rgb_share: float,
    yolo_share: float,
    forensic_share: float,
    fusion_boost: float,
    dominant_branch: str,
    supported: bool,
    target_width: int,
) -> np.ndarray:
    """Build a crisp 4-tile RGB strip (Tri-Channel | RGB | YOLO11n | Forensics) for local HUD."""
    h, w = visuals.composite.shape[:2]
    tiles: list[tuple[np.ndarray, str, tuple[int, int, int]]] = [
        (
            visuals.composite,
            f"Tri-Channel ({dominant_branch}, boost {fusion_boost:+.2f})",
            (238, 242, 248),
        ),
        (visuals.rgb_map, f"RGB Vision ({int(round(rgb_share * 100))}%)", (86, 224, 248)),
    ]
    if supported and visuals.yolo_map is not None:
        tiles.append(
            (visuals.yolo_map, f"YOLO11n ({int(round(yolo_share * 100))}%)", (250, 196, 62))
        )
    if supported and visuals.forensic_map is not None:
        tiles.append(
            (
                visuals.forensic_map,
                f"SafeForensics ({int(round(forensic_share * 100))}%)",
                (244, 114, 182),
            )
        )

    n = len(tiles)
    tw = max(64, target_width // n)
    th = max(48, int(round(tw * h / max(w, 1))))
    header_h = 26
    strip = np.full((th + header_h, target_width, 3), (18, 20, 26), dtype=np.uint8)
    font = cv2.FONT_HERSHEY_SIMPLEX
    for i, (img, label, color) in enumerate(tiles):
        x0 = i * tw
        cur_w = target_width - x0 if i == n - 1 else tw
        resized = cv2.resize(img, (cur_w, th), interpolation=cv2.INTER_AREA)
        strip[header_h : header_h + th, x0 : x0 + cur_w] = resized
        cv2.circle(strip, (x0 + 12, 13), 4, color, -1, cv2.LINE_AA)
        cv2.putText(strip, label, (x0 + 22, 18), font, 0.44, (226, 232, 240), 1, cv2.LINE_AA)
        if i > 0:
            cv2.line(strip, (x0, 0), (x0, th + header_h), (38, 42, 52), 1)
    cv2.line(strip, (0, 0), (target_width, 0), (46, 52, 64), 1)
    return strip
