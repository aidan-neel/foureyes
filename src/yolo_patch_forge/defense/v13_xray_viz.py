"""Multi-branch optical Evidence X-Ray rendering (RGB Cyan + YOLO11n Amber + Forensics Rose)."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


def build_lut(stops: tuple[tuple[float, tuple[int, int, int]], ...]) -> np.ndarray:
    """Interpolate a smooth 256x3 uint8 RGB lookup table from normalized control stops."""
    xs = np.linspace(0.0, 1.0, 256, dtype=np.float32)
    pts = np.asarray([s[0] for s in stops], dtype=np.float32)
    cols = np.asarray([s[1] for s in stops], dtype=np.float32)
    lut = np.empty((256, 3), dtype=np.uint8)
    for ch in range(3):
        lut[:, ch] = np.clip(np.rint(np.interp(xs, pts, cols[:, ch])), 0, 255).astype(np.uint8)
    return lut


def smoothstep(edge0: float, edge1: float, x: np.ndarray) -> np.ndarray:
    t = np.clip((x - edge0) / max(edge1 - edge0, 1e-6), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


# Distinct X-Ray channel optical signatures (Cyan = RGB, Amber = YOLO11n, Rose = Forensics)
_LUT_XRAY_RGB = build_lut(
    (
        (0.00, (6, 28, 42)),
        (0.30, (14, 148, 196)),
        (0.65, (56, 216, 248)),
        (0.90, (186, 246, 255)),
        (1.00, (245, 253, 255)),
    )
)
_LUT_XRAY_YOLO = build_lut(
    (
        (0.00, (42, 22, 6)),
        (0.30, (206, 118, 18)),
        (0.65, (250, 188, 38)),
        (0.90, (254, 234, 146)),
        (1.00, (255, 252, 234)),
    )
)
_LUT_XRAY_FORENSIC = build_lut(
    (
        (0.00, (42, 10, 32)),
        (0.30, (186, 36, 124)),
        (0.65, (244, 88, 168)),
        (0.90, (255, 184, 222)),
        (1.00, (255, 244, 250)),
    )
)


@dataclass
class XRayVisuals:
    """Rendered RGB uint8 optical plates for the Evidence X-Ray Inspector."""

    composite: np.ndarray
    rgb_map: np.ndarray
    yolo_map: np.ndarray | None
    forensic_map: np.ndarray | None


def _xray_base(display: np.ndarray, *, brightness: float = 0.54) -> np.ndarray:
    gray = cv2.cvtColor(display, cv2.COLOR_RGB2GRAY).astype(np.float32) * brightness
    plate = np.empty_like(display, dtype=np.float32)
    plate[:, :, 0] = gray * 0.94
    plate[:, :, 1] = gray * 0.97
    plate[:, :, 2] = np.clip(gray * 1.03, 0.0, 255.0)
    return plate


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
        intensity = smoothstep(0.10, 0.52, rel) * smoothstep(lo, hi, p)
    else:
        intensity = smoothstep(lo, hi, p)
    idx = np.clip(np.rint(np.power(intensity, 0.85) * 255.0), 0, 255).astype(np.uint8)
    emission = lut[idx].astype(np.float32)
    a = intensity[..., None]
    img = np.clip(plate * (1.0 - 0.55 * a) + emission * (0.96 * a), 0.0, 255.0).astype(np.uint8)
    mask = (p >= contour_thr).astype(np.uint8)
    if mask.any():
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

    r_e = smoothstep(0.08, 0.72, r_p)
    y_e = smoothstep(0.32, 0.78, y_p) if y_p is not None else np.zeros_like(r_e)
    if f_p is not None:
        f_rel = np.clip((f_p - float(np.percentile(f_p, 55))) / 0.55, 0.0, 1.0)
        f_e = smoothstep(0.12, 0.55, f_rel) * smoothstep(0.28, 0.50, f_p)
    else:
        f_e = np.zeros_like(r_e)
    if delta_p is not None:
        boost_e = smoothstep(0.25, 1.80, np.clip(delta_p, 0.0, 4.0)) * smoothstep(
            0.14, 0.38, fused_p
        )
        f_e = np.maximum(f_e, boost_e * 0.85)

    comp = plate * 0.92
    comp[:, :, 0] += r_e * 26.0 + y_e * 238.0 + f_e * 230.0
    comp[:, :, 1] += r_e * 212.0 + y_e * 172.0 + f_e * 58.0
    comp[:, :, 2] += r_e * 246.0 + y_e * 28.0 + f_e * 172.0
    composite = np.clip(comp, 0.0, 255.0).astype(np.uint8)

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
