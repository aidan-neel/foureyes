"""Defense v10 adaptive probability EMA, bounded contour persistence and display heatmap."""

from __future__ import annotations

import cv2
import numpy as np

REF_FRAME_MS = 1000.0 / 30.0
HOLD_DECAY = 0.92
COAST_DECAY = 0.88
HIST_TAU_FRAC = 0.75
# (max normalized movement m, min post-warp overlap q, current-frame weight alpha)
ALPHA_TABLE: tuple[tuple[float, float, float], ...] = (
    (0.03, 0.85, 0.22),
    (0.10, 0.70, 0.40),
    (0.25, 0.50, 0.65),
    (0.55, 0.25, 0.78),
)
_DISKS: dict[int, np.ndarray] = {}


def base_alpha(m: float, q: float, *, fresh: bool) -> float:
    """Current-frame weight: heavy smoothing only when the patch is still and well aligned."""
    if fresh:
        return 1.0
    for max_m, min_q, alpha in ALPHA_TABLE:
        if m <= max_m and q >= min_q:
            return alpha
    return 1.0


def damp_cascade_switch(alpha: float, *, switched: bool, m: float, q: float, cap: float) -> float:
    """Absorb the 1-model vs 2-model contour jump when the cascade flips on a tracked patch."""
    if switched and q >= 0.40 and m <= 0.30:
        return min(alpha, cap)
    return alpha


def cadence_alpha(alpha: float, dt_ms: float) -> float:
    """Equivalent per-frame weight at the real cadence (5-60 FPS) from a 30 FPS reference."""
    if alpha >= 1.0:
        return 1.0
    adjusted = 1.0 - (1.0 - alpha) ** (max(dt_ms, 1.0) / REF_FRAME_MS)
    if dt_ms >= REF_FRAME_MS:
        adjusted = max(adjusted, alpha)
    return float(np.clip(adjusted, 0.0, 1.0))


def history_radius(m: float) -> int:
    if m <= 0.05:
        return 3
    if m <= 0.15:
        return 2
    return 0


def _disk(radius: int) -> np.ndarray:
    if radius not in _DISKS:
        size = 2 * radius + 1
        _DISKS[radius] = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))
    return _DISKS[radius]


def persistent_mask(
    p_crop: np.ndarray, e_crop: np.ndarray, tau: float, radius: int, max_add_frac: float
) -> tuple[np.ndarray, np.ndarray]:
    """`M_raw | M_hist`: history only fills a thin ring next to current raw evidence.

    The ring is capped at `max_add_frac * |M_raw|` pixels (highest EMA first), so the mask
    can never grow without bound and never keeps a pixel far from where the patch is now.
    """
    m_raw = p_crop >= tau
    raw_count = int(np.count_nonzero(m_raw))
    if radius <= 0 or raw_count == 0 or max_add_frac <= 0.0:
        return m_raw, np.zeros_like(m_raw)
    grown = cv2.dilate(m_raw.astype(np.uint8), _disk(radius)).astype(bool)
    m_hist = (e_crop >= HIST_TAU_FRAC * tau) & grown & ~m_raw
    budget = int(max_add_frac * raw_count)
    added = int(np.count_nonzero(m_hist))
    if added > budget:
        flat = np.flatnonzero(m_hist)
        keep = flat[np.argsort(-e_crop.ravel()[flat], kind="stable")[:budget]]
        m_hist = np.zeros_like(m_hist)
        m_hist.ravel()[keep] = True
    return m_raw | m_hist, m_hist


def blend(p_crop: np.ndarray, warped: np.ndarray, alpha: float) -> np.ndarray:
    if alpha >= 1.0:
        return p_crop.copy()
    return (alpha * p_crop + (1.0 - alpha) * warped).astype(np.float32, copy=False)


class DisplayHeatmap:
    """Low-res background EMA for display only; it never feeds the mitigation mask."""

    def __init__(self, alpha: float, floor: float) -> None:
        self.alpha = float(alpha)
        self.floor = float(floor)
        self._bg: np.ndarray | None = None

    def reset(self) -> None:
        self._bg = None

    def update(self, small: np.ndarray) -> None:
        if self._bg is None or self._bg.shape != small.shape:
            self._bg = small.astype(np.float32, copy=True)
            return
        self._bg *= 1.0 - self.alpha
        self._bg += self.alpha * small

    def render(
        self,
        shape: tuple[int, int],
        overlays: list[tuple[tuple[int, int, int, int], np.ndarray]],
        prob: np.ndarray,
        mask: np.ndarray | None,
    ) -> np.ndarray:
        height, width = shape
        if self._bg is None or float(self._bg.max()) < self.floor:
            heat = np.zeros(shape, dtype=np.float32)
        else:
            _, bg = cv2.threshold(self._bg, self.floor, 0.0, cv2.THRESH_TOZERO)
            heat = cv2.resize(bg, (width, height), interpolation=cv2.INTER_LINEAR)
        for (x1, y1, x2, y2), crop in overlays:
            region = heat[y1:y2, x1:x2]
            np.maximum(region, crop, out=region)
        if mask is not None and mask.any():
            np.maximum(heat, prob, out=heat, where=mask)
        return heat
