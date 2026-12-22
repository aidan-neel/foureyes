"""Defense v10 candidate extraction, local pool12 scoring, association and crop warping."""

from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np

POOL_K = 12
CROP_PAD = 12
MAX_SPEED_PX_S = 2880.0
MAX_CROP_AREA = 98_304
AREA_RATIO_RANGE = (0.30, 3.33)
MAX_MATCH_COST = 0.80
AMBIGUITY_MARGIN = 0.08
EXACT_SEARCH_MAX_TRACKS = 5
_EPS_P = 1e-6
Box = tuple[float, float, float, float]
Roi = tuple[int, int, int, int]
THUMB_SIZE = (32, 18)


def sanitize_prob(raw_prob: np.ndarray) -> np.ndarray:
    """FP32 array in [0, 1] with NaN/Inf mapped to 0 so a bad frame never crashes a stream."""
    prob = np.asarray(raw_prob)
    if prob.ndim != 2 or prob.shape[0] < 1 or prob.shape[1] < 1:
        raise ValueError(f"raw_prob must be a non-empty 2-D map, got shape {prob.shape}")
    if prob.dtype == np.float32 and prob.flags.c_contiguous:
        lo = float(prob.min())
        hi = float(prob.max())
        # NaN fails both comparisons, so this guarantees all entries are finite and in [0, 1].
        if lo >= 0.0 and hi <= 1.0:
            return prob
    out = prob.astype(np.float32, copy=True)
    np.nan_to_num(out, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
    np.clip(out, 0.0, 1.0, out=out)
    return out


def sanitize_score(raw_score: float) -> float:
    try:
        value = float(raw_score)
    except (TypeError, ValueError):
        return -math.inf
    return value if math.isfinite(value) else -math.inf


def downsample(prob: np.ndarray, tracking_width: int) -> np.ndarray:
    """Peak-preserving downsample so motion-smeared blobs stay visible at tracking resolution."""
    height, width = prob.shape
    track_w = min(tracking_width, width)
    track_h = max(1, int(round(height * track_w / float(width))))
    if (track_h, track_w) == (height, width):
        return prob
    kh = max(1, int(math.ceil(height / float(track_h))))
    kw = max(1, int(math.ceil(width / float(track_w))))
    if kh > 1 or kw > 1:
        kernel = np.ones((kh, kw), dtype=np.uint8)
        peaked = cv2.dilate(prob, kernel)
        return cv2.resize(peaked, (track_w, track_h), interpolation=cv2.INTER_NEAREST)
    return cv2.resize(prob, (track_w, track_h), interpolation=cv2.INTER_AREA)


def logit(p: np.ndarray) -> np.ndarray:
    clipped = np.clip(p, _EPS_P, 1.0 - _EPS_P)
    return np.log(clipped / (1.0 - clipped))


def pad_roi(box: Box, width: int, height: int, pad: int = CROP_PAD) -> Roi:
    x1 = max(0, int(math.floor(box[0])) - pad)
    y1 = max(0, int(math.floor(box[1])) - pad)
    x2 = min(width, int(math.ceil(box[2])) + pad)
    y2 = min(height, int(math.ceil(box[3])) + pad)
    return x1, y1, max(x1 + 1, x2), max(y1 + 1, y2)


def union_roi(a: Roi, b: Roi | None) -> Roi:
    if b is None:
        return a
    return min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3])


def local_pool_score(prob: np.ndarray, roi: Roi) -> float:
    """Exact valid k x k mean of logits over the crop (matches F.avg_pool2d without border pad)."""
    x1, y1, x2, y2 = roi
    crop = logit(prob[y1:y2, x1:x2]).astype(np.float64, copy=False)
    h, w = crop.shape
    k = min(POOL_K, h, w)
    integ = cv2.integral(crop)
    sums = integ[k:, k:] - integ[:-k, k:] - integ[k:, :-k] + integ[:-k, :-k]
    return float(sums.max() / float(k * k))


@dataclass
class Candidate:
    box: Box
    peak: float
    area_px: float
    border_touch: bool
    roi: Roi
    local_score: float

    @property
    def cx(self) -> float:
        return 0.5 * (self.box[0] + self.box[2])

    @property
    def cy(self) -> float:
        return 0.5 * (self.box[1] + self.box[3])

    @property
    def extent(self) -> float:
        return max(self.box[2] - self.box[0], self.box[3] - self.box[1])

    def contains(self, x: float, y: float) -> bool:
        return box_contains(self.box, x, y)


def box_contains(box: Box, x: float, y: float) -> bool:
    return box[0] <= x <= box[2] and box[1] <= y <= box[3]


def extract_candidates(
    prob: np.ndarray,
    small: np.ndarray,
    pixel_threshold: float,
    *,
    min_area_px: int,
    max_candidates: int,
) -> list[Candidate]:
    """8-connected blobs on the tracking map, top `max_candidates` by (-peak, -area)."""
    height, width = prob.shape
    track_h, track_w = small.shape
    sx, sy = width / float(track_w), height / float(track_h)
    binary = (small >= min(0.15, pixel_threshold)).astype(np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    raw: list[tuple[float, int, tuple[int, int, int, int]]] = []
    for idx in range(1, count):
        left, top, comp_w, comp_h, area = (int(v) for v in stats[idx])
        if area < min_area_px:
            continue
        region = small[top : top + comp_h, left : left + comp_w]
        peak = float(region[labels[top : top + comp_h, left : left + comp_w] == idx].max())
        raw.append((peak, area, (left, top, comp_w, comp_h)))
    raw.sort(key=lambda item: (-item[0], -item[1]))
    items: list[Candidate] = []
    for peak, area, (left, top, comp_w, comp_h) in raw[:max_candidates]:
        box = (left * sx, top * sy, (left + comp_w) * sx, (top + comp_h) * sy)
        border = left <= 0 or top <= 0 or left + comp_w >= track_w or top + comp_h >= track_h
        roi = pad_roi(box, width, height)
        score = local_pool_score(prob, roi)
        items.append(Candidate(box, peak, area * sx * sy, border, roi, score))
    return items


def genuine_candidates(
    cands: list[Candidate], prob: np.ndarray, raw_flagged: bool, threshold: float
) -> set[int]:
    """Blobs that earn hit credit: local pool12 >= gate, else the blob holding the global peak.

    The fallback keeps tiny or blurred patches (whose 12 px pool dilutes them) trackable
    whenever the frame-level score already passed the gate.
    """
    if not raw_flagged:
        return set()
    hits = {i for i, c in enumerate(cands) if c.local_score >= threshold}
    if hits or not cands:
        return hits
    py, px = np.unravel_index(int(np.argmax(prob)), prob.shape)
    holder = [i for i, c in enumerate(cands) if c.contains(px + 0.5, py + 0.5)]
    return {holder[0]} if holder else set()


def box_iou(a: Box, b: Box) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0.0 else 0.0


def mask_iou(a: np.ndarray, b: np.ndarray) -> float:
    union = int(np.count_nonzero(a | b))
    return 1.0 if union == 0 else float(np.count_nonzero(a & b)) / float(union)


def cap_velocity(vx: float, vy: float) -> tuple[float, float]:
    speed = math.hypot(vx, vy)
    if speed <= MAX_SPEED_PX_S:
        return vx, vy
    scale = MAX_SPEED_PX_S / speed
    return vx * scale, vy * scale


@dataclass
class TrackPrior:
    """What association needs from a track: its box, motion and size at the last frame."""

    box: Box
    cx: float
    cy: float
    vx: float
    vy: float
    area: float
    extent: float
    border_touch: bool

    def predict(self, dt_s: float) -> tuple[float, float, Box]:
        dx, dy = self.vx * dt_s, self.vy * dt_s
        b = self.box
        return self.cx + dx, self.cy + dy, (b[0] + dx, b[1] + dy, b[2] + dx, b[3] + dy)


def match_cost(prior: TrackPrior, cand: Candidate, dt_s: float) -> float | None:
    """C = .55 (1 - IoU) + .30 min(d/r, 1) + .15 min(|log area ratio|, 1); None when gated out."""
    cx_hat, cy_hat, box_pred = prior.predict(dt_s)
    dist = math.hypot(cand.cx - cx_hat, cand.cy - cy_hat)
    speed = math.hypot(prior.vx, prior.vy)
    radius = max(16.0, 0.65 * prior.extent, 1.5 * speed * dt_s)
    if dist > radius:
        return None
    ratio = cand.area_px / max(prior.area, 1e-6)
    in_range = AREA_RATIO_RANGE[0] <= ratio <= AREA_RATIO_RANGE[1]
    if not (prior.border_touch or cand.border_touch or in_range):
        return None
    cost = 0.55 * (1.0 - box_iou(box_pred, cand.box)) + 0.30 * min(dist / radius, 1.0)
    cost += 0.15 * min(abs(math.log(max(ratio, 1e-6))), 1.0)
    return None if cost > MAX_MATCH_COST else cost


def _exact_assignment(costs: list[list[float | None]]) -> dict[int, int]:
    """Most matches, then least total cost; deterministic DFS (tracks are few)."""
    n_tracks = len(costs)
    best: tuple[int, float, tuple[int, ...]] = (0, 0.0, tuple([-1] * n_tracks))

    def dfs(ti: int, used: frozenset[int], picks: tuple[int, ...], n: int, total: float) -> None:
        nonlocal best
        if ti == n_tracks:
            if n > best[0] or (n == best[0] and total < best[1] - 1e-12):
                best = (n, total, picks)
            return
        for ci, cost in enumerate(costs[ti]):
            if cost is not None and ci not in used:
                dfs(ti + 1, used | {ci}, (*picks, ci), n + 1, total + cost)
        dfs(ti + 1, used, (*picks, -1), n, total)

    dfs(0, frozenset(), (), 0, 0.0)
    return {ti: ci for ti, ci in enumerate(best[2]) if ci >= 0}


def _greedy_assignment(costs: list[list[float | None]]) -> dict[int, int]:
    pairs = sorted(
        (cost, ti, ci)
        for ti, row in enumerate(costs)
        for ci, cost in enumerate(row)
        if cost is not None
    )
    out: dict[int, int] = {}
    used: set[int] = set()
    for _, ti, ci in pairs:
        if ti not in out and ci not in used:
            out[ti] = ci
            used.add(ci)
    return out


@dataclass
class Match:
    cand_idx: int
    cost: float
    ambiguous: bool


def associate(priors: list[TrackPrior], cands: list[Candidate], dt_s: float) -> dict[int, Match]:
    """Deterministic 1-to-1 min-cost association with an ambiguity flag per match."""
    if not priors or not cands:
        return {}
    costs = [[match_cost(p, c, dt_s) for c in cands] for p in priors]
    if len(priors) <= EXACT_SEARCH_MAX_TRACKS:
        assignment = _exact_assignment(costs)
    else:
        assignment = _greedy_assignment(costs)
    out: dict[int, Match] = {}
    for ti, ci in assignment.items():
        cost = costs[ti][ci]
        assert cost is not None
        rivals = [c for j, c in enumerate(costs[ti]) if j != ci and c is not None]
        rivals += [row[ci] for j, row in enumerate(costs) if j != ti and row[ci] is not None]
        ambiguous = any(r - cost <= AMBIGUITY_MARGIN for r in rivals if r is not None)
        out[ti] = Match(ci, cost, ambiguous)
    return out


@dataclass
class StoredCrop:
    """Undilated FP32 probability crop, downsampled when it exceeds `MAX_CROP_AREA` pixels."""

    data: np.ndarray
    origin: tuple[int, int]
    full_size: tuple[int, int]
    center: tuple[float, float]

    @property
    def scale_xy(self) -> tuple[float, float]:
        return self.data.shape[1] / float(self.full_size[0]), self.data.shape[0] / float(
            self.full_size[1]
        )


def store_crop(crop: np.ndarray, roi: Roi, center: tuple[float, float]) -> StoredCrop:
    height, width = crop.shape
    data = crop.astype(np.float32, copy=True)
    if height * width > MAX_CROP_AREA:
        shrink = math.sqrt(MAX_CROP_AREA / float(height * width))
        size = (max(1, int(width * shrink)), max(1, int(height * shrink)))
        data = cv2.resize(data, size, interpolation=cv2.INTER_AREA)
    return StoredCrop(data, (roi[0], roi[1]), (width, height), center)


def isotropic_scale(area_now: float, area_prev: float, border_touch: bool) -> float:
    if border_touch:
        return 1.0
    return float(np.clip(math.sqrt(max(area_now, 1e-6) / max(area_prev, 1e-6)), 0.90, 1.10))


def project_roi(
    stored: StoredCrop, center: tuple[float, float], k: float, width: int, height: int
) -> Roi | None:
    """Frame bounds the stored crop covers once re-centred on `center` and scaled by `k`."""
    ox, oy = stored.origin
    fw, fh = stored.full_size
    x1 = center[0] + k * (ox - stored.center[0])
    y1 = center[1] + k * (oy - stored.center[1])
    rx1, ry1 = max(0, int(math.floor(x1))), max(0, int(math.floor(y1)))
    rx2 = min(width, int(math.ceil(x1 + k * fw)))
    ry2 = min(height, int(math.ceil(y1 + k * fh)))
    if rx2 <= rx1 or ry2 <= ry1:
        return None
    return rx1, ry1, rx2, ry2


def warp_crop(stored: StoredCrop, roi: Roi, center: tuple[float, float], k: float) -> np.ndarray:
    """Bilinear warp of the stored crop into `roi` coordinates; outside pixels are 0.

    Only the warped crop is returned: the old untranslated mask is never unioned back in,
    so a moving patch leaves no trailing silhouette.
    """
    sx, sy = stored.scale_xy
    ox, oy = stored.origin
    tx = k * (ox - stored.center[0]) + center[0] - roi[0]
    ty = k * (oy - stored.center[1]) + center[1] - roi[1]
    mat = np.array([[k / sx, 0.0, tx], [0.0, k / sy, ty]], dtype=np.float32)
    size = (roi[2] - roi[0], roi[3] - roi[1])
    return cv2.warpAffine(
        stored.data,
        mat,
        size,
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0.0,
    )


def pad_crop_to(crop: np.ndarray, origin: tuple[int, int], roi: Roi) -> np.ndarray:
    """Place `crop` (whose top-left is `origin`) into a zero canvas covering `roi`."""
    out = np.zeros((roi[3] - roi[1], roi[2] - roi[0]), dtype=crop.dtype)
    ox, oy = origin[0] - roi[0], origin[1] - roi[1]
    out[oy : oy + crop.shape[0], ox : ox + crop.shape[1]] = crop
    return out


def scene_thumbnail(frame_rgb: np.ndarray) -> np.ndarray | None:
    arr = np.asarray(frame_rgb)
    if arr.ndim not in (2, 3) or arr.shape[0] < 1 or arr.shape[1] < 1:
        return None
    step_y = max(1, arr.shape[0] // (THUMB_SIZE[1] * 2))
    step_x = max(1, arr.shape[1] // (THUMB_SIZE[0] * 2))
    if step_y > 1 or step_x > 1:
        arr = arr[::step_y, ::step_x]
    if arr.dtype != np.uint8:
        arr = np.nan_to_num(arr.astype(np.float32), nan=0.0, posinf=255.0, neginf=0.0)
    small = cv2.resize(arr, THUMB_SIZE, interpolation=cv2.INTER_LINEAR).astype(np.float32)
    return small if small.ndim == 2 else small[..., :3].mean(axis=2)
