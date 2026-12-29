"""Bounded video hysteresis, one instance per source."""

from dataclasses import dataclass, replace
from time import monotonic

import numpy as np

from ._ops import extract_boxes, logit, pool12_score, resize_bilinear


@dataclass
class StabilizedFrame:
    flagged: bool
    alert_confirmed: bool
    track_state: str
    mask: np.ndarray
    prob_map: np.ndarray
    extra_dilation_px: int
    coast_age: int
    duplicate_frame: bool = False


@dataclass
class _Track:
    center: np.ndarray
    crop: np.ndarray
    velocity: np.ndarray
    last_hit: float
    confirmed: bool = False
    age: int = 0
    unsupported: bool = False


def _candidates(prob, threshold):
    height, width = prob.shape
    scale = min(1, 160 / width)
    small = resize_bilinear(prob, max(1, round(height * scale)), round(width * scale))
    boxes = extract_boxes(small >= threshold, small)
    for box in boxes[np.argsort(-boxes[:, 4])[:6]]:
        if box[6] < 6:
            continue
        left, top, right, bottom = np.rint(box[:4] / scale).astype(int)
        region = prob[max(0, top - 12) : bottom + 12, max(0, left - 12) : right + 12]
        center = np.array([(top + bottom) / 2, (left + right) / 2])
        yield center, prob[top:bottom, left:right], pool12_score(logit(region))


class Stabilizer:
    def __init__(self):
        self.reset()

    def reset(self):
        self.tracks = []
        self.context = self.previous = self.seq = self.timestamp = None

    def update(
        self,
        raw_prob,
        raw_score,
        *,
        thr_5,
        thr_1,
        gate="recall",
        pixel_threshold=0.15,
        source_seq=None,
        capture_ms=None,
        context_key="",
    ):
        if gate not in ("recall", "strict"):
            raise ValueError("Unknown gate")
        now = monotonic() * 1000 if capture_ms is None else float(capture_ms)
        if not np.isfinite(now):
            raise ValueError("Expected a finite capture time")
        context = (raw_prob.shape, gate, thr_5, thr_1, context_key)
        if context != self.context:
            self.reset()
        if (source_seq is not None and self.seq is not None and source_seq <= self.seq) or (
            self.timestamp is not None and now <= self.timestamp
        ):
            return replace(self.previous, duplicate_frame=True)
        elapsed = now - self.timestamp if self.timestamp is not None else 0.0
        if elapsed > 500:
            self.reset()
        self.context, self.timestamp = context, now
        if source_seq is not None:
            self.seq = source_seq
        strict = gate == "strict"
        threshold = thr_1 if strict else thr_5
        band = max(thr_1 - thr_5, 0.1)
        exit_score = threshold - (0.18 if strict else 0.30) * band
        max_frames, max_ms = (2, 100) if strict else (3, 150)
        hit = bool(raw_score >= threshold)
        prob = np.nan_to_num(raw_prob).clip(0, 1)
        mask = prob >= pixel_threshold if hit else np.zeros_like(prob, bool)
        candidates = list(_candidates(prob, pixel_threshold))
        kept = []
        extra = 0
        for track in self.tracks:
            predicted = track.center + track.velocity * elapsed
            distance = [np.linalg.norm(center - predicted) for center, _, _ in candidates]
            match = int(np.argmin(distance)) if distance else None
            supported = match is not None and distance[match] <= max(
                16, max(track.crop.shape) * 0.8
            )
            local = -np.inf
            if supported:
                center, crop, local = candidates.pop(match)
                velocity = (center - track.center) / max(elapsed, 1)
                track.velocity = 0.55 * velocity + 0.45 * track.velocity
                track.center = center
            if hit and local >= threshold:
                track.last_hit, track.age, track.confirmed = now, 0, True
                track.crop, track.unsupported = crop.copy(), False
            else:
                track.age += 1
                since = now - track.last_hit
                if not track.confirmed or track.age > max_frames or since > max_ms:
                    continue
                if local < exit_score:
                    if track.unsupported or since > 65:
                        continue
                    track.center, track.unsupported = predicted, True
                else:
                    track.unsupported = False
                held = track.crop * (0.88 if track.unsupported else 0.92**track.age)
                origin = np.rint(track.center - np.array(held.shape) / 2).astype(int)
                limits = np.minimum(origin + held.shape, prob.shape)
                start = np.maximum(origin, 0)
                if np.any(start >= limits):
                    continue
                region = tuple(map(slice, start, limits))
                piece = held[tuple(map(slice, start - origin, limits - origin))]
                if not (piece >= pixel_threshold).any():
                    continue
                np.maximum(prob[region], piece, out=prob[region])
                mask[region] |= prob[region] >= pixel_threshold
            extra = max(extra, min(8, round(np.linalg.norm(track.velocity) * 16)))
            kept.append(track)
        for center, crop, local in candidates:
            if hit and local >= threshold and len(kept) < 3:
                kept.append(_Track(center, crop.copy(), np.zeros(2), now))
        self.tracks = kept
        age = max((track.age for track in kept), default=0)
        confirmed = any(track.confirmed for track in kept)
        strong = raw_score >= threshold + (0.10 if strict else 0.20) * band
        state = "confirmed" if confirmed else "tentative" if hit else "clean"
        if not hit and age:
            state = "coasting"
        self.previous = StabilizedFrame(
            hit or bool(age), bool(strong or confirmed), state, mask, prob, extra, age
        )
        return self.previous
