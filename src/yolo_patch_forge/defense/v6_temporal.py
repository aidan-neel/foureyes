"""Real-time quarter-resolution temporal patch tracker for Defense v6 video."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Literal

import cv2
import numpy as np
from pydantic import BaseModel, Field

TrackState = Literal["clean", "tentative", "confirmed", "coasting"]


class TemporalTrackerConfig(BaseModel, extra="forbid", allow_inf_nan=False):
    tracking_width: int = Field(default=160, ge=32, le=640)
    max_tracks: int = Field(default=3, ge=1, le=16)
    max_candidates: int = Field(default=6, ge=1, le=32)
    confirm_hits: int = Field(default=2, ge=1, le=10)
    confirm_window: int = Field(default=3, ge=1, le=30)
    hold_norm_margin: float = Field(default=0.12, ge=0.0, le=5.0)
    max_coast_ms: float = Field(default=150.0, ge=0.0)
    max_coast_frames: int = Field(default=3, ge=0, le=30)
    high_conf_coast_ms: float = Field(default=65.0, ge=0.0)
    high_conf_coast_frames: int = Field(default=1, ge=0, le=10)
    max_hold_ms: float = Field(default=500.0, ge=0.0)
    max_gap_ms: float = Field(default=500.0, ge=0.0)
    velocity_ema: float = Field(default=0.55, gt=0.0, le=1.0)
    coast_velocity_decay: float = Field(default=0.50, gt=0.0, le=1.0)
    max_speed_px: float = Field(default=96.0, ge=0.0)
    min_component_area_px: int = Field(default=48, ge=1)
    prob_decay: float = Field(default=0.82, gt=0.0, le=1.0)
    max_extra_dilation_px: int = Field(default=12, ge=0, le=64)


class TrackedPatchBox(BaseModel):
    track_id: int
    x1: float
    y1: float
    x2: float
    y2: float
    vx: float
    vy: float
    peak_prob: float
    area_px: int
    state: Literal["tentative", "confirmed", "coasting"]


@dataclass
class TemporalUpdate:
    raw_score: float
    raw_flagged: bool
    flagged: bool
    track_state: TrackState
    coast_age: int
    prob_map: np.ndarray
    boxes: list[TrackedPatchBox]
    extra_dilation_px: int


@dataclass
class _Candidate:
    box: tuple[float, float, float, float]
    peak: float
    area_px: int
    border_touch: bool
    obs_mask: np.ndarray
    obs_origin: tuple[int, int]

    @property
    def cx(self) -> float:
        return 0.5 * (self.box[0] + self.box[2])

    @property
    def cy(self) -> float:
        return 0.5 * (self.box[1] + self.box[3])


@dataclass
class _Track:
    track_id: int
    box: tuple[float, float, float, float]
    cx: float
    cy: float
    vx: float
    vy: float
    peak_prob: float
    area_px: int
    obs_mask: np.ndarray
    obs_origin: tuple[int, int]
    confirmed: bool = False
    hit_frames: list[int] = field(default_factory=list)
    last_real_ts: float = 0.0
    coast_age: int = 0
    credit_ms: float = 0.0
    credit_frames: int = 0

    @property
    def extent(self) -> float:
        return max(self.box[2] - self.box[0], self.box[3] - self.box[1])


def _extract_candidates(
    small: np.ndarray, raw_prob: np.ndarray, pixel_threshold: float, config: TemporalTrackerConfig
) -> list[_Candidate]:
    track_h, track_w = small.shape[:2]
    height, width = raw_prob.shape[:2]
    sx, sy = width / float(track_w), height / float(track_h)
    binary = (small >= pixel_threshold).astype(np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    items: list[_Candidate] = []
    for idx in range(1, count):
        left, top, comp_w, comp_h, area_small = map(int, stats[idx])
        if area_small < config.min_component_area_px:
            continue
        comp = labels[top : top + comp_h, left : left + comp_w] == idx
        peak = float(small[top : top + comp_h, left : left + comp_w][comp].max())
        bx1, by1 = max(0, int(math.floor(left * sx))), max(0, int(math.floor(top * sy)))
        bx2 = min(width, int(math.ceil((left + comp_w) * sx)))
        by2 = min(height, int(math.ceil((top + comp_h) * sy)))
        full = cv2.resize(
            comp.astype(np.uint8), (bx2 - bx1, by2 - by1), interpolation=cv2.INTER_NEAREST
        ).astype(bool)
        crop = raw_prob[by1:by2, bx1:bx2]
        obs_mask = np.where(full & (crop >= pixel_threshold), crop, 0.0).astype(np.float32)
        if not obs_mask.any():
            continue
        x1, y1, x2, y2 = left * sx, top * sy, (left + comp_w) * sx, (top + comp_h) * sy
        border = left <= 0 or top <= 0 or left + comp_w >= track_w or top + comp_h >= track_h
        area = int(round(area_small * sx * sy))
        items.append(_Candidate((x1, y1, x2, y2), peak, area, border, obs_mask, (bx1, by1)))
    items.sort(key=lambda item: (-item.peak, -item.area_px))
    return items[: config.max_candidates]


class TemporalPatchTracker:
    """Pure NumPy/OpenCV temporal tracker with ROI hold and zero-lag raw hits."""

    def __init__(self, config: TemporalTrackerConfig | None = None) -> None:
        self.config = config or TemporalTrackerConfig()
        self.reset()

    def reset(self) -> None:
        self._context_key: str | None = None
        self._shape: tuple[int, int] | None = None
        self._last_ts: float | None = None
        self._frame_idx = 0
        self._next_id = 1
        self._tracks: list[_Track] = []

    def _coast_offset(self, track: _Track, age: int) -> tuple[float, float]:
        if age <= 0:
            return 0.0, 0.0
        decay = self.config.coast_velocity_decay
        factor = sum(decay**j for j in range(1, age + 1))
        total_x, total_y = track.vx * factor, track.vy * factor
        limit = 0.5 * track.extent
        distance = math.hypot(total_x, total_y)
        if distance > limit > 1e-6:
            scale = limit / distance
            return total_x * scale, total_y * scale
        return total_x, total_y

    def _coast_mask(
        self, track: _Track, offset_x: float, offset_y: float, decay: float, width: int, height: int
    ) -> tuple[np.ndarray, tuple[int, int, int, int]] | None:
        ox1, oy1 = track.obs_origin
        oh, ow = track.obs_mask.shape[:2]
        ox2, oy2 = ox1 + ow, oy1 + oh
        rx1 = max(0, min(ox1, int(math.floor(ox1 + offset_x)) - 2))
        ry1 = max(0, min(oy1, int(math.floor(oy1 + offset_y)) - 2))
        rx2 = min(width, max(ox2, int(math.ceil(ox2 + offset_x)) + 2))
        ry2 = min(height, max(oy2, int(math.ceil(oy2 + offset_y)) + 2))
        rw, rh = rx2 - rx1, ry2 - ry1
        out = np.zeros((rh, rw), dtype=np.float32)
        dst_x, dst_y = ox1 - rx1, oy1 - ry1
        out[dst_y : dst_y + oh, dst_x : dst_x + ow] = track.obs_mask
        mat = np.array([[1.0, 0.0, dst_x + offset_x], [0.0, 1.0, dst_y + offset_y]], np.float32)
        shifted = cv2.warpAffine(track.obs_mask, mat, (rw, rh))
        np.maximum(out, shifted, out=out)
        out *= float(decay)
        return out, (rx1, ry1, rx2, ry2)

    def _apply_hit(
        self,
        track: _Track | None,
        cand: _Candidate,
        raw_score: float,
        thr_1: float,
        now_ts: float,
        frame_idx: int,
    ) -> _Track:
        cfg = self.config
        if track is None:
            c = cand
            b, p, ar, om, oo = c.box, c.peak, c.area_px, c.obs_mask, c.obs_origin
            track = _Track(self._next_id, b, c.cx, c.cy, 0.0, 0.0, p, ar, om, oo)
            self._next_id += 1
        else:
            steps = max(1, track.coast_age + 1)
            obs_dx, obs_dy = (cand.cx - track.cx) / steps, (cand.cy - track.cy) / steps
            if cand.border_touch:
                vx, vy = track.vx, track.vy
            elif not track.hit_frames:
                vx, vy = 0.0, 0.0
            else:
                vx = cfg.velocity_ema * obs_dx + (1.0 - cfg.velocity_ema) * track.vx
                vy = cfg.velocity_ema * obs_dy + (1.0 - cfg.velocity_ema) * track.vy
            speed = math.hypot(vx, vy)
            if speed > cfg.max_speed_px > 1e-6:
                vx, vy = vx * cfg.max_speed_px / speed, vy * cfg.max_speed_px / speed
            track.box, track.cx, track.cy = cand.box, cand.cx, cand.cy
            track.vx, track.vy, track.peak_prob, track.area_px = vx, vy, cand.peak, cand.area_px
            track.obs_mask, track.obs_origin = cand.obs_mask, cand.obs_origin
        track.last_real_ts, track.coast_age = now_ts, 0
        min_frame = frame_idx - cfg.confirm_window + 1
        track.hit_frames = [f for f in track.hit_frames if f >= min_frame]
        track.hit_frames.append(frame_idx)
        track.confirmed = track.confirmed or len(track.hit_frames) >= cfg.confirm_hits
        if track.confirmed:
            credit = (cfg.max_coast_ms, cfg.max_coast_frames)
        elif raw_score >= thr_1:
            credit = (cfg.high_conf_coast_ms, cfg.high_conf_coast_frames)
        else:
            credit = (0.0, 0)
        track.credit_ms, track.credit_frames = credit
        return track

    def _make_box(
        self,
        track: _Track,
        state: Literal["tentative", "confirmed", "coasting"],
        offset_x: float = 0.0,
        offset_y: float = 0.0,
        age: int = 0,
    ) -> TrackedPatchBox:
        cfg = self.config
        x1, y1, x2, y2 = track.box
        x1, y1, x2, y2 = x1 + offset_x, y1 + offset_y, x2 + offset_x, y2 + offset_y
        vel_decay = cfg.coast_velocity_decay**age
        peak = round(track.peak_prob * (cfg.prob_decay**age), 4)
        return TrackedPatchBox(
            track_id=track.track_id,
            x1=round(x1, 1),
            y1=round(y1, 1),
            x2=round(x2, 1),
            y2=round(y2, 1),
            vx=round(track.vx * vel_decay, 2),
            vy=round(track.vy * vel_decay, 2),
            peak_prob=peak,
            area_px=track.area_px,
            state=state,
        )

    def update(
        self,
        prob_map: np.ndarray,
        raw_score: float,
        *,
        thr_1: float,
        thr_5: float,
        pixel_threshold: float,
        context_key: str = "",
        timestamp_ms: float | None = None,
    ) -> TemporalUpdate:
        cfg = self.config
        prob = np.asarray(prob_map, dtype=np.float32)
        if prob.ndim != 2:
            raise ValueError(f"prob_map must be 2-D, got shape {prob.shape}")
        height, width = int(prob.shape[0]), int(prob.shape[1])
        now_ts = float(timestamp_ms) if timestamp_ms is not None else time.monotonic() * 1000.0
        reset = self._shape != (height, width) or self._context_key != context_key
        reset = reset or self._last_ts is None or now_ts <= self._last_ts
        reset = reset or (now_ts - float(self._last_ts or 0.0)) > cfg.max_gap_ms
        if reset:
            self.reset()
        self._shape, self._context_key, self._last_ts = (height, width), context_key, now_ts
        self._frame_idx += 1
        frame_idx = self._frame_idx
        raw_prob = np.clip(prob, 0.0, 1.0).astype(np.float32, copy=False)
        track_w = min(cfg.tracking_width, width)
        track_h = max(1, int(round(height * track_w / max(1, width))))
        if track_w == width and track_h == height:
            small = raw_prob
        else:
            small = cv2.resize(raw_prob, (track_w, track_h), interpolation=cv2.INTER_AREA)
        candidates = _extract_candidates(small, raw_prob, pixel_threshold, cfg)
        matched_tracks: set[int] = set()
        used_candidates: set[int] = set()
        for ci, cand in enumerate(candidates):
            best_idx, best_dist = -1, float("inf")
            for ti, track in enumerate(self._tracks):
                if ti in matched_tracks:
                    continue
                if track.coast_age == 0:
                    off_x, off_y = track.vx, track.vy
                else:
                    off_x, off_y = self._coast_offset(track, track.coast_age + 1)
                dist = math.hypot(cand.cx - (track.cx + off_x), cand.cy - (track.cy + off_y))
                cw, ch = cand.box[2] - cand.box[0], cand.box[3] - cand.box[1]
                gate = max(36.0, 0.75 * max(track.extent, cw, ch), 0.75 * cfg.max_speed_px)
                gate = max(gate, 1.5 * math.hypot(track.vx, track.vy))
                if dist <= gate and dist < best_dist:
                    best_idx, best_dist = ti, dist
            if best_idx >= 0:
                matched_tracks.add(best_idx)
                used_candidates.add(ci)
                self._tracks[best_idx] = self._apply_hit(
                    self._tracks[best_idx], cand, float(raw_score), thr_1, now_ts, frame_idx
                )
        for ci, cand in enumerate(candidates):
            if ci in used_candidates or len(self._tracks) >= cfg.max_tracks:
                continue
            cw = cand.box[2] - cand.box[0]
            if any(
                math.hypot(cand.cx - t.cx, cand.cy - t.cy) < 0.35 * max(t.extent, cw)
                for t in self._tracks
            ):
                continue
            self._tracks.append(
                self._apply_hit(None, cand, float(raw_score), thr_1, now_ts, frame_idx)
            )
            matched_tracks.add(len(self._tracks) - 1)
        raw_flagged = bool(raw_score >= thr_5)
        kept, boxes, coast_pieces = [], [], []
        for ti, track in enumerate(self._tracks):
            if ti in matched_tracks:
                kept.append(track)
                boxes.append(self._make_box(track, "confirmed" if track.confirmed else "tentative"))
                continue
            new_age = track.coast_age + 1
            elapsed = now_ts - track.last_real_ts
            if (
                track.credit_frames <= 0
                or track.credit_ms <= 0.0
                or elapsed > track.credit_ms
                or new_age > track.credit_frames
                or (track.confirmed and elapsed > cfg.max_hold_ms)
            ):
                continue
            offset_x, offset_y = self._coast_offset(track, new_age)
            pred_cx, pred_cy = track.cx + offset_x, track.cy + offset_y
            if not (0.0 <= pred_cx < width and 0.0 <= pred_cy < height):
                continue
            if track.confirmed:
                margin = max(8.0, 0.25 * track.extent)
                rx1 = max(0, int(math.floor(track.box[0] + offset_x - margin)))
                ry1 = max(0, int(math.floor(track.box[1] + offset_y - margin)))
                rx2 = min(width, int(math.ceil(track.box[2] + offset_x + margin)))
                ry2 = min(height, int(math.ceil(track.box[3] + offset_y + margin)))
                local = min(max(float(raw_prob[ry1:ry2, rx1:rx2].max()), 1e-6), 1 - 1e-6)
                local_logit = math.log(local / (1.0 - local))
                denom = max(float(thr_1) - float(thr_5), 1e-4)
                if (local_logit - float(thr_5)) / denom < -cfg.hold_norm_margin:
                    continue
            built = self._coast_mask(
                track, offset_x, offset_y, cfg.prob_decay**new_age, width, height
            )
            if built is None or not (built[0] >= pixel_threshold).any():
                continue
            crop, roi = built
            track.coast_age = new_age
            kept.append(track)
            coast_pieces.append((roi, crop))
            boxes.append(self._make_box(track, "coasting", offset_x, offset_y, new_age))
        self._tracks = kept
        flagged, output_prob = raw_flagged, raw_prob
        if not raw_flagged and coast_pieces:
            output_prob = raw_prob.copy()
            for (rx1, ry1, rx2, ry2), crop in coast_pieces:
                region = output_prob[ry1:ry2, rx1:rx2]
                np.maximum(region, crop, out=region)
            flagged = bool((output_prob >= pixel_threshold).any())
        states = {box.state for box in boxes}
        preferred = (
            ("coasting", "confirmed", "tentative")
            if not raw_flagged
            else ("confirmed", "tentative", "coasting")
        )
        track_state: TrackState = next((s for s in preferred if s in states), "clean")
        extra_dilation = 0
        if flagged and kept:
            speed = max(math.hypot(track.vx, track.vy) for track in kept)
            extra_dilation = min(cfg.max_extra_dilation_px, int(round(speed * 0.15)))
        coast_age = max((track.coast_age for track in kept), default=0)
        values = (
            float(raw_score),
            raw_flagged,
            bool(flagged),
            track_state,
            coast_age,
            output_prob,
            boxes,
            extra_dilation,
        )
        return TemporalUpdate(*values)
