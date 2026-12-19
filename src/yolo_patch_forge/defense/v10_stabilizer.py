"""Defense v10 anti-flicker stabilizer: Schmitt-trigger hold with genuine-hit accounting.

Recall-first invariants (tested in `tests/test_defense_v10_stabilizer.py`):
- `flagged >= raw_flagged` and `mask >= raw mask` on every frame; frame 1 equals raw.
- Only a genuine hit (raw gate passed and the blob's local pool12 score clears the gate)
  refreshes hit credit or confirms a track, so sub-threshold evidence can extend a confirmed
  track for a bounded hold budget but can never confirm, refresh or latch it on.
- A tentative 1-hit track is dropped on its first miss: isolated blips never coast.
"""

from __future__ import annotations

import dataclasses
import math
import time
from dataclasses import dataclass, field
from typing import Literal

import numpy as np
from pydantic import BaseModel, Field

from yolo_patch_forge.defense.v6_temporal import TrackedPatchBox, TrackState
from yolo_patch_forge.defense.v10_masks import (
    COAST_DECAY,
    HOLD_DECAY,
    DisplayHeatmap,
    base_alpha,
    blend,
    cadence_alpha,
    damp_cascade_switch,
    history_radius,
    persistent_mask,
)
from yolo_patch_forge.defense.v10_motion import (
    Candidate,
    Roi,
    StoredCrop,
    TrackPrior,
    associate,
    box_contains,
    cap_velocity,
    downsample,
    extract_candidates,
    genuine_candidates,
    isotropic_scale,
    mask_iou,
    pad_crop_to,
    project_roi,
    sanitize_prob,
    sanitize_score,
    scene_thumbnail,
    store_crop,
    union_roi,
    warp_crop,
)

GateKind = Literal["recall", "strict"]
VELOCITY_EMA = 0.55


class V10StabilizerConfig(BaseModel, extra="forbid", allow_inf_nan=False):
    enabled: bool = True
    tracking_width: int = Field(default=160, ge=32, le=640)
    max_tracks: int = Field(default=3, ge=1, le=16)
    max_candidates: int = Field(default=6, ge=1, le=32)
    min_component_area_px: int = Field(default=6, ge=1)
    confirm_hits: int = Field(default=2, ge=1, le=10)
    confirm_window: int = Field(default=3, ge=1, le=30)
    recall_strong_frac: float = Field(default=0.20, ge=0.0, le=2.0)
    strict_strong_frac: float = Field(default=0.10, ge=0.0, le=2.0)
    recall_exit_frac: float = Field(default=0.30, ge=0.0, le=2.0)
    strict_exit_frac: float = Field(default=0.18, ge=0.0, le=2.0)
    recall_max_hold_frames: int = Field(default=3, ge=0, le=30)
    strict_max_hold_frames: int = Field(default=2, ge=0, le=30)
    recall_max_hold_ms: float = Field(default=150.0, ge=0.0)
    strict_max_hold_ms: float = Field(default=100.0, ge=0.0)
    max_unsupported_coast_frames: int = Field(default=1, ge=0, le=5)
    max_unsupported_coast_ms: float = Field(default=65.0, ge=0.0)
    max_gap_ms: float = Field(default=500.0, ge=0.0)
    scene_cut_mad: float = Field(default=45.0, ge=1.0, le=255.0)
    cascade_switch_alpha_cap: float = Field(default=0.25, gt=0.0, le=1.0)
    cascade_switch_frames: int = Field(default=2, ge=0, le=10)
    max_hist_add_frac: float = Field(default=0.12, ge=0.0, le=1.0)
    heatmap_bg_alpha: float = Field(default=0.20, gt=0.0, le=1.0)
    heatmap_floor: float = Field(default=0.03, ge=0.0, le=0.5)


@dataclass
class StabilizedFrame:
    raw_score: float
    raw_flagged: bool
    flagged: bool
    alert_confirmed: bool
    track_state: TrackState
    coast_age: int
    prob_map: np.ndarray
    heatmap_prob: np.ndarray
    mask: np.ndarray
    boxes: list[TrackedPatchBox]
    extra_dilation_px: int
    stabilizer_ms: float
    duplicate_frame: bool = False


@dataclass(frozen=True)
class GateParams:
    threshold: float
    strong: float
    exit: float
    max_hold_frames: int
    max_hold_ms: float


def gate_params(cfg: V10StabilizerConfig, gate: GateKind, thr_5: float, thr_1: float) -> GateParams:
    """Schmitt trigger around the authoritative gate `T` with a non-collapsing band `D`."""
    recall = gate == "recall"
    threshold = float(thr_5 if recall else thr_1)
    band = max(float(thr_1) - float(thr_5), 0.1)
    strong = threshold + (cfg.recall_strong_frac if recall else cfg.strict_strong_frac) * band
    exit_thr = threshold - (cfg.recall_exit_frac if recall else cfg.strict_exit_frac) * band
    frames = cfg.recall_max_hold_frames if recall else cfg.strict_max_hold_frames
    hold_ms = cfg.recall_max_hold_ms if recall else cfg.strict_max_hold_ms
    return GateParams(threshold, strong, exit_thr, frames, hold_ms)


@dataclass
class _Track:
    track_id: int
    box: tuple[float, float, float, float]
    area: float
    border: bool
    ema: StoredCrop
    hold: StoredCrop
    last_hit_ms: float = 0.0
    last_hit_seq: int | None = None
    last_hit_frame: int = 0
    hit_frames: list[int] = field(default_factory=list)
    vx: float = 0.0
    vy: float = 0.0
    peak: float = 0.0
    observations: int = 1
    confirmed: bool = False
    coast_age: int = 0
    unsupported: int = 0

    @property
    def cx(self) -> float:
        return 0.5 * (self.box[0] + self.box[2])

    @property
    def cy(self) -> float:
        return 0.5 * (self.box[1] + self.box[3])

    @property
    def extent(self) -> float:
        return max(self.box[2] - self.box[0], self.box[3] - self.box[1])

    def prior(self) -> TrackPrior:
        return TrackPrior(
            self.box, self.cx, self.cy, self.vx, self.vy, self.area, self.extent, self.border
        )


@dataclass
class _FrameCtx:
    prob: np.ndarray
    tau: float
    dt_ms: float
    now_ms: float
    frame_idx: int
    seq: int | None
    switched: bool
    pieces: list[tuple[Roi, np.ndarray, np.ndarray]] = field(default_factory=list)


class V10Stabilizer:
    """Pure NumPy/OpenCV v10 stabilizer; one instance per live stream."""

    def __init__(self, config: V10StabilizerConfig | None = None) -> None:
        self.config = config or V10StabilizerConfig()
        self._heat = DisplayHeatmap(self.config.heatmap_bg_alpha, self.config.heatmap_floor)
        self.reset()

    def reset(self) -> None:
        self._context_key: str | None = None
        self._shape: tuple[int, int] | None = None
        self._last_ts: float | None = None
        self._last_seq: int | None = None
        self._last_frame: StabilizedFrame | None = None
        self._thumb: np.ndarray | None = None
        self._last_cascade: bool | None = None
        self._switch_frame: int | None = None
        self._frame_idx = 0
        self._next_id = 1
        self._tracks: list[_Track] = []
        self._heat.reset()

    def _observe(self, track: _Track, cand: Candidate, ctx: _FrameCtx, ambiguous: bool):
        """Shared EMA + persistence update for any matched blob; returns (roi, e, mask)."""
        cfg = self.config
        height, width = ctx.prob.shape
        center = (cand.cx, cand.cy)
        k = isotropic_scale(cand.area_px, track.area, cand.border_touch or track.border)
        roi = union_roi(cand.roi, project_roi(track.ema, center, k, width, height))
        p_crop = ctx.prob[roi[1] : roi[3], roi[0] : roi[2]]
        warped = warp_crop(track.ema, roi, center, k)
        move = math.hypot(cand.cx - track.cx, cand.cy - track.cy) / max(track.extent, 16.0)
        overlap = mask_iou(p_crop >= ctx.tau, warped >= ctx.tau)
        alpha = base_alpha(move, overlap, fresh=ambiguous)
        alpha = damp_cascade_switch(
            alpha, switched=ctx.switched, m=move, q=overlap, cap=cfg.cascade_switch_alpha_cap
        )
        e_crop = blend(p_crop, warped, cadence_alpha(alpha, ctx.dt_ms))
        radius = 0 if ambiguous else history_radius(move)
        stable, _ = persistent_mask(p_crop, e_crop, ctx.tau, radius, cfg.max_hist_add_frac)
        dt_s = max(ctx.dt_ms, 1.0) / 1000.0
        if not (cand.border_touch or track.border):
            obs_vx, obs_vy = (cand.cx - track.cx) / dt_s, (cand.cy - track.cy) / dt_s
            if track.observations > 1:
                obs_vx = VELOCITY_EMA * obs_vx + (1.0 - VELOCITY_EMA) * track.vx
                obs_vy = VELOCITY_EMA * obs_vy + (1.0 - VELOCITY_EMA) * track.vy
            track.vx, track.vy = cap_velocity(obs_vx, obs_vy)
        track.box, track.area, track.border = cand.box, cand.area_px, cand.border_touch
        track.peak, track.observations = cand.peak, track.observations + 1
        track.ema = store_crop(e_crop, roi, center)
        return roi, e_crop, stable, k

    def _credit_hit(self, track: _Track, ctx: _FrameCtx) -> None:
        cfg = self.config
        min_frame = ctx.frame_idx - cfg.confirm_window + 1
        track.hit_frames = [f for f in track.hit_frames if f >= min_frame] + [ctx.frame_idx]
        track.confirmed = track.confirmed or len(track.hit_frames) >= cfg.confirm_hits
        track.last_hit_ms, track.last_hit_seq = ctx.now_ms, ctx.seq
        track.last_hit_frame, track.coast_age, track.unsupported = ctx.frame_idx, 0, 0
        track.hold = track.ema

    def _spawn(self, cand: Candidate, ctx: _FrameCtx) -> _Track:
        roi = cand.roi
        p_crop = ctx.prob[roi[1] : roi[3], roi[0] : roi[2]]
        stored = store_crop(p_crop, roi, (cand.cx, cand.cy))
        args = (cand.box, cand.area_px, cand.border_touch, stored, stored)
        track = _Track(self._next_id, *args, peak=cand.peak)
        self._next_id += 1
        self._credit_hit(track, ctx)
        ctx.pieces.append((roi, p_crop, p_crop >= ctx.tau))
        return track

    def _hold(self, track: _Track, cand: Candidate, ctx: _FrameCtx, gp: GateParams, amb: bool):
        """Supported sub-threshold match on a confirmed track: bounded hold, no credit."""
        age = ctx.frame_idx - track.last_hit_frame
        if age > gp.max_hold_frames or (ctx.now_ms - track.last_hit_ms) > gp.max_hold_ms:
            return False
        roi, e_crop, stable, k = self._observe(track, cand, ctx, amb)
        height, width = ctx.prob.shape
        center = (cand.cx, cand.cy)
        hold_roi = project_roi(track.hold, center, k, width, height)
        if hold_roi is not None:
            roi = union_roi(roi, hold_roi)
            e_crop = pad_crop_to(e_crop, track.ema.origin, roi)
            stable = pad_crop_to(stable, track.ema.origin, roi)
        held = warp_crop(track.hold, roi, center, k) * (HOLD_DECAY**age)
        np.maximum(e_crop, held, out=e_crop)
        track.coast_age, track.unsupported = age, 0
        ctx.pieces.append((roi, e_crop, stable | (held >= ctx.tau)))
        return True

    def _coast(self, track: _Track, ctx: _FrameCtx, gp: GateParams) -> bool:
        """Unmatched confirmed track: one short velocity-predicted coast, never any credit."""
        cfg = self.config
        unsupported = track.unsupported + 1
        age = ctx.frame_idx - track.last_hit_frame
        if (
            not track.confirmed
            or unsupported > cfg.max_unsupported_coast_frames
            or (ctx.now_ms - track.last_hit_ms) > cfg.max_unsupported_coast_ms
            or age > gp.max_hold_frames
        ):
            return False
        dt_s = max(ctx.dt_ms, 1.0) / 1000.0
        off_x, off_y = track.vx * dt_s, track.vy * dt_s
        limit = 0.25 * track.extent
        dist = math.hypot(off_x, off_y)
        if dist > limit:
            off_x, off_y = (off_x * limit / dist, off_y * limit / dist) if limit > 0 else (0, 0)
        height, width = ctx.prob.shape
        center = (track.cx + off_x, track.cy + off_y)
        if not (0.0 <= center[0] < width and 0.0 <= center[1] < height):
            return False
        roi = project_roi(track.ema, center, 1.0, width, height)
        if roi is None:
            return False
        crop = warp_crop(track.ema, roi, center, 1.0) * (COAST_DECAY**unsupported)
        coast_mask = crop >= ctx.tau
        if not coast_mask.any():
            return False
        b = track.box
        track.box = (b[0] + off_x, b[1] + off_y, b[2] + off_x, b[3] + off_y)
        track.ema = store_crop(crop, roi, center)
        track.coast_age, track.unsupported = age, unsupported
        ctx.pieces.append((roi, crop, coast_mask))
        return True

    def update(
        self,
        raw_prob: np.ndarray,
        raw_score: float,
        *,
        thr_5: float,
        thr_1: float,
        gate: GateKind = "recall",
        pixel_threshold: float = 0.15,
        source_seq: int | None = None,
        capture_ms: float | None = None,
        context_key: str = "",
        frame_rgb: np.ndarray | None = None,
        cascade_used_secondary: bool | None = None,
    ) -> StabilizedFrame:
        t0 = time.perf_counter()
        cfg = self.config
        prob = sanitize_prob(raw_prob)
        score = sanitize_score(raw_score)
        height, width = prob.shape
        gp = gate_params(cfg, gate, thr_5, thr_1)
        tau = float(pixel_threshold)
        raw_flagged = bool(score >= gp.threshold)
        raw_mask = prob >= tau if raw_flagged else np.zeros(prob.shape, dtype=bool)
        strong_alert = raw_flagged and score >= gp.strong
        if not cfg.enabled:
            ms = (time.perf_counter() - t0) * 1000.0
            return StabilizedFrame(
                score,
                raw_flagged,
                raw_flagged,
                strong_alert,
                "clean",
                0,
                prob,
                prob,
                raw_mask,
                [],
                0,
                ms,
            )
        same_stream = context_key == self._context_key and (height, width) == self._shape
        if source_seq is not None and source_seq == self._last_seq and same_stream:
            assert self._last_frame is not None
            ms = (time.perf_counter() - t0) * 1000.0
            return dataclasses.replace(self._last_frame, duplicate_frame=True, stabilizer_ms=ms)

        now_ms = float(capture_ms) if capture_ms is not None else time.monotonic() * 1000.0
        if not math.isfinite(now_ms):
            now_ms = time.monotonic() * 1000.0
        last = self._last_ts
        if not same_stream or (last is not None and not 0.0 <= now_ms - last <= cfg.max_gap_ms):
            self.reset()
            last = None
        dt_ms = 1000.0 / 30.0 if last is None else max(now_ms - last, 1.0)
        self._context_key, self._shape, self._last_ts = context_key, (height, width), now_ms
        self._frame_idx += 1
        if cascade_used_secondary is not None:
            if self._last_cascade is not None and cascade_used_secondary != self._last_cascade:
                self._switch_frame = self._frame_idx
            self._last_cascade = bool(cascade_used_secondary)
        switched = self._switch_frame is not None and (
            self._frame_idx - self._switch_frame < cfg.cascade_switch_frames
        )
        ctx = _FrameCtx(prob, tau, dt_ms, now_ms, self._frame_idx, source_seq, switched)

        small = downsample(prob, cfg.tracking_width)
        cands = extract_candidates(
            prob,
            small,
            tau,
            min_area_px=cfg.min_component_area_px,
            max_candidates=cfg.max_candidates,
        )
        genuine = genuine_candidates(cands, prob, raw_flagged, gp.threshold)
        matches = associate([t.prior() for t in self._tracks], cands, dt_ms / 1000.0)
        thumb = scene_thumbnail(frame_rgb) if frame_rgb is not None else None
        if thumb is not None and self._thumb is not None and thumb.shape == self._thumb.shape:
            cut = float(np.abs(thumb - self._thumb).mean()) > cfg.scene_cut_mad
            if cut and not any(not m.ambiguous for m in matches.values()):
                self._tracks, matches = [], {}
                self._heat.reset()
        if thumb is not None:
            self._thumb = thumb
        self._heat.update(small)

        kept: list[_Track] = []
        boxes: list[TrackedPatchBox] = []
        hit_ids: set[int] = set()
        held = confirmed_hit = False
        used = {m.cand_idx for m in matches.values()}
        for ti, track in enumerate(self._tracks):
            match = matches.get(ti)
            cand = cands[match.cand_idx] if match is not None else None
            if cand is not None and match is not None and match.cand_idx in genuine:
                roi, e_crop, stable, _ = self._observe(track, cand, ctx, match.ambiguous)
                self._credit_hit(track, ctx)
                ctx.pieces.append((roi, e_crop, stable))
                confirmed_hit |= track.confirmed
                hit_ids.add(track.track_id)
            elif not track.confirmed:
                continue
            elif cand is not None and match is not None and cand.local_score >= gp.exit:
                if not self._hold(track, cand, ctx, gp, match.ambiguous):
                    continue
                held = True
            elif not self._coast(track, ctx, gp):
                continue
            else:
                held = True
            kept.append(track)
        for ci in sorted(genuine - used):
            cand = cands[ci]
            inside = any(box_contains(t.box, cand.cx, cand.cy) for t in kept)
            if inside or len(kept) >= cfg.max_tracks:
                continue
            track = self._spawn(cand, ctx)
            confirmed_hit |= track.confirmed
            hit_ids.add(track.track_id)
            kept.append(track)
        self._tracks = kept

        flagged = raw_flagged or held
        out_prob, mask = prob, raw_mask
        overlays: list[tuple[Roi, np.ndarray]] = []
        if flagged and ctx.pieces:
            copied_prob = False
            for (x1, y1, x2, y2), e_crop, piece_mask in ctx.pieces:
                overlays.append(((x1, y1, x2, y2), e_crop))
                mask[y1:y2, x1:x2] |= piece_mask
                add = piece_mask & ~(prob[y1:y2, x1:x2] >= tau)
                if add.any():
                    if not copied_prob:
                        out_prob = prob.copy()
                        copied_prob = True
                    region = out_prob[y1:y2, x1:x2]
                    region[add] = np.maximum(region[add], e_crop[add])
        heat = self._heat.render((height, width), overlays, prob, mask if flagged else None)
        for track in kept:
            state = "coasting" if track.track_id not in hit_ids else None
            state = state or ("confirmed" if track.confirmed else "tentative")
            boxes.append(_box(track, state))
        states = {b.state for b in boxes}
        order = ("confirmed", "tentative", "coasting") if raw_flagged else ("coasting",)
        track_state: TrackState = next((s for s in order if s in states), "clean")
        coast_age = max((t.coast_age for t in kept if t.track_id not in hit_ids), default=0)
        alert = bool(strong_alert or confirmed_hit or held)
        ms = (time.perf_counter() - t0) * 1000.0
        frame = StabilizedFrame(
            score,
            raw_flagged,
            flagged,
            alert,
            track_state,
            coast_age,
            out_prob,
            heat,
            mask,
            boxes,
            0,
            ms,
        )
        self._last_seq, self._last_frame = source_seq, frame
        return frame


def _box(track: _Track, state: str) -> TrackedPatchBox:
    x1, y1, x2, y2 = track.box
    return TrackedPatchBox(
        track_id=track.track_id,
        x1=round(x1, 1),
        y1=round(y1, 1),
        x2=round(x2, 1),
        y2=round(y2, 1),
        vx=round(track.vx, 2),
        vy=round(track.vy, 2),
        peak_prob=round(float(track.peak), 4),
        area_px=int(round(track.area)),
        state=state,  # type: ignore[arg-type]
    )
