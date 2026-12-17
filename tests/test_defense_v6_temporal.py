"""CPU invariants and latency proof for the Defense v6 TemporalPatchTracker."""

from __future__ import annotations

import time

import numpy as np

from yolo_patch_forge.defense.v6_temporal import TemporalPatchTracker, TemporalTrackerConfig
from yolo_patch_forge.defense.v6_video_eval import (
    CachedClip,
    evaluate_cached_clips,
    motion_velocity_profile,
)

SHAPE = (360, 640)


def _prob(patches=(), shape=SHAPE, base=0.02):
    out = np.full(shape, base, dtype=np.float32)
    for x, y, size, peak in patches:
        out[y : y + size, x : x + size] = peak
    return out


def _update(tracker, prob, score, ts, *, thr_1=2.0, thr_5=0.0, pixel=0.5, key="v6:cascade"):
    return tracker.update(
        prob,
        score,
        thr_1=thr_1,
        thr_5=thr_5,
        pixel_threshold=pixel,
        context_key=key,
        timestamp_ms=ts,
    )


def test_isolated_blip_below_thr1_flags_exactly_one_frame_despite_hover_band():
    tracker = TemporalPatchTracker()
    hit = _update(tracker, _prob([(200, 120, 64, 0.9)]), 0.5, 0.0)
    assert hit.raw_flagged and hit.flagged and hit.track_state == "tentative"
    assert len(hit.boxes) == 1 and hit.boxes[0].state == "tentative"
    hover = _prob([(200, 120, 64, 0.48)])
    flagged_frames = 1
    for idx in range(1, 7):
        update = _update(tracker, hover, -1.0, idx * 33.33)
        assert not update.flagged and update.track_state == "clean" and update.boxes == []
        flagged_frames += int(update.flagged)
    assert flagged_frames == 1


def test_single_high_conf_hit_coasts_at_most_one_frame():
    tracker = TemporalPatchTracker()
    hit = _update(tracker, _prob([(200, 120, 64, 0.9)]), 2.5, 0.0)
    assert hit.flagged and hit.boxes and hit.boxes[0].state == "tentative"
    coast = _update(tracker, _prob(), -1.0, 33.33)
    assert coast.flagged and coast.track_state == "coasting" and coast.coast_age == 1
    assert (coast.prob_map >= 0.5).any()
    assert coast.boxes[0].state == "coasting"
    expired = _update(tracker, _prob(), -1.0, 66.66)
    assert not expired.flagged and expired.track_state == "clean" and expired.boxes == []


def test_confirmed_track_bridges_two_frame_dropout_and_expires_at_max_coast_ms():
    tracker = TemporalPatchTracker()
    first = _update(tracker, _prob([(200, 120, 64, 0.95)]), 2.5, 0.0)
    assert first.boxes[0].state == "tentative"
    second = _update(tracker, _prob([(230, 120, 64, 0.95)]), 2.5, 33.33)
    assert second.track_state == "confirmed" and second.boxes[0].state == "confirmed"
    last_cx = 0.5 * (second.boxes[0].x1 + second.boxes[0].x2)
    residual = _prob([(240, 120, 64, 0.48)])
    first_coast = _update(tracker, residual, -1.0, 66.66)
    assert first_coast.raw_flagged is False and first_coast.flagged is True
    assert first_coast.track_state == "coasting" and first_coast.coast_age == 1
    assert (first_coast.prob_map >= 0.5).any() and first_coast.boxes[0].state == "coasting"
    second_coast = _update(tracker, residual, -1.0, 100.0)
    assert second_coast.flagged and second_coast.coast_age == 2
    assert (second_coast.prob_map >= 0.5).any()
    coast_cx = 0.5 * (second_coast.boxes[0].x1 + second_coast.boxes[0].x2)
    assert coast_cx > last_cx
    expired = _update(tracker, residual, -1.0, 220.0)
    assert not expired.flagged and expired.track_state == "clean" and expired.raw_flagged is False


def test_never_suppresses_raw_hit_and_flagged_always_has_nonempty_mask():
    tracker = TemporalPatchTracker()
    frames = [
        (_prob([(200, 120, 64, 0.95)]), 2.5, 0.0),
        (_prob([(230, 120, 64, 0.95)]), 2.5, 33.33),
        (_prob([(240, 120, 64, 0.48)]), -1.0, 66.66),
        (_prob([(250, 120, 64, 0.48)]), -1.0, 100.0),
        (_prob([(200, 120, 64, 0.9)]), 0.4, 133.0),
        (_prob([(200, 120, 64, 0.9)]), 2.5, 166.0),
        (_prob(), -1.0, 200.0),
        (_prob(), -1.0, 700.0),
    ]
    for raw_prob, score, ts in frames:
        update = _update(tracker, raw_prob, score, ts)
        if score >= 0.0:
            assert update.raw_flagged and update.flagged
            np.testing.assert_allclose(update.prob_map, raw_prob)
        if update.flagged:
            assert (update.prob_map >= 0.5).any()


def test_abrupt_stop_caps_coast_displacement_and_halves_velocity():
    cfg = TemporalTrackerConfig(
        velocity_ema=1.0, coast_velocity_decay=0.5, max_coast_frames=3, max_coast_ms=1000.0
    )
    tracker = TemporalPatchTracker(cfg)
    _update(tracker, _prob([(200, 120, 64, 0.99)]), 2.5, 0.0, pixel=0.45)
    second = _update(tracker, _prob([(260, 120, 64, 0.99)]), 2.5, 33.33, pixel=0.45)
    box = second.boxes[0]
    assert box.state == "confirmed" and box.vx > 30.0
    last_center = 0.5 * (box.x1 + box.x2), 0.5 * (box.y1 + box.y2)
    max_half = 0.5 * max(box.x2 - box.x1, box.y2 - box.y1)
    residual = _prob([(200, 100, 200, 0.448)], base=0.448)
    shifts = []
    velocities = []
    for idx in range(1, 4):
        update = _update(tracker, residual, -1.0, 33.33 + idx * 33.33, pixel=0.45)
        assert update.flagged and update.track_state == "coasting"
        coast = update.boxes[0]
        center = 0.5 * (coast.x1 + coast.x2), 0.5 * (coast.y1 + coast.y2)
        shift = float(np.hypot(center[0] - last_center[0], center[1] - last_center[1]))
        shifts.append(shift)
        velocities.append(abs(coast.vx))
        assert shift <= max_half + 0.5
    assert shifts == sorted(shifts)
    assert shifts[-1] <= max_half + 0.5
    assert velocities[0] > velocities[1] > velocities[2] > 0.0


def test_two_independent_regions_track_without_velocity_cross_contamination():
    tracker = TemporalPatchTracker()
    first = _update(
        tracker, _prob([(120, 120, 64, 0.95), (460, 120, 64, 0.95)]), 2.5, 0.0, pixel=0.45
    )
    second = _update(
        tracker, _prob([(168, 120, 64, 0.95), (460, 120, 64, 0.95)]), 2.5, 33.33, pixel=0.45
    )
    assert len(first.boxes) == 2 and len(second.boxes) == 2
    moving = min(second.boxes, key=lambda b: b.x1)
    fixed = max(second.boxes, key=lambda b: b.x1)
    assert moving.vx > 5.0 and abs(fixed.vx) < 0.5 and abs(fixed.vy) < 0.5
    hover = _prob(base=0.448)
    hover[120:184, 120:260] = 0.448
    hover[120:184, 460:524] = 0.448
    coast = _update(tracker, hover, -1.0, 66.66, pixel=0.45)
    assert coast.flagged and coast.track_state == "coasting" and len(coast.boxes) == 2
    coast_moving = min(coast.boxes, key=lambda b: b.x1)
    coast_fixed = max(coast.boxes, key=lambda b: b.x1)
    assert coast_moving.x1 > moving.x1 + 1.0
    assert abs(coast_fixed.x1 - fixed.x1) < 0.5


def test_context_shape_gap_and_backward_timestamp_reset_state():
    def confirmed():
        tracker = TemporalPatchTracker()
        _update(tracker, _prob([(200, 120, 64, 0.95)]), 2.5, 0.0)
        _update(tracker, _prob([(230, 120, 64, 0.95)]), 2.5, 33.33)
        return tracker

    residual = _prob([(240, 120, 64, 0.48)])
    context = confirmed()
    reset_ctx = _update(context, residual, -1.0, 66.66, key="v6:fast")
    assert not reset_ctx.flagged and reset_ctx.track_state == "clean" and not reset_ctx.boxes
    shape_change = confirmed()
    reset_shape = shape_change.update(
        _prob([(240, 120, 64, 0.48)], shape=(640, 640)),
        -1.0,
        thr_1=2.0,
        thr_5=0.0,
        pixel_threshold=0.5,
        context_key="v6:cascade",
        timestamp_ms=66.66,
    )
    assert not reset_shape.flagged and reset_shape.track_state == "clean"
    gap = confirmed()
    assert not _update(gap, residual, -1.0, 600.0).flagged
    backward = confirmed()
    assert not _update(backward, residual, -1.0, 33.33).flagged


def test_cpu_latency_quarter_res_p95_under_one_ms():
    for shape in ((360, 640), (640, 640)):
        tracker = TemporalPatchTracker()
        hit = _prob([(200, 120, 64, 0.9)], shape=shape)
        hover = _prob([(200, 120, 64, 0.48)], shape=shape, base=0.448)
        latencies = []
        for idx in range(90):
            prob = hit if idx % 3 != 2 else hover
            score = 2.5 if idx % 3 != 2 else -1.0
            started = time.perf_counter()
            _update(tracker, prob, score, idx * 33.33, pixel=0.5)
            latencies.append((time.perf_counter() - started) * 1000.0)
        median = float(np.median(latencies))
        p95 = float(np.percentile(latencies, 95))
        print(f"TemporalPatchTracker {shape}: median={median:.3f} ms p95={p95:.3f} ms")
        assert p95 < 1.0


def test_video_velocity_profile_and_cached_raw_vs_tracked_metrics():
    speeds = motion_velocity_profile(40.0, 16)
    assert len(speeds) == 16
    assert all(abs(speeds[t]) < 1e-9 for t in range(5))
    assert speeds[7] == 40.0 and speeds[7] > speeds[6] > speeds[5] > 0.0
    assert all(abs(speeds[t]) < 1e-9 for t in range(10, 16))
    shape = (180, 320)
    hit = _prob([(80, 60, 32, 0.95)], shape=shape)
    miss = _prob([(80, 60, 32, 0.48)], shape=shape)
    gt = np.zeros(shape, dtype=bool)
    gt[60:92, 80:112] = True
    frames = [
        (2.5, hit, gt, 0.0),
        (2.5, hit, gt, 30.0),
        (-1.0, miss, gt, 30.0),
        (2.5, hit, gt, 0.0),
    ]
    clips = [
        CachedClip("positive", "positive", frames),
        CachedClip("negative", "benign_poster", [(-1.0, _prob(shape=shape), gt, 0.0)] * 2),
    ]
    report = evaluate_cached_clips(clips, thr_1=1.0, thr_5=0.0, pixel_threshold=0.5)
    assert report["raw"]["recall"] == 0.75
    assert report["tracked"]["recall"] == 1.0
    assert report["tracked"]["peak_recall"] == 1.0
    assert report["tracked"]["peak_localized_recall"] >= report["raw"]["peak_localized_recall"]
    assert report["raw"]["benign_video_fpr"] == 0.0 and report["tracked"]["benign_video_fpr"] == 0.0
    assert report["fp_multiplier"] == 0.0
    assert report["tracker_latency_ms_p95"] < 5.0
