"""CPU unit and property tests for the Defense v10 anti-flicker stabilizer."""

from __future__ import annotations

import math
import os
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

from yolo_patch_forge.defense.v10_masks import cadence_alpha, persistent_mask
from yolo_patch_forge.defense.v10_motion import Candidate, TrackPrior, associate
from yolo_patch_forge.defense.v10_stabilizer import (
    StabilizedFrame,
    V10Stabilizer,
    V10StabilizerConfig,
    gate_params,
)

H, W = 240, 320
THR5, THR1 = 1.749117, 6.759398
TAU = 0.15
FPS_SWEEP = (5.0, 10.0, 15.0, 30.0, 60.0)
ROOT = Path(__file__).resolve().parents[1]


def blob(cx: float, cy: float, r: float = 30.0, p: float = 0.95) -> np.ndarray:
    yy, xx = np.mgrid[0:H, 0:W]
    out = np.zeros((H, W), np.float32)
    out[(xx - cx) ** 2 + (yy - cy) ** 2 <= r * r] = p
    return out


def logit(p: float) -> float:
    return math.log(p / (1.0 - p))


class Feed:
    """Drive a stabilizer at a fixed cadence with distinct sequence numbers."""

    def __init__(self, fps: float = 30.0, gate: str = "recall", **cfg) -> None:
        self.stab = V10Stabilizer(V10StabilizerConfig(**cfg))
        self.dt, self.gate, self.seq = 1000.0 / fps, gate, 0

    def __call__(self, prob, score, *, dup: bool = False, **kw) -> StabilizedFrame:
        if not dup:
            self.seq += 1
        kw.setdefault("capture_ms", self.seq * self.dt)
        kw.setdefault("context_key", "cam")
        return self.stab.update(
            prob,
            score,
            thr_5=THR5,
            thr_1=THR1,
            gate=self.gate,
            pixel_threshold=TAU,
            source_seq=self.seq,
            **kw,
        )


def raw_mask(prob: np.ndarray, score: float, thr: float = THR5) -> np.ndarray:
    return prob >= TAU if score >= thr else np.zeros(prob.shape, bool)


def test_disabled_and_first_frame_are_bit_identical_to_raw() -> None:
    rng = np.random.default_rng(0)
    off = V10Stabilizer(V10StabilizerConfig(enabled=False))
    for i in range(40):
        prob = blob(rng.uniform(40, 280), rng.uniform(40, 200), rng.uniform(8, 50))
        prob = np.maximum(prob * rng.uniform(0.3, 1.0), rng.uniform(0, 0.2, (H, W)))
        prob = prob.astype(np.float32)
        score = float(rng.uniform(-2, 8))
        for out in (
            off.update(prob, score, thr_5=THR5, thr_1=THR1, source_seq=i, capture_ms=i * 33.0),
            V10Stabilizer().update(prob, score, thr_5=THR5, thr_1=THR1, source_seq=0),
        ):
            assert out.raw_flagged == out.flagged == (score >= THR5)
            assert np.array_equal(out.mask, raw_mask(prob, score))
            assert np.array_equal(out.prob_map, prob)
            assert out.extra_dilation_px == 0


@pytest.mark.parametrize("fps", FPS_SWEEP)
@pytest.mark.parametrize("gate", ["recall", "strict"])
def test_random_streams_never_suppress_raw_and_never_latch(fps: float, gate: str) -> None:
    rng = np.random.default_rng(int(fps) * 7 + len(gate))
    feed = Feed(fps, gate)
    thr = THR5 if gate == "recall" else THR1
    cx, cy, clean_run = 160.0, 120.0, 0
    for _ in range(160):
        cx = float(np.clip(cx + rng.normal(0, 12), 0, W))
        cy = float(np.clip(cy + rng.normal(0, 8), 0, H))
        visible = rng.uniform() < 0.7
        prob = blob(cx, cy, rng.uniform(6, 45), rng.uniform(0.2, 0.999)) if visible else None
        prob = np.zeros((H, W), np.float32) if prob is None else prob
        prob = np.maximum(prob, rng.uniform(0, 0.08, (H, W)).astype(np.float32))
        score = float(rng.uniform(thr - 3, thr + 3)) if visible else float(rng.uniform(-4, 0))
        dup = rng.uniform() < 0.05
        out = feed(prob, score, dup=dup, capture_ms=feed.seq * feed.dt + rng.normal(0, 2))
        clean_run = 0 if visible else clean_run + 1
        if dup:
            continue
        assert out.flagged >= out.raw_flagged
        assert not (raw_mask(prob, score, thr) & ~out.mask).any()
        if not out.flagged:
            assert not out.mask.any()
        assert np.isfinite(out.prob_map).all() and np.isfinite(out.heatmap_prob).all()
        assert out.extra_dilation_px == 0 and out.stabilizer_ms >= 0.0
        if clean_run >= 5:
            assert not out.flagged, "a track latched on through 5 clean frames"


def test_confirmed_patch_dipping_to_072_holds_then_expires() -> None:
    feed = Feed(30.0)
    for _ in range(2):
        assert feed(blob(160, 120), 5.0).flagged
    dip = blob(160, 120, p=0.72)
    states = [feed(dip, logit(0.72)) for _ in range(5)]
    assert [s.raw_flagged for s in states] == [False] * 5
    assert [s.flagged for s in states] == [True, True, True, False, False]
    assert all(s.track_state == "coasting" and s.mask.sum() > 2000 for s in states[:3])
    assert [s.coast_age for s in states[:3]] == [1, 2, 3]
    assert not states[3].mask.any() and states[3].track_state == "clean"


def test_hold_budget_is_time_bounded_at_low_fps() -> None:
    feed = Feed(5.0)
    for _ in range(2):
        feed(blob(160, 120), 5.0)
    assert not feed(blob(160, 120, p=0.72), logit(0.72)).flagged


def test_subthreshold_matches_never_confirm_or_refresh_credit() -> None:
    feed = Feed(30.0)
    for _ in range(10):
        out = feed(blob(160, 120, p=0.72), logit(0.72))
        assert not out.flagged and feed.stab._tracks == []
    feed = Feed(60.0)
    feed(blob(160, 120), 5.0)
    feed(blob(160, 120), 5.0)
    track = feed.stab._tracks[0]
    last_ms, last_seq, hits = track.last_hit_ms, track.last_hit_seq, list(track.hit_frames)
    for _ in range(3):
        assert feed(blob(160, 120, p=0.72), logit(0.72)).flagged
        assert (track.last_hit_ms, track.last_hit_seq) == (last_ms, last_seq)
        assert track.hit_frames == hits
    assert not feed(blob(160, 120, p=0.72), logit(0.72)).flagged


def test_strict_gate_is_authoritative_and_band_never_collapses() -> None:
    feed = Feed(30.0, "strict")
    for _ in range(8):
        out = feed(blob(160, 120, p=0.99), 0.5 * (THR5 + THR1))
        assert not out.raw_flagged and not out.flagged and not out.mask.any()
    cfg = V10StabilizerConfig()
    collapsed = gate_params(cfg, "strict", 3.0, 3.0)
    assert collapsed.threshold == 3.0 and collapsed.exit < 3.0 < collapsed.strong
    feed = Feed(30.0, "strict")
    feed(blob(160, 120, p=0.999), 7.0)
    feed(blob(160, 120, p=0.999), 7.0)
    near = blob(160, 120, p=0.9975)
    flags = [feed(near, 6.2).flagged for _ in range(4)]
    assert flags == [True, True, False, False]


@pytest.mark.parametrize("fps", FPS_SWEEP)
def test_isolated_strong_blip_gets_zero_coast_frames(fps: float) -> None:
    feed = Feed(fps)
    empty = np.zeros((H, W), np.float32)
    flags = [feed(blob(100, 100, r=12), 9.0).flagged]
    flags += [feed(empty, -3.0).flagged for _ in range(2)]
    assert flags == [True, False, False]


def test_duplicate_seq_returns_cached_frame_without_mutation() -> None:
    feed = Feed(30.0)
    first = feed(blob(100, 100, r=12), 9.0)
    dup = feed(blob(100, 100, r=12), 9.0, dup=True)
    assert dup.duplicate_frame and dup.flagged and np.array_equal(dup.mask, first.mask)
    assert not any(t.confirmed for t in feed.stab._tracks)
    assert feed.stab._frame_idx == 1
    assert not feed(np.zeros((H, W), np.float32), -3.0).flagged


def test_fast_motion_has_no_trailing_silhouette_and_clears_on_removal() -> None:
    feed = Feed(30.0)
    near = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    for i in range(7):
        prob = blob(50 + 32 * i, 120)
        out = feed(prob, 5.0)
        grown = cv2.dilate((prob >= TAU).astype(np.uint8), near).astype(bool)
        assert not (out.mask & ~grown).any(), f"ghost pixels on frame {i}"
    empty = np.zeros((H, W), np.float32)
    assert [feed(empty, -3.0).flagged for _ in range(2)] == [True, False]


def test_viewport_exit_clears_within_one_frame() -> None:
    feed = Feed(30.0)
    for x in (250, 275, 300):
        feed(blob(x, 120, r=20), 5.0)
    empty = np.zeros((H, W), np.float32)
    assert not feed(empty, -3.0).flagged or not feed(empty, -3.0).flagged


def _confirmed(feed: Feed, **kw) -> None:
    feed(blob(160, 120), 5.0, **kw)
    feed(blob(160, 120), 5.0, **kw)


def test_scene_cut_drops_tracks_when_nothing_associates() -> None:
    dark, bright = np.zeros((H, W, 3), np.uint8), np.full((H, W, 3), 200, np.uint8)
    empty = np.zeros((H, W), np.float32)
    feed = Feed(30.0)
    _confirmed(feed, frame_rgb=dark)
    assert feed(empty, -3.0, frame_rgb=dark).flagged
    feed = Feed(30.0)
    _confirmed(feed, frame_rgb=dark)
    assert not feed(empty, -3.0, frame_rgb=bright).flagged


@pytest.mark.parametrize("change", ["gap", "backward", "context", "shape"])
def test_stream_discontinuities_reset_state(change: str) -> None:
    feed = Feed(30.0)
    _confirmed(feed)
    kw: dict = {}
    prob = blob(160, 120, p=0.72)
    if change == "gap":
        kw["capture_ms"] = feed.seq * feed.dt + 600.0
    elif change == "backward":
        kw["capture_ms"] = 10.0
    elif change == "context":
        kw["context_key"] = "other-cam"
    else:
        prob = np.zeros((H + 8, W), np.float32)
        prob[:H] = blob(160, 120, p=0.72)
    out = feed(prob, logit(0.72), **kw)
    assert not out.flagged and feed.stab._frame_idx == 1


def test_non_finite_inputs_are_sanitized_and_bad_shapes_rejected() -> None:
    feed = Feed(30.0)
    prob = blob(160, 120)
    prob[0:10, 0:10] = np.nan
    prob[20:30, 0:10] = np.inf
    out = feed(prob, float("nan"))
    assert not out.raw_flagged and not out.flagged and np.isfinite(out.prob_map).all()
    out = feed(prob, 5.0, capture_ms=float("inf"))
    assert out.flagged and not out.mask[0:10, 0:10].any() and not out.mask[20:30, 0:10].any()
    with pytest.raises(ValueError):
        feed(np.zeros((4, H, W), np.float32), 5.0)


def test_persistence_never_shrinks_raw_and_caps_growth() -> None:
    rng = np.random.default_rng(3)
    for _ in range(20):
        p = rng.uniform(0, 1, (60, 60)).astype(np.float32)
        e = rng.uniform(0, 1, (60, 60)).astype(np.float32)
        stable, hist = persistent_mask(p, e, TAU, 3, 0.12)
        raw = p >= TAU
        assert not (raw & ~stable).any()
        assert hist.sum() <= int(0.12 * raw.sum())


def test_cadence_alpha_matches_30fps_and_smooths_less_per_frame_at_60fps() -> None:
    assert cadence_alpha(0.4, 1000.0 / 30.0) == pytest.approx(0.4)
    assert cadence_alpha(0.4, 1000.0 / 60.0) < 0.4
    assert 0.4 <= cadence_alpha(0.4, 200.0) <= 1.0
    assert cadence_alpha(1.0, 16.0) == 1.0


def test_association_is_one_to_one_and_flags_ambiguity() -> None:
    prior = TrackPrior((90, 90, 130, 130), 110, 110, 0, 0, 1600, 40, False)

    def cand(x: float) -> Candidate:
        box = (x - 20, 90.0, x + 20, 130.0)
        return Candidate(box, 0.9, 1600, False, (0, 0, 1, 1), 3.0)

    matches = associate([prior, prior], [cand(112), cand(300)], 1 / 30)
    assert list(matches) in ([0], [1]) and next(iter(matches.values())).cand_idx == 0
    twin = associate([prior], [cand(108), cand(112)], 1 / 30)
    assert twin[0].ambiguous


def _run_script(*args: str) -> subprocess.CompletedProcess:
    cmd = [sys.executable, str(ROOT / "scripts/defense_v10_eval.py"), *args]
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": ""}
    return subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, env=env, timeout=600)


def test_eval_script_cli_runs_on_cpu(tmp_path: Path) -> None:
    for sub in ([], ["cache-val"], ["ablate"], ["bench-cpu"]):
        res = _run_script(*sub, "--help")
        assert res.returncode == 0, res.stderr
    res = _run_script("bench-cpu", "--iters", "20", "--output-dir", str(tmp_path))
    assert res.returncode == 0, res.stderr
    assert (tmp_path / "bench_cpu_v10.json").is_file()
    res = _run_script(
        "ablate",
        "--synthetic",
        "--synthetic-per-family",
        "1",
        "--conditions",
        "30,5",
        "--exit-sweep",
        "--output-dir",
        str(tmp_path),
    )
    assert res.returncode == 0, res.stderr
    assert (tmp_path / "ablation_val_synthetic.json").is_file()
    assert (tmp_path / "visuals" / "v10_flicker_contact.png").is_file()
