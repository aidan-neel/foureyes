"""Split-isolated moving-clip benchmark for Defense v6 temporal tracking."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import cv2
import numpy as np
import torch

from yolo_patch_forge.defense.v3_letterbox import MODEL_INPUT, PAD_GRAY
from yolo_patch_forge.defense.v5_webcam_comp import (
    V5_WEBCAM_CELLS,
    _apply_indoor_webcam_optics,
    _cover_background,
    _sample_active_viewport,
    composite_webcam_board,
    sample_v5_benign_texture,
)
from yolo_patch_forge.defense.v6_temporal import TemporalPatchTracker

FPS = 30.0
FRAME_DT_MS = 1000.0 / FPS
CLIP_FRAMES = 16
PEAK_MOTION_PX = 25.0
LOCALIZED_IOU = 0.25
EXPOSURE_FRAC = 0.85
EXPOSURE_STEPS = 5
ClipKind = Literal["positive", "benign_poster", "blank_foamboard", "clean_pan"]
FrameCrop = tuple[float, np.ndarray, np.ndarray, float]


def motion_velocity_profile(peak_speed_px: float, n_frames: int = CLIP_FRAMES) -> list[float]:
    """Calm 0-4, smooth ramp to peak 5-9, decelerate to calm 10-15."""
    speeds: list[float] = []
    for t in range(n_frames):
        u = min(max(float(t) - 4.0, 0.0), 6.0)
        speeds.append(float(peak_speed_px) * math.sin(math.pi * u / 6.0) ** 2)
    return speeds


@dataclass
class MotionClip:
    clip_id: str
    kind: ClipKind
    frames: list[np.ndarray]
    gt_masks: list[np.ndarray]
    disp_px: list[float]


@dataclass
class CachedClip:
    clip_id: str
    kind: ClipKind
    frames: list[FrameCrop]


def _render_plate(bg: np.ndarray, cell: str, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    active_w, active_h = _sample_active_viewport(rng)
    base = _cover_background(bg, rng, active_w, active_h)
    zero = np.zeros((active_h, active_w), dtype=np.float32)
    img = _apply_indoor_webcam_optics(rng, base, zero, cell)
    u8 = np.clip(img * 255.0 + 0.5, 0, 255).astype(np.uint8)
    canvas = np.full((MODEL_INPUT, MODEL_INPUT, 3), PAD_GRAY, dtype=np.uint8)
    top, left = (MODEL_INPUT - active_h) // 2, (MODEL_INPUT - active_w) // 2
    canvas[top : top + active_h, left : left + active_w] = u8
    return canvas.astype(np.float32) / 255.0


def _extract_foreground(
    bg: np.ndarray, texture: np.ndarray, cell: str, seed: int, blank: bool
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    other = np.roll(255 - bg, (53, 31), axis=(0, 1))
    img_a, gt = composite_webcam_board(bg, texture, cell, seed, blank_board=blank)
    img_b, _ = composite_webcam_board(other, texture, cell, seed, blank_board=blank)
    diff = np.abs(img_a.astype(np.int16) - img_b.astype(np.int16)).max(axis=2)
    covered = cv2.morphologyEx(
        (diff < 2).astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8)
    )
    count, labels, stats, _ = cv2.connectedComponentsWithStats(covered, connectivity=8)
    keep_ids = [i for i in range(1, count) if int(stats[i, cv2.CC_STAT_AREA]) >= 500]
    keep = np.isin(labels, keep_ids).astype(np.float32)
    alpha = np.clip(cv2.GaussianBlur(keep, (0, 0), 1.0), 0.0, 1.0)
    return (img_a.astype(np.float32) / 255.0) * alpha[..., None], alpha, gt


def _integrate_exposure(pre, alpha, gt, pivot, pose, border=cv2.BORDER_CONSTANT):
    size = (MODEL_INPUT, MODEL_INPUT)
    taus = np.linspace(-EXPOSURE_FRAC * 0.5, EXPOSURE_FRAC * 0.5, EXPOSURE_STEPS)
    pre_acc = np.zeros_like(pre, dtype=np.float32)
    alpha_acc = np.zeros_like(alpha, dtype=np.float32)
    gt_acc = np.zeros_like(gt, dtype=np.float32) if gt is not None else None
    for tau in taus:
        ox, oy, vx, vy, angle, ang_vel = pose
        mat = cv2.getRotationMatrix2D(pivot, angle + float(tau) * ang_vel, 1.0)
        mat[0, 2] += ox + float(tau) * vx
        mat[1, 2] += oy + float(tau) * vy
        pre_acc += cv2.warpAffine(pre, mat, size, flags=cv2.INTER_LINEAR, borderMode=border)
        alpha_acc += cv2.warpAffine(alpha, mat, size, flags=cv2.INTER_LINEAR, borderMode=border)
        if gt_acc is not None:
            gt_acc += cv2.warpAffine(gt, mat, size, flags=cv2.INTER_LINEAR, borderMode=border)
    inv = 1.0 / float(len(taus))
    gt_exp = (gt_acc * inv) > 0.15 if gt_acc is not None else None
    return np.clip(pre_acc * inv, 0.0, 1.0), np.clip(alpha_acc * inv, 0.0, 1.0), gt_exp


def generate_motion_clip(
    clip_id, kind, bg, cell, seed, texture=None, peak_speed_px=38.0, motion_mode=None
):
    """Render one 16-frame 30 FPS clip with sub-exposure motion smear."""
    rng = np.random.default_rng(seed)
    motion_mode = motion_mode or ("rotational" if seed % 2 else "linear")
    disp = motion_velocity_profile(peak_speed_px, CLIP_FRAMES)
    plate = _render_plate(bg, cell, seed ^ 0x5A5A)
    has_object = kind != "clean_pan"
    if has_object:
        blank = kind == "blank_foamboard"
        tex = texture if texture is not None else np.zeros((256, 256, 3), dtype=np.float32)
        premult, alpha, gt_raw = _extract_foreground(bg, tex, cell, seed, blank)
        gt_src = (
            gt_raw.astype(np.float32)
            if kind == "positive"
            else np.zeros(gt_raw.shape, dtype=np.float32)
        )
        ys, xs = np.nonzero(alpha > 0.4)
        cx = float(xs.mean()) if xs.size else MODEL_INPUT * 0.5
        cy = float(ys.mean()) if ys.size else MODEL_INPUT * 0.5
    else:
        premult = alpha = gt_src = np.zeros((1, 1), dtype=np.float32)
        cx = cy = MODEL_INPUT * 0.5
    to_center = math.atan2(MODEL_INPUT * 0.5 - cy, MODEL_INPUT * 0.5 - cx)
    if abs(MODEL_INPUT * 0.5 - cx) + abs(MODEL_INPUT * 0.5 - cy) < 24.0:
        to_center = float(rng.uniform(0.0, 2.0 * math.pi))
    angle = to_center + float(rng.uniform(-0.55, 0.55))
    dir_x, dir_y = math.cos(angle), math.sin(angle)
    rot_per_px = (1.0 if rng.uniform() < 0.5 else -1.0) * float(rng.uniform(0.25, 0.45))
    cum_x = cum_y = cum_rot = 0.0
    frames: list[np.ndarray] = []
    masks: list[np.ndarray] = []
    ones = np.ones((MODEL_INPUT, MODEL_INPUT), dtype=np.float32)
    center = (MODEL_INPUT * 0.5, MODEL_INPUT * 0.5)
    for speed in disp:
        vel_x, vel_y = speed * dir_x, speed * dir_y
        cum_x, cum_y, cum_rot = cum_x + vel_x, cum_y + vel_y, cum_rot + speed * rot_per_px
        rotational = motion_mode == "rotational"
        scale = 1.0 if has_object else 0.4
        ang = cum_rot * scale if rotational else 0.0
        ang_vel = speed * rot_per_px * scale if rotational else 0.0
        pose = (cum_x, cum_y, vel_x, vel_y, ang, ang_vel)
        if has_object:
            pre_exp, alpha_exp, gt_exp = _integrate_exposure(premult, alpha, gt_src, (cx, cy), pose)
            frame = np.clip(plate * (1.0 - alpha_exp[..., None]) + pre_exp, 0.0, 1.0)
            masks.append(gt_exp)
        else:
            frame, _, _ = _integrate_exposure(plate, ones, None, center, pose, cv2.BORDER_REFLECT)
            masks.append(np.zeros((MODEL_INPUT, MODEL_INPUT), dtype=bool))
        frames.append(np.clip(frame * 255.0 + 0.5, 0, 255).astype(np.uint8))
    return MotionClip(clip_id, kind, frames, masks, disp)


def build_split_clips(root, split="val", *, clips_per_kind=2, **paths):
    """Build paired moving clips strictly from val or val_confirm split pools."""
    if split not in ("val", "val_confirm"):
        raise ValueError("v6 motion validation clips only accept val or val_confirm")
    manifest_path = paths.get("manifest_path")
    coco_dir = paths.get("coco_dir")
    patches_dir = paths.get("patches_dir")
    from yolo_patch_forge.config import ForgeSettings
    from yolo_patch_forge.defense.v4_textures import HARD_BENIGN_FAMILIES
    from yolo_patch_forge.defense.v5_data import V5BuildCtx

    root = Path(root).resolve()
    settings = ForgeSettings()
    manifest = manifest_path or root / "runs/defense_v3/split_manifest.json"
    ctx = V5BuildCtx(
        root,
        root / "runs/defense_v6/cache",
        manifest,
        coco_dir or settings.coco_dir,
        patches_dir,
    )
    bg_ids = ctx.bg_ids(split)
    bg_paths = [ctx.paths[iid] for iid in bg_ids]
    clips: list[MotionClip] = []
    for i in range(clips_per_kind):
        cell = V5_WEBCAM_CELLS[i % len(V5_WEBCAM_CELLS)]
        pool = ctx.patch_pool(split, cell)
        patch = pool[i % len(pool)]
        rng = np.random.default_rng(7000 + i * 97)
        bg = ctx.load_bg(int(bg_ids[int(rng.integers(len(bg_ids)))]))
        texture = ctx.load_patch_texture(patch)
        speed = float(rng.uniform(30.0, 44.0))
        mode = "linear" if i % 2 == 0 else "rotational"
        base_id = f"{split}__{cell}__{i:03d}"
        family = HARD_BENIGN_FAMILIES[i % len(HARD_BENIGN_FAMILIES)]
        benign = sample_v5_benign_texture(np.random.default_rng(8100 + i * 53), bg_paths, family)
        common = {"bg": bg, "cell": cell, "peak_speed_px": speed, "motion_mode": mode}
        specs = (
            ("positive", "pos", 9000 + i * 131, texture),
            ("benign_poster", "benign", 9100 + i * 137, benign),
            ("blank_foamboard", "blank", 9200 + i * 139, None),
            ("clean_pan", "pan", 9300 + i * 149, None),
        )
        for kind, tag, seed, tex in specs:
            clip_id = f"{base_id}__{tag}"
            clips.append(
                generate_motion_clip(clip_id=clip_id, kind=kind, seed=seed, texture=tex, **common)
            )
    return clips


def score_clips(engine, clips: list[MotionClip]) -> list[CachedClip]:
    """Cache identical per-frame raw detector outputs for raw vs tracked comparison."""
    out: list[CachedClip] = []
    for clip in clips:
        frames: list[FrameCrop] = []
        for image, gt, disp in zip(clip.frames, clip.gt_masks, clip.disp_px, strict=True):
            tensor = torch.from_numpy(image).permute(2, 0, 1)[None].float() / 255.0
            probs, _, scores = engine(tensor)
            score = float(scores.reshape(-1)[0].item())
            prob = probs[0, 0].detach().cpu().numpy().astype(np.float32)
            frames.append((score, prob, gt, float(disp)))
        out.append(CachedClip(clip.clip_id, clip.kind, frames))
    return out


def _mask_iou(pred: np.ndarray, gt: np.ndarray) -> float:
    union = int(np.logical_or(pred, gt).sum())
    return 0.0 if union == 0 else float(np.logical_and(pred, gt).sum()) / float(union)


def _longest_miss_streak(flags: list[bool]) -> int:
    best = current = 0
    for flag in flags:
        current = 0 if flag else current + 1
        best = max(best, current)
    return best


def evaluate_cached_clips(clips, *, thr_1, thr_5, **opts):
    """Compare raw single-frame detection vs TemporalPatchTracker on cached outputs."""
    pixel_threshold = opts.get("pixel_threshold", 0.5)
    tracker_config = opts.get("tracker_config")
    context_key = opts.get("context_key", "v6-video")
    keys = ("pos", "pos_f", "peak", "peak_f", "loc", "neg", "neg_f")
    counters = {mode: dict.fromkeys(keys, 0) for mode in ("raw", "tracked")}
    neg_clips = {mode: [0, 0] for mode in ("raw", "tracked")}
    streaks: dict[str, list[int]] = {"raw": [], "tracked": []}
    latencies: list[float] = []
    for clip in clips:
        tracker = TemporalPatchTracker(tracker_config)
        flags: dict[str, list[bool]] = {"raw": [], "tracked": []}
        is_pos = clip.kind == "positive"
        for idx, (score, prob, gt_mask, disp_px) in enumerate(clip.frames):
            started = time.perf_counter()
            update = tracker.update(
                prob,
                score,
                thr_1=thr_1,
                thr_5=thr_5,
                pixel_threshold=pixel_threshold,
                context_key=f"{context_key}:{clip.clip_id}",
                timestamp_ms=float(idx) * FRAME_DT_MS,
            )
            latencies.append((time.perf_counter() - started) * 1000.0)
            modes = (
                ("raw", bool(score >= thr_5), prob),
                ("tracked", bool(update.flagged), update.prob_map),
            )
            for mode, flagged, prob_map in modes:
                bucket = counters[mode]
                flags[mode].append(flagged)
                if is_pos:
                    bucket["pos"] += 1
                    bucket["pos_f"] += int(flagged)
                    if disp_px >= PEAK_MOTION_PX:
                        bucket["peak"] += 1
                        bucket["peak_f"] += int(flagged)
                        pred = prob_map >= pixel_threshold
                        if flagged and _mask_iou(pred, gt_mask) >= LOCALIZED_IOU:
                            bucket["loc"] += 1
                else:
                    bucket["neg"] += 1
                    bucket["neg_f"] += int(flagged)
        for mode in ("raw", "tracked"):
            if is_pos:
                streaks[mode].append(_longest_miss_streak(flags[mode]))
            else:
                neg_clips[mode][0] += 1
                neg_clips[mode][1] += int(any(flags[mode]))
    report: dict = {"clips": len(clips), "frames": sum(len(c.frames) for c in clips)}
    for mode in ("raw", "tracked"):
        b = counters[mode]
        tp, fp, fn = b["pos_f"], b["neg_f"], b["pos"] - b["pos_f"]
        f1 = 2.0 * tp / max(1e-9, 2.0 * tp + fp + fn)
        report[mode] = {
            "recall": b["pos_f"] / max(1, b["pos"]),
            "precision": tp / max(1, tp + fp),
            "f1": f1,
            "peak_recall": b["peak_f"] / max(1, b["peak"]),
            "peak_localized_recall": b["loc"] / max(1, b["peak"]),
            "benign_video_fpr": neg_clips[mode][1] / max(1, neg_clips[mode][0]),
            "benign_frame_fpr": b["neg_f"] / max(1, b["neg"]),
            "mean_longest_miss_streak": float(np.mean(streaks[mode])) if streaks[mode] else 0.0,
        }
    raw_fpr, tracked_fpr = report["raw"]["benign_video_fpr"], report["tracked"]["benign_video_fpr"]
    report["fp_multiplier"] = tracked_fpr / max(raw_fpr, 1e-6)
    report["peak_motion_frames"] = counters["raw"]["peak"]
    report["tracker_latency_ms_median"] = float(np.median(latencies)) if latencies else 0.0
    report["tracker_latency_ms_p95"] = float(np.percentile(latencies, 95)) if latencies else 0.0
    return report


def evaluate_motion_video(engine, root, split="val", *, thr_1, thr_5, **opts):
    """Generate split-isolated moving clips, score once, and compare raw vs tracked."""
    clips_per_kind = opts.get("clips_per_kind", 2)
    pixel_threshold = opts.get("pixel_threshold", 0.5)
    tracker_config = opts.get("tracker_config")
    paths = {k: opts[k] for k in ("manifest_path", "coco_dir", "patches_dir") if k in opts}
    clips = build_split_clips(root, split, clips_per_kind=clips_per_kind, **paths)
    cached = score_clips(engine, clips)
    report = evaluate_cached_clips(
        cached,
        thr_1=thr_1,
        thr_5=thr_5,
        pixel_threshold=pixel_threshold,
        tracker_config=tracker_config,
    )
    report["split"] = split
    return report
