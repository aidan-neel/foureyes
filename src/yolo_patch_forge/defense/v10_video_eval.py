"""Strictly `val`-only video flicker benchmark and ablation replay for Defense v10.

Clips use the `val_webcam_stress` (v5 compositor cells) and `val_motion_stress` (v6 motion
generator) recipes on `val_dev_backgrounds` + the `val` patch pool only. Raw model outputs are
cached once per (model, clip) so `raw`, `v6_temporal` and `v10_stabilizer` replay on CPU.
"""

from __future__ import annotations

import json
import math
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from yolo_patch_forge.defense.v3_letterbox import MODEL_INPUT, PAD_GRAY
from yolo_patch_forge.defense.v6_temporal import TemporalPatchTracker
from yolo_patch_forge.defense.v10_motion import mask_iou
from yolo_patch_forge.defense.v10_stabilizer import V10Stabilizer, V10StabilizerConfig

V10_DIR = Path("runs/defense_v10")
SPLIT = "val"
FAMILIES = (
    "clean_static",
    "hard_negative",
    "steady_patch",
    "borderline_patch",
    "pan_patch",
    "fast_move",
    "enter_exit",
)
POSITIVE = frozenset({"steady_patch", "borderline_patch", "pan_patch", "fast_move", "enter_exit"})
CLIP_FRAMES = 24
ENTER, EXIT = 6, 18
BASE_PER_FAMILY = 8
SRC_FPS = 30.0
SRC_DT = 1000.0 / SRC_FPS
FLAG_PIXEL = 0.15
LOCALIZED_IOU = 0.25
# condition -> (fps, source stride, pattern)
CONDITIONS: dict[str, tuple[float, int, str | None]] = {
    "60": (60.0, 1, None),
    "30": (30.0, 1, None),
    "15": (15.0, 2, None),
    "10": (10.0, 3, None),
    "5": (5.0, 6, None),
    "30_dup": (30.0, 1, "dup"),
    "30_drop": (30.0, 1, "drop"),
}


@dataclass
class ClipMeta:
    clip_id: str
    family: str
    present: np.ndarray
    gt: np.ndarray
    poses: np.ndarray
    warp_known: bool
    frames_small: np.ndarray


@dataclass
class ClipScores:
    scores: np.ndarray
    probs: np.ndarray
    cascade: np.ndarray

    def prob(self, idx: int) -> np.ndarray:
        return self.probs[idx].astype(np.float32) / 255.0


def per_family(scale: float) -> int:
    return max(1, int(round(BASE_PER_FAMILY * float(scale))))


def active_rect(canvas: np.ndarray) -> tuple[int, int, int, int]:
    """(left, top, w, h) of the webcam viewport inside a gray-letterboxed 640 canvas."""
    for active_h in (360, 480):
        top = (MODEL_INPUT - active_h) // 2
        pad = np.concatenate([canvas[:top], canvas[top + active_h :]])
        if pad.size and bool((pad == PAD_GRAY).all()):
            return 0, top, MODEL_INPUT, active_h
    return 0, 0, MODEL_INPUT, MODEL_INPUT


def _pose(scale: float, tx: float, ty: float, angle_deg: float, w: int, h: int) -> np.ndarray:
    mat = cv2.getRotationMatrix2D((w * 0.5, h * 0.5), angle_deg, scale)
    mat[0, 2] += tx
    mat[1, 2] += ty
    return mat.astype(np.float32)


def relative_warp(pose_to: np.ndarray, pose_from: np.ndarray) -> np.ndarray:
    """Affine mapping frame `from` pixels to frame `to` pixels (`A_to @ A_from^-1`)."""
    a = np.vstack([pose_to, [0.0, 0.0, 1.0]])
    b = np.vstack([pose_from, [0.0, 0.0, 1.0]])
    return (a @ np.linalg.inv(b))[:2].astype(np.float32)


def _poses(family: str, rng: np.random.Generator, w: int, h: int) -> np.ndarray:
    poses = []
    walk = np.zeros(2)
    direction = 1.0 if rng.uniform() < 0.5 else -1.0
    for t in range(CLIP_FRAMES):
        if family == "pan_patch":
            u = t / (CLIP_FRAMES - 1) - 0.5
            tx, ty = direction * 0.18 * w * u, 0.04 * h * math.sin(math.pi * u)
            poses.append(_pose(1.25, tx, ty, 2.0 * u, w, h))
            continue
        walk = np.clip(walk + rng.normal(0.0, 0.35, 2), -2.0, 2.0)
        poses.append(_pose(1.0, float(walk[0]), float(walk[1]), 0.0, w, h))
    return np.stack(poses)


def _render_frames(
    on: np.ndarray, off: np.ndarray | None, gt: np.ndarray, family: str, seed: int
) -> tuple[list[np.ndarray], np.ndarray, np.ndarray, np.ndarray]:
    """Per-frame known affine pose + webcam gain flicker + sensor noise on the active viewport."""
    rng = np.random.default_rng(seed)
    left, top, w, h = active_rect(on)
    poses = _poses(family, rng, w, h)
    present = np.ones(CLIP_FRAMES, dtype=bool)
    if family == "enter_exit":
        present[:] = False
        present[ENTER:EXIT] = True
    frames, gts = [], []
    for t in range(CLIP_FRAMES):
        src = on if present[t] or off is None else off
        act = src[top : top + h, left : left + w].astype(np.float32)
        warped = cv2.warpAffine(
            act, poses[t], (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT101
        )
        gain = 1.0 + 0.03 * math.sin(2.0 * math.pi * t / 9.0) + float(rng.normal(0.0, 0.01))
        noisy = warped * gain + rng.normal(0.0, 2.0, warped.shape)
        canvas = np.full((MODEL_INPUT, MODEL_INPUT, 3), PAD_GRAY, dtype=np.uint8)
        canvas[top : top + h, left : left + w] = np.clip(noisy + 0.5, 0, 255).astype(np.uint8)
        frames.append(canvas)
        g = gt[top : top + h, left : left + w].astype(np.uint8)
        g = cv2.warpAffine(g, poses[t], (w, h), flags=cv2.INTER_NEAREST) > 0
        gts.append(g & present[t])
    return frames, np.stack(gts), poses, present


def _small(frames: list[np.ndarray], rect: tuple[int, int, int, int]) -> np.ndarray:
    left, top, w, h = rect
    size = (w // 2, h // 2)
    return np.stack(
        [
            cv2.resize(f[top : top + h, left : left + w], size, interpolation=cv2.INTER_AREA)
            for f in frames
        ]
    )


def iter_val_clips(
    root: Path, *, scale: float = 0.25, **paths
) -> Iterator[tuple[ClipMeta, list[np.ndarray], tuple[int, int, int, int]]]:
    """Yield (meta, full 640 canvases, active rect) for every family, `val` split only."""
    from yolo_patch_forge.config import ForgeSettings
    from yolo_patch_forge.defense.v4_textures import HARD_BENIGN_FAMILIES
    from yolo_patch_forge.defense.v5_data import V5BuildCtx
    from yolo_patch_forge.defense.v5_webcam_comp import (
        V5_WEBCAM_CELLS,
        composite_webcam_board,
        sample_v5_benign_texture,
    )
    from yolo_patch_forge.defense.v6_video_eval import _render_plate, generate_motion_clip

    root = Path(root).resolve()
    settings = ForgeSettings()
    manifest = paths.get("manifest_path") or root / "runs/defense_v3/split_manifest.json"
    coco = paths.get("coco_dir") or settings.coco_dir
    ctx = V5BuildCtx(root, root / V10_DIR / "cache", manifest, coco, paths.get("patches_dir"))
    bg_ids = ctx.bg_ids(SPLIT)
    bg_paths = [ctx.paths[iid] for iid in bg_ids]
    for i in range(per_family(scale)):
        cell = V5_WEBCAM_CELLS[i % len(V5_WEBCAM_CELLS)]
        rng = np.random.default_rng(10_000 + 97 * i)
        bg = ctx.load_bg(int(bg_ids[int(rng.integers(len(bg_ids)))]))
        pool = ctx.patch_pool(SPLIT, cell)
        texture = ctx.load_patch_texture(pool[i % len(pool)])
        family = HARD_BENIGN_FAMILIES[i % len(HARD_BENIGN_FAMILIES)]
        benign = sample_v5_benign_texture(np.random.default_rng(8100 + 53 * i), bg_paths, family)
        dim = float(rng.uniform(0.30, 0.45))
        seed = 20_000 + 131 * i
        pos, gt = composite_webcam_board(bg, texture, cell, seed)
        blank, _ = composite_webcam_board(bg, texture, cell, seed, blank_board=True)
        neg, _ = composite_webcam_board(
            bg, benign if i % 2 == 0 else texture, cell, seed + 7, blank_board=i % 2 == 1
        )
        faint, faint_gt = composite_webcam_board(bg, 0.5 + dim * (texture - 0.5), cell, seed)
        plate = np.clip(_render_plate(bg, cell, seed ^ 0x5A5A) * 255.0 + 0.5, 0, 255)
        plate = plate.astype(np.uint8)
        none = np.zeros_like(gt)
        specs = {
            "clean_static": (plate, None, none),
            "hard_negative": (neg, None, none),
            "steady_patch": (pos, None, gt),
            "borderline_patch": (faint, None, faint_gt),
            "pan_patch": (pos, None, gt),
            "enter_exit": (pos, blank, gt),
        }
        for fam, (on, off, g) in specs.items():
            frames, gts, poses, present = _render_frames(on, off, g, fam, seed + len(fam))
            if fam in ("clean_static", "hard_negative"):
                present[:] = False
            rect = active_rect(frames[0])
            meta = ClipMeta(
                f"{SPLIT}__{fam}__{i:03d}", fam, present, gts, poses, True, _small(frames, rect)
            )
            yield meta, frames, rect
        motion = generate_motion_clip(
            f"{SPLIT}__fast_move__{i:03d}",
            "positive",
            bg,
            cell,
            seed + 991,
            texture=texture,
            peak_speed_px=float(rng.uniform(30.0, 44.0)),
        )
        rect = active_rect(motion.frames[0])
        lt, tp, w, h = rect
        gts = np.stack([m[tp : tp + h, lt : lt + w] for m in motion.gt_masks])
        poses = np.repeat(_pose(1.0, 0.0, 0.0, 0.0, w, h)[None], len(motion.frames), axis=0)
        present = np.ones(len(motion.frames), dtype=bool)
        meta = ClipMeta(
            motion.clip_id, "fast_move", present, gts, poses, False, _small(motion.frames, rect)
        )
        yield meta, motion.frames, rect


def save_meta(cache_dir: Path, meta: ClipMeta) -> None:
    path = cache_dir / "clips" / f"{meta.clip_id}.npz"
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        family=meta.family,
        present=meta.present,
        gt=np.packbits(meta.gt, axis=-1),
        gt_w=meta.gt.shape[-1],
        poses=meta.poses,
        warp_known=meta.warp_known,
        frames_small=meta.frames_small,
    )


def save_scores(cache_dir: Path, model: str, clip_id: str, scores: ClipScores) -> None:
    path = cache_dir / "scores" / model / f"{clip_id}.npz"
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, scores=scores.scores, probs=scores.probs, cascade=scores.cascade)


def quantize_prob(prob: np.ndarray) -> np.ndarray:
    return np.clip(np.rint(np.nan_to_num(prob) * 255.0), 0, 255).astype(np.uint8)


def load_cache(cache_dir: Path) -> tuple[dict, list[ClipMeta], dict[str, dict[str, ClipScores]]]:
    manifest = json.loads((cache_dir / "manifest.json").read_text())
    if manifest.get("split") != SPLIT:
        raise SystemExit(f"{cache_dir} is not a val-only cache: {manifest.get('split')!r}")
    metas: list[ClipMeta] = []
    for path in sorted((cache_dir / "clips").glob("*.npz")):
        with np.load(path) as z:
            gt = np.unpackbits(z["gt"], axis=-1, count=int(z["gt_w"])).astype(bool)
            metas.append(
                ClipMeta(
                    path.stem,
                    str(z["family"]),
                    z["present"],
                    gt,
                    z["poses"],
                    bool(z["warp_known"]),
                    z["frames_small"],
                )
            )
    scores: dict[str, dict[str, ClipScores]] = {}
    for model in manifest["models"]:
        scores[model] = {}
        for meta in metas:
            with np.load(cache_dir / "scores" / model / f"{meta.clip_id}.npz") as z:
                scores[model][meta.clip_id] = ClipScores(z["scores"], z["probs"], z["cascade"])
    return manifest, metas, scores


def schedule(n: int, condition: str) -> list[tuple[int, int, float]]:
    """(source frame, source_seq, capture_ms) per delivered frame for one cadence condition."""
    fps, stride, pattern = CONDITIONS[condition]
    out: list[tuple[int, int, float]] = []
    for k, src in enumerate(range(0, n, stride)):
        if pattern == "drop" and k % 5 == 4:
            continue
        t_ms = k * 1000.0 / fps if fps > SRC_FPS else src * SRC_DT
        out.append((src, src, t_ms))
        if pattern == "dup" and k % 4 == 3:
            out.append((src, src, t_ms))
    return out


@dataclass
class ModeRun:
    src: list[int]
    flagged: list[bool]
    masks: list[np.ndarray]
    times: list[float]


def replay(
    meta: ClipMeta,
    sc: ClipScores,
    mode: str,
    *,
    gate: str,
    thr_5: float,
    thr_1: float,
    condition: str,
    v10_config: V10StabilizerConfig | None = None,
) -> ModeRun:
    thr = thr_5 if gate == "recall" else thr_1
    v6 = TemporalPatchTracker() if mode == "v6_temporal" else None
    v10 = V10Stabilizer(v10_config) if mode.startswith("v10") else None
    run = ModeRun([], [], [], [])
    last_t = -1.0
    for src, seq, t_ms in schedule(len(sc.scores), condition):
        prob, score = sc.prob(src), float(sc.scores[src])
        if v6 is not None:
            stamp = t_ms if t_ms > last_t else last_t + 0.5
            up = v6.update(
                prob,
                score,
                thr_1=thr_1,
                thr_5=thr,
                pixel_threshold=FLAG_PIXEL,
                context_key=meta.clip_id,
                timestamp_ms=stamp,
            )
            mask = up.prob_map >= FLAG_PIXEL if up.flagged else np.zeros(prob.shape, bool)
            if up.flagged and up.extra_dilation_px > 0:
                k = 2 * up.extra_dilation_px + 1
                kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
                mask = cv2.dilate(mask.astype(np.uint8), kernel).astype(bool)
            flagged = up.flagged
            last_t = stamp
        elif v10 is not None:
            cas = None if int(sc.cascade[src]) < 0 else bool(sc.cascade[src])
            out = v10.update(
                prob,
                score,
                thr_5=thr_5,
                thr_1=thr_1,
                gate=gate,
                pixel_threshold=FLAG_PIXEL,
                source_seq=seq,
                capture_ms=t_ms,
                context_key=meta.clip_id,
                frame_rgb=meta.frames_small[src],
                cascade_used_secondary=cas,
            )
            flagged, mask = out.flagged, out.mask
        else:
            flagged = score >= thr
            mask = prob >= FLAG_PIXEL if flagged else np.zeros(prob.shape, bool)
        run.src.append(src)
        run.flagged.append(bool(flagged))
        run.masks.append(mask)
        run.times.append(t_ms)
    return run


def _toggles(flags: list[bool]) -> int:
    return sum(int(a != b) for a, b in zip(flags, flags[1:], strict=False))


def clip_metrics(meta: ClipMeta, run: ModeRun) -> dict[str, float]:
    present = [bool(meta.present[s]) for s in run.src]
    pos = [f for f, p in zip(run.flagged, present, strict=True) if p]
    neg = [f for f, p in zip(run.flagged, present, strict=True) if not p]
    absent = "absent" if meta.family == "enter_exit" else "neg"
    out: dict[str, float] = {"pos_frames": len(pos), "neg_frames": 0.0, "neg_hits": 0.0}
    out["pos_hits"], out[f"{absent}_frames"], out[f"{absent}_hits"] = sum(pos), len(neg), sum(neg)
    out["toggles"] = float(_toggles(pos)) if meta.family in POSITIVE else float(_toggles(neg))
    streak = best = 0
    for flag in pos:
        streak = 0 if flag else streak + 1
        best = max(best, streak)
    out["longest_miss"] = float(best)
    t_ious, g_ious, ghosts, loc = [], [], [], 0
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25))
    for k, src in enumerate(run.src):
        if not (present[k] and run.flagged[k]):
            continue
        mask, gt = run.masks[k], meta.gt[src]
        iou = mask_iou(mask, gt)
        g_ious.append(iou)
        loc += int(iou >= LOCALIZED_IOU)
        near = cv2.dilate(gt.astype(np.uint8), kernel).astype(bool)
        ghosts.append(float((mask & ~near).sum()) / max(1.0, float(mask.sum())))
        if k > 0 and present[k - 1] and run.flagged[k - 1] and meta.warp_known:
            prev = run.masks[k - 1].astype(np.uint8)
            warp = relative_warp(meta.poses[src], meta.poses[run.src[k - 1]])
            h, w = mask.shape
            moved = cv2.warpAffine(prev, warp, (w, h), flags=cv2.INTER_NEAREST) > 0
            t_ious.append(mask_iou(mask, moved))
    out["temporal_iou"] = float(np.mean(t_ious)) if t_ious else math.nan
    out["gt_iou"] = float(np.mean(g_ious)) if g_ious else math.nan
    out["ghost_frac"] = float(np.mean(ghosts)) if ghosts else math.nan
    out["localized"] = float(loc)
    if meta.family == "enter_exit":
        on = [k for k, s in enumerate(run.src) if s >= ENTER and run.flagged[k] and present[k]]
        enter_k = next(k for k, s in enumerate(run.src) if s >= ENTER)
        out["onset_ms"] = run.times[on[0]] - run.times[enter_k] if on else math.nan
        after = [k for k, s in enumerate(run.src) if s >= EXIT]
        tail = 0
        for k in after:
            if not run.flagged[k]:
                break
            tail += 1
        out["exit_frames"] = float(tail)
        end = run.times[after[tail]] if tail < len(after) else math.nan
        out["exit_ms"] = end - run.times[after[0]] if after else math.nan
    return out


def summarize(rows: list[dict]) -> dict[str, dict[str, float]]:
    """Pool per-clip rows into plain-English metrics keyed by `model|gate|mode|condition`."""
    groups: dict[str, list[dict]] = {}
    for row in rows:
        key = "|".join(str(row[k]) for k in ("model", "gate", "mode", "condition"))
        groups.setdefault(key, []).append(row)
    out: dict[str, dict[str, float]] = {}
    for key, items in groups.items():
        pos = [r for r in items if r["family"] in POSITIVE]
        negs = [r for r in items if r["family"] not in POSITIVE]

        def mean(name: str, pool: list[dict]) -> float:
            vals = [r[name] for r in pool if name in r and not math.isnan(r[name])]
            return float(np.mean(vals)) if vals else math.nan

        pos_frames = sum(r["pos_frames"] for r in items)
        neg_frames = sum(r["neg_frames"] for r in items)
        out[key] = {
            "recall": sum(r["pos_hits"] for r in items) / max(1.0, pos_frames),
            "localized_recall": sum(r["localized"] for r in items) / max(1.0, pos_frames),
            "frame_fpr": sum(r["neg_hits"] for r in items) / max(1.0, neg_frames),
            "video_fpr": float(np.mean([r["neg_hits"] > 0 for r in negs])) if negs else math.nan,
            "toggles_per_pos_clip": mean("toggles", pos),
            "longest_miss": mean("longest_miss", pos),
            "temporal_iou": mean("temporal_iou", pos),
            "gt_miou": mean("gt_iou", pos),
            "ghost_frac": mean("ghost_frac", pos),
            "onset_ms": mean("onset_ms", items),
            "exit_frames": mean("exit_frames", items),
            "exit_ms": mean("exit_ms", items),
        }
    return out
