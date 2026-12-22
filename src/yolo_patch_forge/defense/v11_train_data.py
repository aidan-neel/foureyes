"""Lineage-balanced epoch sampler and augmented Dataset for Defense v11/v12 training."""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING

import cv2
import numpy as np
import torch
from torch import Tensor
from torch.utils.data import Dataset

from yolo_patch_forge.defense.train_data import augment
from yolo_patch_forge.defense.v3_schema import V3SampleRecord, load_v3_sample
from yolo_patch_forge.defense.v3_train_data import _cap_negative_repeats
from yolo_patch_forge.defense.v11_motion_comp import apply_v11_online_motion_blur

if TYPE_CHECKING:
    from yolo_patch_forge.defense.v11_train import V11TrainConfig

_LUMA = np.array([0.299, 0.587, 0.114], dtype=np.float32)
_PR_OTHER_MODES = ("v4", "poster_handheld", "poster_wall", "cloth_v2")


def _v11_sampling_groups(records: list[V3SampleRecord], shares: Mapping[str, float]) -> list[str]:
    v11_on = shares.get("v11_motion:1", 0.0) > 0 or shares.get("v11_motion:0", 0.0) > 0
    v5_on = shares.get("v5_webcam:1", 0.0) > 0 or shares.get("v5_webcam:0", 0.0) > 0
    v4_on = shares.get("v4_train:1", 0.0) > 0 or shares.get("v4_train:0", 0.0) > 0
    pr_on = shares.get("photoreal_real:1", 0.0) > 0 or shares.get("photoreal_real:0", 0.0) > 0
    groups: list[str] = []
    for r in records:
        vid = r.view_id or ""
        if v11_on and (vid.startswith("v11_motion:") or vid.startswith("v6_motion:")):
            groups.append(f"v11_motion:{r.label}")
        elif v5_on and vid.startswith("v5_webcam:"):
            groups.append(f"v5_webcam:{r.label}")
        elif v4_on and vid.startswith("v4_train:"):
            groups.append(f"v4_train:{r.label}")
        elif pr_on and vid.startswith("photoreal_real:"):
            groups.append(f"photoreal_real:{r.label}")
        else:
            groups.append(f"{r.domain}:{r.label}")
    return groups


def v11_draw_epoch(
    records: list[V3SampleRecord],
    cfg: V11TrainConfig,
    epoch: int,
    hardness: Mapping[int, float],
    rng: np.random.Generator,
) -> np.ndarray:
    frac = epoch / max(1, cfg.epochs - 1) if cfg.epochs > 1 else 1.0
    m_total = cfg.v11_motion_start_share + frac * (
        cfg.v11_motion_end_share - cfg.v11_motion_start_share
    )
    m_pos = m_neg = 0.5 * m_total
    extras = {
        "photoreal_real:1": cfg.photoreal_real_pos_share,
        "photoreal_real:0": cfg.photoreal_real_neg_share,
        "v4_train:1": cfg.v4_train_pos_share,
        "v4_train:0": cfg.v4_train_neg_share,
        "v5_webcam:1": cfg.v5_webcam_pos_share,
        "v5_webcam:0": cfg.v5_webcam_neg_share,
        "v11_motion:1": m_pos,
        "v11_motion:0": m_neg,
    }
    extra_sum = sum(extras.values())
    if extra_sum >= 1.0:
        raise ValueError(f"v11 extra shares sum to {extra_sum:.3f} >= 1.0")
    rest = 1.0 - extra_sum
    base_pos_sum = sum(v for k, v in cfg.domain_shares.items() if k.endswith(":1"))
    base_neg_sum = sum(v for k, v in cfg.domain_shares.items() if k.endswith(":0"))
    shares: dict[str, float] = {}
    for k, v in cfg.domain_shares.items():
        denom = base_pos_sum if k.endswith(":1") else base_neg_sum
        shares[k] = (v / denom) * (0.5 * rest) if denom > 0 else 0.0
    for k, v in extras.items():
        if v > 0:
            shares[k] = v

    groups = _v11_sampling_groups(records, shares)
    if m_total > 0 and not any(g.startswith("v11_motion:") for g in groups):
        raise ValueError("v11_motion shares requested but no v11_motion records loaded")

    views = [(r.view_id or "").removeprefix("photoreal_real:") for r in records]
    keys = []
    for r, view, g in zip(records, views, groups, strict=True):
        if g == "v11_motion:1":
            cell = (r.view_id or "").split(":", 1)[-1].split("_benign_", 1)[0]
            keys.append(("v11_motion", cell, r.lineage_id or r.sample_id))
        elif g == "photoreal_real:1":
            keys.append(("photoreal_real", view, r.lineage_id or r.sample_id))
        else:
            keys.append((g, r.lineage_id or r.sample_id))
    counts = Counter(k for k, r in zip(keys, records, strict=True) if r.label)
    weights = np.array(
        [1.0 / counts.get(k, 1) if r.label else 1.0 for k, r in zip(keys, records, strict=True)],
        dtype=np.float64,
    )
    for i, r in enumerate(records):
        if 0 < r.visible_pixels < 1024:
            weights[i] *= (
                cfg.tiny_pos_boost
                if r.label
                else (cfg.tiny_neg_boost if r.kind == "benign" else 1.0)
            )
    totals: dict[tuple[str, str], float] = defaultdict(float)
    for g, view, w in zip(groups, views, weights, strict=True):
        totals[(g, view if g == "photoreal_real:1" else "")] += w
    other = (1.0 - cfg.photoreal_real_v5_frac) / len(_PR_OTHER_MODES)
    pr_targets = {"v5": cfg.photoreal_real_v5_frac, **dict.fromkeys(_PR_OTHER_MODES, other)}
    for i, (g, view) in enumerate(zip(groups, views, strict=True)):
        tot = totals[(g, view if g == "photoreal_real:1" else "")]
        extra = pr_targets.get(view, 0.0) if g == "photoreal_real:1" else 1.0
        weights[i] = weights[i] * shares.get(g, 0.0) * extra / tot if tot > 0 else 0.0
    weights /= weights.sum()

    draws = rng.choice(len(records), size=cfg.samples_per_epoch, p=weights)
    slots = [i for i, idx in enumerate(draws) if not records[int(idx)].label]
    quota = int(len(slots) * cfg.hard_neg_replay_frac)
    if hardness and quota > 0:
        hardest: dict[str, list[int]] = defaultdict(list)
        for idx in sorted(hardness, key=hardness.__getitem__, reverse=True):
            if not records[idx].label:
                hardest[groups[idx]].append(idx)
        used: Counter[str] = Counter()
        for slot in rng.choice(slots, size=quota, replace=False):
            g = groups[int(draws[slot])]
            if used[g] < len(hardest[g]):
                draws[slot] = hardest[g][used[g]]
                used[g] += 1
    return _cap_negative_repeats(draws, records, weights, cfg.hard_neg_max_repeats, rng)


class V11TrainSet(Dataset):
    def __init__(
        self,
        records: list[V3SampleRecord],
        cfg: V11TrainConfig,
        cache_dir: Path,
        epoch: int,
        hardness: Mapping[int, float],
    ) -> None:
        self.records = records
        self.cfg = cfg
        self.cache_dir = cache_dir
        self.epoch = epoch
        rng = np.random.default_rng([cfg.seed, epoch])
        self.draws = v11_draw_epoch(records, cfg, epoch, hardness, rng)
        batches = math.ceil(len(self.draws) / cfg.micro_batch_size)
        self.full = rng.random(batches) < cfg.full_frame_prob
        sizes = cfg.full_frame_sizes or (640,)
        self.full_sizes = [int(sizes[int(i)]) for i in rng.integers(len(sizes), size=batches)]

    def __len__(self) -> int:
        return len(self.draws)

    def __getitem__(self, slot: int) -> tuple[Tensor, Tensor, int]:
        cfg = self.cfg
        idx = int(self.draws[slot])
        rec = self.records[idx]
        sample = load_v3_sample(rec, self.cache_dir)
        rng = np.random.default_rng([cfg.seed, self.epoch, slot])
        bidx = slot // cfg.micro_batch_size
        full = bool(self.full[bidx])
        size = self.full_sizes[bidx] if full else cfg.crop_size
        zoom = cfg.zoom
        if full:
            sc = size / min(sample.image.shape[:2])
            zoom = (sc, sc * 1.06)
        pristine = rec.domain == "clean_coco" and rng.random() < cfg.pristine_clean_coco_prob
        is_motion = (rec.view_id or "").startswith(("v11_motion:", "v6_motion:"))
        image, mask = augment(
            sample.image,
            sample.mask & bool(rec.label),
            rng,
            size,
            zoom,
            positive=bool(rec.label) and not full,
            strength=0.0 if pristine else cfg.photometric,
        )
        if cfg.motion_blur_prob > 0 and not pristine and not is_motion:
            brng = np.random.default_rng([cfg.seed, self.epoch, slot, 2])
            if brng.random() < cfg.motion_blur_prob:
                image, mask = apply_v11_online_motion_blur(image, mask, brng, max_length=45)
        if cfg.grayscale_prob > 0:
            grng = np.random.default_rng([cfg.seed, self.epoch, slot, 1])
            if grng.random() < cfg.grayscale_prob:
                luma = image @ _LUMA
                image = np.ascontiguousarray(np.repeat(luma[:, :, None], 3, axis=2))
        if cfg.down_up_prob > 0 and not is_motion and rng.uniform() < cfg.down_up_prob:
            sc = float(rng.uniform(0.4, 0.9))
            h, w = image.shape[:2]
            small = (max(1, round(w * sc)), max(1, round(h * sc)))
            image = cv2.resize(cv2.resize(image, small, interpolation=cv2.INTER_AREA), (w, h))
        return torch.from_numpy(image).permute(2, 0, 1), torch.from_numpy(mask)[None], idx
