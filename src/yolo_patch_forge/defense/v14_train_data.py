"""Paired (pos, neg) epoch sampler and augmented Dataset for Defense v14."""

from __future__ import annotations

import json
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
    from yolo_patch_forge.defense.v14_train import V14TrainConfig

_LUMA = np.array([0.299, 0.587, 0.114], dtype=np.float32)
_PR_OTHER_MODES = ("v4", "poster_handheld", "poster_wall", "cloth_v2")


def v14_sampling_groups(records: list[V3SampleRecord]) -> list[str]:
    groups: list[str] = []
    for r in records:
        vid = r.view_id or ""
        if vid.startswith("v14_hard_phys:"):
            groups.append(f"v14_hard_phys:{r.label}")
        elif vid.startswith("v14_tail_neg:"):
            groups.append("v14_tail_neg:0")
        elif vid.startswith(("v11_motion:", "v6_motion:")):
            groups.append(f"v11_motion:{r.label}")
        elif vid.startswith("v5_webcam:"):
            groups.append(f"v5_webcam:{r.label}")
        elif vid.startswith("v4_train:"):
            groups.append(f"v4_train:{r.label}")
        elif vid.startswith("photoreal_real:"):
            groups.append(f"photoreal_real:{r.label}")
        else:
            groups.append(f"{r.domain}:{r.label}")
    return groups


def load_mined_hardness(records: list[V3SampleRecord], path: Path | None) -> dict[int, float]:
    """Load pre-mined frozen-v13 pool12 scores keyed by sample_id into record-index hardness."""
    if path is None or not path.is_file():
        return {}
    raw: dict[str, float] = json.loads(path.read_text())
    out: dict[int, float] = {}
    for i, r in enumerate(records):
        if not r.label and r.sample_id in raw:
            out[i] = float(raw[r.sample_id])
    return out


def _build_group_shares(cfg: V14TrainConfig) -> tuple[dict[str, float], dict[str, float]]:
    pos_extras = {
        "photoreal_real:1": cfg.photoreal_real_pos_share,
        "v4_train:1": cfg.v4_train_pos_share,
        "v5_webcam:1": cfg.v5_webcam_pos_share,
        "v11_motion:1": cfg.v11_motion_pos_share,
        "v14_hard_phys:1": cfg.v14_phys_pos_share,
    }
    neg_extras = {
        "photoreal_real:0": cfg.photoreal_real_neg_share,
        "v4_train:0": cfg.v4_train_neg_share,
        "v5_webcam:0": cfg.v5_webcam_neg_share,
        "v11_motion:0": cfg.v11_motion_neg_share,
        "v14_tail_neg:0": cfg.v14_tail_neg_share,
    }
    pos_rest = 0.5 - sum(pos_extras.values())
    # v14_hard_phys:0 is strictly twin-paired with v14_hard_phys:1, so reserve its share too
    neg_rest = (0.5 - cfg.v14_phys_pos_share) - sum(neg_extras.values())
    if pos_rest <= 0 or neg_rest <= 0:
        raise ValueError(
            f"v14 shares exceed 0.5 budget: pos_rest={pos_rest:.3f}, neg_rest={neg_rest:.3f}"
        )

    base_pos = {k: v for k, v in cfg.domain_shares.items() if k.endswith(":1")}
    if "dust2_shirt:1" in base_pos:
        base_pos["dust2_shirt:1"] *= cfg.shirt_pos_boost
    base_neg = {k: v for k, v in cfg.domain_shares.items() if k.endswith(":0")}
    bp_sum, bn_sum = sum(base_pos.values()), sum(base_neg.values())

    pos_shares = {k: (v / bp_sum) * pos_rest for k, v in base_pos.items() if bp_sum > 0}
    pos_shares.update({k: v for k, v in pos_extras.items() if v > 0})
    neg_shares = {k: (v / bn_sum) * neg_rest for k, v in base_neg.items() if bn_sum > 0}
    neg_shares.update({k: v for k, v in neg_extras.items() if v > 0})
    return pos_shares, neg_shares


def _compute_side_weights(
    records: list[V3SampleRecord],
    groups: list[str],
    shares: Mapping[str, float],
    cfg: V14TrainConfig,
    *,
    is_pos: bool,
) -> np.ndarray:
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
    counts = Counter(k for k, r in zip(keys, records, strict=True) if bool(r.label) == is_pos)
    weights = np.zeros(len(records), dtype=np.float64)
    for i, (r, k) in enumerate(zip(records, keys, strict=True)):
        if bool(r.label) != is_pos:
            continue
        w = 1.0 / counts.get(k, 1) if is_pos else 1.0
        if 0 < r.visible_pixels < 1024:
            w *= (
                cfg.tiny_pos_boost
                if is_pos
                else (cfg.tiny_neg_boost if r.kind == "benign" else 1.0)
            )
        weights[i] = w

    totals: dict[tuple[str, str], float] = defaultdict(float)
    for g, view, w in zip(groups, views, weights, strict=True):
        if w > 0:
            totals[(g, view if g == "photoreal_real:1" else "")] += w

    other = (1.0 - cfg.photoreal_real_v5_frac) / len(_PR_OTHER_MODES)
    pr_targets = {"v5": cfg.photoreal_real_v5_frac, **dict.fromkeys(_PR_OTHER_MODES, other)}
    for i, (g, view) in enumerate(zip(groups, views, strict=True)):
        if weights[i] <= 0:
            continue
        tot = totals[(g, view if g == "photoreal_real:1" else "")]
        extra = pr_targets.get(view, 0.0) if g == "photoreal_real:1" else 1.0
        weights[i] = weights[i] * shares.get(g, 0.0) * extra / tot if tot > 0 else 0.0
    total_w = float(weights.sum())
    if total_w <= 0:
        raise ValueError(f"no {'positive' if is_pos else 'negative'} records match v14 shares")
    return weights / total_w


def v14_draw_paired_epoch(
    records: list[V3SampleRecord],
    cfg: V14TrainConfig,
    hardness: Mapping[int, float],
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """Return interleaved `[pos, neg, ...]` draws and boolean `shared_aug` flag per pair."""
    groups = v14_sampling_groups(records)
    pos_shares, neg_shares = _build_group_shares(cfg)
    pos_w = _compute_side_weights(records, groups, pos_shares, cfg, is_pos=True)
    neg_w = _compute_side_weights(records, groups, neg_shares, cfg, is_pos=False)

    # Map twin reference_id -> negative record index for exact twin pairing
    twin_neg_by_ref: dict[str, int] = {}
    for i, r in enumerate(records):
        if not r.label and r.reference_id and (r.view_id or "").startswith("v14_hard_phys:"):
            twin_neg_by_ref[r.reference_id] = i

    n_pairs = cfg.samples_per_epoch // 2
    pos_draws = rng.choice(len(records), size=n_pairs, p=pos_w)
    neg_draws = np.empty(n_pairs, dtype=np.int64)
    shared_aug = np.zeros(n_pairs, dtype=bool)
    non_twin_slots: list[int] = []

    for slot, p_idx in enumerate(pos_draws.tolist()):
        ref = records[p_idx].reference_id
        if ref and ref in twin_neg_by_ref:
            neg_draws[slot] = twin_neg_by_ref[ref]
            shared_aug[slot] = True
        else:
            non_twin_slots.append(slot)

    if non_twin_slots:
        drawn_negs = rng.choice(len(records), size=len(non_twin_slots), p=neg_w)
        quota = int(len(non_twin_slots) * cfg.hard_neg_replay_frac)
        if hardness and quota > 0:
            by_group: dict[str, list[int]] = defaultdict(list)
            for idx in sorted(hardness, key=hardness.__getitem__, reverse=True):
                if not records[idx].label and neg_w[idx] > 0:
                    by_group[groups[idx]].append(idx)
            # Restrict hard replay to top 10% hardest negatives within each group
            top_by_group = {
                g: idxs[: max(1, math.ceil(len(idxs) * cfg.hard_neg_top_frac))]
                for g, idxs in by_group.items()
            }
            chosen = rng.choice(
                len(non_twin_slots), size=min(quota, len(non_twin_slots)), replace=False
            )
            for pos_i in chosen.tolist():
                g = groups[int(drawn_negs[pos_i])]
                pool = top_by_group.get(g)
                if pool:
                    drawn_negs[pos_i] = int(pool[int(rng.integers(len(pool)))])
        drawn_negs = _cap_negative_repeats(
            drawn_negs, records, neg_w, cfg.hard_neg_max_repeats, rng
        )
        for s_idx, n_idx in zip(non_twin_slots, drawn_negs.tolist(), strict=True):
            neg_draws[s_idx] = n_idx

    order = rng.permutation(n_pairs)
    pos_draws = pos_draws[order]
    neg_draws = neg_draws[order]
    shared_aug = shared_aug[order]
    interleaved = np.empty(n_pairs * 2, dtype=np.int64)
    interleaved[0::2] = pos_draws
    interleaved[1::2] = neg_draws
    return interleaved, shared_aug


class V14TrainSet(Dataset):
    """Micro-batch-2 paired `(pos, neg)` dataset with identical aug RNG for matched twins."""

    def __init__(
        self,
        records: list[V3SampleRecord],
        cfg: V14TrainConfig,
        cache_dir: Path,
        epoch: int,
        hardness: Mapping[int, float],
    ) -> None:
        if cfg.micro_batch_size != 2:
            raise ValueError("V14TrainSet requires micro_batch_size=2 for (pos, neg) pairing")
        self.records = records
        self.cfg = cfg
        self.cache_dir = cache_dir
        self.epoch = epoch
        rng = np.random.default_rng([cfg.seed, epoch])
        self.draws, self.shared_aug = v14_draw_paired_epoch(records, cfg, hardness, rng)
        n_batches = len(self.draws) // 2
        self.full = rng.random(n_batches) < cfg.full_frame_prob
        sizes = cfg.full_frame_sizes or (576,)
        self.full_sizes = [int(sizes[int(i)]) for i in rng.integers(len(sizes), size=n_batches)]

    def __len__(self) -> int:
        return len(self.draws)

    def __getitem__(self, slot: int) -> tuple[Tensor, Tensor, int]:
        cfg = self.cfg
        idx = int(self.draws[slot])
        rec = self.records[idx]
        sample = load_v3_sample(rec, self.cache_dir)
        bidx = slot // 2
        is_twin_pair = bool(self.shared_aug[bidx])
        seed_key = (
            [cfg.seed, self.epoch, bidx, 99] if is_twin_pair else [cfg.seed, self.epoch, slot]
        )
        rng = np.random.default_rng(seed_key)
        full = bool(self.full[bidx])
        size = self.full_sizes[bidx] if full else cfg.crop_size
        zoom = cfg.zoom
        if full:
            sc = size / min(sample.image.shape[:2])
            zoom = (sc, sc * 1.06)
        pristine = rec.domain == "clean_coco" and rng.random() < cfg.pristine_clean_coco_prob
        is_motion = (rec.view_id or "").startswith(("v11_motion:", "v6_motion:"))
        # Matched twins must use the exact same crop center; use positive=False on both if cropped
        crop_pos = bool(rec.label) and (not full) and (not is_twin_pair)
        image, mask = augment(
            sample.image,
            sample.mask & bool(rec.label),
            rng,
            size,
            zoom,
            positive=crop_pos,
            strength=0.0 if pristine else cfg.photometric,
        )
        if cfg.motion_blur_prob > 0 and not pristine and not is_motion:
            brng = np.random.default_rng([*seed_key, 2])
            if brng.random() < cfg.motion_blur_prob:
                image, mask = apply_v11_online_motion_blur(
                    image, mask, brng, max_length=cfg.motion_blur_max_len
                )
        if cfg.grayscale_prob > 0:
            grng = np.random.default_rng([*seed_key, 1])
            if grng.random() < cfg.grayscale_prob:
                luma = image @ _LUMA
                image = np.ascontiguousarray(np.repeat(luma[:, :, None], 3, axis=2))
        if cfg.down_up_prob > 0 and not is_motion and rng.uniform() < cfg.down_up_prob:
            sc = float(rng.uniform(0.4, 0.9))
            h, w = image.shape[:2]
            small = (max(1, round(w * sc)), max(1, round(h * sc)))
            image = cv2.resize(cv2.resize(image, small, interpolation=cv2.INTER_AREA), (w, h))
        return torch.from_numpy(image).permute(2, 0, 1), torch.from_numpy(mask)[None], idx
