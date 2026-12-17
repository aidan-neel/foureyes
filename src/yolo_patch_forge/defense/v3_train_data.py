"""Sampling, replay and extra-index loading helpers for defense v3/v4 training."""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from yolo_patch_forge.defense.v3_photoreal_bridge import (
    PHOTOREAL_INDEX_NAME,
    PHOTOREAL_REAL_ROOT,
    read_photoreal_index,
)
from yolo_patch_forge.defense.v3_schema import (
    V3_CACHE_DIR,
    V3SampleRecord,
    read_v3_fit_index,
)

if TYPE_CHECKING:
    from yolo_patch_forge.defense.v3_train import V3TrainConfig

DEFAULT_SHARES = {
    "v1_render:1": 0.09,
    "synth_2d:1": 0.08,
    "dust2_shirt:1": 0.11,
    "dust2_poster:1": 0.07,
    "photoreal:1": 0.09,
    "cross_arch:1": 0.06,
    "v1_render:0": 0.06,
    "synth_2d:0": 0.05,
    "dust2_shirt:0": 0.12,
    "dust2_poster:0": 0.06,
    "photoreal:0": 0.07,
    "cross_arch:0": 0.05,
    "clean_coco:0": 0.09,
}
_PR_OTHER_MODES = ("v4", "poster_handheld", "poster_wall", "cloth_v2")
_DOMAINS = (
    "v1_render",
    "synth_2d",
    "dust2_shirt",
    "dust2_poster",
    "photoreal",
    "cross_arch",
    "clean_coco",
    "apricot",
    "apricot_tainted",
    "recorded",
)


def _v6_cell(record: V3SampleRecord) -> str:
    tag = (record.view_id or "").removeprefix("v6_motion:")
    return tag.split("_benign_", 1)[0]


def _sampling_groups(records: Sequence[V3SampleRecord], shares: Mapping[str, float]) -> list[str]:
    real = shares.get("photoreal_real:1", 0) > 0 or shares.get("photoreal_real:0", 0) > 0
    v4_active = shares.get("v4_train:1", 0) > 0 or shares.get("v4_train:0", 0) > 0
    v5_active = shares.get("v5_webcam:1", 0) > 0 or shares.get("v5_webcam:0", 0) > 0
    v6_active = shares.get("v6_motion:1", 0) > 0 or shares.get("v6_motion:0", 0) > 0
    groups = []
    for record in records:
        view_id = record.view_id or ""
        if real and view_id.startswith("photoreal_real:"):
            groups.append(f"photoreal_real:{record.label}")
        elif v6_active and view_id.startswith("v6_motion:"):
            groups.append(f"v6_motion:{record.label}")
        elif v5_active and view_id.startswith("v5_webcam:"):
            groups.append(f"v5_webcam:{record.label}")
        elif v4_active and view_id.startswith("v4_train:"):
            groups.append(f"v4_train:{record.label}")
        else:
            groups.append(f"{record.domain}:{record.label}")
    return groups


def sample_weights(
    records: Sequence[V3SampleRecord],
    shares: Mapping[str, float],
    tiny_pos_boost: float = 1.0,
    tiny_neg_boost: float = 1.0,
    photoreal_real_v5_frac: float = 0.5,
) -> np.ndarray:
    if any(r.suite != "train" for r in records):
        raise ValueError("training sampler accepts train records only")

    views = [(r.view_id or "").removeprefix("photoreal_real:") for r in records]
    groups = _sampling_groups(records, shares)
    keys = []
    for record, view, group in zip(records, views, groups, strict=True):
        if group == "photoreal_real:1":
            keys.append(("photoreal_real", view, record.lineage_id or record.sample_id))
        elif group == "v5_webcam:1":
            keys.append(("v5_webcam", record.lineage_id or record.sample_id))
        elif group == "v4_train:1":
            keys.append(("v4_train", record.lineage_id or record.sample_id))
        elif group == "v6_motion:1":
            keys.append(("v6_motion", _v6_cell(record), record.lineage_id or record.sample_id))
        else:
            keys.append((record.domain, record.lineage_id or record.sample_id))
    counts = Counter(key for key, r in zip(keys, records, strict=True) if r.label)
    weights = np.array(
        [1.0 / counts.get(k, 1) if r.label else 1.0 for k, r in zip(keys, records, strict=True)]
    )
    for i, record in enumerate(records):
        if not 0 < record.visible_pixels < 1024:
            continue
        if record.label:
            weights[i] *= tiny_pos_boost
        elif record.kind == "benign":
            weights[i] *= tiny_neg_boost
    totals: dict[tuple[str, str], float] = defaultdict(float)
    for g, view, weight in zip(groups, views, weights, strict=True):
        totals[(g, view if g == "photoreal_real:1" else "")] += weight

    other = (1.0 - photoreal_real_v5_frac) / len(_PR_OTHER_MODES)
    targets = {"v5": photoreal_real_v5_frac, **dict.fromkeys(_PR_OTHER_MODES, other)}
    for i, (g, view) in enumerate(zip(groups, views, strict=True)):
        total = totals[(g, view if g == "photoreal_real:1" else "")]
        extra = targets.get(view, 0.0) if g == "photoreal_real:1" else 1.0
        weights[i] *= shares.get(g, 0.0) * extra / total if total else 0.0

    if not weights.sum():
        raise ValueError("no training records match the configured domain shares")

    return weights / weights.sum()


def _cap_negative_repeats(
    draws: np.ndarray,
    records: Sequence[V3SampleRecord],
    weights: np.ndarray,
    max_repeats: int,
    rng: np.random.Generator,
) -> np.ndarray:
    counts = np.bincount(draws, minlength=len(records))
    negative = np.array([not record.label for record in records])
    excess = np.flatnonzero(negative & (counts > max_repeats))
    if not excess.size:
        return draws

    draws = draws.copy()
    slots: dict[int, list[int]] = defaultdict(list)
    for slot, index in enumerate(draws.tolist()):
        slots[index].append(slot)

    for index in excess.tolist():
        for slot in slots[index][max_repeats:]:
            available = negative & (counts < max_repeats)
            if not available.any():
                return draws
            probability = weights * available
            total = probability.sum()
            if total <= 0:
                return draws
            replacement = int(rng.choice(len(records), p=probability / total))
            draws[slot] = replacement
            counts[index] -= 1
            counts[replacement] += 1

    return draws


def draw_epoch(
    records: Sequence[V3SampleRecord],
    cfg: V3TrainConfig,
    hardness: Mapping[int, float],
    rng: np.random.Generator,
) -> np.ndarray:
    pos, neg = cfg.photoreal_real_pos_share, cfg.photoreal_real_neg_share
    v4_pos, v4_neg = cfg.v4_train_pos_share, cfg.v4_train_neg_share
    v5_pos, v5_neg = cfg.v5_webcam_pos_share, cfg.v5_webcam_neg_share
    v6_pos, v6_neg = cfg.v6_motion_pos_share, cfg.v6_motion_neg_share
    shares = dict(cfg.domain_shares)
    extra_total = pos + neg + v4_pos + v4_neg + v5_pos + v5_neg + v6_pos + v6_neg
    if extra_total > 0:
        if extra_total >= 1.0:
            raise ValueError("extra dataset shares must sum to < 1.0")
        rest = 1.0 - extra_total
        total = sum(shares.values())
        shares = {name: value / total * rest for name, value in shares.items()}
        if pos > 0 or neg > 0:
            shares["photoreal_real:1"], shares["photoreal_real:0"] = pos, neg
        if v4_pos > 0 or v4_neg > 0:
            shares["v4_train:1"], shares["v4_train:0"] = v4_pos, v4_neg
        if v5_pos > 0 or v5_neg > 0:
            shares["v5_webcam:1"], shares["v5_webcam:0"] = v5_pos, v5_neg
        if v6_pos > 0 or v6_neg > 0:
            shares["v6_motion:1"], shares["v6_motion:0"] = v6_pos, v6_neg

    weights = sample_weights(
        records, shares, cfg.tiny_pos_boost, cfg.tiny_neg_boost, cfg.photoreal_real_v5_frac
    )
    draws = rng.choice(len(records), size=cfg.samples_per_epoch, p=weights)
    slots = [i for i, index in enumerate(draws) if not records[int(index)].label]
    quota = int(len(slots) * cfg.hard_neg_replay_frac)

    if not hardness or not quota:
        return _cap_negative_repeats(draws, records, weights, cfg.hard_neg_max_repeats, rng)

    groups = _sampling_groups(records, shares)
    hardest: dict[str, list[int]] = defaultdict(list)
    for i in sorted(hardness, key=hardness.__getitem__, reverse=True):
        if not records[i].label:
            hardest[groups[i]].append(i)

    used = Counter()
    for slot in rng.choice(slots, size=quota, replace=False):
        group = groups[int(draws[slot])]
        if used[group] < len(hardest[group]):
            draws[slot] = hardest[group][used[group]]
            used[group] += 1

    return _cap_negative_repeats(draws, records, weights, cfg.hard_neg_max_repeats, rng)


def _split_extra_indices(value: Path | str | None) -> list[Path]:
    if value is None:
        return []
    parts = [part.strip() for part in str(value).split(",") if part.strip()]
    return [Path(part) for part in parts]


def _infer_domain(source_tag: str, index_path: Path) -> str:
    tag = source_tag.lower()
    for domain in _DOMAINS:
        if tag.startswith(domain):
            return domain
    if tag.startswith("photoreal_real") or tag.startswith("v4_physical"):
        return "photoreal"
    if "cross_arch" in tag or tag.startswith("ca_") or "cross" in index_path.name:
        return "cross_arch"
    return "photoreal"


def _resolve_generic_path(
    value: str | None, record: V3SampleRecord, index_path: Path
) -> str | None:
    if value is None or Path(value).is_absolute():
        return value
    candidates = (
        index_path.parent / value,
        index_path.parent / PHOTOREAL_REAL_ROOT / record.suite / value,
        index_path.parent / record.suite / value,
    )
    chosen = next((path for path in candidates if path.is_file()), candidates[0])
    return str(chosen.resolve())


def _read_extra_index(index_path: Path) -> list[V3SampleRecord]:
    if index_path.name == PHOTOREAL_INDEX_NAME:
        return read_photoreal_index(index_path, suite="train")
    records = []
    for line in index_path.read_text().splitlines():
        if not line.strip():
            continue
        payload = json.loads(line)
        payload.setdefault("suite", "train")
        if payload.get("suite") != "train":
            continue
        source = str(payload.get("source_tag") or "")
        if payload.get("view_id") is None and source:
            payload["view_id"] = source
        if "domain" not in payload:
            payload["domain"] = _infer_domain(source, index_path)
        record = V3SampleRecord.model_validate(payload)
        updates = {
            key: _resolve_generic_path(getattr(record, key), record, index_path)
            for key in ("image_path", "mask_path")
        }
        records.append(record.model_copy(update=updates))
    return records


def load_train_records(
    cache_dir: Path = V3_CACHE_DIR, extra_train_index: Path | str | None = None
) -> list[V3SampleRecord]:
    records = read_v3_fit_index("train", cache_dir)
    extras = _split_extra_indices(extra_train_index)
    for index_path in extras:
        records.extend(_read_extra_index(index_path))
    return records
