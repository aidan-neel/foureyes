"""Selection checks and paired confidence intervals for promoting a Defense v14 candidate."""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from yolo_patch_forge.defense.lineage import sha256_file
from yolo_patch_forge.defense.v3_metrics import _thresholds
from yolo_patch_forge.defense.v3_schema import V3SampleRecord


def load_selected(select_path: Path, candidate: str) -> dict:
    """Return the sweep record for `candidate`, refusing failed guardrails or changed weights."""
    matches = [r for r in json.loads(select_path.read_text()) if r["name"] == candidate]
    if len(matches) != 1:
        raise ValueError(f"{candidate} appears {len(matches)} times in {select_path}")
    rec = matches[0]
    if not rec["guardrails_ok"]:
        raise ValueError(f"{candidate} failed dev guardrails: {rec['guardrail_fails']}")
    for part in ("c", "s"):
        if sha256_file(Path(rec[f"ckpt_{part}"])) != rec.get(f"sha256_{part}"):
            raise ValueError(f"{rec[f'ckpt_{part}']} is not the file the sweep scored; rerun it")
    return rec


def _groups(keys: list[str]) -> list[np.ndarray]:
    by_key: dict[str, list[int]] = defaultdict(list)
    for i, key in enumerate(keys):
        by_key[key].append(i)
    return [np.asarray(v) for v in by_key.values()]


def _resample(groups: list[np.ndarray], rng: np.random.Generator) -> np.ndarray:
    return np.concatenate([groups[j] for j in rng.integers(0, len(groups), len(groups))])


def _recalls(pos: np.ndarray, neg: np.ndarray, neg_domain: np.ndarray) -> np.ndarray:
    by_domain = {d: neg[neg_domain == d].tolist() for d in np.unique(neg_domain)}
    thr1, thr5 = _thresholds(by_domain)
    return np.array([(pos >= thr1).mean(), (pos >= thr5).mean()])


def paired_bootstrap(
    records: list[V3SampleRecord],
    a: dict[str, float],
    b: dict[str, float],
    reps: int,
    seed: int = 0,
) -> dict:
    """Recall of detectors `a` and `b` on the same samples, with 95% intervals on `b - a`.

    Each replicate resamples whole patch lineages and whole negative backgrounds, then
    recalibrates both thresholds, so the interval covers calibration noise too.
    """
    pos = [r for r in records if r.label]
    neg = [r for r in records if not r.label]
    pos_groups = _groups([r.lineage_id or r.sample_id for r in pos])
    neg_groups = _groups([r.background_id for r in neg])
    domains = np.array([r.domain for r in neg])
    scored = [
        (np.array([s[r.sample_id] for r in pos]), np.array([s[r.sample_id] for r in neg]))
        for s in (a, b)
    ]
    point = [_recalls(p, n, domains) for p, n in scored]
    rng = np.random.default_rng(seed)
    deltas = np.empty((reps, 2))
    for i in range(reps):
        pi = np.concatenate(
            [pos_groups[j] for j in rng.integers(0, len(pos_groups), len(pos_groups))]
        )
        ni = np.concatenate(
            [neg_groups[j] for j in rng.integers(0, len(neg_groups), len(neg_groups))]
        )
        ra, rb = (_recalls(p[pi], n[ni], domains[ni]) for p, n in scored)
        deltas[i] = rb - ra
    out: dict = {"reps": reps, "pos_lineages": len(pos_groups), "neg_backgrounds": len(neg_groups)}
    for k, gate in enumerate(("strict_1pct", "live_5pct")):
        lo, hi = np.percentile(deltas[:, k], [2.5, 97.5])
        out[gate] = {
            "a": float(point[0][k]),
            "b": float(point[1][k]),
            "delta": float(point[1][k] - point[0][k]),
            "ci95": [float(lo), float(hi)],
        }
    return out
