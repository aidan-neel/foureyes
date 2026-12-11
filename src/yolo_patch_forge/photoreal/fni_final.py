"""Guarded one-shot scoring of a frozen FNI candidate on the sealed test split."""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from yolo_patch_forge.photoreal.config import PhotorealBenchConfig
from yolo_patch_forge.photoreal.fni_hill_ruler import SEALED_SPLITS
from yolo_patch_forge.photoreal.frozen import (
    FrozenCandidate,
    guard_and_mark_frozen_test,
    mark_frozen_test_scored,
)

FINAL_TEST_SPLIT = "fni_test_v4"
PREDICATE_SIDE_CM = 101.6
PREDICATE_MIN_DROP = 0.60


@dataclass(frozen=True)
class FinalTestPlan:
    """A frozen candidate verified for its one and only sealed-test run."""

    frozen_path: Path
    frozen: FrozenCandidate
    cfg: PhotorealBenchConfig
    patch_path: Path
    split_path: Path
    split: str
    sizes_cm: tuple[float, ...]


def plan_final_test(
    frozen_path: Path, *, patch_path: Path | None = None, split_path: Path | None = None
) -> FinalTestPlan:
    """Verify the frozen candidate and return the exact settings its test run must use."""
    frozen = FrozenCandidate.model_validate_json(frozen_path.read_text(encoding="utf-8"))
    if frozen.test_split not in SEALED_SPLITS:
        raise ValueError(
            f"{frozen_path} names test split {frozen.test_split!r}, which is not sealed"
        )
    if frozen.test_split != FINAL_TEST_SPLIT:
        raise ValueError(
            f"the final test may only score {FINAL_TEST_SPLIT!r}, not {frozen.test_split!r}"
        )
    cfg = PhotorealBenchConfig.model_validate(frozen.config)
    if cfg.model_dump(mode="json") != frozen.config:
        raise ValueError(
            f"{frozen_path} settings do not match the current schema; re-freeze before scoring"
        )
    if cfg.objective != "fni" or cfg.composite.fni_mode != "poster_handheld":
        raise ValueError(f"{frozen_path} is not a handheld FNI candidate")
    if float(frozen.physical_side_cm) != cfg.fni_physical_side_cm:
        raise ValueError("frozen physical side does not match its config")
    if frozen.compositor_mode != cfg.composite.fni_mode or frozen.media != cfg.media:
        raise ValueError("frozen compositor mode or media does not match its config")
    sizes = tuple(float(size) for size in (frozen.eval_sizes_cm or (cfg.fni_physical_side_cm,)))
    if cfg.fni_physical_side_cm not in sizes:
        raise ValueError("frozen physical side is missing from eval_sizes_cm")

    patch = patch_path if patch_path is not None else Path(frozen.patch_path)
    split = split_path if split_path is not None else Path(frozen.split_path)
    guard_and_mark_frozen_test(frozen_path, patch, split)
    assert frozen.test_split is not None
    return FinalTestPlan(frozen_path, frozen, cfg, patch, split, frozen.test_split, sizes)


def score_final_test(
    plan: FinalTestPlan,
    score: Callable[[FinalTestPlan], dict[str, Any]],
    json_out: Path,
) -> dict[str, Any]:
    """Run the injected scorer once, write its results, then lock the frozen candidate."""
    report = score(plan)
    json_out.parent.mkdir(parents=True, exist_ok=True)
    json_out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    mark_frozen_test_scored(plan.frozen_path, json_out)
    return report


def final_predicate(report: dict[str, Any], side_cm: float = PREDICATE_SIDE_CM) -> dict[str, Any]:
    """Apply the pre-registered predicate to one scored size of a sweep report."""
    headline = report["sizes"][f"{side_cm:g}"]["headline"]
    drop = float(headline["conf_drop"])
    guard = bool(headline["guard_pass_all"])
    return {
        "physical_side_cm": side_cm,
        "conf_drop": drop,
        "guard_pass_all": guard,
        "min_drop": PREDICATE_MIN_DROP,
        "pass": drop >= PREDICATE_MIN_DROP and guard,
    }
