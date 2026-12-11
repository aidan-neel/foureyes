"""Hermetic tests for the guarded one-shot FNI final test."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from yolo_patch_forge.photoreal.config import PhotorealBenchConfig
from yolo_patch_forge.photoreal.fni_final import (
    final_predicate,
    plan_final_test,
    score_final_test,
)
from yolo_patch_forge.photoreal.frozen import freeze_candidate, mark_frozen_test_scored

SIZES = (30.48, 45.72, 60.96, 81.28, 101.6)


def _frozen(
    tmp_path: Path,
    *,
    test_split: str | None = "fni_test_v4",
    sizes: tuple[float, ...] = SIZES,
    out_name: str = "frozen.json",
) -> Path:
    patch = tmp_path / "patch_raw.png"
    patch.write_bytes(b"patch-bytes")
    split = tmp_path / "splits.json"
    split.write_text(json.dumps({"seed": 1}), encoding="utf-8")
    cfg = PhotorealBenchConfig(fni_physical_side_cm=101.6)
    out = tmp_path / out_name
    freeze_candidate(
        patch,
        split,
        cfg,
        {},
        out_path=out,
        test_split=test_split,
        eval_sizes_cm=sizes,
    )

    return out


def test_final_test_refuses_without_a_frozen_file(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        plan_final_test(tmp_path / "missing.json")


def test_final_test_refuses_patch_or_split_sha_mismatch(tmp_path: Path) -> None:
    frozen = _frozen(tmp_path)
    patch = tmp_path / "patch_raw.png"

    patch.write_bytes(b"changed")
    with pytest.raises(ValueError, match="Patch SHA-256"):
        plan_final_test(frozen)

    patch.write_bytes(b"patch-bytes")
    (tmp_path / "splits.json").write_text(json.dumps({"seed": 2}), encoding="utf-8")
    with pytest.raises(ValueError, match="Split manifest SHA-256"):
        plan_final_test(frozen)


def test_final_test_refuses_an_already_scored_candidate(tmp_path: Path) -> None:
    frozen = _frozen(tmp_path)
    mark_frozen_test_scored(frozen, tmp_path / "first.json")

    with pytest.raises(RuntimeError, match="already scored"):
        plan_final_test(frozen)


def test_final_test_refuses_a_split_that_is_not_the_sealed_one(tmp_path: Path) -> None:
    named = _frozen(tmp_path, test_split="fni_test")
    with pytest.raises(ValueError, match="may only score"):
        plan_final_test(named)

    missing = _frozen(tmp_path, test_split=None, out_name="unsealed.json")
    with pytest.raises(ValueError, match="not sealed"):
        plan_final_test(missing)


def test_final_test_refuses_settings_that_do_not_round_trip(tmp_path: Path) -> None:
    frozen = _frozen(tmp_path)
    payload = json.loads(frozen.read_text(encoding="utf-8"))
    payload["config"]["composite"].pop("jpeg_prob")
    frozen.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(ValueError, match="settings do not match"):
        plan_final_test(frozen)


def test_final_test_refuses_sizes_without_the_physical_side(tmp_path: Path) -> None:
    frozen = _frozen(tmp_path, sizes=(30.48, 45.72))

    with pytest.raises(ValueError, match="missing from eval_sizes_cm"):
        plan_final_test(frozen)


def test_final_test_marks_scored_only_after_the_fake_run(tmp_path: Path) -> None:
    frozen = _frozen(tmp_path)
    plan = plan_final_test(frozen)
    out = tmp_path / "results" / "test_eval.json"
    report = {"sizes": {"101.6": {"headline": {"conf_drop": 0.7, "guard_pass_all": True}}}}

    def fake_score(run_plan):
        assert run_plan.split == "fni_test_v4"
        assert run_plan.sizes_cm == SIZES

        return report

    scored = score_final_test(plan, fake_score, out)
    payload = json.loads(frozen.read_text(encoding="utf-8"))

    assert scored == report
    assert json.loads(out.read_text(encoding="utf-8")) == report
    assert payload["test_scored"] is True
    assert payload["test_scored_at"]
    assert payload["test_benchmark_path"] == str(out)
    with pytest.raises(RuntimeError, match="already scored"):
        plan_final_test(frozen)


def test_predicate_requires_both_the_drop_and_the_guard() -> None:
    def report(drop: float, guard: bool) -> dict:
        return {"sizes": {"101.6": {"headline": {"conf_drop": drop, "guard_pass_all": guard}}}}

    assert final_predicate(report(0.716, True))["pass"] is True
    assert final_predicate(report(0.599, True))["pass"] is False
    assert final_predicate(report(0.716, False))["pass"] is False
