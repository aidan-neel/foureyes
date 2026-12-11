"""CPU-only tests for the photoreal trainer's stage selection and refine-only arms."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

from yolo_patch_forge.photoreal.config import PhotorealTrainConfig
from yolo_patch_forge.photoreal.trainer import _keep_refined

_SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "photoreal_train.py"


def _train_script():
    spec = importlib.util.spec_from_file_location("photoreal_train", _SCRIPT)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)

    return module


def test_refined_stage_replaces_the_first_only_when_it_scores_better() -> None:
    assert _keep_refined(False, 0.40, 0.39)
    assert not _keep_refined(False, 0.40, 0.40)
    assert not _keep_refined(False, 0.40, 0.55)


def test_keep_raw_refine_flag_always_keeps_the_refined_stage() -> None:
    assert _keep_refined(True, 0.40, 0.55)
    assert _keep_refined(True, 0.40, 0.41)


def test_keep_raw_refine_defaults_off() -> None:
    assert PhotorealTrainConfig(name="default").keep_raw_refine is False
    assert PhotorealTrainConfig(name="arm", keep_raw_refine=True).keep_raw_refine is True


def test_keep_raw_refine_flag_is_on_the_cli() -> None:
    parser = _train_script()._build_parser()

    assert parser.parse_args(["--out-dir", "x"]).keep_raw_refine is False
    assert parser.parse_args(["--out-dir", "x", "--keep-raw-refine"]).keep_raw_refine is True


def test_xcls_person_exempt_iou_flag_is_on_the_cli_and_unset_by_default() -> None:
    parser = _train_script()._build_parser()

    assert parser.parse_args(["--out-dir", "x"]).xcls_person_exempt_iou is None
    parsed = parser.parse_args(["--out-dir", "x", "--xcls-person-exempt-iou", "0.3"])
    assert parsed.xcls_person_exempt_iou == pytest.approx(0.3)


@pytest.mark.parametrize("steps", [0, 1])
def test_zero_pyramid_steps_with_a_refine_budget_is_valid(steps: int) -> None:
    cfg = PhotorealTrainConfig(steps=steps, raw_refine_steps=250)

    assert cfg.steps == steps
