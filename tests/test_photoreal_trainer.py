"""CPU-only tests for the photoreal trainer's stage selection and refine-only arms."""

from __future__ import annotations

import hashlib
import importlib.util
import sys
from pathlib import Path

import pytest

from yolo_patch_forge.photoreal.config import PhotorealTrainConfig
from yolo_patch_forge.photoreal.train_init import init_patch_provenance
from yolo_patch_forge.photoreal.train_schedule import keep_refined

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
    assert keep_refined(False, 0.40, 0.39)
    assert not keep_refined(False, 0.40, 0.40)
    assert not keep_refined(False, 0.40, 0.55)


def test_keep_raw_refine_flag_always_keeps_the_refined_stage() -> None:
    assert keep_refined(True, 0.40, 0.55)
    assert keep_refined(True, 0.40, 0.41)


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


def test_init_patch_provenance_records_the_repo_relative_path_and_hash(tmp_path: Path) -> None:
    root = tmp_path / "repo"
    patch = root / "runs" / "photoreal" / "fni_hill" / "r12_new_s101" / "patch_raw.png"
    patch.parent.mkdir(parents=True)
    patch.write_bytes(b"init-patch-bytes")

    provenance = init_patch_provenance(patch, root)

    assert provenance == {
        "path": "runs/photoreal/fni_hill/r12_new_s101/patch_raw.png",
        "sha256": hashlib.sha256(b"init-patch-bytes").hexdigest(),
    }


def test_init_patch_provenance_keeps_an_outside_path_absolute(tmp_path: Path) -> None:
    root = tmp_path / "repo"
    root.mkdir()
    patch = tmp_path / "elsewhere" / "patch_raw.png"
    patch.parent.mkdir()
    patch.write_bytes(b"init-patch-bytes")

    provenance = init_patch_provenance(patch, root)

    assert provenance is not None
    assert provenance["path"] == patch.resolve().as_posix()


def test_init_patch_provenance_is_none_without_an_init_patch(tmp_path: Path) -> None:
    assert init_patch_provenance(None, tmp_path) is None


def test_init_patch_provenance_names_a_missing_init_patch(tmp_path: Path) -> None:
    missing = tmp_path / "absent.png"

    with pytest.raises(FileNotFoundError, match="absent.png is not a file"):
        init_patch_provenance(missing, tmp_path)
