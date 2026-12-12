"""CPU-only tests for retiring the burned v4 split and carving the sealed v5 split."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

from yolo_patch_forge.photoreal.coco_photos import FniPhotoRecord, PhotoSplitManifest

_SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "photoreal_carve_hill_splits.py"


def _carve_script():
    spec = importlib.util.spec_from_file_location("photoreal_carve_hill_splits", _SCRIPT)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)

    return module


def _record(image_id: int) -> FniPhotoRecord:
    return FniPhotoRecord(
        image_id=image_id,
        file_name=f"{image_id}.jpg",
        width=640,
        height=480,
        bbox_xyxy=(1.0, 1.0, 40.0, 300.0),
        keypoints=[0.0] * 51,
        segmentation=[[1.0, 1.0, 40.0, 1.0, 40.0, 300.0]],
        torso_quad=[[1.0, 1.0], [40.0, 1.0], [40.0, 300.0], [1.0, 300.0]],
        plainness_score=0.5,
        person_count=1,
    )


def _manifest(**overrides) -> PhotoSplitManifest:
    fields = {
        "seed": 1,
        "fni_train": [_record(1)],
        "fni_val": [_record(2)],
        "fni_test": [_record(3)],
        "fpi_train": [],
        "fpi_val": [],
        "fpi_test": [],
        "fni_hill_val": [_record(4)],
        "fni_test_v4": [_record(5), _record(6)],
    }
    fields.update(overrides)

    return PhotoSplitManifest(**fields)


def test_retire_v4_moves_every_id_to_burned_and_empties_v4() -> None:
    module = _carve_script()

    retired = module.retire_v4(_manifest())

    assert retired.fni_test_v4 == []
    assert retired.fni_test_v4_burned == [5, 6]
    retired.verify_disjoint()


def test_retire_v4_keeps_ids_burned_by_an_earlier_retirement() -> None:
    module = _carve_script()

    once = module.retire_v4(_manifest(fni_test_v4=[], fni_test_v4_burned=[5, 6]))
    twice = module.retire_v4(_manifest(fni_test_v4=[_record(7)], fni_test_v4_burned=[5, 6]))

    assert once.fni_test_v4_burned == [5, 6]
    assert twice.fni_test_v4_burned == [5, 6, 7]


def test_carve_v5_below_the_floor_carves_nothing() -> None:
    module = _carve_script()
    pool = [_record(image_id) for image_id in range(100, 160)]

    carved, stats = module.carve_v5(_manifest(), pool, test_count=96, seed=7, floor=64)

    assert stats["v5_pool_eligible_unused"] == 60
    assert stats["v5_carved"] == 0
    assert carved.fni_test_v5 == []
    carved.verify_disjoint()


def test_carve_v5_takes_the_target_count_and_stays_disjoint() -> None:
    module = _carve_script()
    pool = [_record(image_id) for image_id in range(100, 200)]

    carved, stats = module.carve_v5(_manifest(), pool, test_count=96, seed=7, floor=64)

    chosen = [record.image_id for record in carved.fni_test_v5]
    assert stats["v5_carved"] == 96
    assert len(chosen) == len(set(chosen)) == 96
    assert set(chosen) <= {record.image_id for record in pool}
    carved.verify_disjoint()


def test_carve_v5_takes_the_whole_pool_when_it_is_smaller_than_the_target() -> None:
    module = _carve_script()
    pool = [_record(image_id) for image_id in range(100, 180)]

    carved, stats = module.carve_v5(_manifest(), pool, test_count=96, seed=7, floor=64)

    assert stats["v5_carved"] == 80
    assert sorted(record.image_id for record in carved.fni_test_v5) == list(range(100, 180))
    carved.verify_disjoint()


def test_carve_v5_is_reproducible_for_a_seed() -> None:
    module = _carve_script()
    pool = [_record(image_id) for image_id in range(100, 200)]

    first, _ = module.carve_v5(_manifest(), pool, test_count=96, seed=7, floor=64)
    again, _ = module.carve_v5(_manifest(), pool, test_count=96, seed=7, floor=64)
    other, _ = module.carve_v5(_manifest(), pool, test_count=96, seed=8, floor=64)

    assert first.fni_test_v5 == again.fni_test_v5
    assert len(other.fni_test_v5) == 96
    assert set(record.image_id for record in other.fni_test_v5) <= {
        record.image_id for record in pool
    }
