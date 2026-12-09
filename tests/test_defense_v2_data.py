"""Tests for v2 data: unseen benign families, bank roles, fit planning, and the cache audit."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from yolo_patch_forge.defense.banks import bank_named, bank_of_view, view_callout, view_key
from yolo_patch_forge.defense.build_dust2_fit import (
    BENIGN_PER_VIEW,
    TRAIN_VIEWS_PER_PATCH,
    benign_families,
    plan_views,
)
from yolo_patch_forge.defense.leak_audit_v2 import record_violations, view_disjointness
from yolo_patch_forge.defense.records import SampleRecord, Suite
from yolo_patch_forge.defense.splits import ManifestEntry
from yolo_patch_forge.defense.textures import TEXTURE_FAMILIES, TEXTURE_SIZE, any_texture
from yolo_patch_forge.defense.textures_unseen import UNSEEN_FAMILIES, UnseenFamily


def test_unseen_families_are_disjoint_from_the_fit_families() -> None:
    assert len(UNSEEN_FAMILIES) >= 4
    assert not set(UNSEEN_FAMILIES) & set(TEXTURE_FAMILIES)


@pytest.mark.parametrize("family", UNSEEN_FAMILIES)
def test_every_unseen_family_renders_a_varied_valid_texture(
    family: UnseenFamily, tmp_path: Path
) -> None:
    photo = tmp_path / "photo.png"
    gradient = np.linspace(0, 255, 120 * 80 * 3).reshape(80, 120, 3).astype(np.uint8)
    Image.fromarray(gradient).save(photo)
    texture = any_texture(family, seed=3, photos=[photo])

    assert texture.shape == (TEXTURE_SIZE, TEXTURE_SIZE, 3)
    assert texture.min() >= 0.0 and texture.max() <= 1.0
    assert texture.std() > 0.02
    assert not np.array_equal(texture, any_texture(family, seed=4, photos=[photo]))


def test_view_callout_and_bank_parse_attack_and_defense_view_names() -> None:
    fresh = bank_named("fni_test").path / "t_phoenix_dust2_goose_0123456789ab.pt"
    poster = bank_named("poster_train").path / "poster_train_bowed_dust2_a_long_abcdefabcdef.pt"

    assert view_callout(fresh) == "dust2_goose"
    assert view_callout(poster) == "dust2_a_long"
    assert bank_of_view(fresh).role == "test"
    assert bank_of_view(poster).surface == "poster"
    assert view_key(fresh) == "fni_test_t_phoenix_dust2_goose_0123456789ab"
    with pytest.raises(ValueError, match="no known G-buffer bank"):
        bank_of_view(Path("runs/elsewhere/x_dust2_ramp_0123456789ab.pt"))


def test_train_benign_families_are_seen_only_and_fresh_test_adds_unseen_ones() -> None:
    train = benign_families("train", "fni_train_a")
    fresh = benign_families("dust2_fresh", "fni_test_a")

    assert len(train) == BENIGN_PER_VIEW["train"]
    assert set(train) <= set(TEXTURE_FAMILIES)
    assert set(benign_families("val", "fni_val_a")) <= set(TEXTURE_FAMILIES)
    assert set(fresh) & set(UNSEEN_FAMILIES)


def _entry(path: str) -> ManifestEntry:
    return ManifestEntry(
        path=path,
        sha256="x",
        kind="patch",
        origin="defense_fresh",
        lineage_id="lin",
        family="fni:person:dust2_gbuffer",
        init_mode=None,
        init_seed=None,
        split="train",
    )


def _bank(root: Path, name: str, count: int) -> None:
    folder = root / bank_named(name).path
    folder.mkdir(parents=True)
    for index in range(count):
        (folder / f"t_phoenix_dust2_a_site_{index:012x}.pt").write_bytes(f"{name}{index}".encode())


def test_train_prints_each_patch_on_a_subset_of_both_surfaces_and_val_on_every_view(
    tmp_path: Path,
) -> None:
    for name, count in (("fni_train", 40), ("poster_train", 36), ("fni_val", 5), ("poster_val", 3)):
        _bank(tmp_path, name, count)

    entries = [_entry("a.png"), _entry("b.png")]
    train = plan_views("train", entries, tmp_path)
    val = plan_views("val", entries, tmp_path)
    per_patch = sum(len(planned) for planned in train.values()) / len(entries)

    assert per_patch == 2 * TRAIN_VIEWS_PER_PATCH
    assert {bank_of_view(path).name for path in train} == {"fni_train", "poster_train"}
    assert len(val) == 8 and all(len(planned) == 2 for planned in val.values())


def _record(suite: Suite, sample_id: str, **fields: object) -> SampleRecord:
    return SampleRecord.model_validate(
        {
            "sample_id": sample_id,
            "suite": suite,
            "label": 0,
            "kind": "benign",
            "image_path": "x.png",
            "background_id": "dust2:x",
            **fields,
        }
    )


def test_record_audit_flags_test_patches_unseen_families_and_wrong_banks_in_fit() -> None:
    train_view = (bank_named("fni_train").path / "a_dust2_a_site_000000000001.pt").as_posix()
    val_view = (bank_named("fni_val").path / "a_dust2_ramp_000000000002.pt").as_posix()
    records = [
        _record("train", "ok", texture_id="train:stripes:v:0", view_path=train_view),
        _record("train", "unseen", texture_id="train:camo:v:0"),
        _record("train", "leak", label=1, kind="patch", patch_key="t.png"),
        _record("train", "bank", view_path=val_view),
    ]

    codes = [v.code for v in record_violations("train", records, {"t.png": "test_fresh"})]

    assert sorted(codes) == [
        "fit_view_from_wrong_bank",
        "suite_patch_outside_split",
        "unseen_family_in_fit",
    ]


def test_view_audit_flags_shared_views_and_fresh_callouts_seen_in_train(tmp_path: Path) -> None:
    train_view = (bank_named("fni_train").path / "a_dust2_ramp_000000000001.pt").as_posix()
    fresh_view = (bank_named("fni_test").path / "a_dust2_ramp_000000000002.pt").as_posix()
    for path in (train_view, fresh_view):
        (tmp_path / path).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / path).write_bytes(b"same bytes")

    built = {
        "train": [_record("train", "t", view_path=train_view)],
        "dust2_fresh": [_record("dust2_fresh", "f", view_path=fresh_view)],
    }
    codes = {v.code for v in view_disjointness(built, tmp_path)}

    assert codes == {"fresh_test_callout_in_fit_train", "view_bytes_shared_fit_test"}
    built["dust2_fresh"] = [_record("dust2_fresh", "f", view_path=train_view)]
    shared = {v.code for v in view_disjointness(built, tmp_path, hash_files=False)}
    assert {"view_shared_fit_test", "view_id_shared_fit_test"} <= shared
