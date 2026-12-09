"""Tests for the v2 manifest rules: pinned splits, fresh attacks, and their audit checks."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from yolo_patch_forge.dataset_gen.schema import DatasetSplit
from yolo_patch_forge.defense.leak_audit_v2 import fresh_split_loosened, pinned_split_changes
from yolo_patch_forge.defense.lineage import PatchFeatures
from yolo_patch_forge.defense.sources import PatchSource, discover_run_patches
from yolo_patch_forge.defense.splits import (
    Split,
    SplitManifest,
    build_split_manifest,
    target_class_id,
)


def _features(seed: int) -> PatchFeatures:
    rng = np.random.default_rng(seed)

    return PatchFeatures(phash=int(rng.integers(0, 2**62)), lf_colour=rng.normal(size=192))


def _fresh(path: str, split: DatasetSplit, init_parent: str | None = None) -> PatchSource:
    return PatchSource(
        path=path,
        sha256=f"sha-{path}",
        kind="patch",
        origin="defense_fresh",
        family="fni:person:dust2_gbuffer",
        init_parent=init_parent,
        intended_split=split,
    )


def _old(path: str, init_parent: str | None = None) -> PatchSource:
    return PatchSource(
        path=path,
        sha256=f"sha-{path}",
        kind="patch",
        origin="runs",
        family="fni:person:dust2_gbuffer",
        init_parent=init_parent,
    )


def _build(sources: list[PatchSource], pinned: dict[str, Split] | None = None) -> SplitManifest:
    features = {source.path: _features(index) for index, source in enumerate(sources)}

    return build_split_manifest(sources, [], features, pinned)


def _split(manifest: SplitManifest, path: str) -> str:
    return next(entry.split for entry in manifest.entries if entry.path == path)


def test_fresh_only_lineage_takes_its_intended_split_and_test_maps_to_test_fresh() -> None:
    manifest = _build(
        [_fresh("f/a.png", "train"), _fresh("f/b.png", "val"), _fresh("f/c.png", "test")]
    )

    assert _split(manifest, "f/a.png") == "train"
    assert _split(manifest, "f/b.png") == "val"
    assert _split(manifest, "f/c.png") == "test_fresh"


def test_mixed_intended_fresh_lineage_goes_to_the_most_restrictive_split() -> None:
    sources = [_fresh("f/a.png", "train"), _fresh("f/b.png", "test", init_parent="f/a.png")]

    manifest = _build(sources)

    assert {_split(manifest, "f/a.png"), _split(manifest, "f/b.png")} == {"test_fresh"}


def test_fresh_patch_joining_a_pinned_holdout_lineage_stays_out_of_fit() -> None:
    old = "runs/hillclimb/dust2_round1/patch_raw.png"
    sources = [_old(old), _fresh("f/a.png", "train", init_parent=old)]

    manifest = _build(sources, pinned={old: "test_family_holdout"})

    assert _split(manifest, "f/a.png") == "test_family_holdout"
    assert _split(manifest, old) == "test_family_holdout"


def test_pinned_split_wins_even_when_hash_rules_would_move_the_patch() -> None:
    manifest = _build([_old("runs/x/patch_raw.png")], pinned={"runs/x/patch_raw.png": "val"})

    assert _split(manifest, "runs/x/patch_raw.png") == "val"


def test_a_fresh_patch_bridging_two_pinned_splits_is_refused() -> None:
    sources = [
        _old("runs/a/patch_raw.png"),
        _old("runs/b/patch_raw.png"),
        _fresh("f/x.png", "train", init_parent="runs/a/patch_raw.png"),
    ]
    features = {source.path: _features(index) for index, source in enumerate(sources)}
    features["f/x.png"] = features["runs/b/patch_raw.png"]
    pinned: dict[str, Split] = {"runs/a/patch_raw.png": "train", "runs/b/patch_raw.png": "val"}

    with pytest.raises(ValueError, match="joins earlier lineages"):
        build_split_manifest(sources, [], features, pinned)


def test_a_pinned_patch_that_vanished_fails_the_build() -> None:
    with pytest.raises(ValueError, match="left their pinned split"):
        _build([_old("runs/a/patch_raw.png")], pinned={"runs/gone/patch_raw.png": "train"})


def test_audit_flags_pinned_split_changes_and_loosened_fresh_splits() -> None:
    manifest = _build([_fresh("f/a.png", "test"), _old("runs/a/patch_raw.png")])
    loosened = manifest.model_copy(
        update={
            "entries": [
                e.model_copy(update={"split": "train"}) if e.path == "f/a.png" else e
                for e in manifest.entries
            ]
        }
    )

    assert not fresh_split_loosened(manifest)
    assert [v.code for v in fresh_split_loosened(loosened)] == ["fresh_split_loosened"]
    moved = pinned_split_changes(manifest, {"runs/a/patch_raw.png": "val"})
    assert [v.code for v in moved] == ["pinned_split_changed"]


def test_fresh_run_discovery_reads_split_and_target_from_fresh_attack_json(tmp_path: Path) -> None:
    run = tmp_path / "runs/defense_attacks/fresh_003_fpi_tv"
    run.mkdir(parents=True)
    Image.fromarray(np.full((8, 8, 3), 7, dtype=np.uint8)).save(run / "patch_raw.png")
    config = {"objective": "fpi", "target_class_id": 62, "init_mode": "uniform", "seed": 5051}
    (run / "train_metrics.json").write_text(json.dumps({"config": config}))
    spec = {
        "name": run.name,
        "split": "test",
        "objective": "fpi",
        "target": "tv",
        "target_class_id": 62,
        "init_mode": "uniform",
        "seed": 5051,
    }
    (run / "fresh_attack.json").write_text(json.dumps(spec))

    [source] = discover_run_patches(tmp_path / "runs", tmp_path)
    manifest = build_split_manifest([source], [], {source.path: _features(0)})

    assert source.origin == "defense_fresh"
    assert source.intended_split == "test"
    assert source.family == "fpi:tv:dust2_gbuffer"
    assert manifest.entries[0].split == "test_fresh"
    assert target_class_id(manifest.entries[0]) == 62
