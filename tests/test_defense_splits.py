"""Tests for patch discovery and the lineage-grouped split manifest."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image

from yolo_patch_forge.dataset_gen.schema import DatasetSplit
from yolo_patch_forge.defense.lineage import PatchFeatures, sha256_file
from yolo_patch_forge.defense.sources import (
    BackgroundUse,
    PatchSource,
    discover_apricot,
    discover_recorded,
    discover_run_patches,
)
from yolo_patch_forge.defense.splits import (
    SplitManifest,
    build_split_manifest,
    is_holdout_family_path,
    load_manifest,
    write_manifest,
)


def _features(seed: int) -> PatchFeatures:
    rng = np.random.default_rng(seed)

    return PatchFeatures(phash=int(rng.integers(0, 2**62)), lf_colour=rng.normal(size=192))


def _patch(
    path: str,
    v1_split: DatasetSplit | None = None,
    init_parent: str | None = None,
    v1_patch_id: str | None = None,
) -> PatchSource:
    return PatchSource(
        path=path,
        sha256=f"sha-{path}",
        kind="patch",
        origin="patch_forge_v1" if v1_split else "runs",
        family="fni:person:3d_world",
        init_parent=init_parent,
        v1_split=v1_split,
        v1_patch_id=v1_patch_id,
    )


def _build(
    sources: list[PatchSource], backgrounds: list[BackgroundUse] | None = None
) -> SplitManifest:
    features = {source.path: _features(index) for index, source in enumerate(sources)}

    return build_split_manifest(sources, backgrounds or [], features)


def _split_of(manifest: SplitManifest, path: str) -> str:
    return next(entry.split for entry in manifest.entries if entry.path == path)


def test_holdout_family_paths_cover_dust2_hillclimb_dust2_world_suite_and_fpi() -> None:
    assert is_holdout_family_path("runs/hillclimb/dust2_round5/patch_raw.png")
    assert is_holdout_family_path("runs/suite_v4_dust2_fni/dust2_person_fni_3d_world/patch_raw.png")
    assert is_holdout_family_path("runs/fpi/poster_a/patch_raw.png")
    assert not is_holdout_family_path("runs/suite_v4_dust2_fni/dust2_person_fni_2d_eot/p.png")
    assert not is_holdout_family_path("runs/hillclimb/r2_lr014/r2_car/patch_raw.png")


def test_v1_train_patch_chained_to_a_dust2_run_moves_whole_lineage_to_family_holdout() -> None:
    sources = [
        _patch("datasets/v1/hero.png", v1_split="train"),
        _patch("runs/hillclimb/dust2_round1/patch_raw.png", init_parent="datasets/v1/hero.png"),
        _patch("datasets/v1/other.png", v1_split="train"),
    ]

    manifest = _build(sources)

    assert _split_of(manifest, "datasets/v1/hero.png") == "test_family_holdout"
    assert _split_of(manifest, "runs/hillclimb/dust2_round1/patch_raw.png") == "test_family_holdout"
    assert _split_of(manifest, "datasets/v1/other.png") == "train"


def test_v1_component_follows_its_majority_split_and_ties_go_to_the_more_held_out_split() -> None:
    sources = [
        _patch("a/train1.png", v1_split="train"),
        _patch("a/train2.png", v1_split="train", init_parent="a/train1.png"),
        _patch("a/test.png", v1_split="test", init_parent="a/train1.png"),
        _patch("b/val.png", v1_split="val"),
        _patch("b/test.png", v1_split="test", init_parent="b/val.png"),
    ]

    manifest = _build(sources)

    assert {_split_of(manifest, f"a/{name}.png") for name in ("train1", "train2", "test")} == {
        "train"
    }
    assert {_split_of(manifest, f"b/{name}.png") for name in ("val", "test")} == {"test_id"}


def test_renders_of_a_patch_that_changed_split_are_excluded_from_background_checks() -> None:
    sources = [
        _patch("datasets/v1/hero.png", v1_split="train", v1_patch_id="hero"),
        _patch("runs/fpi/poster/patch_raw.png", init_parent="datasets/v1/hero.png"),
    ]
    backgrounds = [
        BackgroundUse(source_id="coco:1", v1_split="train", v1_patch_id="hero"),
        BackgroundUse(source_id="coco:2", v1_split="train", v1_patch_id=None),
    ]

    manifest = _build(sources, backgrounds)

    by_id = {record.source_id: record for record in manifest.backgrounds}
    assert by_id["coco:1"].excluded
    assert by_id["coco:1"].split == "test_family_holdout"
    assert not by_id["coco:2"].excluded
    assert by_id["coco:2"].split == "train"


def test_manifest_json_is_identical_for_shuffled_inputs(tmp_path: Path) -> None:
    sources = [_patch(f"runs/p{index}/patch_raw.png") for index in range(8)]
    features = {source.path: _features(index) for index, source in enumerate(sources)}
    backgrounds = [
        BackgroundUse(source_id=f"coco:{i}", v1_split="val", v1_patch_id=None) for i in range(3)
    ]

    write_manifest(build_split_manifest(sources, backgrounds, features), tmp_path / "a.json")
    write_manifest(
        build_split_manifest(sources[::-1], backgrounds[::-1], features), tmp_path / "b.json"
    )

    assert (tmp_path / "a.json").read_bytes() == (tmp_path / "b.json").read_bytes()
    assert load_manifest(tmp_path / "a.json").entries[0].path == "runs/p0/patch_raw.png"


def _write_png(path: Path, value: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.full((8, 8, 3), value, dtype=np.uint8)).save(path)


def test_run_discovery_reads_family_from_config_and_init_chain_from_train_metrics(
    tmp_path: Path,
) -> None:
    runs = tmp_path / "runs"
    _write_png(runs / "parent/patch_raw.png", 10)
    (runs / "parent/train_config.json").write_text(
        json.dumps({"mode": "fpi", "target_class_id": 11, "backend": "2d_eot", "seed": 42})
    )
    _write_png(runs / "child/patch_raw.png", 20)
    _write_png(runs / "child/checkpoints/patch_raw.png", 30)
    metrics = {"config": {"target_class_id": 0, "init_patch_path": "runs/parent/patch_raw.png"}}
    (runs / "child/train_metrics.json").write_text(json.dumps(metrics))

    sources = {source.path: source for source in discover_run_patches(runs, tmp_path)}

    assert sorted(sources) == ["runs/child/patch_raw.png", "runs/parent/patch_raw.png"]
    assert sources["runs/parent/patch_raw.png"].family == "fpi:stop_sign:2d_eot"
    assert sources["runs/child/patch_raw.png"].family == "fni:person:dust2_gbuffer"
    assert sources["runs/child/patch_raw.png"].init_parent == sha256_file(
        runs / "parent/patch_raw.png"
    )


def test_apricot_photos_sharing_a_model_and_target_with_cal_dev_are_contaminated(
    tmp_path: Path,
) -> None:
    annotations = {
        "patches": [
            {"id": 0, "name": "frc1", "adv_target": 53, "adv_model": 0},
            {"id": 10, "name": "frs1", "adv_target": 53, "adv_model": 0},
            {"id": 1, "name": "frc2", "adv_target": 27, "adv_model": 0},
        ],
        "images": [{"id": i, "file_name": f"img{i}.jpg"} for i in range(3)],
        "annotations": [{"image_id": i, "patch_id": pid} for i, pid in enumerate((0, 10, 1))],
    }
    ann_path = tmp_path / "APRICOTv1.0/Annotations/apricot_annotations_test.json"
    ann_path.parent.mkdir(parents=True)
    ann_path.write_text(json.dumps(annotations))
    for index in range(3):
        _write_png(tmp_path / f"APRICOTv1.0/Images/test/img{index}.jpg", index)

    photos = {Path(s.path).name: s for s in discover_apricot(tmp_path, cal_patch_ids=(10,))}

    assert photos["img0.jpg"].contaminated_reused
    assert "yolo_patch_lens_cal_dev_sibling" in photos["img0.jpg"].tags
    assert "yolo_patch_lens_cal_dev" in photos["img1.jpg"].tags
    assert not photos["img2.jpg"].contaminated_reused
    assert photos["img0.jpg"].fixed_lineage == photos["img1.jpg"].fixed_lineage


def test_recorded_frames_are_external_and_flagged_contaminated_reused(tmp_path: Path) -> None:
    session = tmp_path / "s1"
    _write_png(session / "frames/frame_0001.png", 5)
    manifest = {
        "session_id": "s1",
        "label": "patch",
        "patch_name": "car_fni",
        "frames": [{"relpath": "frames/frame_0001.png"}],
    }
    (session / "manifest.json").write_text(json.dumps(manifest))

    frames = discover_recorded(tmp_path)
    split_manifest = build_split_manifest(frames, [], {})

    assert [frame.contaminated_reused for frame in frames] == [True]
    assert "depicts_patch:car_fni" in frames[0].tags
    assert split_manifest.entries[0].split == "external"
    assert split_manifest.entries[0].lineage_id == "recorded:s1"
