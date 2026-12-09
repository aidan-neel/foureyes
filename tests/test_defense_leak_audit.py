"""Tests for the leak audit: planted leaks must be caught and a clean split must pass."""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from yolo_patch_forge.cli import main
from yolo_patch_forge.dataset_gen.schema import DatasetSplit, PatchRecord, RenderedSampleRecord
from yolo_patch_forge.defense.leak_audit import (
    FROZEN_OPERATING_POINTS,
    audit_manifest,
    background_overlaps,
    external_reuse,
    frozen_operating_point_leaks,
    holdout_family_in_fit,
    lineage_crossings,
    manifest_features,
    near_duplicates,
)
from yolo_patch_forge.defense.lineage import sha256_file
from yolo_patch_forge.defense.sources import SourceKind
from yolo_patch_forge.defense.splits import (
    BackgroundRecord,
    ManifestEntry,
    Split,
    SplitManifest,
)


def _write_patch(path: Path, seed: int, noise_std: float = 0.0) -> Path:
    rng = np.random.default_rng(seed)
    blocks = rng.uniform(0.0, 255.0, (16, 16, 3)).repeat(16, axis=0).repeat(16, axis=1)
    noisy = blocks + np.random.default_rng(seed + 1000).normal(0.0, noise_std, blocks.shape)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.clip(noisy, 0, 255).astype(np.uint8)).save(path)

    return path


def _entry(
    root: Path, path: str, split: Split, lineage: str, kind: SourceKind = "patch"
) -> ManifestEntry:
    return ManifestEntry(
        path=path,
        sha256=sha256_file(root / path),
        kind=kind,
        origin="runs",
        lineage_id=lineage,
        family="fni:person:3d_world",
        init_mode=None,
        init_seed=None,
        split=split,
    )


def _manifest(
    entries: list[ManifestEntry], backgrounds: list[BackgroundRecord] | None = None
) -> SplitManifest:
    return SplitManifest(entries=entries, backgrounds=backgrounds or [], lineage_edges=[])


def test_byte_copy_and_noisy_near_duplicate_across_fit_and_test_are_caught(tmp_path: Path) -> None:
    _write_patch(tmp_path / "a.png", seed=1)
    shutil.copyfile(tmp_path / "a.png", tmp_path / "a_copy.png")
    _write_patch(tmp_path / "b.png", seed=2)
    _write_patch(tmp_path / "b_noisy.png", seed=2, noise_std=6.0)
    _write_patch(tmp_path / "c.png", seed=3)
    manifest = _manifest(
        [
            _entry(tmp_path, "a.png", "train", "l1"),
            _entry(tmp_path, "a_copy.png", "test_id", "l2"),
            _entry(tmp_path, "b.png", "val", "l3"),
            _entry(tmp_path, "b_noisy.png", "test_family_holdout", "l4"),
            _entry(tmp_path, "c.png", "test_id", "l5"),
        ]
    )

    violations = near_duplicates(manifest, manifest_features(manifest, tmp_path))

    details = sorted(violation.detail for violation in violations)
    assert len(details) == 2
    assert "a.png (train) ~ a_copy.png (test_id): byte_identical" in details[0]
    assert "b.png (val) ~ b_noisy.png (test_family_holdout): phash_hamming=" in details[1]


def test_init_chain_split_across_train_and_test_is_a_lineage_crossing(tmp_path: Path) -> None:
    _write_patch(tmp_path / "parent.png", seed=1)
    _write_patch(tmp_path / "child.png", seed=2)
    manifest = _manifest(
        [
            _entry(tmp_path, "parent.png", "train", "lin_chain"),
            _entry(tmp_path, "child.png", "test_id", "lin_chain"),
        ]
    )

    violations = lineage_crossings(manifest)

    assert [violation.code for violation in violations] == ["lineage_crosses_splits"]
    assert "lin_chain spans splits ['test_id', 'train']" in violations[0].detail


def test_background_shared_by_train_and_test_renders_is_caught_unless_excluded() -> None:
    backgrounds = [
        BackgroundRecord(source_id="coco:7", split="train"),
        BackgroundRecord(source_id="coco:7", split="test_id"),
        BackgroundRecord(source_id="coco:8", split="train"),
        BackgroundRecord(source_id="coco:8", split="test_id", excluded=True),
    ]

    violations = background_overlaps(_manifest([], backgrounds))

    assert [violation.detail for violation in violations] == [
        "background coco:7 is used in splits ['test_id', 'train']"
    ]


def test_external_photo_reused_in_train_by_sha_or_as_background_is_caught(tmp_path: Path) -> None:
    _write_patch(tmp_path / "ext/frame.png", seed=1)
    shutil.copyfile(tmp_path / "ext/frame.png", tmp_path / "train_copy.png")
    manifest = _manifest(
        [
            _entry(tmp_path, "ext/frame.png", "external", "recorded:s1", kind="photo"),
            _entry(tmp_path, "train_copy.png", "train", "l1"),
        ],
        [BackgroundRecord(source_id="recorded:s1/frame_0001", split="val")],
    )

    codes = [violation.code for violation in external_reuse(manifest)]

    assert codes == ["external_in_fit_split", "external_background_in_fit_split"]


def test_dust2_and_fpi_poster_patches_in_train_or_val_are_caught(tmp_path: Path) -> None:
    for name in ("hillclimb/dust2_round1", "fpi/poster", "suite_final/car"):
        _write_patch(tmp_path / f"runs/{name}/patch_raw.png", seed=len(name))
    manifest = _manifest(
        [
            _entry(tmp_path, "runs/hillclimb/dust2_round1/patch_raw.png", "train", "l1"),
            _entry(tmp_path, "runs/fpi/poster/patch_raw.png", "val", "l2"),
            _entry(tmp_path, "runs/suite_final/car/patch_raw.png", "train", "l3"),
        ]
    )

    violations = holdout_family_in_fit(manifest)

    assert len(violations) == 2
    assert all(violation.code == "holdout_family_in_fit_split" for violation in violations)


def test_operating_points_edited_after_a_test_report_or_with_changed_checkpoint_are_caught(
    tmp_path: Path,
) -> None:
    checkpoint = tmp_path / "detector.pt"
    checkpoint.write_bytes(b"weights-v1")
    frozen = tmp_path / FROZEN_OPERATING_POINTS
    frozen.write_text(json.dumps({"checkpoints": {"detector.pt": sha256_file(checkpoint)}}))
    report = tmp_path / "test_report_apricot.json"
    report.write_text("{}")
    os.utime(frozen, (1_000, 1_000))
    os.utime(report, (2_000, 2_000))

    assert frozen_operating_point_leaks(tmp_path, tmp_path) == []

    os.utime(frozen, (3_000, 3_000))
    checkpoint.write_bytes(b"weights-v2-retuned")

    codes = [violation.code for violation in frozen_operating_point_leaks(tmp_path, tmp_path)]
    assert codes == ["operating_points_after_test", "checkpoint_sha_mismatch"]


def test_patch_changed_after_manifest_build_is_caught(tmp_path: Path) -> None:
    _write_patch(tmp_path / "a.png", seed=1)
    manifest = _manifest([_entry(tmp_path, "a.png", "train", "l1")])
    _write_patch(tmp_path / "a.png", seed=2)

    codes = [violation.code for violation in audit_manifest(manifest, tmp_path, tmp_path)]

    assert codes == ["patch_changed"]


def _v1_record(patch_id: str, split: DatasetSplit, seed: int) -> PatchRecord:
    return PatchRecord(
        patch_id=patch_id,
        split=split,
        mode="fni",
        target_class_name="person",
        target_class_id=0,
        backend="2d_eot",
        param_style="raw",
        tv_regime="balanced",
        surface_type="rigid_board",
        surrogate_models=["yolo11n.pt"],
        init_mode="gray",
        seed=seed,
        steps=10,
        raw_path=f"patches/raw/{patch_id}.png",
        print_path=f"patches/print/{patch_id}.png",
        tv_loss=0.1,
        nps_loss=0.1,
        final_attack_loss=0.1,
    )


def _v1_scene(patch_id: str | None, split: DatasetSplit, background: str) -> RenderedSampleRecord:
    return RenderedSampleRecord(
        sample_id=f"{patch_id or 'clean'}_{background}",
        split=split,
        is_adversarial=patch_id is not None,
        label="adversarial_patch" if patch_id else "clean_scene",
        patch_id=patch_id,
        attack_mode="fni" if patch_id else None,
        target_class_name="person" if patch_id else None,
        source_scene_id=background,
        world_scene="composite_world",
        surface_type=None,
        lighting="outdoor",
        distance_m=3.0,
        azimuth_deg=0.0,
        elevation_deg=0.0,
        image_path="images/x.png",
        clean_path=None,
        mask_path=None,
        patch_box_xyxy=None,
        patch_area_frac=0.0,
        clean_target_dets=0,
        patched_target_dets=0,
        attack_succeeded=None,
    )


def _write_repo(root: Path, plant_leaks: bool) -> None:
    v1 = root / "datasets/v1"
    records = [_v1_record("tr_a", "train", 1), _v1_record("va_b", "val", 2)]
    records += [_v1_record("te_c", "test", 3), _v1_record("te_d", "test", 4)]
    for record in records:
        _write_patch(v1 / record.raw_path, seed=record.seed)

    scenes = [_v1_scene("tr_a", "train", "coco:1"), _v1_scene("te_c", "test", "coco:2")]
    scenes.append(_v1_scene(None, "test", "coco:1" if plant_leaks else "coco:3"))
    if plant_leaks:
        shutil.copyfile(v1 / "patches/raw/tr_a.png", v1 / "patches/raw/te_c.png")
        _write_patch(v1 / "patches/raw/te_d.png", seed=2, noise_std=6.0)

    (v1 / "patches.jsonl").write_text("".join(r.model_dump_json() + "\n" for r in records))
    for split in ("train", "val", "test"):
        rows = [scene.model_dump_json() + "\n" for scene in scenes if scene.split == split]
        (v1 / f"scenes_{split}.jsonl").write_text("".join(rows))

    run = root / "runs/suite_final/car_fni"
    _write_patch(run / "patch_raw.png", seed=9)
    config = {"mode": "fni", "target_class_id": 2, "backend": "3d_world", "seed": 5}
    (run / "train_config.json").write_text(json.dumps(config))


def _cli(root: Path, *args: str) -> int:
    common = ["--root", str(root), "--pin-manifest", "none"]
    if args[0] == "audit":
        common += ["--cache-dir", str(root / "cache")]
    if args[0] == "split":
        common += ["--runs-dir", str(root / "runs"), "--v1-dataset", "datasets/v1"]
        common += ["--apricot-dir", str(root / "none"), "--recorded-dir", str(root / "none")]

    return main(["defense", *args, *common])


def test_clean_fixture_passes_the_cli_audit_in_both_views(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _write_repo(tmp_path, plant_leaks=False)
    manifest = tmp_path / "runs/defense/split_manifest.json"

    assert _cli(tmp_path, "split", "--out", str(manifest)) == 0
    assert _cli(tmp_path, "audit", "--manifest", str(manifest)) == 0
    assert _cli(tmp_path, "audit", "--manifest", str(manifest), "--view", "v1") == 0
    assert "Leak audit (v1 view): clean" in capsys.readouterr().out


def test_cli_v1_audit_exits_nonzero_and_prints_each_planted_leak_on_one_line(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _write_repo(tmp_path, plant_leaks=True)
    manifest = tmp_path / "runs/defense/split_manifest.json"
    _cli(tmp_path, "split", "--out", str(manifest))
    capsys.readouterr()

    grouped_exit = _cli(tmp_path, "audit", "--manifest", str(manifest))
    v1_exit = _cli(tmp_path, "audit", "--manifest", str(manifest), "--view", "v1")

    lines = capsys.readouterr().out.splitlines()
    leaks = [line for line in lines if line.startswith("[")]
    assert grouped_exit == 0
    assert v1_exit == 1
    assert sum(line.startswith("[lineage_crosses_splits]") for line in leaks) == 2
    assert any("tr_a.png (train) ~ " in line and "te_c.png (test_id)" in line for line in leaks)
    assert any("va_b.png (val) ~ " in line and "te_d.png (test_id)" in line for line in leaks)
    assert any(line.startswith("[background_overlap] background coco:1") for line in leaks)
    assert all(" -> fix: " in line for line in leaks)
