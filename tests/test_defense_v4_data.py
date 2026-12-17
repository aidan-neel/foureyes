"""CPU checks for defense v4 patch grid, hard benign prints, stress datasets, and audit."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image
from torch import nn

from yolo_patch_forge.defense import v4_data as D
from yolo_patch_forge.defense.detectors.segnet_v3 import (
    ScoreRule,
    V3DetectorEngine,
    V3InferenceConfig,
)
from yolo_patch_forge.defense.lineage import sha256_file
from yolo_patch_forge.defense.textures_unseen import UNSEEN_FAMILIES
from yolo_patch_forge.defense.v4_patchgen import (
    ALL_DETECTORS,
    PATCH_SPECS,
    SEEN_DETECTORS,
    SPLIT_QUOTAS,
    UNSEEN_DETECTORS,
    build_patch_specs,
    lineage_id_for,
)
from yolo_patch_forge.defense.v4_textures import HARD_BENIGN_FAMILIES, sample_v4_benign_texture

REPO = Path(__file__).resolve().parents[1]
MANIFEST = REPO / "runs/defense_v3/split_manifest.json"
COCO = Path("/home/aneel/datasets/coco_val2017_clean")


def test_patch_grid_quotas_split_isolation_and_determinism() -> None:
    specs = build_patch_specs()
    assert len(specs) == 210 and tuple(specs) == PATCH_SPECS
    assert specs == build_patch_specs()
    assert specs != build_patch_specs(4001)
    assert len({spec["name"] for spec in specs}) == 210
    assert len({spec["seed"] for spec in specs}) == 210

    for split in ("train", "val", "val_confirm"):
        split_specs = [spec for spec in specs if spec["split"] == split]
        assert len(split_specs) == sum(SPLIT_QUOTAS[split].values())
        for detector, count in SPLIT_QUOTAS[split].items():
            assert sum(spec["detector"] == detector for spec in split_specs) == count
    train = [spec for spec in specs if spec["split"] == "train"]
    assert len(train) == 150
    assert {spec["detector"] for spec in train} == set(SEEN_DETECTORS)
    assert not {spec["detector"] for spec in train} & set(UNSEEN_DETECTORS)
    val = [spec for spec in specs if spec["split"] == "val"]
    assert sum(spec["detector"] in UNSEEN_DETECTORS for spec in val) == 6
    confirm = [spec for spec in specs if spec["split"] == "val_confirm"]
    assert sum(spec["detector"] in UNSEEN_DETECTORS for spec in confirm) == 4

    embeddings = [lineage_id_for(spec["split"], spec["name"]) for spec in specs]
    assert all(item.startswith("v4_") for item in embeddings)
    assert len(set(embeddings)) == 210
    allowed_targets = {
        "person",
        "bicycle",
        "car",
        "motorcycle",
        "bus",
        "truck",
        "traffic_light",
        "stop_sign",
        "dog",
        "backpack",
        "bottle",
        "chair",
    }
    assert {spec["target"] for spec in specs} <= allowed_targets
    assert {spec["style"] for spec in specs} == {"full", "coarse", "smooth", "photo_init"}
    assert {spec["shape"] for spec in specs} == {"square", "circle"}
    assert {spec["detector"] for spec in specs} == set(ALL_DETECTORS)
    for spec in specs:
        assert 0.005 <= spec["tv_weight"] <= 1.0
        if spec["objective"] == "multi":
            assert spec["target_2"] and spec["target_2"] != spec["target"]
        else:
            assert spec["target_2"] is None
        if spec["style"] == "coarse":
            assert spec["style_params"]["cell_size"] in {8, 16, 32, 64}
            assert spec["style_params"]["interp"] in {"bilinear", "nearest"}
        if spec["style"] == "smooth":
            assert 1.5 <= spec["style_params"]["sigma"] <= 4.0
    objectives = [spec["objective"] for spec in specs]
    for name, expected in (("fpi", 0.45), ("fni", 0.35), ("multi", 0.20)):
        assert objectives.count(name) / len(objectives) == pytest.approx(expected, abs=0.08)
    shapes = [spec["shape"] == "square" for spec in specs]
    assert float(np.mean(shapes)) == pytest.approx(0.65, abs=0.12)


def test_dry_run_cli_isolates_split_backgrounds(tmp_path: Path) -> None:
    out = tmp_path / "patches"
    cmd = [
        sys.executable,
        str(REPO / "scripts/defense_v4_gen_patches.py"),
        "--root",
        str(REPO),
        "--out-dir",
        str(out),
        "--device",
        "cpu",
        "--dry-run",
        "--steps",
        "2",
        "--batch-size",
        "2",
        "--splits",
        "val",
        "--detectors",
        "retinanet",
        "--limit",
        "1",
    ]
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": ""}
    result = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=120, check=False)
    assert result.returncode == 0, result.stderr
    folders = [p.parent for p in out.glob("*/patch_raw.png")]
    assert len(folders) == 1
    folder = folders[0]
    meta = json.loads((folder / "meta.json").read_text())
    assert (folder / "patch_raw.png").is_file()
    with Image.open(folder / "patch_raw.png") as opened:
        assert opened.size == (256, 256)
    assert meta["split"] == "val" and meta["detector"] == "retinanet"
    for field in (
        "style",
        "objective",
        "target",
        "tv_weight",
        "shape",
        "seed",
        "patch_sha256",
        "lineage_id",
        "score_init",
        "score_final",
        "score_delta",
    ):
        assert field in meta
    assert meta["lineage_id"].startswith("v4_")
    assert meta["lineage_id"] == lineage_id_for("val", meta["name"])
    assert meta["patch_sha256"] == sha256_file(folder / "patch_raw.png")
    assert meta["score_delta"] == pytest.approx(meta["score_final"] - meta["score_init"], abs=1e-6)
    manifest = json.loads(MANIFEST.read_text())
    allowed = set(manifest["val_dev_backgrounds"])
    forbidden = set(manifest["partition"]["train_backgrounds"])
    forbidden |= set(manifest["val_confirm_backgrounds"])
    forbidden |= set(manifest["partition"]["reserved_test"])
    forbidden |= set(manifest["partition"]["test_texture_photos"])
    assert meta["background_ids"] and set(meta["background_ids"]) <= allowed
    assert not set(meta["background_ids"]) & forbidden

    before = meta["patch_sha256"]
    again = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=120, check=False)
    assert again.returncode == 0, again.stderr
    assert meta["name"] not in again.stdout
    assert json.loads((folder / "meta.json").read_text())["patch_sha256"] == before
    assert len([p for p in out.glob("*/patch_raw.png")]) == 2


def test_hard_benign_generators_render_valid_isolated_prints(tmp_path: Path) -> None:
    photos = []
    for index in range(3):
        path = tmp_path / f"photo_{index}.png"
        rng = np.random.default_rng(100 + index)
        px = rng.integers(0, 256, (96, 128, 3), dtype=np.uint8)
        Image.fromarray(px).save(path)
        photos.append(path)
    assert not set(HARD_BENIGN_FAMILIES) & set(UNSEEN_FAMILIES)
    for family in HARD_BENIGN_FAMILIES:
        first = sample_v4_benign_texture(np.random.default_rng(7), photos, family)
        again = sample_v4_benign_texture(np.random.default_rng(7), photos, family)
        other = sample_v4_benign_texture(np.random.default_rng(8), photos, family)
        assert first.shape == (256, 256, 3) and first.dtype == np.float32
        assert np.isfinite(first).all()
        assert float(first.min()) >= 0.0 and float(first.max()) <= 1.0
        assert float(first.std()) > 0.02
        assert np.array_equal(first, again)
        assert not np.array_equal(first, other)
        assert D.sample_v4_benign_texture is sample_v4_benign_texture
    for family in UNSEEN_FAMILIES:
        with pytest.raises(ValueError, match="test-only unseen family"):
            sample_v4_benign_texture(np.random.default_rng(1), photos, family)


def _write_patch(root: Path, split: str, detector: str, index: int, style: str = "full") -> None:
    name = f"v4_{split}_{detector}_{index}"
    folder = root / "runs/defense_v4/patches" / name
    folder.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(1000 + index + len(split) * 13 + len(detector) * 7)
    image = rng.integers(0, 256, (256, 256, 3), dtype=np.uint8)
    Image.fromarray(image).save(folder / "patch_raw.png")
    meta = {
        "name": name,
        "split": split,
        "detector": detector,
        "objective": "fpi" if index % 2 else "fni",
        "target": "person",
        "target_2": None,
        "style": style,
        "style_params": {},
        "tv_weight": 0.02,
        "shape": "square",
        "seed": 5000 + index,
        "target_class_id": 1,
        "lineage_id": f"v4_{split}_{detector}_{index}",
        "patch_sha256": sha256_file(folder / "patch_raw.png"),
    }
    (folder / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")


def _make_smoke_patches(root: Path) -> Path:
    patches = root / "runs/defense_v4/patches"
    for split in ("train", "val", "val_confirm"):
        for index, detector in enumerate(SEEN_DETECTORS):
            style = "smooth" if detector == "retinanet" else "full"
            _write_patch(root, split, detector, index, style=style)
        if split != "train":
            for offset, detector in enumerate(UNSEEN_DETECTORS):
                _write_patch(root, split, detector, 10 + offset, style="full")
    return patches


class _ChannelModel(nn.Module):
    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return images[:, 0:1]


def test_smoke_build_audit_and_eval_stress(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    patches = _make_smoke_patches(tmp_path)
    cache = tmp_path / "runs/defense_v4/cache"
    assert (
        D.build_v4_train(tmp_path, cache, MANIFEST, COCO, n_pos=5, n_neg=5, patches_dir=patches)
        == 10
    )
    assert (
        D.build_val_physical_stress(
            tmp_path, cache, MANIFEST, COCO, n_pos=1, n_neg=1, patches_dir=patches
        )
        == 10
    )
    assert (
        D.build_val_confirm_physical(
            tmp_path, cache, MANIFEST, COCO, n_pos=5, n_neg=5, patches_dir=patches
        )
        == 10
    )

    manifest = json.loads(MANIFEST.read_text())
    allowed = {
        "v4_train": set(manifest["partition"]["train_backgrounds"]),
        "val_physical_stress": set(manifest["val_dev_backgrounds"]),
        "val_confirm_physical": set(manifest["val_confirm_backgrounds"]),
    }
    backgrounds = {}
    for suite_name in allowed:
        folder, rows = D.read_v4_suite(suite_name, cache)
        assert len(rows) == 10
        backgrounds[suite_name] = {record.background_id for record, _ in rows}
        assert backgrounds[suite_name] <= {f"coco:{iid}" for iid in allowed[suite_name]}
        for record, raw in rows:
            assert record.kind == ("patch" if record.label else "benign")
            if record.label:
                assert record.visible_pixels >= 64
                assert record.lineage_id and record.lineage_id.startswith("v4_")
            with Image.open(folder / record.image_path) as opened:
                assert opened.size == (640, 640)
            if suite_name == "v4_train":
                assert raw["source_tag"].startswith("v4_train:")
            else:
                cell = raw["source_tag"].removeprefix("stress:")
                assert cell in D.STRESS_CELLS and record.view_id == cell
        if suite_name != "v4_train":
            cells = {record.view_id for record, _ in rows}
            assert cells == set(D.STRESS_CELLS)
    assert not backgrounds["v4_train"] & backgrounds["val_physical_stress"]
    assert not backgrounds["v4_train"] & backgrounds["val_confirm_physical"]
    assert not backgrounds["val_physical_stress"] & backgrounds["val_confirm_physical"]

    train_rows = D.read_v4_suite("v4_train", cache)[1]
    train_tags = [str(raw["source_tag"]) for _, raw in train_rows]
    for detector in SEEN_DETECTORS:
        assert train_tags.count(f"v4_train:{detector}") == 1
    for unseen in UNSEEN_DETECTORS:
        assert f"v4_train:{unseen}" not in train_tags
    for family in HARD_BENIGN_FAMILIES:
        assert train_tags.count(f"v4_train:benign_{family}") == 1
    assert D.audit_v4_cache(cache, MANIFEST) == []

    engine = V3DetectorEngine(
        V3InferenceConfig(score_rule=ScoreRule(kind="topk", topk=1)),
        "cpu",
        models=[_ChannelModel()],
    )
    result = D.eval_physical_stress(engine, "val_physical_stress", cache)
    assert set(result["cells"]) == set(D.STRESS_CELLS)
    assert result["worst_cell"] in D.STRESS_CELLS
    assert result["worst_cell_tpr_at_5"] == min(row["tpr_at_5"] for row in result["cells"].values())
    table = capsys.readouterr().out
    assert "AUROC" in table and "TPR@5%" in table and "worst-cell TPR@5%" in table

    bad_cache = tmp_path / "bad_cache"
    shutil.copytree(cache, bad_cache)
    train_path = bad_cache / "v4_train/index.jsonl"
    train_rows = [json.loads(line) for line in train_path.read_text().splitlines() if line.strip()]
    val_path = bad_cache / "val_physical_stress/index.jsonl"
    val_rows = [json.loads(line) for line in val_path.read_text().splitlines() if line.strip()]
    train_patch = next(row for row in train_rows if row["kind"] == "patch")
    train_benign = next(row for row in train_rows if row["kind"] == "benign")
    val_patch = next(row for row in val_rows if row["kind"] == "patch")
    leaked = dict(train_patch)
    leaked["sample_id"] = "leaked_train_unseen"
    leaked["background_id"] = f"coco:{manifest['partition']['reserved_test'][0]}"
    leaked["source_tag"] = "v4_train:ssdlite_mnv3"
    leaked["lineage_id"] = val_patch["lineage_id"]
    leaked["patch_key"] = val_patch["patch_key"]
    leaked_bg = dict(train_benign)
    leaked_bg["sample_id"] = "leaked_train_val_bg"
    leaked_bg["background_id"] = val_patch["background_id"]
    leaked_bg["texture_id"] = "v4_train:blur_photo:leak"
    leaked_bg["source_tag"] = "v4_train:benign_blur_photo"
    train_rows.extend([leaked, leaked_bg])
    train_path.write_text("\n".join(json.dumps(row) for row in train_rows) + "\n")
    codes = {violation.code for violation in D.audit_v4_cache(bad_cache, MANIFEST)}
    for expected in (
        "v4_background_split_leak",
        "v4_reserved_background_leak",
        "v4_background_overlap",
        "v4_unseen_detector_in_train",
        "v4_lineage_overlap",
        "v4_patch_overlap",
    ):
        assert expected in codes
