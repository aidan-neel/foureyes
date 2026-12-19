"""CPU checks for the v7 exact FPN collapse, crushed-positive filter and ablation CLI."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from typing import Literal

import numpy as np
import pytest
import torch

from yolo_patch_forge.defense import v3_train
from yolo_patch_forge.defense.detectors.segnet_v3 import (
    _FPN,
    PatchSegNetV3,
    V3DetectorEngine,
    V3InferenceConfig,
)
from yolo_patch_forge.defense.detectors.v7_fpn_collapse import CollapsedFPN, collapse_fpn_eval
from yolo_patch_forge.defense.v3_schema import V3LoadedSample, V3SampleRecord
from yolo_patch_forge.defense.v3_train import V3TrainConfig, V3TrainSet

ROOT = Path(__file__).resolve().parents[1]


def _model(arch: str, forensics: bool) -> PatchSegNetV3:
    torch.manual_seed(0)
    return PatchSegNetV3(arch, pretrained_backbone=False, use_forensics=forensics).eval()  # type: ignore[arg-type]


@pytest.mark.parametrize("arch", ["convnext_tiny_fpn", "convnext_small_fpn", "swinv2_t_fpn"])
@pytest.mark.parametrize("forensics", [False, True])
def test_collapse_fpn_eval_is_exact_and_replaces_fpn(arch: str, forensics: bool) -> None:
    model = _model(arch, forensics)
    collapsed = collapse_fpn_eval(model)
    images = torch.rand(2, 3, 64, 96)
    with torch.no_grad():
        diff = (model(images) - collapsed(images)).abs().max().item()

    assert diff < 1e-4
    assert isinstance(model.net, _FPN), "the source model must stay untouched"
    assert isinstance(collapsed.net, CollapsedFPN)
    assert not any(isinstance(m, _FPN) for m in collapsed.modules())
    assert not collapsed.training
    assert len(collapsed.net.level_heads) == 4


def test_swinv2_collapsed_fp16_finite_at_padded_resolution() -> None:
    model = _model("swinv2_t_fpn", False)
    collapsed = collapse_fpn_eval(model)
    # 288 -> 9x9 last stage (not divisible by 8x8 SwinV2 window, matching 576/640 padding behavior).
    x32 = torch.rand(1, 3, 288, 288)
    with torch.no_grad():
        assert (model(x32) - collapsed(x32)).abs().max().item() < 1e-4
        half = collapsed.half().eval()
        for tensor in (
            torch.zeros(1, 3, 288, 288, dtype=torch.float16),
            torch.full((1, 3, 288, 288), 114.0 / 255.0, dtype=torch.float16),
            x32.half(),
        ):
            assert torch.isfinite(half(tensor)).all()


def test_collapse_fpn_eval_returns_plain_copy_without_fpn() -> None:
    model = PatchSegNetV3("resnet18_tinyfpn", pretrained_backbone=False).train()
    copied = collapse_fpn_eval(model)
    images = torch.rand(1, 3, 64, 64)

    assert copied is not model
    assert model.training and not copied.training
    with torch.no_grad():
        assert torch.equal(model.eval()(images), copied(images))


def test_engine_collapse_fpn_matches_uncollapsed() -> None:
    model = _model("convnext_tiny_fpn", True)
    images = torch.rand(2, 3, 80, 80)
    outputs = []
    for collapse in (False, True):
        cfg = V3InferenceConfig(input_size=64, collapse_fpn=collapse)
        engine = V3DetectorEngine(cfg, "cpu", models=[model])
        assert isinstance(engine.models[0].net, CollapsedFPN if collapse else _FPN)
        outputs.append(engine(images))

    assert (outputs[0][1] - outputs[1][1]).abs().max().item() < 1e-4
    assert (outputs[0][2] - outputs[1][2]).abs().max().item() < 1e-4
    assert V3InferenceConfig().collapse_fpn is False


def _record(key: str, label: Literal[0, 1]) -> V3SampleRecord:
    return V3SampleRecord.model_validate(
        {
            "sample_id": key,
            "suite": "train",
            "domain": "synth_2d",
            "label": label,
            "kind": "patch" if label else "benign",
            "image_path": "x.png",
            "mask_path": "m.png",
            "background_id": "b",
        }
    )


def _crushed_set(monkeypatch: pytest.MonkeyPatch, crushed: set[str], std: float, n: int):
    mask = np.zeros((8, 8), dtype=bool)
    mask[2:6, 2:6] = True
    texture = np.random.default_rng(0).integers(0, 256, (8, 8, 3), dtype=np.uint8)

    def fake_load(record: V3SampleRecord, cache_dir: object) -> V3LoadedSample:
        image = np.zeros_like(texture) if record.sample_id in crushed else texture.copy()
        return V3LoadedSample(record=record, image=image, mask=mask.copy())

    def fake_augment(image, target, rng, crop, zoom, positive, strength=0.0):
        return image.astype(np.float32) / 255.0, target.copy()

    monkeypatch.setattr(v3_train, "load_v3_sample", fake_load)
    monkeypatch.setattr(v3_train, "augment", fake_augment)
    records = [_record(f"p{i}", 1) for i in range(n)]
    cfg = V3TrainConfig(
        name="crushed",
        samples_per_epoch=32,
        domain_shares={"synth_2d:1": 1},
        full_frame_prob=0.0,
        min_pos_mask_std=std,
    )
    return V3TrainSet(records, cfg, Path("unused"), 1, {})


def test_min_pos_mask_std_resamples_crushed_positives(monkeypatch: pytest.MonkeyPatch) -> None:
    plain = _crushed_set(monkeypatch, {"p0"}, 0.0, 8)
    assert 0 in {plain[i][2] for i in range(len(plain))}, "filter off keeps crushed draws"

    dataset = _crushed_set(monkeypatch, {"p0"}, 4.0 / 255.0, 8)
    items = [dataset[i] for i in range(len(dataset))]
    assert len(items) == 32
    assert all(index != 0 for _, _, index in items)
    assert all(image.abs().sum() > 0 for image, _, _ in items)
    assert [i for _, _, i in items] == [dataset[i][2] for i in range(len(dataset))]


def test_min_pos_mask_std_all_crushed_does_not_crash(monkeypatch: pytest.MonkeyPatch) -> None:
    dataset = _crushed_set(monkeypatch, {"p0", "p1"}, 4.0 / 255.0, 2)
    image, mask, index = dataset[0]
    assert image.shape == (3, 8, 8) and mask.shape == (1, 8, 8)
    assert index in (0, 1)


def test_ablation_script_help_runs_on_cpu() -> None:
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": ""}
    proc = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "defense_v7_val_ablation.py"), "--help"],
        capture_output=True,
        text=True,
        env=env,
        cwd=ROOT,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    for flag in ("--max-per-cell", "--skip-bench", "--output-dir", "--device"):
        assert flag in proc.stdout
