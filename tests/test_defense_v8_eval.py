"""CPU checks for the v8 pure-RGB pair guard (soft_or/prob + cascade), freeze, CLI and Forge."""

from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch
from torch import nn

from yolo_patch_forge.defense.detectors import segnet_v3 as v3
from yolo_patch_forge.defense.local_catalog import resolve_model_spec
from yolo_patch_forge.defense.local_runner import save_cascade_bundle
from yolo_patch_forge.defense.v7_eval import (
    FusedV7Guard,
    engine_parity,
    export_torchscript,
    fp16_finite_report,
    load_collapsed,
)
from yolo_patch_forge.defense.v8_eval import v8_config
from yolo_patch_forge.web import defense_live_versions as versions

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "defense_v8_eval.py"
SIZE = 256  # SwinV2 FP16 needs window-aligned stages (no padded zero keys)


@pytest.fixture(scope="module")
def pair(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path]:
    folder = tmp_path_factory.mktemp("v8")
    for seed, arch in enumerate(("convnext_tiny_fpn", "swinv2_t_fpn")):
        torch.manual_seed(seed)
        model = v3.PatchSegNetV3(arch, pretrained_backbone=False, use_forensics=False)
        v3.save_v3_checkpoint(folder / f"{seed}.pt", model.eval(), {})
    return folder / "0.pt", folder / "1.pt"


@pytest.mark.parametrize("fusion", ["soft_or", "prob"])
def test_v8_guard_parity_and_fp16_on_rgb_pair(pair, fusion: str, tmp_path: Path) -> None:
    bundle = save_cascade_bundle(tmp_path / "b.pt", pair, version="defense_v8", label="b")
    models = load_collapsed([bundle], "cpu")
    assert len(models) == 2 and not any(m.use_forensics for m in models)
    guard = FusedV7Guard(models, fusion, cascade_hi=4.0)
    assert export_torchscript(guard, SIZE, tmp_path / "ts.pt")["max_abs_diff"] < 1e-4
    cfg = v8_config([bundle], fusion_mode=fusion, input_size=SIZE)
    assert cfg.cascade_gray_zone == (None, 4.0) and cfg.collapse_fpn and cfg.scales == (1.0,)
    assert engine_parity(guard, v3.V3DetectorEngine(cfg, "cpu"), SIZE) < 1e-4
    fp16 = fp16_finite_report(guard, SIZE, "cpu")
    assert fp16["all_finite"] and fp16["inputs"]["gray114"]["finite"], fp16


class _Const(nn.Module):
    def __init__(self, value: float) -> None:
        super().__init__()
        self.value = nn.Parameter(torch.tensor(value), requires_grad=False)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.value.expand(images.shape[0], 1, *images.shape[-2:])


@pytest.mark.parametrize(("first", "keeps_first"), [(6.0, True), (1.0, False)])
def test_v8_guard_cascade_matches_engine(first: float, keeps_first: bool) -> None:
    models = [_Const(first), _Const(-3.0)]
    guard = FusedV7Guard(models, "soft_or", cascade_hi=4.0)
    cfg = v8_config(fusion_mode="soft_or", input_size=64).model_copy(update={"collapse_fpn": False})
    engine = v3.V3DetectorEngine(cfg, "cpu", models=models)
    assert engine_parity(guard, engine, 64) < 1e-4
    assert (abs(float(guard(torch.rand(1, 3, 64, 64))[1]) - first) < 1e-4) is keeps_first
    assert engine.cascade_secondary_calls == (0 if keeps_first else 1)
    with pytest.raises(ValueError, match="v8 fusion"):
        v8_config(fusion_mode="max")


def test_v8_freeze_soft_or_writes_single_bundle(pair, tmp_path: Path) -> None:
    spec = importlib.util.spec_from_file_location("defense_v8_eval_script", SCRIPT)
    script = importlib.util.module_from_spec(spec)  # type: ignore[arg-type]
    spec.loader.exec_module(script)  # type: ignore[union-attr]
    summary, out, docs = tmp_path / "sel.json", tmp_path / "v8", tmp_path / "docs.json"
    summary.write_text(json.dumps({"candidates": {}}))
    args = ["freeze", "--checkpoints", f"{pair[0]},{pair[1]}", "--fusion-mode", "soft_or"]
    args += ["--thr-at-1", "5", "--thr-at-5", "1", "--val-summary", str(summary), "--allow-dirty"]
    assert script.main([*args, "--output-dir", str(out), "--docs-path", str(docs)]) == 0
    frozen = json.loads((out / "frozen_operating_points.json").read_text())
    assert frozen["version"] == "defense_v8" and frozen["inference"]["fusion_mode"] == "soft_or"
    assert frozen["cascade_gray_zone"] == [None, 4.0] and frozen["export"]["fp16"]["all_finite"]
    assert frozen["export"]["torchscript"]["engine_parity_max_abs_diff"] < 1e-4
    cfg, resolved = versions._parse_inference(ROOT, frozen["inference"])
    assert resolved == (out / "exports" / "v8_fable.pt",) and cfg.cascade_gray_zone
    assert len(v3.V3DetectorEngine(cfg, "cpu").models) == 2


def _help(*args: str) -> str:
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": ""}
    cmd = [sys.executable, str(SCRIPT), *args, "--help"]
    proc = subprocess.run(cmd, capture_output=True, text=True, env=env, cwd=ROOT, check=False)
    assert proc.returncode == 0, proc.stderr
    return proc.stdout


def test_v8_script_help_and_subcommands() -> None:
    assert all(cmd in _help() for cmd in ("select", "freeze", "held-out"))
    select, freeze = _help("select"), _help("freeze")
    assert all(f in select for f in ("--reuse-cache", "--bench-compile", "--cascade-hi"))
    assert all(f in freeze for f in ("--checkpoints", "--fusion-mode", "--roi-alpha", "soft_or"))
    assert "--smoke" in _help("held-out")


def test_forge_and_local_catalog_know_v8() -> None:
    assert versions.VERSION_ORDER == ("v13", "v12", "v8", "v7", "v6", "v5", "v4", "v3")
    names = (versions.VERSION_DIRS, versions.VERSION_LABELS, versions.VERSION_DOWNLOAD_NAMES)
    assert [n["v8"] for n in names] == [
        "defense_v8",
        "v8 (Fable Fast)",
        ("v8_opus", "v8_fable_91_25fps"),
    ]
    spec = resolve_model_spec("v8_fable")
    assert spec.collapse_fpn and spec.cascade_gray_zone == (None, 4.0) and not spec.use_roi
    assert spec.input_size == 576 and spec.fusion_mode == "soft_or"
    assert resolve_model_spec("fable").name == "v13_fable"
