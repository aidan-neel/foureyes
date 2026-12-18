"""CPU checks for the v7 fused export, single-file bundles, held-out gate and eval CLI."""

from __future__ import annotations

import dataclasses
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from yolo_patch_forge.defense.detectors.segnet_v3 import (
    PatchSegNetV3,
    V3DetectorEngine,
    load_v3_models,
    save_v3_checkpoint,
)
from yolo_patch_forge.defense.detectors.v7_fpn_collapse import CollapsedFPN
from yolo_patch_forge.defense.local_catalog import resolve_model_spec
from yolo_patch_forge.defense.local_runner import LocalPatchDetector, save_cascade_bundle
from yolo_patch_forge.defense.v3_schema import V3SampleRecord
from yolo_patch_forge.defense.v7_eval import (
    FusedV7Guard,
    engine_parity,
    export_torchscript,
    fp16_finite_report,
    load_collapsed,
    v7_config,
    v7_engine,
)
from yolo_patch_forge.defense.v7_heldout import GENUINE, Frame, physical_score, recorded_gate
from yolo_patch_forge.web.defense_live_versions import _parse_inference

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "defense_v7_eval.py"
SIZE = 64


@pytest.fixture(scope="module")
def bundle(tmp_path_factory: pytest.TempPathFactory) -> Path:
    folder = tmp_path_factory.mktemp("v7")
    paths = []
    for seed in (0, 1):
        torch.manual_seed(seed)
        model = PatchSegNetV3("convnext_tiny_fpn", pretrained_backbone=False).eval()
        paths.append(folder / f"m{seed}.pt")
        save_v3_checkpoint(paths[-1], model, {})
    out = folder / "v7_fable.pt"
    save_cascade_bundle(out, (paths[0], paths[1]), version="defense_v7", label="v7_fable")
    return out


@pytest.mark.parametrize("fusion", ["logit", "prob"])
def test_fused_torchscript_parity_and_fp16_finite(bundle: Path, fusion: str, tmp_path: Path):
    models = load_collapsed([bundle], "cpu")
    assert len(models) == 2 and all(isinstance(m.net, CollapsedFPN) for m in models)
    guard = FusedV7Guard(models, fusion)

    ts = export_torchscript(guard, SIZE, tmp_path / "v7_fable_ts.pt")
    assert ts["max_abs_diff"] < 1e-4 and Path(ts["path"]).is_file()

    engine = v7_engine(load_v3_models([bundle], "cpu"), "cpu", fusion_mode=fusion, input_size=SIZE)
    assert engine_parity(guard, engine, SIZE) < 1e-4

    fp16 = fp16_finite_report(guard, SIZE, "cpu")
    assert fp16["all_finite"], fp16
    assert set(fp16["inputs"]) == {"black", "white", "gray114", "random"}


def test_v7_config_shape_and_engine_unpacks_bundle(bundle: Path, tmp_path: Path) -> None:
    cfg = v7_config([bundle], fusion_mode="logit", input_size=SIZE)
    assert cfg.collapse_fpn and cfg.roi_refine is None and cfg.scales == (1.0,)
    with pytest.raises(ValueError, match="soft_or"):
        v7_config(fusion_mode="soft_or")

    engine = V3DetectorEngine(cfg, "cpu")
    assert len(engine.models) == 2
    assert all(isinstance(m.net, CollapsedFPN) for m in engine.models)

    parsed, resolved = _parse_inference(tmp_path, cfg.model_dump(mode="json"))
    assert resolved == (bundle,) and parsed.collapse_fpn and parsed.weights is None


def test_local_detector_collapse_fpn_on_single_file_bundle(bundle: Path) -> None:
    spec = dataclasses.replace(resolve_model_spec("v7_fable"), input_size=SIZE)
    assert spec.collapse_fpn and not spec.use_roi and spec.scales == (1.0,)
    collapsed = LocalPatchDetector(spec, (bundle,), device="cpu", cuda_graph=False)
    plain = LocalPatchDetector(
        dataclasses.replace(spec, collapse_fpn=False), (bundle,), device="cpu", cuda_graph=False
    )
    assert collapsed._engine is not None and len(collapsed._engine.models) == 2
    assert all(isinstance(m.net, CollapsedFPN) for m in collapsed._engine.models)

    canvas = np.random.default_rng(0).integers(0, 256, (640, 640, 3), dtype=np.uint8)
    prob_c, score_c, _ = collapsed.predict_canvas(canvas)
    prob_p, score_p, _ = plain.predict_canvas(canvas)
    assert prob_c.shape == (640, 640) and np.isfinite(score_c)
    assert abs(score_c - score_p) < 1e-4 and np.abs(prob_c - prob_p).max() < 1e-4


def _frame(index: int, score: float) -> Frame:
    record = V3SampleRecord.model_validate(
        {
            "sample_id": f"f{index}",
            "suite": "recorded",
            "domain": "recorded",
            "label": int(index < 46),
            "kind": "patch" if index < 46 else "clean",
            "image_path": f"images/f{index}.png",
            "background_id": "b",
        }
    )
    return Frame("recorded", index, record, record.image_path, score, None)


def test_recorded_gate_lists_every_regression() -> None:
    scores = dict.fromkeys(range(60), -5.0) | dict.fromkeys(GENUINE, 3.0)
    scores |= {16: -1.0, 9: 2.0, 50: 1.5}
    frames = [_frame(i, s) for i, s in scores.items()]
    gate = recorded_gate(frames, 1.0, {"v5_ens": {2, 16}, "v3": {2}})
    assert gate["genuine_hits"] == 21 and gate["clip1_hits"] == 10 and gate["clip2_hits"] == 11
    assert gate["missed_indices"] == [16]
    assert gate["regressions"] == {"v5_ens": [16], "v3": []}
    assert gate["nonvis_fp"] == [9] and gate["clean_fp"] == [50]
    assert gate["margins_genuine"]["16"] == -2.0
    assert physical_score(0.9208, 20 / 22) == 91


def _help(*args: str) -> str:
    proc = subprocess.run(
        [sys.executable, str(SCRIPT), *args, "--help"],
        capture_output=True,
        text=True,
        env={**os.environ, "CUDA_VISIBLE_DEVICES": ""},
        cwd=ROOT,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    return proc.stdout


def test_eval_script_help_and_subcommands() -> None:
    top = _help()
    for command in ("select", "freeze", "held-out"):
        assert command in top
    assert "--soups" in _help("select") and "--max-per-cell" in _help("select")
    freeze = _help("freeze")
    for flag in ("--checkpoints", "--fusion-mode", "--thr-at-1", "--thr-at-5", "--val-summary"):
        assert flag in freeze
    assert "--smoke" in _help("held-out")
