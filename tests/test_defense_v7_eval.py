"""CPU checks for the v7 fused export, single-file bundles, held-out gate and eval CLI."""

from __future__ import annotations

import dataclasses
import importlib.util
import json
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
    V3InferenceConfig,
    load_v3_models,
    save_v3_checkpoint,
)
from yolo_patch_forge.defense.detectors.v3_scoring import ScoreRule
from yolo_patch_forge.defense.detectors.v7_fpn_collapse import CollapsedFPN
from yolo_patch_forge.defense.local_catalog import resolve_model_spec
from yolo_patch_forge.defense.local_runner import LocalPatchDetector, save_cascade_bundle
from yolo_patch_forge.defense.v3_schema import V3SampleRecord
from yolo_patch_forge.defense.v7_eval import (
    FusedV7Guard,
    engine_parity,
    export_rgb_only_checkpoint,
    export_torchscript,
    fp16_finite_report,
    load_collapsed,
    matched_fpr_recall,
    roi_refine_config,
    suite_cache_path,
    v7_config,
    v7_engine,
    worst_lineage_recall,
)
from yolo_patch_forge.defense.v7_heldout import GENUINE, Frame, physical_score, recorded_gate
from yolo_patch_forge.defense.v7_round2 import REF, paired_recall_ci, round2_plan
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
    r2 = _help("select-r2")
    for flag in ("--r11a-soup", "--r11b-soup", "--v6-frozen", "--max-per-cell", "--skip-bench"):
        assert flag in r2
    assert "--roi-alpha" in freeze


def test_export_rgb_only_strips_forensics(tmp_path: Path, bundle: Path) -> None:
    torch.manual_seed(3)
    model = PatchSegNetV3("convnext_tiny_fpn", pretrained_backbone=False, use_forensics=True)
    assert model.forensic_proj is not None
    with torch.no_grad():
        model.forensic_proj.gamma.zero_()  # a zero gate makes stripping exactly lossless
    src = tmp_path / "forensic.pt"
    save_v3_checkpoint(src, model.eval(), {})

    dst = export_rgb_only_checkpoint(src, tmp_path / "stripped" / "rgb.pt")
    payload = torch.load(dst, map_location="cpu", weights_only=True)
    assert payload["use_forensics"] is False and payload["stripped_forensics_from"] == str(src)
    assert not any(k.startswith(("forensics.", "forensic_proj.")) for k in payload["state_dict"])
    assert (
        payload["state_dict"].keys()
        == PatchSegNetV3("convnext_tiny_fpn", pretrained_backbone=False).state_dict().keys()
    )

    (rgb,) = load_v3_models([dst], "cpu")
    gray = torch.full((1, 3, SIZE, SIZE), 114 / 255)
    with torch.inference_mode():
        assert torch.allclose(rgb(gray), model(gray), atol=1e-5)
    fp16 = fp16_finite_report(FusedV7Guard(load_collapsed([dst], "cpu")), SIZE, "cpu")
    assert fp16["inputs"]["gray114"]["finite"] and fp16["all_finite"], fp16

    with pytest.raises(ValueError, match="single-model"):
        export_rgb_only_checkpoint(bundle, tmp_path / "bad.pt")


def test_cache_key_covers_resolution_and_roi(tmp_path: Path) -> None:
    ckpt = tmp_path / "m.pt"
    ckpt.write_bytes(b"weights")

    def key(**kw) -> Path:
        return suite_cache_path(tmp_path, "val", "cand", [ckpt], "logit", **kw)

    sizes = {key(input_size=n) for n in (512, 576, 640)}
    assert len(sizes) == 3
    assert key(input_size=512, roi_alpha=None) != key(input_size=512, roi_alpha=0.30)
    assert key(input_size=512) != key(input_size=512, drop_forensics=True)
    assert key(input_size=512) != key(input_size=512, max_per_cell=40)
    assert key(input_size=512, roi_alpha=0.3) == key(input_size=512, roi_alpha=0.3)


def _val_record(index: int, lineage: str, label: int = 1, domain: str = "synth_2d"):
    return V3SampleRecord.model_validate(
        {
            "sample_id": f"s{index}",
            "suite": "val",
            "domain": domain,
            "label": label,
            "kind": "patch" if label else "clean",
            "image_path": f"images/s{index}.png",
            "background_id": "b",
            "lineage_id": lineage,
        }
    )


def test_worst_lineage_and_matched_fpr_arithmetic() -> None:
    hits = {"a": [1, 1], "b": [1, 0], "c": [0, 0, 0, 0], "d": [1, 1, 1, 0], "e": [1]}
    records, scores = [], []
    for lineage, flags in hits.items():
        for flag in flags:
            records.append(_val_record(len(records), lineage))
            scores.append(2.0 if flag else -2.0)
    records += [_val_record(90, "neg", label=0, domain="clean_coco")]
    records += [_val_record(91, "z", domain="clean_coco")]  # not a positive val domain
    scores += [5.0, -9.0]
    arr = np.asarray(scores)
    assert worst_lineage_recall(records, arr, 0.0) == 0.0  # ceil(0.2 * 5) = 1 lineage
    assert worst_lineage_recall(records, arr, 0.0, frac=0.4) == pytest.approx(0.25)
    assert worst_lineage_recall(records, arr, 0.0, frac=1.0) == pytest.approx(3.25 / 5)

    neg, pos = np.arange(10.0), np.array([6.5, 7.5, 8.5, 9.5])
    assert matched_fpr_recall(pos, neg, 0.2) == 0.75  # threshold just above 7
    assert matched_fpr_recall(pos, neg, 0.0) == 0.25
    assert matched_fpr_recall(pos, neg, 1.0) == 1.0
    ties = np.array([5.0, 5.0, 5.0, 1.0])
    assert matched_fpr_recall(np.array([5.0, 6.0]), ties, 0.25) == 0.5  # tied 5s all excluded

    same = np.array([1.0, -1.0, 2.0])
    assert paired_recall_ci(same, same, 0.0, 0.0) == [0.0, 0.0, 0.0]
    assert paired_recall_ci(same, same, 0.0, 1.5)[0] == pytest.approx(1 / 3)


def test_round2_plan_is_the_preregistered_seven(tmp_path: Path) -> None:
    a, b = tmp_path / "a_rgb.pt", tmp_path / "b_rgb.pt"
    ref = V3InferenceConfig(
        checkpoints=(Path("v6a.pt"), Path("v6b.pt")),
        scales=(0.8, 1.0),
        roi_refine=roi_refine_config(0.65),
        score_rule=ScoreRule(kind="pool12"),
        fusion_mode="soft_or",
        scale_fusion="max",
        cascade_gray_zone=(None, 4.0),
    )
    members, cands = round2_plan({"r11a_rgb": a, "r11b_rgb": b}, ref.model_dump(mode="json"))
    assert list(cands) == [
        REF,
        "S_r11a_rgb@512_roi030",
        "S_r11a_rgb@512_roi045",
        "S_r11a_rgb@512_roi065",
        "S_r11a_rgb@576_roi030",
        "S_r11a_rgb@640_noRoI",
        "S+V2_r11ab_rgb@512_prob",
    ]
    assert cands[REF].config == ref and not members["v6_ref"].drop_forensics
    shape = {
        n: (c.config.input_size, c.config.roi_refine and c.config.roi_refine.blend_alpha)
        for n, c in cands.items()
        if n != REF
    }
    assert list(shape.values()) == [
        (512, 0.30),
        (512, 0.45),
        (512, 0.65),
        (576, 0.30),
        (640, None),
        (512, None),
    ]
    for name, cand in cands.items():
        if name != REF:
            assert cand.config.collapse_fpn and cand.config.scales == (1.0,)
            assert all(members[k].drop_forensics for k in cand.members)
    pair = cands["S+V2_r11ab_rgb@512_prob"]
    assert pair.members == ("a512", "b512") and pair.fusion == "prob"
    assert pair.config.checkpoints == (a, b) and pair.config.fusion_mode == "prob"


def _script():
    spec = importlib.util.spec_from_file_location("defense_v7_eval_script", SCRIPT)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_freeze_roi_alpha_writes_exact_roi_config(tmp_path: Path) -> None:
    torch.manual_seed(4)
    src = tmp_path / "rgb.pt"
    save_v3_checkpoint(src, PatchSegNetV3("convnext_tiny_fpn", pretrained_backbone=False), {})
    summary = tmp_path / "val_selection_r2.json"
    summary.write_text(json.dumps({"candidates": {}}))
    out, docs = tmp_path / "round2", tmp_path / "docs.json"
    base = ["freeze", "--thr-at-1", "5.0", "--thr-at-5", "1.0", "--val-summary", str(summary)]
    base += ["--output-dir", str(out), "--docs-path", str(docs), "--input-size", str(SIZE)]
    base += ["--allow-dirty", "--label", "r2_test"]
    script = _script()

    with pytest.raises(SystemExit, match="exactly one checkpoint"):
        script.main([*base, "--checkpoints", f"{src},{src}", "--roi-alpha", "0.30"])
    with pytest.raises(SystemExit):
        script.main([*base, "--checkpoints", str(src), "--roi-alpha", "1.5"])

    assert script.main([*base, "--checkpoints", str(src), "--roi-alpha", "0.30"]) == 0
    frozen = json.loads((out / "frozen_operating_points.json").read_text())
    want = roi_refine_config(0.30).model_dump(mode="json")
    assert want == {
        "trigger_prob": 0.06,
        "max_rois": 2,
        "crop_size": 160,
        "roi_input_size": 320,
        "blend_alpha": 0.30,
        "window_kind": "flat_top",
        "skip_yolo_on_roi": True,
        "skip_above_logit": 4.0,
    }
    assert frozen["inference"]["roi_refine"] == want and frozen["roi_refine"] == want
    assert (out / "exports" / "r2_test.pt").is_file() and (
        out / "exports" / "r2_test_ts.pt"
    ).is_file()
    assert frozen["export"]["fp16"]["all_finite"]
    engine = V3DetectorEngine(V3InferenceConfig.model_validate(frozen["inference"]), "cpu")
    assert engine.config.roi_refine and engine.config.roi_refine.blend_alpha == 0.30


def test_local_spec_roi_alpha_default_and_override(bundle: Path) -> None:
    spec = resolve_model_spec("v6_fable")
    assert spec.use_roi and spec.roi_alpha == 0.65
    custom = dataclasses.replace(spec, roi_alpha=0.30, input_size=SIZE)
    detector = LocalPatchDetector(custom, (bundle,), device="cpu", cuda_graph=False)
    assert detector._engine is not None and detector._engine.config.roi_refine is not None
    assert detector._engine.config.roi_refine.blend_alpha == 0.30
