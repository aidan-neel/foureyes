"""CPU checks for the v9 sampler group, epoch EMAs, strict init, bootstrap gates, CLI and Forge."""

from __future__ import annotations

import importlib.util
import json
import math
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from yolo_patch_forge.defense import v3_train
from yolo_patch_forge.defense import v9_eval as v9
from yolo_patch_forge.defense.detectors.segnet_v3 import PatchSegNetV3
from yolo_patch_forge.defense.local_catalog import resolve_model_spec
from yolo_patch_forge.defense.v3_schema import V3LoadedSample, V3SampleRecord
from yolo_patch_forge.defense.v3_train import V3TrainConfig, V3TrainSet
from yolo_patch_forge.defense.v3_train_data import (
    check_init_keys,
    is_unblurred_motion,
    sample_weights,
)
from yolo_patch_forge.defense.v7_ablation import STRESS
from yolo_patch_forge.defense.v7_eval import CONFIRM
from yolo_patch_forge.web import defense_live_versions as versions

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "defense_v9_eval.py"
ARCH = "resnet18_tinyfpn"


def _record(
    i: int, domain: str, label: int, view: str | None = None, lineage: str | None = None
) -> V3SampleRecord:
    return V3SampleRecord(
        sample_id=f"s{i}",
        suite="train",
        domain=domain,
        label=label,
        kind="patch" if label else "clean",
        image_path=f"{i}.png",
        background_id=f"bg{i}",
        view_id=view,
        lineage_id=lineage,
    )


def _records() -> list[V3SampleRecord]:
    out = [_record(i, "dust2_shirt", 1, lineage=f"d{i}") for i in range(10)]
    out += [_record(10 + i, "clean_coco", 0) for i in range(10)]
    out += [_record(20, "photoreal", 1, "v9_train:motion_a", "rare")]
    out += [_record(21 + i, "photoreal", 1, "v9_train:static_b", "common") for i in range(9)]
    out += [_record(30 + i, "photoreal", 0, f"v9_train:benign_{i}") for i in range(10)]
    return out


def _cfg(**kw) -> V3TrainConfig:
    base = {
        "name": "t",
        "arch": ARCH,
        "pretrained_backbone": False,
        "samples_per_epoch": 6000,
        "domain_shares": {"dust2_shirt:1": 0.5, "clean_coco:0": 0.5},
        "v9_train_pos_share": 0.2,
        "v9_train_neg_share": 0.1,
        "hard_neg_max_repeats": 100_000,
        "num_workers": 0,
    }
    return V3TrainConfig(**(base | kw))


def _script():
    spec = importlib.util.spec_from_file_location("defense_v9_eval_script", SCRIPT)
    module = importlib.util.module_from_spec(spec)  # type: ignore[arg-type]
    spec.loader.exec_module(module)  # type: ignore[union-attr]
    return module


def test_v9_train_group_quota_and_realized_shares(tmp_path: Path) -> None:
    shares = V3TrainSet(_records(), _cfg(), tmp_path, 1, {}).group_shares
    want = {"clean_coco:0": 0.35, "dust2_shirt:1": 0.35, "v9_train:0": 0.1, "v9_train:1": 0.2}
    assert shares.keys() == want.keys()
    assert all(abs(shares[k] - v) < 0.03 for k, v in want.items()), shares
    off = V3TrainSet(_records(), _cfg(v9_train_pos_share=0, v9_train_neg_share=0), tmp_path, 1, {})
    assert "v9_train:1" not in off.group_shares and "photoreal:1" not in off.group_shares


def test_v9_train_positives_are_lineage_balanced() -> None:
    records = _records()
    shares = {"dust2_shirt:1": 0.35, "clean_coco:0": 0.35, "v9_train:1": 0.2, "v9_train:0": 0.1}
    weights = sample_weights(records, shares)
    rare = sum(w for w, r in zip(weights, records, strict=True) if r.lineage_id == "rare")
    common = sum(w for w, r in zip(weights, records, strict=True) if r.lineage_id == "common")
    assert rare == pytest.approx(0.1) and common == pytest.approx(0.1)


def test_extra_shares_must_leave_room_for_base_domains() -> None:
    with pytest.raises(ValueError, match="sum to < 1.0"):
        _cfg(v9_train_pos_share=0.45, v9_train_neg_share=0.3, v6_motion_pos_share=0.3)


def test_v9_motion_records_skip_online_blur(tmp_path: Path, monkeypatch) -> None:
    assert is_unblurred_motion("v9_train:motion_a") and is_unblurred_motion("v6_motion:x")
    assert not is_unblurred_motion("v9_train:static_b") and not is_unblurred_motion(None)
    blurred: list[str] = []

    def load(record, _cache):
        mask = np.zeros((64, 64), bool)
        mask[20:40, 20:40] = True
        return V3LoadedSample(record, np.full((64, 64, 3), 90, np.uint8), mask)

    def blur(image, mask, _rng):
        blurred.append("x")
        return image, mask

    monkeypatch.setattr(v3_train, "load_v3_sample", load)
    monkeypatch.setattr(v3_train, "apply_active_online_motion_blur", blur)
    cfg = _cfg(motion_blur_prob=1.0, crop_size=32, full_frame_prob=0.0, samples_per_epoch=8)
    for view, calls in (("v9_train:motion_a", 0), ("v9_train:static_b", 1)):
        blurred.clear()
        dataset = V3TrainSet([_record(0, "photoreal", 1, view, "l")], cfg, tmp_path, 1, {})
        assert dataset[0][2] == 0
        assert len(blurred) == calls, view


def test_check_init_keys_rejects_missing_extra_and_shape() -> None:
    target = {"a": torch.zeros(2), "b": torch.zeros(3)}
    check_init_keys(target, {"a": torch.ones(2), "b": torch.ones(3)})
    for source, text in (
        ({"a": torch.ones(2)}, "1 missing"),
        ({**target, "c": torch.ones(1)}, "1 unexpected"),
        ({"a": torch.ones(2), "b": torch.ones(4)}, "1 shape"),
    ):
        with pytest.raises(ValueError, match=text):
            check_init_keys(target, source)


def test_strict_init_keys_in_initial_model(monkeypatch) -> None:
    source = PatchSegNetV3(ARCH, pretrained_backbone=False)
    source.register_buffer("stray_probe", torch.zeros(1))
    monkeypatch.setattr(v3_train, "load_v3_checkpoint", lambda *_: source)
    cfg = _cfg(init_from=Path("init.pt"))
    assert isinstance(v3_train._initial_model(cfg, "cpu"), PatchSegNetV3)
    with pytest.raises(ValueError, match="1 unexpected"):
        v3_train._initial_model(cfg.model_copy(update={"strict_init_keys": True}), "cpu")


class _Report:
    J, score_rule, thr_at_1, thr_at_5 = 0.5, None, 2.0, 1.0

    def model_dump(self) -> dict:
        return {"J": self.J}


class _Set:
    def __init__(self, records, cfg, cache_dir, epoch, hardness) -> None:
        self.group_shares = {"v9_train:1": 0.2, "clean_coco:0": 0.8}


def test_save_epoch_emas_writes_each_epoch(tmp_path: Path, monkeypatch) -> None:
    saved: list[str] = []
    monkeypatch.setattr(v3_train, "load_train_records", lambda *_: [])
    monkeypatch.setattr(v3_train, "V3TrainSet", _Set)
    monkeypatch.setattr(v3_train, "_train_epoch", lambda *a, **k: {"total": 0.0})
    monkeypatch.setattr(v3_train, "evaluate_v3", lambda *a, **k: _Report())
    monkeypatch.setattr(v3_train, "format_v3_val_report", lambda _: "")
    monkeypatch.setattr(v3_train, "V3DetectorEngine", lambda *a, **k: None)
    monkeypatch.setattr(v3_train, "save_v3_checkpoint", lambda path, *_: saved.append(path.name))
    folder = v3_train.train_v3(
        _cfg(epochs=2, save_epoch_emas=True), tmp_path, "cpu", defense_dir=tmp_path
    )
    assert {"epoch_01_ema.pt", "epoch_02_ema.pt", "last_ema.pt"} <= set(saved)
    history = [json.loads(line) for line in (folder / "history.jsonl").read_text().splitlines()]
    assert history[0]["draw_shares"] == {"v9_train:1": 0.2, "clean_coco:0": 0.8}


def _clustered_hits(seed: int = 0) -> tuple[np.ndarray, np.ndarray, list[str]]:
    rng = np.random.default_rng(seed)
    lineages = [f"l{i}" for i in range(20) for _ in range(10)]
    cand = np.repeat(rng.random(20) < 0.6, 10)
    ref = np.repeat(rng.random(20) < 0.5, 10)
    return cand, ref, lineages


def test_clustered_bootstrap_is_wider_than_frame_bootstrap() -> None:
    cand, ref, lineages = _clustered_hits()
    clustered = v9.paired_clustered_ci(cand, ref, lineages)
    frames = v9.paired_clustered_ci(cand, ref, [str(i) for i in range(len(cand))])
    assert clustered["delta"] == pytest.approx(cand.mean() - ref.mean())
    assert clustered["clusters"] == 20 and frames["clusters"] == 200
    width = [s["ci90"][1] - s["ci90"][0] for s in (clustered, frames)]
    assert width[0] > 1.5 * width[1]
    assert clustered == v9.paired_clustered_ci(cand, ref, lineages)
    assert v9.paired_clustered_ci(np.array([]), np.array([]), []) is None


def test_mean_and_worst_cell_statistics() -> None:
    cand = np.array([1, 1, 0, 1, 1, 1], bool)
    ref = np.array([1, 0, 0, 1, 1, 0], bool)
    cells = ["a", "a", "a", "b", "b", "b"]
    lineages = [str(i) for i in range(6)]
    worst = v9.paired_clustered_ci(cand, ref, lineages, cells, how="worst", n=50)
    mean = v9.paired_clustered_ci(cand, ref, lineages, cells, how="mean", n=50)
    assert (worst["cand"], worst["ref"]) == pytest.approx((2 / 3, 1 / 3))
    assert (mean["cand"], mean["ref"]) == pytest.approx((5 / 6, 1 / 2))


def test_worst_lineage_ci_observed_matches_direct_mean() -> None:
    cand, ref, lineages = _clustered_hits(1)
    cand = cand.astype(float) * np.tile(np.linspace(0.2, 1.0, 10) > 0.5, 20)
    stat = v9.worst_lineage_ci(cand, ref, lineages, n=100)
    rates = np.array([cand[i * 10 : (i + 1) * 10].mean() for i in range(20)])
    assert stat["cand"] == pytest.approx(np.sort(rates)[: math.ceil(0.2 * 20)].mean())


def test_gate_rules() -> None:
    assert v9.non_inferior({"ci90": [-0.009, 0.02], "delta": 0.0}, 0.01)["pass"]
    assert not v9.non_inferior({"ci90": [-0.011, 0.02], "delta": 0.0}, 0.01)["pass"]
    assert v9.non_inferior(None, 0.01)["pass"] is None
    assert v9.superior({"delta": 0.03, "ci90": [0.001, 0.05]})["pass"]
    assert not v9.superior({"delta": 0.015, "ci90": [0.001, 0.05]})["pass"]
    assert not v9.superior({"delta": 0.03, "ci90": [-0.001, 0.05]})["pass"]
    assert v9.all_pass({"a": {"pass": True}, "b": {"pass": None}, "c": {"rule": "reported"}})
    assert not v9.all_pass({"a": {"pass": True}, "b": {"pass": False}})


def test_matched_threshold_is_strictest_cut_within_target() -> None:
    neg = np.random.default_rng(2).permutation(np.arange(100.0))
    thr = v9.matched_threshold(neg, 0.05)
    assert (neg >= thr).mean() == pytest.approx(0.05) and 94.0 < thr <= 95.0
    assert v9.matched_threshold(neg, 1.0) == -math.inf


def test_v9_pairs_and_plan_are_pre_registered(tmp_path: Path) -> None:
    init = {"a": tmp_path / "a.pt", "b": tmp_path / "b.pt"}
    runs = {"a": tmp_path / "ra", "b": tmp_path / "rb"}
    pairs, soups = v9.v9_pairs(init, runs, tmp_path / "soups", None)
    assert list(pairs) == [v9.REF, "E1", "E1_soup50", "E2", "E2_soup50", "E3", "E3_soup50"]
    assert pairs["E2"] == (runs["a"] / "epoch_02_ema.pt", runs["b"] / "epoch_02_ema.pt")
    assert soups[tmp_path / "soups" / "r13b_e3_soup50.pt"] == (
        init["b"],
        runs["b"] / "epoch_03_ema.pt",
    )
    control = (tmp_path / "c1.pt", tmp_path / "c2.pt")
    assert v9.v9_pairs(init, runs, tmp_path, control)[0][v9.CONTROL] == control
    members, cands = v9.v9_plan(pairs)
    assert len(members) == 14 and len(cands) == 7
    cfg = cands["E1_soup50"].config
    assert cfg.input_size == 576 and cfg.fusion_mode == "soft_or" and cfg.collapse_fpn
    assert cfg.cascade_gray_zone == (None, 4.0)


def test_select_never_loads_confirm_suites(monkeypatch) -> None:
    loaded: list[str] = []
    monkeypatch.setattr(v9, "load_val_suite", lambda suite, cap: loaded.append(suite) or suite)
    data = v9.load_select_data(0)
    assert list(data) == loaded == ["val", *STRESS]
    assert not set(loaded) & set(CONFIRM)


def test_converged_lineages_eval_gain_and_fallback(tmp_path: Path) -> None:
    patches = tmp_path / "patches"
    metas = {
        "p1": {"lineage_id": "v4_a", "eval_before": 0.1, "eval_after": 1.0},
        "p2": {"lineage_id": "v4_b", "eval_before": 0.1, "eval_after": 0.2},
    }
    for name, meta in metas.items():
        (patches / name).mkdir(parents=True)
        (patches / name / "meta.json").write_text(json.dumps(meta))
    found = v9.converged_lineages(tmp_path / "c.json", patches)
    assert found["source"] == "eval_gain" and found["lineages"] == ["v4_a"]
    (patches / "p1" / "meta.json").write_text(json.dumps({"lineage_id": "v4_changed"}))
    assert v9.converged_lineages(tmp_path / "c.json", patches) == found
    (patches / "p2" / "meta.json").write_text(json.dumps({"lineage_id": "v4_b", "photo_init": 1}))
    fallback = v9.converged_lineages(tmp_path / "f.json", patches)
    assert fallback["source"] == "non_photo_init" and fallback["lineages"] == ["v4_changed"]


def test_confirm_is_one_shot_and_locked(tmp_path: Path) -> None:
    script = _script()
    selection = {"candidates": {v9.REF: {"passed": None}, "E1": {"passed": False}}}
    (tmp_path / v9.SELECT_NAME).write_text(json.dumps(selection))
    base = ["confirm", "--output-dir", str(tmp_path), "--device", "cpu"]
    with pytest.raises(SystemExit, match="non-reference"):
        script.main([*base, "--candidate", v9.REF])
    with pytest.raises(SystemExit, match="failed selection"):
        script.main([*base, "--candidate", "E1"])
    (tmp_path / v9.CONFIRM_NAME).write_text("{}")
    with pytest.raises(SystemExit, match="one-shot"):
        script.main([*base, "--candidate", "E1"])


def test_selection_table_ranks_passing_candidates_first() -> None:
    script = _script()
    gate = {"delta": 0.01, "ci90": [-0.01, 0.03], "pass": True}

    def entry(passed: bool, primary: float) -> dict:
        gates = dict.fromkeys(script.TABLE_KEYS, gate)
        gates["primary_physical_matched_fpr"] = {**gate, "delta": primary, "pass": passed}
        gates["val_clean_coco_fpr_at_5"] = {"fpr": 0.004, "fp": 2, "pass": True}
        return {"passed": passed, "val": {"thr_at_5": 1.5}, "gates": gates}

    ref = {"passed": None, "val": {"thr_at_5": 1.7, "clean_coco_fpr_at_5": 0.003}, "gates": {}}
    report = {v9.REF: ref, "E1": entry(False, 0.09), "E2": entry(True, 0.03)}
    rows = script.selection_table(report).splitlines()
    assert "| - | v8_init_ref | reference" in rows[2]
    assert rows[3].startswith("| 1 | E2 | PASS") and rows[4].startswith("| 2 | E1 | FAIL")


def _help(*args: str) -> str:
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": ""}
    cmd = [sys.executable, str(SCRIPT), *args, "--help"]
    proc = subprocess.run(cmd, capture_output=True, text=True, env=env, cwd=ROOT, check=False)
    assert proc.returncode == 0, proc.stderr
    return proc.stdout


def test_v9_script_help_and_subcommands() -> None:
    assert all(cmd in _help() for cmd in ("select", "confirm", "freeze", "held-out"))
    assert all(f in _help("select") for f in ("--r13a-dir", "--control-pair", "--init-a"))
    assert all(f in _help("confirm") for f in ("--candidate", "--force"))
    assert all(f in _help("freeze") for f in ("--label", "--allow-dirty", "--docs-path"))
    assert "--smoke" in _help("held-out")


def test_train_script_exposes_v9_flags() -> None:
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": ""}
    cmd = [sys.executable, str(ROOT / "scripts" / "defense_v3_train.py"), "train", "--help"]
    proc = subprocess.run(cmd, capture_output=True, text=True, env=env, cwd=ROOT, check=False)
    assert proc.returncode == 0, proc.stderr
    flags = ("--v9-train-pos-share", "--v9-train-neg-share", "--save-epoch-emas")
    assert all(f in proc.stdout for f in (*flags, "--strict-init-keys"))


def test_forge_and_local_catalog_know_v9() -> None:
    assert versions.VERSION_ORDER[0] == "v9"
    names = (versions.VERSION_DIRS, versions.VERSION_LABELS, versions.VERSION_DOWNLOAD_NAMES)
    assert [n["v9"] for n in names] == ["defense_v9", "v9 (Fable)", ("v9_opus", "v9_fable")]
    spec = resolve_model_spec("v9_fable")
    assert spec.assets[0].local_rel == "runs/defense_v9/exports/v9_fable.pt"
    assert spec.collapse_fpn and spec.cascade_gray_zone == (None, 4.0) and not spec.use_roi
    assert spec.input_size == 576 and spec.fusion_mode == "soft_or"
    assert resolve_model_spec("fable").name == "v8_fable"
