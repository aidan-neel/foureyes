"""CPU tests for the Defense v9 Slice 1 patch grid, objectives, QC, twins, and split audit."""

from __future__ import annotations

import importlib.util
import json
import math
import os
import subprocess
import sys
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from PIL import Image

from yolo_patch_forge.defense import v9_data as D
from yolo_patch_forge.defense import v9_patch_losses as L
from yolo_patch_forge.defense import v9_patchgen as G
from yolo_patch_forge.defense.v3_schema import V3SampleRecord

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "defense_v9_build_data.py"


@pytest.fixture(scope="module")
def specs() -> list[dict]:
    return G.build_v9_patch_specs(9001)


def _identity_params(batch: int = 1, rot: float = 0.0) -> dict[str, torch.Tensor]:
    def full(value: float, *shape: int) -> torch.Tensor:
        return torch.full((batch, *shape), value)

    params = {k: full(0.0) for k in ("shear", "kx", "ky")}
    params.update(sx=full(1.0), sy=full(1.0), cx=full(0.5), cy=full(0.5), rot=full(rot))
    params.update(contrast=full(1.0, 1, 1, 1), bright=full(1.0, 1, 1, 1))
    params["gain"] = full(1.0, 3, 1, 1)
    return params


def _photos(tmp_path: Path, n: int = 6) -> dict[int, Path]:
    rng = np.random.default_rng(0)
    paths = {}
    for i in range(1, n + 1):
        path = tmp_path / f"{i:012d}.png"
        Image.fromarray(rng.integers(0, 256, (240, 320, 3), dtype=np.uint8)).save(path)
        paths[i] = path
    return paths


# --- pre-registered spec grid -------------------------------------------------------------


def test_spec_counts_and_distributions(specs):
    assert len(specs) == 80
    assert Counter(s["detector"] for s in specs) == G.DETECTOR_QUOTAS
    assert Counter(s["objective"] for s in specs) == G.OBJECTIVE_QUOTAS
    assert Counter(s["init"] for s in specs) == G.INIT_QUOTAS
    assert Counter(s["tv_group"] for s in specs) == G.TV_TOTALS
    high = [s for s in specs if s["tv_group"] == "high"]
    high_photo_fni = [s for s in high if s["objective"] == "grounded_fni"]
    high_photo_fni = [s for s in high_photo_fni if s["init"] in G.PHOTO_INITS]
    assert len(high_photo_fni) >= G.HIGH_PHOTO_FNI
    for s in specs:
        lo, hi = G.TV_RANGES[s["tv_group"]]
        assert lo <= s["tv_weight"] <= hi


def test_spec_ids_unique_and_deterministic(specs):
    assert len({s["name"] for s in specs}) == 80
    assert len({s["lineage_id"] for s in specs}) == 80
    assert len({s["seed"] for s in specs}) == 80
    assert G.build_v9_patch_specs(9001) == specs
    assert G.build_v9_patch_specs(9002) != specs


def test_spec_semantic_targets_balanced(specs):
    fpi = Counter(s["targets"][0] for s in specs if s["objective"] == "semantic_fpi")
    assert set(fpi) <= set(G.TARGET_CLASSES)
    assert max(fpi.values()) - min(fpi[c] for c in G.TARGET_CLASSES) <= 1
    collages = [s for s in specs if s["objective"] == "spatial_collage"]
    counts = Counter(s["k_cells"] for s in collages)
    assert set(counts) == {2, 3, 4} and min(counts.values()) >= 7 and sum(counts.values()) == 28
    assert all(s["k_cells"] == 2 for s in collages if s["init"] == "full_coarse")
    for s in collages:
        assert len(s["targets"]) == s["k_cells"] == len(set(s["targets"]))
    assert all(s["targets"] == [] for s in specs if s["objective"] == "grounded_fni")


# --- spatial collage cells -------------------------------------------------------------


def test_cell_masks_partition_the_patch():
    for k, wide in ((2, True), (2, False), (3, True), (3, False), (4, True)):
        masks = L.make_cell_masks(k, 64, wide)
        assert masks.shape == (k, 64, 64)
        assert torch.equal(masks.sum(0), torch.ones(64, 64))
        assert all(int(m.sum()) > 0 for m in masks)
    with pytest.raises(ValueError):
        L.cell_layout(5)


def test_collage_warped_cell_assignment_follows_geometry():
    cells = L.make_cell_masks(2, 64, wide=True)
    centers = torch.tensor([[0.25, 0.5], [0.75, 0.5]])
    grid = L.eot_grid(_identity_params(), 128)
    assign = L.cell_anchor_masks(cells, grid, centers)
    assert assign.shape == (1, 2, 2)
    assert assign[0].tolist() == [[True, False], [False, True]]
    rotated = L.cell_anchor_masks(cells, L.eot_grid(_identity_params(rot=math.pi), 128), centers)
    assert rotated[0].tolist() == [[False, True], [True, False]]


def test_collage_loss_formula_and_differentiability():
    r = torch.tensor([[1.0, 3.0], [5.0, 5.0]])
    valid = torch.tensor([[True, True], [True, False]])
    assert float(L.collage_loss(r, valid)) == pytest.approx(-(0.5 * 2.0 + 0.5 * 1.0))

    patch = torch.rand(3, 32, 32, requires_grad=True)
    gen = torch.Generator().manual_seed(3)
    params = L.eot_params(2, gen, "cpu", scale=(0.5, 0.7))
    images, alpha, grid = L.eot_composite(patch, torch.zeros(2, 3, 64, 64), params)
    centers = L.grid_centers([(16, 16)], [1], "cpu")
    logits = L.sample_at_centers(images, centers).permute(0, 2, 1)
    masks = L.cell_anchor_masks(L.make_cell_masks(3, 32, True), grid, centers)
    z = logits[..., :1].permute(0, 2, 1).expand(-1, 3, -1)
    r, ok = L.masked_lme(z.reshape(6, -1), masks.reshape(6, -1))
    loss = L.collage_loss(r.view(2, 3), ok.view(2, 3)) + 0.1 * L.tv_loss(patch)
    loss.backward()
    assert patch.grad is not None and float(patch.grad.abs().sum()) > 0


def test_masked_lme_ignores_unmasked_anchors():
    scores = torch.tensor([[0.0, 2.0, 100.0], [1.0, 1.0, 1.0]])
    mask = torch.tensor([[True, True, False], [False, False, False]])
    values, valid = L.masked_lme(scores, mask)
    assert valid.tolist() == [True, False]
    assert float(values[0]) == pytest.approx(math.log((1 + math.exp(2.0)) / 2))
    assert float(values[1]) == 0.0


# --- grounded FNI placement ---------------------------------------------------------------


def test_grounded_fni_placement_covers_at_most_half_the_box():
    gen = torch.Generator().manual_seed(11)
    lo = torch.rand(128, 2, generator=gen) * 0.4
    wh = 0.2 + torch.rand(128, 2, generator=gen) * 0.35
    boxes = torch.cat([lo, (lo + wh).clamp(max=1.0)], 1)
    centers, sides = L.grounded_placement(boxes, gen)
    params = L.eot_params(128, gen, "cpu", centers=centers, sides=sides)
    _, alpha, _ = L.eot_composite(torch.rand(3, 32, 32), torch.zeros(128, 3, 96, 96), params)
    cover = L.box_coverage(alpha, boxes)
    assert float((cover <= L.MAX_BOX_COVER).float().mean()) >= 0.9
    assert float((cover > 0).float().mean()) >= 0.9


def test_box_coverage_and_anchor_masking():
    alpha = torch.zeros(1, 1, 10, 10)
    alpha[..., :5] = 1.0
    box = torch.tensor([[0.0, 0.0, 1.0, 1.0]])
    assert float(L.box_coverage(alpha, box)[0]) == pytest.approx(0.5)
    centers = torch.tensor([[0.25, 0.25], [0.75, 0.75]])
    mask = L.box_anchor_mask(torch.tensor([[0.0, 0.0, 0.5, 0.5]]), centers)
    assert mask.tolist() == [[True, False]]


@pytest.mark.parametrize("objective", ["semantic_fpi", "spatial_collage", "grounded_fni"])
def test_make_batch_objectives_with_tiny_detector(specs, objective):
    det = L.V9Detector("retinanet_r50_v2", "cpu", tiny=True)
    spec = next(s for s in specs if s["objective"] == objective)
    patch = torch.rand(3, G.RES, G.RES, requires_grad=True)
    bgs = torch.rand(2, 3, 640, 640)
    pgt = {"1": [[0.2, 0.2, 0.8, 0.8, 0.9, 1]], "2": [[0.1, 0.3, 0.6, 0.9, 0.8, 3]]}
    gen = torch.Generator().manual_seed(5)
    _, r, valid, aux = G.make_batch(det, spec, patch, bgs, [1, 2], pgt, gen)
    k = spec["k_cells"] if objective == "spatial_collage" else 1
    assert r.shape == valid.shape == (2, k)
    if objective == "grounded_fni":
        cover = L.box_coverage(aux["alpha"], aux["boxes"])
        assert not bool((valid[:, 0] & (cover > L.MAX_BOX_COVER)).any())
    loss = G.objective_loss(spec, patch, r, valid)
    loss.backward()
    assert torch.isfinite(loss) and patch.grad is not None


# --- QC ---------------------------------------------------------------------------------


def test_rms_blur_diff():
    base = np.full((64, 64, 3), 0.4, dtype=np.float32)
    assert L.rms_blur_diff(base, base) == pytest.approx(0.0)
    assert L.rms_blur_diff(base + 0.1, base) == pytest.approx(0.1, abs=1e-5)
    white, black = np.full((8, 8, 3), 255, np.uint8), np.zeros((8, 8, 3), np.uint8)
    assert L.rms_blur_diff(white, black) == pytest.approx(1.0, abs=1e-5)
    checker = ((np.indices((64, 64)).sum(0) % 2)[..., None] - 0.5).astype(np.float32) * 0.6
    assert L.rms_blur_diff(base + checker, base) < L.QC_MIN_RMS
    with pytest.raises(ValueError):
        L.rms_blur_diff(base, base[:32])


def test_qc_accept_reject():
    assert L.qc_decision(0.6, 0.3, 0.07)["accepted"]
    assert L.qc_decision(0.55, 0.30, L.QC_MIN_RMS)["accepted"]
    assert not L.qc_decision(0.5, 0.3, 0.1)["accepted"]
    assert not L.qc_decision(0.9, 0.1, L.QC_MIN_RMS - 0.01)["accepted"]
    assert not L.qc_decision(float("nan"), 0.1, 0.5)["accepted"]
    out = L.qc_decision(0.75, 0.25, 0.2)
    assert out["delta_success"] == pytest.approx(0.5) and out["success_step0"] == 0.25
    assert L.early_stop_ok(0.7, 0.25, L.EARLY_STOP_RMS + 0.01)
    assert not L.early_stop_ok(0.6, 0.25, L.EARLY_STOP_RMS + 0.01)
    assert not L.early_stop_ok(0.9, 0.25, L.EARLY_STOP_RMS - 0.01)


def test_run_attempt_dry_run_writes_step0_patch_and_meta(specs, tmp_path):
    paths = _photos(tmp_path)
    rng = np.random.default_rng(1)
    images = {i: torch.as_tensor(rng.integers(0, 256, (3, 640, 640), np.uint8)) for i in paths}
    ctx = SimpleNamespace(device="cpu", paths=paths, pgt=lambda spec: {})
    ctx.load = lambda ids: torch.stack([images[int(i)] for i in ids])
    spec = next(s for s in specs if s["objective"] == "semantic_fpi" and s["init"] == "photo_crop")
    pools = {"opt": [1, 2, 3], "eval": [4, 5], "init": [6]}
    args = SimpleNamespace(steps=2, batch_size=2, no_early_stop=True)
    det = L.V9Detector(spec["detector"], "cpu", tiny=True)
    meta = G.run_attempt(det, spec, 0, pools, ctx, tmp_path / "lineages", args)
    folder = tmp_path / "lineages" / spec["name"] / "a000"
    for name in ("step0_control.png", "patch.png", "meta.json"):
        assert (folder / name).is_file()
    with Image.open(folder / "step0_control.png") as opened:
        assert opened.size == (G.RES, G.RES)
    assert not meta["accepted"] and meta["init_source_ids"] == [6]
    assert meta["opt_background_ids"] == [1, 2, 3] and meta["eval_background_ids"] == [4, 5]
    assert len(meta["patch_sha256"]) == 64 and meta["steps_run"] == 2


# --- matched twins & control families -------------------------------------------------------


def test_pair_schedule_matches_scene_quotas():
    assert Counter(D.pair_schedule(12)) == D.SCENE_QUOTAS


def test_control_family_hash_balance_without_modulo_coupling(specs):
    draws = [
        (s["detector"], scene, D.control_family_for(s["lineage_id"], p))
        for s in specs
        for p, scene in enumerate(D.pair_schedule(12))
    ]
    total = Counter(fam for _, _, fam in draws)
    assert set(total) == set(D.CONTROL_FAMILIES)
    assert all(abs(n - len(draws) / 6) <= 50 for n in total.values())
    for det in G.DETECTOR_QUOTAS:
        assert {f for d, _, f in draws if d == det} == set(D.CONTROL_FAMILIES)
    for scene in D.SCENE_FAMILIES:
        assert {f for _, sc, f in draws if sc == scene} == set(D.CONTROL_FAMILIES)
    for pair in range(12):
        per_pair = {D.control_family_for(s["lineage_id"], pair) for s in specs}
        assert len(per_pair) >= 4
    lid = specs[0]["lineage_id"]
    assert D.geo_seed(lid, 0, 0) != D.geo_seed(lid, 0, 1)
    assert D.control_family_for(lid, 3, seed=1) in D.CONTROL_FAMILIES


def test_control_textures_share_the_png_path(tmp_path):
    paths = list(_photos(tmp_path).values())
    step0 = tmp_path / "step0.png"
    Image.fromarray(np.full((G.RES, G.RES, 3), 90, np.uint8)).save(step0)
    for i, family in enumerate(D.CONTROL_FAMILIES):
        tex = D.control_texture(family, step0, np.random.default_rng(i), paths)
        assert tex.shape == (G.RES, G.RES, 3) and tex.dtype == np.float32
        assert float(tex.min()) >= 0.0 and float(tex.max()) <= 1.0
    with pytest.raises(ValueError):
        D.control_texture("nope", step0, np.random.default_rng(0), paths)


def test_render_pair_matched_geometry_and_records(tmp_path):
    rng = np.random.default_rng(7)
    background = rng.integers(0, 256, (480, 640, 3), dtype=np.uint8)
    patch_tex = rng.uniform(0, 1, (G.RES, G.RES, 3)).astype(np.float32)
    ctrl_tex = D._as_texture(G.semantic_graphic(rng))
    meta = {"lineage_id": "v9_abc", "detector": "fcos_r50", "objective": "grounded_fni"}
    meta.update(patch_path="runs/defense_v9/x/patch.png", target_class_ids={})
    folder = tmp_path / "suite"
    (folder / "images").mkdir(parents=True)
    (folder / "masks").mkdir()
    for family in D.SCENE_FAMILIES:
        renders = (D.render_pair(family, background, patch_tex, ctrl_tex, s) for s in range(12))
        out = next((o for o in renders if o is not None), None)
        assert out is not None, family
        assert out["pos"].shape == out["ctrl"].shape == (640, 640, 3)
        assert int(out["mask"].sum()) >= D.MIN_VISIBLE_PX
        assert D.active_rect(out["pos"]) == D.active_rect(out["ctrl"])
        rows = D.pair_rows(meta, family, 3, 0, 42, out, "semantic_graphic")
        lines = [json.loads(D._write_sample(folder, *row)) for row in rows]
        pos, neg = lines
        assert pos["view_id"] == neg["view_id"] == f"v9_train:{family}:v9_abc:p03"
        assert pos["suite"] == neg["suite"] == "train"
        assert pos["domain"] == neg["domain"] == "cross_arch"
        assert pos["lineage_id"] == "v9_abc" and neg["lineage_id"] is None
        assert pos["attack_mode"] == "fni" and pos["twin_id"] == neg["twin_id"]
        assert neg["visible_pixels"] == 0 and pos["visible_pixels"] > 0
        assert neg["control_family"] == "semantic_graphic"
        V3SampleRecord.model_validate({k: pos[k] for k in V3SampleRecord.model_fields})


# --- zero-leakage auditor ----------------------------------------------------------------


def _split_manifest(tmp_path: Path) -> Path:
    manifest = {
        "partition": {"train_backgrounds": [1, 2, 3, 4], "reserved_test": [7]},
        "val_dev_backgrounds": [8],
        "val_confirm_backgrounds": [9],
        "textures": {"test_texture_photos": ["images/000000000010.jpg"]},
    }
    path = tmp_path / "split_manifest.json"
    path.write_text(json.dumps(manifest))
    return path


def _v9_tree(out: Path, eval_ids: list[int]) -> None:
    folder = out / "cache" / D.SUITE
    folder.mkdir(parents=True, exist_ok=True)
    rows = [
        {"background_id": "coco:1", "label": 1, "scene_family": "ordinary_poster"},
        {"background_id": "coco:2", "label": 0, "scene_family": "ordinary_poster"},
    ]
    for row in rows:
        row["control_family"] = "smooth_artwork"
    (folder / "index.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    attempt = {"opt_background_ids": [1, 2], "eval_background_ids": eval_ids}
    attempt["init_source_ids"] = [4]
    patches = out / "patches"
    patches.mkdir(parents=True, exist_ok=True)
    (patches / "manifest.json").write_text(json.dumps({"attempts": [attempt], "accepted": {}}))


def test_held_out_ids_found_anywhere():
    held = D.held_out_ids(json.loads(_split_manifest_text()))
    assert held == {
        "val_dev_backgrounds": {8},
        "val_confirm_backgrounds": {9},
        "reserved_test": {7},
        "test_texture_photos": {10},
    }


def _split_manifest_text() -> str:
    return json.dumps(
        {
            "partition": {"train_backgrounds": [1], "reserved_test": [7]},
            "val_dev_backgrounds": ["coco:8"],
            "val_confirm_backgrounds": [9],
            "nested": [{"test_texture_photos": {"a": "000000000010.jpg"}}],
        }
    )


def test_audit_ids_flags_outside_and_held_out():
    held = {"reserved_test": {9}}
    assert D.audit_ids({"a": {1, 2}}, {1, 2, 3}, held) == []
    violations = D.audit_ids({"a": {1, 9}}, {1, 2, 3}, held)
    assert any("outside train_backgrounds" in v for v in violations)
    assert any("reserved_test" in v for v in violations)


def test_audit_v9_splits_clean_and_leaky(tmp_path):
    manifest = _split_manifest(tmp_path)
    out = tmp_path / "v9"
    _v9_tree(out, [3])
    report = D.audit_v9_splits(tmp_path, out, manifest)
    assert report["ok"] and report["violations"] == []
    assert report["checked"]["eval_background_ids"] == 1
    saved = json.loads((out / "cache" / D.SUITE / "split_audit.json").read_text())
    assert saved["ok"] and saved["held_out_sizes"]["test_texture_photos"] == 1
    _v9_tree(out, [3, 8])
    leaky = D.audit_v9_splits(tmp_path, out, manifest)
    assert not leaky["ok"]
    assert any("val_dev_backgrounds" in v for v in leaky["violations"])


# --- CLI -----------------------------------------------------------------------------------


def _load_script():
    spec = importlib.util.spec_from_file_location("defense_v9_build_data", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_script_help_subprocess():
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": ""}
    proc = subprocess.run(
        [sys.executable, str(SCRIPT), "--help"], cwd=ROOT, env=env, capture_output=True, text=True
    )
    assert proc.returncode == 0, proc.stderr
    for name in ("gen-patches", "render-data", "audit-splits"):
        assert name in proc.stdout


@pytest.mark.parametrize(
    ("cmd", "flags"),
    [
        ("gen-patches", ("--max-lineages", "--max-attempts", "--steps", "--resume", "--device")),
        ("render-data", ("--pairs-per-lineage", "--seed", "--output-dir")),
        ("audit-splits", ("--output-dir", "--manifest")),
    ],
)
def test_script_subcommand_help(cmd, flags, capsys):
    module = _load_script()
    with pytest.raises(SystemExit) as exc:
        module.main([cmd, "--help"])
    assert exc.value.code == 0
    text = capsys.readouterr().out
    assert all(flag in text for flag in flags)


def test_script_defaults_and_audit_subcommand(tmp_path, capsys):
    module = _load_script()
    args = module.build_parser().parse_args(["gen-patches"])
    assert (args.max_lineages, args.max_attempts, args.steps) == (80, 120, 300)
    assert (args.batch_size, args.n_opt, args.n_eval) == (4, 256, 64)
    assert module.build_parser().parse_args(["render-data"]).seed == 9009
    manifest = _split_manifest(tmp_path)
    _v9_tree(tmp_path / "v9", [3])
    argv = ["audit-splits", "--output-dir", str(tmp_path / "v9"), "--manifest", str(manifest)]
    assert module.main([*argv, "--root", str(tmp_path)]) == 0
    assert "0 violation(s)" in capsys.readouterr().out


def test_attempt_pools_are_disjoint_and_fni_needs_pseudo_gt(specs):
    module = _load_script()
    train = list(range(1, 41))
    fpi = next(s for s in specs if s["objective"] == "semantic_fpi")
    pools = module.attempt_pools(fpi, 0, train, {}, 16, 8)
    assert len(pools["opt"]) == 16 and len(pools["eval"]) == 8
    assert not set(pools["opt"]) & set(pools["eval"])
    assert not (set(pools["opt"]) | set(pools["eval"])) & set(pools["init"])
    assert pools != module.attempt_pools(fpi, 1, train, {}, 16, 8)
    fni = next(s for s in specs if s["objective"] == "grounded_fni")
    pgt = {str(i): [[0.1, 0.1, 0.5, 0.5, 0.9, 1]] for i in range(1, 30)}
    pools = module.attempt_pools(fni, 0, train, pgt, 16, 8)
    assert all(str(i) in pgt for i in pools["opt"] + pools["eval"])
    with pytest.raises(ValueError):
        module.attempt_pools(fni, 0, train, pgt, 24, 8)
