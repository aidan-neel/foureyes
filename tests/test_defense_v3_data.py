"""Tests for defense v3 textures, physical compositor, manifest, data adaptation, and audit."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from yolo_patch_forge.defense import v3_data as D
from yolo_patch_forge.defense.textures import TEXTURE_FAMILIES
from yolo_patch_forge.defense.textures_unseen import UNSEEN_FAMILIES
from yolo_patch_forge.defense.v3_compositor import (
    MIN_VISIBLE_PIXELS,
    composite_physical,
    sample_physical_spec,
)
from yolo_patch_forge.defense.v3_schema import V3SampleRecord, write_v3_index
from yolo_patch_forge.defense.v3_textures import (
    V3_TRAIN_FAMILIES,
    V3_VAL_UNSEEN_FAMILIES,
    v3_benign_texture,
)

REPO = Path(__file__).resolve().parents[1]


def _photo(tmp_path: Path) -> Path:
    path = tmp_path / "photo.png"
    grad = np.linspace(0, 255, 80 * 120 * 3).reshape(80, 120, 3).astype(np.uint8)
    Image.fromarray(grad).save(path)
    return path


def _bg(size: int = 640) -> np.ndarray:
    return np.full((size, size, 3), 90, dtype=np.uint8)


def _write_png(path: Path, seed: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    px = np.random.default_rng(seed).integers(0, 256, (16, 16, 3), np.uint8)
    Image.fromarray(px).save(path)


def _rec(suite: str, sid: str, **kw: object) -> V3SampleRecord:
    d = {"sample_id": sid, "suite": suite, "domain": "synth_2d", "lineage_id": None}
    d.update(label=0, kind="benign", image_path=f"images/{sid}.png", background_id="coco:1")
    d.update(kw)
    return V3SampleRecord.model_validate(d)


def _patch(suite: str, sid: str, **kw: object) -> V3SampleRecord:
    return _rec(suite, sid, kind="patch", label=1, texture_id=None, **kw)


def test_texture_families_disjoint_from_forbidden(tmp_path: Path) -> None:
    train, val_unseen = set(V3_TRAIN_FAMILIES), set(V3_VAL_UNSEEN_FAMILIES)
    assert len(train) == 10 and len(val_unseen) == 4 and not train & val_unseen
    assert not (train | val_unseen) & set(UNSEEN_FAMILIES)
    assert not (train | val_unseen) & set(TEXTURE_FAMILIES)
    forbidden = ("camo", "floral", "tie_dye", "halftone", "band_logo", "leopard")
    assert not any(word in f for f in train | val_unseen for word in forbidden)
    photo = _photo(tmp_path)
    for family in ("checker", "photo_crop"):
        tex = v3_benign_texture(family, 2, [photo])
        assert tex.shape == (256, 256, 3) and tex.dtype == np.float32
    for family in UNSEEN_FAMILIES:
        with pytest.raises(ValueError, match="test-only unseen family"):
            v3_benign_texture(family, 1)


@pytest.mark.parametrize("family", V3_TRAIN_FAMILIES + V3_VAL_UNSEEN_FAMILIES)
def test_every_v3_family_renders_varied_texture(family: str, tmp_path: Path) -> None:
    photo = _photo(tmp_path)
    one, two = v3_benign_texture(family, 3, [photo]), v3_benign_texture(family, 4, [photo])
    assert one.shape == (256, 256, 3) and one.dtype == np.float32
    assert one.min() >= 0.0 and one.max() <= 1.0 and float(one.std()) > 0.02
    assert np.array_equal(one, v3_benign_texture(family, 3, [photo]))
    assert not np.array_equal(one, two)


def test_composite_mask_is_geometric_and_deterministic() -> None:
    bg = np.zeros((640, 640, 3), dtype=np.uint8)
    zero, one = np.zeros((256, 256, 3), np.float32), np.ones((256, 256, 3), np.float32)
    img, mask = composite_physical(bg, zero, 42, apply_post=False)
    img2, mask2 = composite_physical(bg, one, 42, apply_post=False)
    again, mask_again = composite_physical(bg, zero, 42, apply_post=False)
    assert img.shape == (640, 640, 3) and img.dtype == np.uint8 and mask.any()
    assert np.array_equal(mask, mask2) and np.array_equal(mask, mask_again)
    assert np.array_equal(img, again)


@pytest.mark.parametrize("shape", ["quad", "circle", "ellipse", "polygon"])
def test_compositor_shapes_tiny_visibility_and_anchor(shape: str) -> None:
    tex = np.random.default_rng(7).random((256, 256, 3), dtype=np.float32)
    for seed in range(20):
        img, mask = composite_physical(
            _bg(), tex, seed, size_bucket="tiny", shape=shape, apply_post=False
        )
        rows, cols = np.nonzero(mask)
        assert img.shape == (640, 640, 3) and int(mask.sum()) >= MIN_VISIBLE_PIXELS
        assert max(int(np.ptp(rows)), int(np.ptp(cols))) <= 40
    _, mask = composite_physical(
        _bg(), tex, 7, anchor=(300, 250, 360, 380), size_bucket="small", apply_post=False
    )
    rows, cols = np.nonzero(mask)
    assert 300 <= cols.mean() <= 360 and 250 <= rows.mean() <= 380


def test_border_and_occlusion_mask_semantics() -> None:
    seed = next(
        s
        for s in range(150)
        if sample_physical_spec(s, size_bucket="medium", shape="quad").paper_border
    )
    img, mask = composite_physical(
        _bg(320),
        np.zeros((256, 256, 3), np.float32),
        seed,
        size_bucket="medium",
        shape="quad",
        apply_post=False,
    )
    assert mask.any() and img[mask].mean() < 100 and float(img[~mask].max()) > 200
    big = np.random.default_rng(3).random((256, 256, 3), dtype=np.float32)
    occ = [
        composite_physical(_bg(), big, s, size_bucket="large", apply_post=False)[1]
        for s in range(120)
        if sample_physical_spec(s, size_bucket="large").occluder
    ]
    assert len(occ) >= 10
    for m in occ:
        rows, cols = np.nonzero(m)
        assert int(m.sum()) >= MIN_VISIBLE_PIXELS
        assert int(m.sum()) < int((np.ptp(rows) + 1) * (np.ptp(cols) + 1))


def test_compositor_spec_sampling_rates() -> None:
    specs = [sample_physical_spec(s) for s in range(3000)]
    for bucket, rate in (("tiny", 0.20), ("small", 0.25), ("medium", 0.30), ("large", 0.25)):
        assert sum(s.size_bucket == bucket for s in specs) / 3000 == pytest.approx(rate, abs=0.06)
    for shape, rate in (("quad", 0.50), ("circle", 0.25), ("ellipse", 0.15), ("polygon", 0.10)):
        assert sum(s.shape == shape for s in specs) / 3000 == pytest.approx(rate, abs=0.06)
    quads = [s for s in specs if s.shape == "quad"]
    assert sum(s.paper_border for s in quads) / len(quads) == pytest.approx(0.25, abs=0.07)
    checks = (
        ("occ", lambda s: s.occluder, 0.25),
        ("contrast", lambda s: s.contrast != 1, 0.35),
        ("sat", lambda s: s.saturation != 1, 0.30),
        ("blur", lambda s: s.blur_sigma > 0, 0.25),
        ("uneven", lambda s: s.uneven_light, 0.30),
        ("gray", lambda s: s.grayscale, 0.10),
        ("jpeg", lambda s: s.jpeg_quality is not None, 0.35),
        ("noise", lambda s: s.noise_std is not None, 0.30),
        ("skip", lambda s: s.jpeg_quality is None and s.noise_std is None, 0.40),
    )
    for name, pred, rate in checks:
        assert sum(pred(s) for s in specs) / 3000 == pytest.approx(rate, abs=0.06), name
    assert all(
        s.jpeg_quality is None and s.noise_std is None
        for s in (sample_physical_spec(i, apply_post=False) for i in range(100))
    )


def test_build_manifest_lineages_and_background_split(tmp_path: Path) -> None:
    cache = tmp_path / "runs/defense_v2/cache"
    cache.mkdir(parents=True)
    pd = {"attack_pool_limit": 1, "used_by_attacks_or_v1": 0}
    pd.update(train_backgrounds=[1, 2, 3, 4], val_backgrounds=list(range(10, 20)))
    pd.update(reserved_test=[900, 901], test_texture_photos=[910, 911])
    (cache / "coco_partition.json").write_text(D.CocoPartition.model_validate(pd).model_dump_json())
    names = ["fni_apex_v6_master", "fpi_apex_v5_master"]
    names += ["fni_v4", "fpi_v2", "seed_a", "seed_b", "other"]
    for i, name in enumerate(names):
        folder = tmp_path / "runs/photoreal" / name
        _write_png(folder / "patch_raw.png", 10 + i)
        seed = 5 if name.startswith("seed") else 1000 if name == "other" else 100 + i
        cfg = {"config": {"init_mode": "white_noise", "seed": seed}}
        (folder / "train_metrics.json").write_text(json.dumps(cfg))
    child = tmp_path / "runs/photoreal/child"
    _write_png(child / "patch_raw.png", 99)
    tm = {"config": {"init_mode": "white_noise", "seed": 42}}
    tm["provenance"] = {"init_patch": {"path": "runs/photoreal/fni_v4/patch_raw.png"}}
    (child / "train_metrics.json").write_text(json.dumps(tm))
    for i, (name, split) in enumerate(
        (("ca_a", "train"), ("ca_b", "val"), ("ca_c", "val_confirm"))
    ):
        folder = tmp_path / "runs/defense_v3/cross_arch_patches" / name
        _write_png(folder / "patch_raw.png", 200 + i)
        (folder / "cross_arch_meta.json").write_text(json.dumps({"split": split}))
    manifest = D.build_v3_manifest(tmp_path)
    assert (len(manifest["val_dev_backgrounds"]), len(manifest["val_confirm_backgrounds"])) == (
        7,
        3,
    )
    roles = manifest["photoreal_lineage_split"]
    assert set(roles.values()) <= {"train", "val", "val_confirm", "test_photoreal"}
    flags = {f"runs/photoreal/{n}/patch_raw.png" for n in names[:4]}
    comps = {c for c, ks in manifest["photoreal_members"].items() if flags & set(ks)}
    assert len(comps) == 4 and all(roles[c] == "test_photoreal" for c in comps)
    k2c = {k: c for c, ks in manifest["photoreal_members"].items() for k in ks}
    assert k2c["runs/photoreal/seed_a/patch_raw.png"] == k2c["runs/photoreal/seed_b/patch_raw.png"]
    assert k2c["runs/photoreal/child/patch_raw.png"] == k2c["runs/photoreal/fni_v4/patch_raw.png"]
    assert set(manifest["cross_arch_lineage_split"].values()) == {"train", "val", "val_confirm"}


def test_adapt_v2_maps_domains_pixels_and_lineages(tmp_path: Path) -> None:
    v2 = tmp_path / "runs/defense_v2/cache"
    src = v2 / "train"
    (src / "images").mkdir(parents=True)
    (src / "masks").mkdir(parents=True)
    _write_png(src / "images/a.png", 1)
    m = np.zeros((8, 8), bool)
    m[1:3, 1:4] = True
    Image.fromarray(m.astype(np.uint8) * 255).save(src / "masks/a.png")
    pk = "datasets/patch_forge_v1/patches/raw/train_00_fpi_person.png"
    base = {"suite": "train", "image_path": "images/a.png", "background_id": "coco:1"}
    mask = {"mask_path": "masks/a.png"}

    def row(sid, kind, label, **kw):
        d = {"sample_id": sid, "kind": kind, "label": label, **base}
        d.update(kw)
        return d

    rows = [
        row("train_00_fpi_person_s000", "patch", 1, patch_key=pk, **mask),
        row("synth_train_benign_0000", "benign", 0, texture_id="train:checker:v:0", **mask),
        row("synth_train_clean_0000", "clean", 0),
        row("shirt__benign0", "benign", 0, surface="shirt", **mask),
        row("poster__patch", "patch", 1, surface="poster", **mask),
    ]
    (src / "index.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    out = D._adapt_v2(v2, tmp_path / "cache", "train", "train", None, {pk: "lin_1"}, False)
    by = {r.sample_id: r for r in out}
    doms = [by[r["sample_id"]].domain for r in rows]
    assert doms == ["v1_render", "synth_2d", "clean_coco", "dust2_shirt", "dust2_poster"]
    first = by["train_00_fpi_person_s000"]
    assert first.visible_pixels == 6 and first.lineage_id == "lin_1"
    assert by["synth_train_clean_0000"].visible_pixels == 0


def _clean_records() -> dict[str, list[V3SampleRecord]]:
    tr = _patch("train", "t1", patch_key="p1", lineage_id="lt", background_id="coco:1")
    v1 = _patch("val", "v1", patch_key="p2", lineage_id="lv", background_id="coco:10")
    v2 = _rec("val", "v2", texture_id="val:val_wood_grain:v:0", is_unseen_benign=True)
    vc = _patch("val_confirm", "vc1", patch_key="p3", lineage_id="lc", background_id="coco:12")
    r1 = _rec("coco_reserved", "r1", domain="clean_coco", kind="clean", background_id="coco:900")
    pt = _patch("photoreal_test", "pt1", domain="photoreal", patch_key="p4", lineage_id="li")
    return {
        "train": [tr],
        "val": [v1, v2],
        "val_confirm": [vc],
        "coco_reserved": [r1],
        "photoreal_test": [pt],
    }


def test_audit_v3_clean_and_leaks(tmp_path: Path) -> None:
    for suite, recs in _clean_records().items():
        write_v3_index(recs, tmp_path / "clean" / suite)
    assert D.audit_v3(tmp_path / "clean") == []
    bad, suites = tmp_path / "bad", _clean_records()
    suites["train"] += [
        _patch("train", "t_overlap", lineage_id="lv", background_id="coco:2"),
        _rec("train", "t_camo", texture_id="train:camo:v:0", background_id="coco:3"),
        _rec("train", "t_val_only", texture_id="train:val_stained_glass:v:0"),
        _patch("train", "t_apricot", domain="apricot", background_id="apricot:x"),
        _rec("train", "t_reserved", background_id="coco:900"),
    ]
    suites["val"] += [_rec("val", "v_confirm_bg", background_id="coco:12")]
    for suite, recs in suites.items():
        write_v3_index(recs, bad / suite)
    codes = {v.code for v in D.audit_v3(bad)}
    exp = "v3_lineage_overlap v3_unseen_family_in_fit v3_val_unseen_family_in_train "
    exp += "v3_apricot_in_fit v3_reserved_background_leak v3_confirm_background_overlap"
    assert set(exp.split(" ")) <= codes


def test_cross_arch_script_plan() -> None:
    path = REPO / "scripts" / "defense_v3_gen_cross_arch.py"
    spec = importlib.util.spec_from_file_location("defense_v3_gen_cross_arch", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    specs = module.PATCH_SPECS
    assert sum(s["split"] == "train" for s in specs) == 20
    assert {s["seed"] for s in specs if s["split"] == "train"} == set(range(7001, 7021))
    assert {s["seed"] for s in specs if s["split"] != "train"} == set(range(8001, 8009))
    train = [s for s in specs if s["split"] == "train"]
    ds = "fasterrcnn_resnet50_fpn_v2 fasterrcnn_mobilenet_v3_large_fpn ssd300_vgg16 "
    ds += "ssdlite320_mobilenet_v3_large fcos_resnet50_fpn"
    assert [sum(s["detector"] == d for s in train) for d in ds.split(" ")] == [5, 4, 4, 4, 3]
    assert sum(s["detector"] == "retinanet_resnet50_fpn_v2" for s in specs) == 4
    assert {s["shape"] for s in specs} == {"circle", "square"}
    assert {s["param_style"] for s in specs} == {"raw", "pyramid"}
    assert min(s["tv_weight"] for s in specs) == 0.005
    assert max(s["tv_weight"] for s in specs) == 0.08
