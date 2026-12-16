from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
import pytest
from PIL import Image

from yolo_patch_forge.defense import v3_schema as S
from yolo_patch_forge.defense import v3_textures as T
from yolo_patch_forge.defense.textures_unseen import UNSEEN_FAMILIES, unseen_texture
from yolo_patch_forge.defense.v3_metrics import V3SampleResult, v3_val_report
from yolo_patch_forge.defense.v3_photoreal_bridge import (
    MODE_FIELDS,
    PHOTOREAL_INDEX_NAME,
    PHOTOREAL_REAL_ROOT,
    audit_photoreal_real,
    mode_config,
    mode_quota,
    normalize_texture,
    partition_patch_pools,
    partition_photo_roles,
    read_photoreal_index,
    scaled_counts,
    write_photoreal_index,
)
from yolo_patch_forge.defense.v3_train import V3TrainConfig, load_train_records


def _photos(*ids: int) -> list[NS]:
    return [NS(image_id=i) for i in ids]


def _manifest() -> dict[str, object]:
    m: dict[str, object] = {"partition": {"train_backgrounds": [1, 2], "reserved_test": [9]}}
    m.update(val_dev_backgrounds=[3, 4], val_confirm_backgrounds=[5, 6])
    lins = ("lin_t", "lin_v", "lin_c", "lin_x")
    roles = ("train", "val", "val_confirm", "test_photoreal")
    names = ("fni_t", "fpi_v", "fni_c", "fni_x")
    m["photoreal_lineage_split"] = dict(zip(lins, roles, strict=True))
    m["photoreal_members"] = {
        lin: [f"runs/photoreal/{name}/patch_raw.png"] for lin, name in zip(lins, names, strict=True)
    }
    return m


def _rec(suite: str, sid: str, **kw: object) -> S.V3SampleRecord:
    data = {"sample_id": sid, "suite": suite, "domain": "photoreal"}
    data.update(label=0, kind="benign", image_path=f"images/{sid}.png", background_id="coco:1")
    data.update(kw)
    return S.V3SampleRecord.model_validate(data)


def _patch(
    suite: str,
    sid: str,
    lineage: str = "lin_a",
    bg: str = "coco:1",
    mode: str = "v5",
    mask: str | None = None,
    **kw: object,
) -> S.V3SampleRecord:
    return _rec(
        suite,
        sid,
        label=1,
        kind="patch",
        mask_path=mask or f"masks/{sid}.png",
        lineage_id=lineage,
        background_id=bg,
        view_id=f"photoreal_real:{mode}",
        visible_pixels=256,
        **kw,
    )


def _benign(
    suite: str, sid: str, texture_id: str, bg: str = "coco:1", **kw: object
) -> S.V3SampleRecord:
    return _rec(
        suite, sid, texture_id=texture_id, background_id=bg, view_id="photoreal_real:v5", **kw
    )


def _base_records() -> list[S.V3SampleRecord]:
    return [
        _patch("train", "tr_pos", "lin_a", "coco:1", "v5", attack_mode="fni", surface="shirt"),
        _benign("train", "tr_ben", "train:woven_fabric:v5:0"),
        _patch("val", "va_pos", "lin_b", "coco:2", "v4"),
        _patch("val_confirm", "vc_pos", "lin_c", "coco:3", "poster_wall"),
        _patch("photoreal_test", "te_pos", "lin_d", "coco:9", "cloth_v2"),
    ]


def _write_case(tmp_path: Path, records: list[S.V3SampleRecord], mask_px: int = 16) -> Path:
    cache = tmp_path / "cache"
    index_path = cache / PHOTOREAL_INDEX_NAME
    for rec in records:
        folder = cache / PHOTOREAL_REAL_ROOT / rec.suite
        (folder / "images").mkdir(parents=True, exist_ok=True)
        (folder / "masks").mkdir(parents=True, exist_ok=True)
        Image.fromarray(np.zeros((8, 8, 3), np.uint8)).save(folder / rec.image_path)
        if rec.mask_path:
            Image.fromarray(np.full((mask_px, mask_px), 255, np.uint8)).save(folder / rec.mask_path)
    write_photoreal_index(records, index_path)
    (tmp_path / "split_manifest.json").write_text(json.dumps(_manifest()))
    return index_path


def test_split_disjointness_and_patch_pools() -> None:
    photos = NS(
        fni_train=_photos(1, 2, 3),
        fni_val=_photos(4),
        fni_hill_val=_photos(),
        fni_test=_photos(9),
        fpi_train=_photos(2, 5),
        fpi_val=_photos(6),
        fpi_test=_photos(9),
    )
    roles = partition_photo_roles(_manifest(), photos)
    ids = {s: {o: {r.image_id for r in recs} for o, recs in by.items()} for s, by in roles.items()}
    assert ids["train"]["fni"] == {1, 2} and ids["val"]["fni"] == {3, 4}
    assert ids["val_confirm"]["fpi"] == {5, 6}
    assert ids["photoreal_test"] == {"fni": {9}, "fpi": {9}}
    fit_ids = set().union(*(ids[s]["fni"] | ids[s]["fpi"] for s in ("train", "val", "val_confirm")))
    assert 9 not in fit_ids
    pools = partition_patch_pools(_manifest())
    assert pools["train"] == {"fni": [("runs/photoreal/fni_t/patch_raw.png", "lin_t")], "fpi": []}
    assert pools["val"]["fpi"][0][1] == "lin_v" and pools["val_confirm"]["fni"][0][1] == "lin_c"
    assert pools["photoreal_test"]["fni"][0][1] == "lin_x"


def test_mode_config_quota_and_texture_normalization() -> None:
    assert sum(f[3] for f in MODE_FIELDS.values()) == pytest.approx(1.0)
    train_cfg = mode_config("v5", train=True)
    assert not train_cfg.deterministic and train_cfg.jpeg_prob == 0.5
    assert (train_cfg.hflip_prob, train_cfg.media, train_cfg.fni_mode) == (0.5, "cloth", "v5")
    eval_cfg = mode_config("poster_wall", train=False)
    assert eval_cfg.deterministic and eval_cfg.jpeg_prob == 0.35 and eval_cfg.media == "paper"
    assert eval_cfg.fpi_mode == "poster_wall"
    modes = mode_quota(180, np.random.default_rng(3))
    counts = {m: modes.count(m) for m in ("v5", "v4", "poster_handheld", "poster_wall", "cloth_v2")}
    assert sum(counts.values()) == 180 and all(counts.values())
    assert abs(counts["v5"] / 180 - 0.28) < 0.02 and abs(counts["cloth_v2"] / 180 - 0.16) < 0.02
    assert scaled_counts("train", 10) == (6, 4) and scaled_counts("val") == (180, 120)
    for raw in (np.full((4, 4, 3), 200, np.uint8), np.full((4, 4, 3), 0.8, np.float32)):
        out = normalize_texture(raw)
        assert out.dtype == np.float32 and 0.7 < float(out.max()) <= 1.0
    assert normalize_texture(T.v3_benign_texture("woven_fabric", 1)).max() > 0.05
    assert normalize_texture(unseen_texture("camo", 1, [])).max() > 0.05
    assert not set(UNSEEN_FAMILIES) & set(T.V3_TRAIN_FAMILIES)


def test_audit_passes_clean_and_catches_injected_leaks(tmp_path: Path) -> None:
    records = _base_records()
    index_path = _write_case(tmp_path / "clean", records)
    assert audit_photoreal_real(index_path, tmp_path / "clean" / "split_manifest.json") == []
    payloads = [json.loads(x) for x in index_path.read_text().splitlines()]
    payload = next(p for p in payloads if p["sample_id"] == "tr_pos")
    assert payload["source_tag"] == "photoreal_real:v5" and payload["patch_area_px"] >= 64
    cases = [
        (_patch("val", "va_pos", "lin_b", "coco:1"), 16, "background_id overlap"),
        (_patch("train", "tr_pos", "lin_a", "coco:9"), 16, "reserved_test"),
        (_patch("val", "va_pos", "lin_a", "coco:2"), 16, "lineage_id overlap"),
        (_benign("train", "tr_ben", "train:camo:v5:0"), 16, "unseen benign family"),
        (_benign("train", "tr_ben2", "train:val_stained_glass:v5:0"), 16, "val unseen family"),
        (_patch("train", "tr_pos", "lin_a"), 4, "small/empty mask"),
    ]
    for i, (rec, mask_px, expected) in enumerate(cases):
        case_dir = tmp_path / f"case_{i}"
        case_records = [records[0], rec] if i in (0, 2) else [rec]
        case_index = _write_case(case_dir, case_records, mask_px)
        violations = audit_photoreal_real(case_index, case_dir / "split_manifest.json")
        assert any(expected in v for v in violations), (i, violations)
    missing = _write_case(tmp_path / "missing", [records[0]])
    (tmp_path / "missing/cache/photoreal_real/train/masks/tr_pos.png").unlink()
    violations = audit_photoreal_real(missing, tmp_path / "missing" / "split_manifest.json")
    assert any("missing mask file" in v for v in violations)


def test_extra_train_index_loads_only_train_records(tmp_path: Path) -> None:
    cache = tmp_path / "cache"
    orig = _benign("train", "orig", "train:woven_fabric:v5:0")
    S.write_v3_index([orig], cache / "train")
    extra = [
        _patch("train", "pr_train_v5_00000", "lin_a", mask="masks/p.png"),
        _patch("val", "pr_val_v5_00000", "lin_b", "coco:2", mask="masks/v.png"),
    ]
    index_path = cache / PHOTOREAL_INDEX_NAME
    folder = cache / PHOTOREAL_REAL_ROOT / "train"
    (folder / "images").mkdir(parents=True)
    (folder / "masks").mkdir(parents=True)
    Image.fromarray(np.zeros((8, 8, 3), np.uint8)).save(folder / "images/pr_train_v5_00000.png")
    Image.fromarray(np.full((16, 16), 255, np.uint8)).save(folder / "masks/p.png")
    write_photoreal_index(extra, index_path)
    cfg = V3TrainConfig(name="bridge_test", extra_train_index=index_path)
    assert cfg.extra_train_index == index_path
    assert [r.sample_id for r in load_train_records(cache, None)] == ["orig"]
    loaded = load_train_records(cache, cfg.extra_train_index)
    assert {r.sample_id for r in loaded} == {"orig", "pr_train_v5_00000"}
    rec = next(r for r in loaded if r.sample_id == "pr_train_v5_00000")
    assert Path(rec.image_path).is_absolute() and Path(rec.mask_path).is_absolute()
    assert [r.sample_id for r in read_photoreal_index(index_path, suite="val")] == [
        "pr_val_v5_00000"
    ]


def test_v3_val_report_accepts_photoreal_only_subset() -> None:
    pos = _patch("val", "p", "lin_b", "coco:2", mask="m.png")
    neg = _benign("val", "n", "val:val_stained_glass:v5:0", "coco:2", is_unseen_benign=True)
    results = [
        V3SampleResult(sample_id="p", score=2.0, iou=0.8, pred_pixels=40, fp_pixels_outside_gt=5),
        V3SampleResult(sample_id="n", score=0.1, iou=None, pred_pixels=0, fp_pixels_outside_gt=0),
    ]
    report = v3_val_report([pos, neg], results)
    assert set(report.lineage_balanced) == {"photoreal"}
    assert np.isfinite(report.J) and report.lineage_balanced["photoreal"].auroc == 1.0
