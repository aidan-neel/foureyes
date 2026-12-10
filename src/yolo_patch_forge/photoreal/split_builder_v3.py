"""Version-3 handheld-person and metric paper-poster split carving."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from yolo_patch_forge.photoreal.coco_photos import FpiPhotoRecord, PhotoSplitManifest, _load_rgb
from yolo_patch_forge.photoreal.config import PhotoSplitConfig
from yolo_patch_forge.photoreal.depth_model import MetricDepthEstimator
from yolo_patch_forge.photoreal.paper_mounts import find_best_poster_wall_mount
from yolo_patch_forge.photoreal.split_builder import (
    _anns_by_img,
    _collect_fni_pool,
    _fpi_tiers,
    _load_coco_jsons,
    _merge_burned,
    _mount_fields,
    _ordered_fni,
    _recompute_fni,
    _sample_fni_front_back,
    _save_manifest,
)


def carve_v3_fni_splits_impl(
    existing_manifest_path: Path, cfg: PhotoSplitConfig
) -> PhotoSplitManifest:
    """Retire v2 FNI test IDs to `fni_test_v2_burned` and carve 48 wrinkled FNI `test_v3`."""
    old = PhotoSplitManifest.model_validate_json(existing_manifest_path.read_text("utf-8"))
    kp_data, _ = _load_coco_jsons(cfg.coco_dir)
    rng = np.random.default_rng(cfg.seed + 3)

    fni_tr = [_recompute_fni(r) for r in old.fni_train]
    fni_va = [_recompute_fni(r) for r in old.fni_val]
    fni_keep = {r.image_id for r in (*fni_tr, *fni_va)} | set(old.fni_test_v1_burned)
    v2_burned = _merge_burned(
        old.fni_test_v2_burned, old.fni_test, cfg.retired_test_fni_ids, fni_keep
    )
    fpi_used = {r.image_id for r in (*old.fpi_train, *old.fpi_val, *old.fpi_test)} | set(
        old.fpi_test_v1_burned
    )
    blocked = fni_keep | set(v2_burned) | fpi_used

    wrinkles: dict[int, float] = {}
    pri, fb, front = _collect_fni_pool(kp_data, cfg, exclude_ids=blocked, wrinkle_scores=wrinkles)
    need = cfg.fni_test_count
    pool = _ordered_fni(pri, fb, need)[: max(need * 3, 144)]
    by_wrinkle = sorted(pool, key=lambda r: wrinkles.get(r.image_id, 0.0), reverse=True)
    n_wrink = min(len(by_wrinkle), max((need + 1) // 2, 1))
    wrink_pool = by_wrinkle[: min(len(by_wrinkle), max(n_wrink * 2, need))]
    chosen = [wrink_pool[int(i)] for i in rng.permutation(len(wrink_pool))[:n_wrink]]
    rem = [r for r in pool if r.image_id not in {x.image_id for x in chosen}]
    fni_te = chosen + _sample_fni_front_back(rem, [], front, max(0, need - len(chosen)), rng)
    rng.shuffle(fni_te)  # type: ignore[arg-type]
    upd = {
        "fni_train": fni_tr,
        "fni_val": fni_va,
        "fni_test": fni_te[:need],
        "fni_test_v2_burned": v2_burned,
    }

    return _save_manifest(old.model_copy(update=upd), cfg.split_path)


def _poster_record(
    im: dict[str, Any],
    anns: list[dict[str, Any]],
    images_dir: Path,
    depth_estimator: MetricDepthEstimator,
    side_cm: float,
) -> FpiPhotoRecord | None:
    iid, width, height = int(im["id"]), int(im["width"]), int(im["height"])
    file_name = str(im["file_name"])
    rgb_u8 = _load_rgb(images_dir / file_name)
    depth_m = depth_estimator.predict_depth_m(rgb_u8, cache_key=f"coco_{iid}")
    mount = find_best_poster_wall_mount(
        depth_m,
        width,
        height,
        side_cm=side_cm,
        rgb_u8=rgb_u8,
        anns=anns,
    )
    if mount is None or not mount.valid:
        return None

    return FpiPhotoRecord(
        image_id=iid, file_name=file_name, width=width, height=height, **_mount_fields(mount)
    )


def _upgrade_existing_poster_record(
    rec: FpiPhotoRecord,
    anns: list[dict[str, Any]],
    images_dir: Path,
    depth_estimator: MetricDepthEstimator,
    side_cm: float,
) -> FpiPhotoRecord | None:
    rgb_u8 = _load_rgb(images_dir / rec.file_name)
    depth_m = depth_estimator.predict_depth_m(rgb_u8, cache_key=f"coco_{rec.image_id}")
    mount = find_best_poster_wall_mount(
        depth_m,
        rec.width,
        rec.height,
        side_cm=side_cm,
        rgb_u8=rgb_u8,
        anns=anns,
    )
    if mount is None or not mount.valid:
        return None

    return rec.model_copy(update=_mount_fields(mount))


def carve_v3_fpi_poster_splits_impl(
    existing_manifest_path: Path,
    out_manifest_path: Path,
    cfg: PhotoSplitConfig,
    *,
    depth_estimator: MetricDepthEstimator,
    side_cm: float = 101.6,
) -> PhotoSplitManifest:
    """Retire the v2 cloth-banner FPI test set and carve metric wall-poster splits."""
    old = PhotoSplitManifest.model_validate_json(existing_manifest_path.read_text("utf-8"))
    _, inst_data = _load_coco_jsons(cfg.coco_dir)
    rng, images_dir = np.random.default_rng(cfg.seed + 4), cfg.coco_dir / "images"
    anns_by = _anns_by_img(inst_data)

    fpi_tr = [
        upgraded
        for rec in old.fpi_train
        if (
            upgraded := _upgrade_existing_poster_record(
                rec, anns_by[rec.image_id], images_dir, depth_estimator, side_cm
            )
        )
        is not None
    ]
    fpi_va = [
        upgraded
        for rec in old.fpi_val
        if (
            upgraded := _upgrade_existing_poster_record(
                rec, anns_by[rec.image_id], images_dir, depth_estimator, side_cm
            )
        )
        is not None
    ]
    active_keep = {r.image_id for r in (*fpi_tr, *fpi_va)}
    prior_exposure = (
        {r.image_id for r in (*old.fpi_train, *old.fpi_val, *old.fpi_test)}
        | set(old.fpi_test_v1_burned)
        | set(old.fpi_test_v2_burned)
        | set(cfg.retired_test_fpi_ids)
    )
    retired_now = {r.image_id for r in old.fpi_test}
    v2_burned = sorted(
        (set(old.fpi_test_v2_burned) | retired_now | set(cfg.retired_test_fpi_ids)) - active_keep
    )
    tiers, _ = _fpi_tiers(inst_data, cfg, exclude_ids=prior_exposure | active_keep)
    examined: set[int] = set()

    def _take_valid(count: int) -> list[FpiPhotoRecord]:
        out: list[FpiPhotoRecord] = []
        for tier in tiers:
            for index in rng.permutation(len(tier)):
                if len(out) >= count:
                    return out
                im = tier[int(index)]
                iid = int(im["id"])
                if iid in examined:
                    continue
                examined.add(iid)
                if rec := _poster_record(im, anns_by[iid], images_dir, depth_estimator, side_cm):
                    out.append(rec)
        return out

    need_tr = cfg.fpi_train_count - len(fpi_tr)
    need_va = cfg.fpi_val_count - len(fpi_va)
    if need_tr > 0:
        fpi_tr.extend(_take_valid(need_tr))
    if need_va > 0:
        fpi_va.extend(_take_valid(need_va))
    used_ids = prior_exposure | {r.image_id for r in (*fpi_tr, *fpi_va)}
    tiers, _ = _fpi_tiers(inst_data, cfg, exclude_ids=used_ids)
    fpi_te = _take_valid(cfg.fpi_test_count)
    shortfall = (
        cfg.fpi_train_count - len(fpi_tr),
        cfg.fpi_val_count - len(fpi_va),
        cfg.fpi_test_count - len(fpi_te),
    )
    if any(shortfall):
        raise RuntimeError(f"insufficient valid {side_cm:.1f} cm poster mounts: {shortfall}")

    manifest = old.model_copy(
        update={
            "fpi_train": fpi_tr,
            "fpi_val": fpi_va,
            "fpi_test": fpi_te,
            "fpi_test_v2_burned": v2_burned,
        }
    )

    return _save_manifest(manifest, out_manifest_path)
