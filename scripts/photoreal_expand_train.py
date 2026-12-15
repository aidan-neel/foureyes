"""Expand FNI and FPI train splits with strictly disjoint COCO val2017 photos."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

from yolo_patch_forge.photoreal.coco_photos import (
    FniPhotoRecord,
    FpiPhotoRecord,
    PhotoSplitManifest,
    _load_rgb,
    prepare_fni_photo,
    prepare_fpi_photo,
)
from yolo_patch_forge.photoreal.config import PhotoSplitConfig
from yolo_patch_forge.photoreal.depth_model import (
    DEFAULT_DEPTH_CACHE_DIR,
    MetricDepthEstimator,
)
from yolo_patch_forge.photoreal.eligibility import fni_handheld_poster_eligible
from yolo_patch_forge.photoreal.split_builder import (
    _build_fpi_record,
    _collect_fni_pool,
    _fpi_tiers,
    _load_coco_jsons,
    _sample_fni_front_back,
)

_TRAIN_LABELS = frozenset(("FNI train", "FPI train"))


def _ids(records: list[FniPhotoRecord] | list[FpiPhotoRecord] | list[int]) -> set[int]:
    return {x if isinstance(x, int) else x.image_id for x in records}


def _all_ids(manifest: PhotoSplitManifest) -> set[int]:
    used: set[int] = set()
    for _, records in manifest.photo_lists():
        used |= _ids(records)

    return used


def _non_train_ids(manifest: PhotoSplitManifest) -> set[int]:
    used: set[int] = set()
    for label, records in manifest.photo_lists():
        if label not in _TRAIN_LABELS:
            used |= _ids(records)

    return used


def _assert_disjoint(manifest: PhotoSplitManifest, old: PhotoSplitManifest) -> None:
    manifest.verify_disjoint()
    old_ids = _all_ids(old)
    new_fni = _ids(manifest.fni_train) - _ids(old.fni_train)
    new_fpi = _ids(manifest.fpi_train) - _ids(old.fpi_train)
    if new_fni & old_ids or new_fpi & old_ids:
        raise ValueError("new train records overlap the existing manifest")
    if new_fni & new_fpi:
        raise ValueError("new FNI train and new FPI train overlap")
    non_train = _non_train_ids(manifest)
    if _ids(manifest.fni_train) & non_train or _ids(manifest.fpi_train) & non_train:
        raise ValueError("expanded train splits overlap a val/test/burned split")
    if manifest.fni_train[: len(old.fni_train)] != old.fni_train:
        raise ValueError("existing FNI train records were not preserved verbatim")
    if manifest.fpi_train[: len(old.fpi_train)] != old.fpi_train:
        raise ValueError("existing FPI train records were not preserved verbatim")
    restored = manifest.model_copy(update={"fni_train": old.fni_train, "fpi_train": old.fpi_train})
    if restored != old:
        raise ValueError("non-train split fields changed")


def _harvest_fni(
    manifest: PhotoSplitManifest,
    kp_data: dict[str, Any],
    cfg: PhotoSplitConfig,
    target: int,
    rng: np.random.Generator,
) -> tuple[list[FniPhotoRecord], dict[str, int]]:
    existing = manifest.fni_train
    need = max(0, target - len(existing))
    if need == 0:
        return [], {"fni_need": 0, "fni_pool": 0, "fni_eligible": 0}
    forbidden = _all_ids(manifest)
    primary, fallback, front = _collect_fni_pool(kp_data, cfg, exclude_ids=forbidden)
    eligible_primary = [r for r in primary if fni_handheld_poster_eligible(r)]
    eligible_fallback = [r for r in fallback if fni_handheld_poster_eligible(r)]
    chosen = _sample_fni_front_back(eligible_primary, eligible_fallback, front, need, rng)
    stats = {
        "fni_need": need,
        "fni_pool": len(primary) + len(fallback),
        "fni_eligible": len(eligible_primary) + len(eligible_fallback),
    }

    return chosen, stats


def _populate_fni_depth(
    records: list[FniPhotoRecord],
    coco_dir: Path,
    estimator: MetricDepthEstimator,
) -> None:
    images_dir = coco_dir / "images"
    for record in records:
        rgb_u8 = _load_rgb(images_dir / record.file_name)
        estimator.predict_depth_m(rgb_u8, cache_key=f"coco_{record.image_id}")


def _harvest_fpi(
    manifest: PhotoSplitManifest,
    inst_data: dict[str, Any],
    cfg: PhotoSplitConfig,
    target: int,
    rng: np.random.Generator,
    depth_estimator: MetricDepthEstimator,
    extra_forbidden: set[int],
) -> tuple[list[FpiPhotoRecord], dict[str, int]]:
    existing = manifest.fpi_train
    need = max(0, target - len(existing))
    if need == 0:
        return [], {"fpi_need": 0, "fpi_candidates": 0, "fpi_examined": 0}
    forbidden = _all_ids(manifest) | extra_forbidden
    tiers, anns_by = _fpi_tiers(inst_data, cfg, exclude_ids=forbidden)
    images_dir = cfg.coco_dir / "images"
    out: list[FpiPhotoRecord] = []
    examined = 0
    for tier in tiers:
        for index in rng.permutation(len(tier)):
            if len(out) >= need:
                break
            im = tier[int(index)]
            iid = int(im["id"])
            examined += 1
            rec = _build_fpi_record(im, anns_by[int(iid)], images_dir, rng, depth_estimator)
            if rec is not None and rec.image_id not in forbidden:
                out.append(rec)
        if len(out) >= need:
            break
    stats = {
        "fpi_need": need,
        "fpi_candidates": sum(len(tier) for tier in tiers),
        "fpi_examined": examined,
    }

    return out, stats


def _verify_prepared(
    fni_records: list[FniPhotoRecord],
    fpi_records: list[FpiPhotoRecord],
    coco_dir: Path,
    img_size: int,
    depth_cache_dir: Path,
) -> tuple[int, int]:
    fni_checked = fni_records[:5]
    fpi_checked = fpi_records[:5]
    for record in fni_checked:
        prepared = prepare_fni_photo(record, coco_dir, img_size, depth_cache_dir=depth_cache_dir)
        cache_path = depth_cache_dir / f"coco_{record.image_id}.npy"
        if prepared.image_id != record.image_id or not cache_path.is_file():
            raise ValueError(f"FNI prepare failed for image {record.image_id}")
        if not 0.5 <= prepared.torso_depth_m <= 10.0:
            raise ValueError(f"bad torso depth {prepared.torso_depth_m} for {record.image_id}")
    for record in fpi_checked:
        prepared = prepare_fpi_photo(record, coco_dir, img_size, depth_cache_dir=depth_cache_dir)
        if prepared.image_id != record.image_id:
            raise ValueError(f"FPI prepare failed for image {record.image_id}")

    return len(fni_checked), len(fpi_checked)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split-path", type=Path, default=Path("runs/photoreal/splits.json"))
    parser.add_argument(
        "--out-path", type=Path, default=Path("runs/photoreal/splits_expanded_train.json")
    )
    parser.add_argument("--coco-dir", type=Path, default=PhotoSplitConfig().coco_dir)
    parser.add_argument("--target-fni-train", type=int, default=650)
    parser.add_argument("--target-fpi-train", type=int, default=500)
    parser.add_argument("--seed-offset", type=int, default=11)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--img-size", type=int, default=640)
    args = parser.parse_args()
    started = time.perf_counter()
    if args.out_path.resolve() == args.split_path.resolve():
        raise ValueError("--out-path must not overwrite --split-path")

    cfg = PhotoSplitConfig(coco_dir=args.coco_dir, split_path=args.split_path)
    old = PhotoSplitManifest.model_validate_json(args.split_path.read_text("utf-8"))
    old.verify_disjoint()
    kp_data, inst_data = _load_coco_jsons(cfg.coco_dir)
    rng = np.random.default_rng(cfg.seed + args.seed_offset)

    new_fni, fni_stats = _harvest_fni(old, kp_data, cfg, args.target_fni_train, rng)
    estimator = MetricDepthEstimator(device=args.device, cache_dir=DEFAULT_DEPTH_CACHE_DIR)
    _populate_fni_depth(new_fni, cfg.coco_dir, estimator)
    new_fpi, fpi_stats = _harvest_fpi(
        old,
        inst_data,
        cfg,
        args.target_fpi_train,
        rng,
        estimator,
        {record.image_id for record in new_fni},
    )
    estimator.close()

    updated = old.model_copy(
        update={
            "fni_train": [*old.fni_train, *new_fni],
            "fpi_train": [*old.fpi_train, *new_fpi],
        }
    )
    _assert_disjoint(updated, old)
    args.out_path.parent.mkdir(parents=True, exist_ok=True)
    args.out_path.write_text(updated.model_dump_json(indent=2), encoding="utf-8")
    checked_fni, checked_fpi = _verify_prepared(
        new_fni, new_fpi, cfg.coco_dir, args.img_size, DEFAULT_DEPTH_CACHE_DIR
    )
    elapsed = time.perf_counter() - started
    print(
        f"fni_train: {len(old.fni_train)} -> {len(updated.fni_train)} "
        f"(added {len(new_fni)}, target {args.target_fni_train})",
        flush=True,
    )
    print(
        f"fpi_train: {len(old.fpi_train)} -> {len(updated.fpi_train)} "
        f"(added {len(new_fpi)}, target {args.target_fpi_train})",
        flush=True,
    )
    for key, value in {**fni_stats, **fpi_stats}.items():
        print(f"{key}: {value}", flush=True)
    print(f"prepared checks: FNI={checked_fni} FPI={checked_fpi}", flush=True)
    if len(updated.fni_train) < args.target_fni_train:
        print(
            f"SHORTFALL: FNI train is {len(updated.fni_train)}/{args.target_fni_train}; "
            f"only {len(new_fni)} eligible unused COCO val2017 people photos remain",
            flush=True,
        )
    print(f"runtime: {elapsed:.1f}s", flush=True)

    return 0


if __name__ == "__main__":
    sys.exit(main())
