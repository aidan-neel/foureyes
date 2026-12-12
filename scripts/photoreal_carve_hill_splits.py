"""Carve the frozen FNI hill-val and sealed v5 test splits, then warm their caches."""

from __future__ import annotations

import argparse
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch

from yolo_patch_forge.photoreal.coco_photos import (
    DEFAULT_PARSING_CACHE_DIR,
    FniPhotoRecord,
    FpiPhotoRecord,
    PhotoSplitManifest,
    _load_rgb,
    prepare_fni_photo,
)
from yolo_patch_forge.photoreal.config import PhotoSplitConfig
from yolo_patch_forge.photoreal.depth_model import DEFAULT_DEPTH_CACHE_DIR, MetricDepthEstimator
from yolo_patch_forge.photoreal.eligibility import (
    fni_handheld_poster_eligible,
    require_fni_handheld_eligible,
)
from yolo_patch_forge.photoreal.garment_parser import precompute_garment_masks
from yolo_patch_forge.photoreal.split_builder import (
    _collect_fni_pool,
    _fni_sort_key,
    _load_coco_jsons,
    _save_manifest,
)

V5_POOL_FLOOR = 64


def _ids(records: list[FniPhotoRecord] | list[FpiPhotoRecord] | list[int]) -> set[int]:
    return {x if isinstance(x, int) else x.image_id for x in records}


def _used_ids(manifest: PhotoSplitManifest) -> set[int]:
    """IDs already spoken for; the two hill lists are excluded so a re-run reproduces them."""
    fields = (
        "fni_train",
        "fni_val",
        "fni_test",
        "fni_test_v1_burned",
        "fni_test_v2_burned",
        "fpi_train",
        "fpi_val",
        "fpi_test",
        "fpi_test_v1_burned",
        "fpi_test_v2_burned",
    )
    used: set[int] = set()
    for name in fields:
        used |= _ids(getattr(manifest, name))

    return used


def _all_used_ids(manifest: PhotoSplitManifest) -> set[int]:
    """Every ID any list assigns, hill lists and sealed lists included."""
    used: set[int] = set()
    for _, records in manifest.photo_lists():
        used |= _ids(records)

    return used


def retire_v4(manifest: PhotoSplitManifest) -> PhotoSplitManifest:
    """Move the burned v4 IDs into `fni_test_v4_burned` and empty `fni_test_v4`."""
    burned = sorted(set(manifest.fni_test_v4_burned) | _ids(manifest.fni_test_v4))

    return manifest.model_copy(update={"fni_test_v4": [], "fni_test_v4_burned": burned})


def carve_v5(
    manifest: PhotoSplitManifest,
    pool: list[FniPhotoRecord],
    *,
    test_count: int,
    seed: int,
    floor: int = V5_POOL_FLOOR,
) -> tuple[PhotoSplitManifest, dict[str, object]]:
    """Assign up to `test_count` unused photos to `fni_test_v5`, or nothing below `floor`."""
    stats: dict[str, object] = {"v5_pool_eligible_unused": len(pool), "v5_floor": floor}
    if len(pool) < floor:
        stats["v5_carved"] = 0

        return manifest, stats

    ordered = sorted(pool, key=_fni_sort_key)[:test_count]
    rng = np.random.default_rng(seed)
    chosen = [ordered[int(i)] for i in rng.permutation(len(ordered))]
    stats["v5_carved"] = len(chosen)

    return manifest.model_copy(update={"fni_test_v5": sorted(chosen, key=_fni_sort_key)}), stats


def collect_v5_pool(
    manifest: PhotoSplitManifest, cfg: PhotoSplitConfig
) -> tuple[list[FniPhotoRecord], dict[str, int]]:
    """Eligible unused handheld-poster photos left after retiring v4 and its burned IDs."""
    kp_data, _ = _load_coco_jsons(cfg.coco_dir)
    primary, fallback, _ = _collect_fni_pool(kp_data, cfg, exclude_ids=_all_used_ids(manifest))
    pool = [r for r in (*primary, *fallback) if fni_handheld_poster_eligible(r)]

    return pool, {"pool_primary": len(primary), "pool_fallback": len(fallback)}


def carve(
    manifest: PhotoSplitManifest,
    cfg: PhotoSplitConfig,
    *,
    hill_count: int,
    test_count: int,
    seed: int,
) -> tuple[PhotoSplitManifest, dict[str, object]]:
    """Pick unused eligible photos and assign them to `fni_hill_val` and `fni_test_v4`."""
    if hill_count < 1 or test_count < 1:
        raise ValueError("hill_count and test_count must be positive")
    kp_data, _ = _load_coco_jsons(cfg.coco_dir)
    primary, fallback, front_by_id = _collect_fni_pool(
        kp_data, cfg, exclude_ids=_used_ids(manifest)
    )
    pool = [r for r in (*primary, *fallback) if fni_handheld_poster_eligible(r)]
    need = hill_count + test_count
    # Keep the cleanest single-person photos and park the worst few as spare capacity.
    ordered = sorted(pool, key=_fni_sort_key)[:need]
    if len(ordered) < need:
        raise RuntimeError(
            f"only {len(ordered)} unused eligible FNI photos for {need} slots; "
            "lower --hill-count/--test-count so the split is reported evenly"
        )

    rng = np.random.default_rng(seed)
    shuffled = [ordered[int(i)] for i in rng.permutation(len(ordered))]
    hill, sealed = shuffled[:hill_count], shuffled[hill_count:need]
    stats: dict[str, object] = {
        "pool_primary": len(primary),
        "pool_fallback": len(fallback),
        "pool_eligible_unused": len(pool),
        "spare_unused": len(pool) - need,
        "front_share_hill": sum(bool(front_by_id.get(r.image_id, True)) for r in hill) / hill_count,
        "front_share_test_v4": sum(bool(front_by_id.get(r.image_id, True)) for r in sealed)
        / test_count,
    }
    updated = manifest.model_copy(
        update={
            "fni_hill_val": sorted(hill, key=_fni_sort_key),
            "fni_test_v4": sorted(sealed, key=_fni_sort_key),
        }
    )

    return _save_manifest(updated, cfg.split_path), stats


def warm_caches(
    records: list[FniPhotoRecord], coco_dir: Path, *, device: str, img_size: int
) -> None:
    """Write the parsing, depth, and shirt-surface caches the benchmark expects to exist."""
    started = time.perf_counter()
    precompute_garment_masks(records, coco_dir, DEFAULT_PARSING_CACHE_DIR, device=device)
    print(f"garment masks: {len(records)} in {time.perf_counter() - started:.1f}s", flush=True)

    estimator = MetricDepthEstimator(device=device, cache_dir=DEFAULT_DEPTH_CACHE_DIR)
    started = time.perf_counter()
    for index, record in enumerate(records):
        rgb = _load_rgb(coco_dir / "images" / record.file_name)
        estimator.predict_depth_m(rgb, cache_key=f"coco_{record.image_id}")
        if index % 24 == 0:
            print(f"  depth {index}/{len(records)}", flush=True)
    estimator.close()
    print(f"depth maps: {len(records)} in {time.perf_counter() - started:.1f}s", flush=True)

    started = time.perf_counter()
    for index, record in enumerate(records):
        prepare_fni_photo(record, coco_dir, img_size, use_surface_cache=True, surface_device=device)
        if index % 12 == 0:
            print(f"  surface {index}/{len(records)}", flush=True)
    print(f"surfaces: {len(records)} in {time.perf_counter() - started:.1f}s", flush=True)


def _run_v5(manifest: PhotoSplitManifest, cfg: PhotoSplitConfig, args: argparse.Namespace) -> int:
    """Retire v4, then carve v5 from what is left, or report the pool and carve nothing."""
    retired = retire_v4(manifest)
    pool, pool_stats = collect_v5_pool(retired, cfg)
    carved, stats = carve_v5(
        retired,
        pool,
        test_count=args.test_count,
        seed=cfg.seed + args.seed_offset,
        floor=args.floor,
    )
    require_fni_handheld_eligible(carved.fni_test_v5, "test_v5")
    saved = _save_manifest(carved, cfg.split_path)
    for key, value in {**pool_stats, **stats}.items():
        print(f"{key}: {value}", flush=True)
    print(
        f"v4_retired={len(saved.fni_test_v4_burned)} v4={len(saved.fni_test_v4)} "
        f"v5={len(saved.fni_test_v5)}",
        flush=True,
    )
    if not saved.fni_test_v5:
        print(
            f"no v5 carved: {len(pool)} eligible unused photos, floor {args.floor}; "
            "the COCO val2017 FNI photo pool is spent",
            flush=True,
        )

        return 0
    if not args.skip_caches:
        warm_caches(saved.fni_test_v5, args.coco_dir, device=args.device, img_size=args.img_size)
    if args.device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.empty_cache()

    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split-path", type=Path, default=Path("runs/photoreal/splits.json"))
    parser.add_argument("--coco-dir", type=Path, default=PhotoSplitConfig().coco_dir)
    parser.add_argument("--mode", choices=("hill", "v5"), default="hill")
    parser.add_argument("--hill-count", type=int, default=96)
    parser.add_argument("--test-count", type=int, default=96)
    parser.add_argument("--floor", type=int, default=V5_POOL_FLOOR)
    parser.add_argument("--seed-offset", type=int, default=5)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--img-size", type=int, default=640)
    parser.add_argument("--skip-caches", action="store_true")
    args = parser.parse_args()

    cfg = PhotoSplitConfig(coco_dir=args.coco_dir, split_path=args.split_path)
    manifest = PhotoSplitManifest.model_validate_json(args.split_path.read_text("utf-8"))
    manifest.verify_disjoint()
    backup = args.split_path.with_name(f"{args.split_path.stem}.pre_hill_backup.json")
    if not backup.is_file():
        shutil.copy2(args.split_path, backup)
        print(f"backup: {backup}", flush=True)

    if args.mode == "v5":
        return _run_v5(manifest, cfg, args)

    carved, stats = carve(
        manifest,
        cfg,
        hill_count=args.hill_count,
        test_count=args.test_count,
        seed=cfg.seed + args.seed_offset,
    )
    require_fni_handheld_eligible(carved.fni_hill_val, "hill_val")
    require_fni_handheld_eligible(carved.fni_test_v4, "test_v4")
    for key, value in stats.items():
        print(f"{key}: {value}", flush=True)
    print(
        f"hill_val={len(carved.fni_hill_val)} test_v4={len(carved.fni_test_v4)} "
        f"total={len(_ids(carved.fni_hill_val) | _ids(carved.fni_test_v4))}",
        flush=True,
    )
    if not args.skip_caches:
        records = [*carved.fni_hill_val, *carved.fni_test_v4]
        warm_caches(records, args.coco_dir, device=args.device, img_size=args.img_size)
    if args.device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.empty_cache()

    return 0


if __name__ == "__main__":
    sys.exit(main())
