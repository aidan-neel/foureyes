"""COCO val2017 split selection, v1-burned retirement, and v2 depth-backed split carving."""

from __future__ import annotations

import json
import zipfile
from collections import defaultdict
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from yolo_patch_forge.photoreal.coco_photos import (
    FniPhotoRecord,
    FpiPhotoRecord,
    PhotoSplitManifest,
    _load_rgb,
)
from yolo_patch_forge.photoreal.config import PhotoSplitConfig
from yolo_patch_forge.photoreal.depth_model import MetricDepthEstimator
from yolo_patch_forge.photoreal.depth_surface import SurfaceMount, find_best_support_mount
from yolo_patch_forge.photoreal.photo_analysis import (
    KP_LEFT_HIP,
    KP_LEFT_SHOULDER,
    KP_RIGHT_HIP,
    KP_RIGHT_SHOULDER,
    compute_shirt_plainness_score,
    compute_torso_patch_quad,
    photo_color_and_shirt_luma,
    rasterize_coco_polygons,
)
from yolo_patch_forge.photoreal.shirt_surface import score_shirt_wrinkles

_ANNOTATION_ZIP = "annotations_trainval2017.zip"
_KEYPOINTS_MEMBER = "annotations/person_keypoints_val2017.json"
_INSTANCES_MEMBER = "annotations/instances_val2017.json"
_FPI_EXCLUDE_IDS = frozenset((5, 9, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 38, 42))
_FPI_URBAN_IDS = frozenset(
    (2, 3, 4, 6, 7, 8, 10, 11, 13, 14, 15, 62, 63, 64, 65, 67, 70, 72, 78, 79, 81, 82)
)
_FPI_SURFACE_IDS = frozenset((15, 62, 63, 65, 67, 72, 82))
_FPI_FOCAL_IDS = frozenset(
    (2, 3, 4, 6, 7, 8, 11, 13, 44, 47, 51, 73, 74, 76, 77, 78, 79, 81, 84, 85, 86)
)


def _round4(box: tuple[float, float, float, float]) -> tuple[float, float, float, float]:
    return (round(box[0], 4), round(box[1], 4), round(box[2], 4), round(box[3], 4))


def _anns_by_img(doc: dict[str, Any]) -> defaultdict[int, list[dict[str, Any]]]:
    grouped: defaultdict[int, list[dict[str, Any]]] = defaultdict(list)
    for ann in doc["annotations"]:
        grouped[int(ann["image_id"])].append(ann)

    return grouped


def _is_qualifying_upright_person(
    ann: dict[str, Any], img_w: int, img_h: int, min_h_frac: float
) -> bool:
    seg = ann.get("segmentation")
    if ann.get("iscrowd", 0) or not isinstance(seg, list) or not seg:
        return False
    _, _, bw, bh = (float(v) for v in ann["bbox"])
    if bh / max(float(img_h), 1.0) < min_h_frac or bw < 40.0:
        return False

    kp = np.asarray(ann["keypoints"], dtype=np.float32).reshape(17, 3)
    ls, rs = kp[KP_LEFT_SHOULDER], kp[KP_RIGHT_SHOULDER]
    lh, rh = kp[KP_LEFT_HIP], kp[KP_RIGHT_HIP]
    if min(float(ls[2]), float(rs[2]), float(lh[2]), float(rh[2])) < 2.0:
        return False

    torso_h = 0.5 * (float(lh[1]) + float(rh[1])) - 0.5 * (float(ls[1]) + float(rs[1]))
    sh_w = abs(float(ls[0]) - float(rs[0]))
    if (
        torso_h < 0.14 * img_h
        or sh_w < 0.08 * img_w
        or not (0.38 <= sh_w / max(torso_h, 1.0) <= 1.55)
    ):
        return False
    return all(
        0.02 * img_w <= pt[0] <= 0.98 * img_w and 0.02 * img_h <= pt[1] <= 0.98 * img_h
        for pt in (ls, rs, lh, rh)
    )


def _sample_fpi_placement_norm(
    rng: np.random.Generator,
    img_w: int,
    img_h: int,
    *,
    rgb_u8: np.ndarray | None = None,
    anns: list[dict[str, Any]] | None = None,
) -> tuple[float, float, float, float]:
    """Sample a plausible `[0, 1]` square banner box covering 18-42% of image height."""
    h_frac = float(rng.uniform(0.20, 0.40))
    w_frac = min(0.72, h_frac * (img_h / max(float(img_w), 1.0)))
    max_x1, max_y1 = max(0.94 - w_frac, 0.07), max(0.62 - h_frac, 0.08)
    cands = [
        (x, y, x + w_frac, y + h_frac)
        for x, y in (
            (float(rng.uniform(0.06, max_x1)), float(rng.uniform(0.07, max_y1))) for _ in range(12)
        )
    ]

    focal: list[tuple[float, float, float, float]] = []
    for ann in anns or ():
        raw = ann.get("bbox")
        if not isinstance(raw, list) or len(raw) < 4:
            continue
        bx, by, bw, bh = (float(v) for v in raw[:4])
        bn = (bx / img_w, by / img_h, (bx + bw) / img_w, (by + bh) / img_h)
        cid = int(ann.get("category_id", -1))
        if cid in _FPI_SURFACE_IDS:
            cx = 0.5 * (bn[0] + bn[2]) + float(rng.uniform(-0.08, 0.08)) - 0.5 * w_frac
            sx1 = float(np.clip(cx, 0.06, max_x1))
            sy1 = float(np.clip(bn[1] - 0.80 * h_frac, 0.06, max(0.86 - h_frac, 0.07)))
            cands.append((sx1, sy1, sx1 + w_frac, sy1 + h_frac))
        if cid in _FPI_FOCAL_IDS:
            focal.append(bn)

    if rgb_u8 is None and not focal:
        return _round4(cands[0])

    gray_m = grad_m = None
    if rgb_u8 is not None:
        small = cv2.resize(rgb_u8, (96, 96), interpolation=cv2.INTER_AREA)
        gray_m = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
        grad_m = np.hypot(
            cv2.Sobel(gray_m, cv2.CV_32F, 1, 0, ksize=3),
            cv2.Sobel(gray_m, cv2.CV_32F, 0, 1, ksize=3),
        )

    best, best_cost = cands[0], float("inf")
    low_med = float(np.median(gray_m[48:, :])) if gray_m is not None else 0.5
    for cx1, cy1, cx2, cy2 in cands:
        cost = float(rng.uniform(0.0, 0.12))
        if grad_m is not None and gray_m is not None:
            ix1, ix2 = max(0, int(cx1 * 96)), min(96, max(int(cx1 * 96) + 1, int(cx2 * 96)))
            iy1, iy2 = max(0, int(cy1 * 96)), min(96, max(int(cy1 * 96) + 1, int(cy2 * 96)))
            gm, lm = float(grad_m[iy1:iy2, ix1:ix2].mean()), float(gray_m[iy1:iy2, ix1:ix2].mean())
            sky_pen = 0.0
            if lm < 0.08 or (cy1 < 0.24 and lm > 0.88):
                sky_pen = 1.5
            elif cy1 < 0.32 and gm < 0.035 and lm > max(0.50, low_med * 1.25):
                sky_pen = 2.2
            cost += gm * 3.8 + sky_pen
        c_area = max((cx2 - cx1) * (cy2 - cy1), 1e-6)
        for ox1, oy1, ox2, oy2 in focal:
            inter = max(0.0, min(cx2, ox2) - max(cx1, ox1)) * max(
                0.0, min(cy2, oy2) - max(cy1, oy1)
            )
            cost += (inter / min(c_area, max((ox2 - ox1) * (oy2 - oy1), 1e-6))) * 2.5
        if cost < best_cost:
            best_cost, best = cost, (cx1, cy1, cx2, cy2)

    return _round4(best)


def _collect_fni_pool(
    kp_data: dict[str, Any],
    cfg: PhotoSplitConfig,
    exclude_ids: set[int] | None = None,
    wrinkle_scores: dict[int, float] | None = None,
) -> tuple[list[FniPhotoRecord], list[FniPhotoRecord], dict[int, bool]]:
    images_by_id = {int(im["id"]): im for im in kp_data["images"]}
    anns_by = _anns_by_img(kp_data)
    primary, fallback, front_by_id = [], [], {}
    images_dir, blocked = cfg.coco_dir / "images", exclude_ids or set()
    for iid in sorted(anns_by.keys()):
        if iid in blocked:
            continue
        im = images_by_id[iid]
        w, h = int(im["width"]), int(im["height"])
        anns = anns_by[iid]
        qual = [
            a for a in anns if _is_qualifying_upright_person(a, w, h, cfg.min_person_height_frac)
        ]
        img_path = images_dir / str(im["file_name"])
        if min(w, h) < 300 or not qual or not img_path.is_file():
            continue
        best = max(qual, key=lambda a: float(a["bbox"][2]) * float(a["bbox"][3]))
        x, y, bw, bh = (float(v) for v in best["bbox"])
        kp_list = [float(v) for v in best["keypoints"]]
        kp_arr = np.asarray(kp_list, dtype=np.float32).reshape(17, 3)
        quad = compute_torso_patch_quad(kp_arr, w, h, width_frac=1.12, height_aspect=1.25)
        rgb_u8 = _load_rgb(img_path)
        plain = compute_shirt_plainness_score(rgb_u8, quad)
        sat, med_luma, _ = photo_color_and_shirt_luma(rgb_u8, quad)
        if wrinkle_scores is not None:
            wrinkle_scores[iid] = score_shirt_wrinkles(
                rgb_u8, quad, rasterize_coco_polygons(best["segmentation"], h, w)
            )
        front_by_id[iid] = bool(
            kp_arr[KP_RIGHT_SHOULDER, 0] < kp_arr[KP_LEFT_SHOULDER, 0] and (kp_arr[:3, 2] > 0).any()
        )
        rec = FniPhotoRecord(
            image_id=iid,
            file_name=str(im["file_name"]),
            width=w,
            height=h,
            bbox_xyxy=(round(x, 2), round(y, 2), round(x + bw, 2), round(y + bh, 2)),
            keypoints=kp_list,
            segmentation=[[float(c) for c in p] for p in best["segmentation"]],
            torso_quad=[[round(float(p[0]), 2), round(float(p[1]), 2)] for p in quad],
            plainness_score=round(plain, 4),
            person_count=len(anns),
        )
        (primary if (sat >= 4.0 and 0.12 <= med_luma <= 0.88) else fallback).append(rec)

    return primary, fallback, front_by_id


def _fni_sort_key(r: FniPhotoRecord) -> tuple[int, float, int]:
    return (0 if r.person_count == 1 else 1, r.plainness_score, r.image_id)


def _ordered_fni(
    primary: list[FniPhotoRecord], fallback: list[FniPhotoRecord], need: int
) -> list[FniPhotoRecord]:
    return sorted(primary, key=_fni_sort_key) + (
        sorted(fallback, key=_fni_sort_key) if len(primary) < need else []
    )


def _sample_fni_front_back(
    primary: list[FniPhotoRecord],
    fallback: list[FniPhotoRecord],
    front_by_id: dict[int, bool],
    need: int,
    rng: np.random.Generator,
) -> list[FniPhotoRecord]:
    pool = _ordered_fni(primary, fallback, need)[
        : min(len(primary) + len(fallback), int(need * 1.6))
    ]
    front = [r for r in pool if front_by_id.get(r.image_id, True)]
    back = [r for r in pool if not front_by_id.get(r.image_id, True)]
    n_back = min(len(back), max(0, round(0.22 * need)))
    n_front = min(len(front), need - n_back)
    if n_front + n_back < need:
        n_back = min(len(back), need - n_front)
    chosen = [front[int(i)] for i in rng.permutation(len(front))[:n_front]] + [
        back[int(i)] for i in rng.permutation(len(back))[:n_back]
    ]
    rng.shuffle(chosen)  # type: ignore[arg-type]

    return chosen


def _mount_fields(mount: SurfaceMount) -> dict[str, Any]:
    return {
        "placement_box_norm": mount.box_norm,
        "mount_kind": mount.mount_kind,
        "wall_depth_m": mount.wall_depth_m,
        "plane_abc": mount.plane_abc,
        "surface_score": mount.score,
    }


def _build_fpi_record(
    im: dict[str, Any],
    anns: list[dict[str, Any]],
    images_dir: Path,
    rng: np.random.Generator,
    depth_estimator: MetricDepthEstimator | None = None,
) -> FpiPhotoRecord | None:
    iid, w, h, fname = int(im["id"]), int(im["width"]), int(im["height"]), str(im["file_name"])
    rgb_u8 = _load_rgb(images_dir / fname)
    if depth_estimator is None:
        box = _sample_fpi_placement_norm(rng, w, h, rgb_u8=rgb_u8, anns=anns)
        return FpiPhotoRecord(
            image_id=iid, file_name=fname, width=w, height=h, placement_box_norm=box
        )
    depth_m = depth_estimator.predict_depth_m(rgb_u8, cache_key=f"coco_{iid}")
    mount = find_best_support_mount(rgb_u8, depth_m, anns)
    if mount is None or not mount.valid:
        return None
    return FpiPhotoRecord(image_id=iid, file_name=fname, width=w, height=h, **_mount_fields(mount))


def _fpi_tiers(
    inst_data: dict[str, Any], cfg: PhotoSplitConfig, exclude_ids: set[int] | None = None
) -> tuple[list[list[dict[str, Any]]], defaultdict[int, list[dict[str, Any]]]]:
    anns_by = _anns_by_img(inst_data)
    blocked = {
        int(a["image_id"]) for a in inst_data["annotations"] if int(a["category_id"]) == 1
    } | (exclude_ids or set())
    images_dir = cfg.coco_dir / "images"
    urban, neutral, rest = [], [], []
    for im in sorted(inst_data["images"], key=lambda x: int(x["id"])):
        iid = int(im["id"])
        if iid in blocked or min(int(im["width"]), int(im["height"])) < 360:
            continue
        if not (images_dir / str(im["file_name"])).is_file():
            continue
        cids = {int(a["category_id"]) for a in anns_by[iid]}
        target = (
            rest if (cids & _FPI_EXCLUDE_IDS) else urban if (cids & _FPI_URBAN_IDS) else neutral
        )
        target.append(im)

    return [urban, neutral, rest], anns_by


def _load_coco_jsons(coco_dir: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    zip_path = coco_dir / _ANNOTATION_ZIP
    if not zip_path.is_file():
        raise FileNotFoundError(f"COCO annotations zip missing at {zip_path}")
    with zipfile.ZipFile(zip_path) as zf:
        return json.loads(zf.read(_KEYPOINTS_MEMBER)), json.loads(zf.read(_INSTANCES_MEMBER))


def _save_manifest(manifest: PhotoSplitManifest, split_path: Path) -> PhotoSplitManifest:
    manifest.verify_disjoint()
    split_path.parent.mkdir(parents=True, exist_ok=True)
    split_path.write_text(manifest.model_dump_json(indent=2), encoding="utf-8")

    return manifest


def build_or_load_splits_impl(
    cfg: PhotoSplitConfig, *, rebuild: bool = False
) -> PhotoSplitManifest:
    """Create or load frozen strictly disjoint COCO val2017 FNI and FPI train/val/test splits."""
    if cfg.split_path.is_file() and not rebuild:
        manifest = PhotoSplitManifest.model_validate_json(cfg.split_path.read_text("utf-8"))
        manifest.verify_disjoint()
        return manifest

    kp_data, inst_data = _load_coco_jsons(cfg.coco_dir)
    rng = np.random.default_rng(cfg.seed)
    primary, fallback, front_by_id = _collect_fni_pool(kp_data, cfg)
    need_fni = cfg.fni_train_count + cfg.fni_val_count + cfg.fni_test_count
    chosen_fni = _sample_fni_front_back(primary, fallback, front_by_id, need_fni, rng)
    n_tr, n_va = cfg.fni_train_count, cfg.fni_val_count
    fni_te = sorted(chosen_fni[n_tr + n_va : need_fni], key=_fni_sort_key)

    tiers, anns_by = _fpi_tiers(inst_data, cfg)
    need_fpi = cfg.fpi_train_count + cfg.fpi_val_count + cfg.fpi_test_count
    sel: list[dict[str, Any]] = []
    for tier in tiers:
        if len(sel) < need_fpi and tier:
            sel.extend(tier[int(i)] for i in rng.permutation(len(tier))[: need_fpi - len(sel)])
    images_dir = cfg.coco_dir / "images"
    fpi_all = [
        r
        for im in sel
        if (r := _build_fpi_record(im, anns_by[int(im["id"])], images_dir, rng)) is not None
    ]
    m_tr, m_va = cfg.fpi_train_count, cfg.fpi_val_count

    return _save_manifest(
        PhotoSplitManifest(
            seed=cfg.seed,
            fni_train=chosen_fni[:n_tr],
            fni_val=chosen_fni[n_tr : n_tr + n_va],
            fni_test=fni_te,
            fpi_train=fpi_all[:m_tr],
            fpi_val=fpi_all[m_tr : m_tr + m_va],
            fpi_test=fpi_all[m_tr + m_va : need_fpi],
        ),
        cfg.split_path,
    )


def _recompute_fni(rec: FniPhotoRecord) -> FniPhotoRecord:
    kp = np.asarray(rec.keypoints, dtype=np.float32).reshape(17, 3)
    q = compute_torso_patch_quad(kp, rec.width, rec.height, width_frac=1.12, height_aspect=1.25)
    return rec.model_copy(
        update={"torso_quad": [[round(float(p[0]), 2), round(float(p[1]), 2)] for p in q]}
    )


def _merge_burned(
    existing: list[int],
    retired: list[FniPhotoRecord] | list[FpiPhotoRecord],
    extra: list[int],
    keep: set[int],
) -> list[int]:
    return sorted((set(existing) | {r.image_id for r in retired} | set(extra)) - keep)


def carve_v2_splits_impl(
    existing_manifest_path: Path,
    cfg: PhotoSplitConfig,
    *,
    depth_estimator: MetricDepthEstimator | None = None,
) -> PhotoSplitManifest:
    """Retire v1 test IDs to `test_v1_burned`, preserve train/val, and build v2 test splits."""
    old = PhotoSplitManifest.model_validate_json(existing_manifest_path.read_text("utf-8"))
    kp_data, inst_data = _load_coco_jsons(cfg.coco_dir)
    rng, images_dir = np.random.default_rng(cfg.seed + 2), cfg.coco_dir / "images"

    fni_tr = [_recompute_fni(r) for r in old.fni_train]
    fni_va = [_recompute_fni(r) for r in old.fni_val]
    fni_keep = {r.image_id for r in (*fni_tr, *fni_va)}
    fni_burned = _merge_burned(
        old.fni_test_v1_burned, old.fni_test, cfg.retired_test_fni_ids, fni_keep
    )
    pri, fb, front = _collect_fni_pool(kp_data, cfg, exclude_ids=fni_keep | set(fni_burned))
    fni_te = _sample_fni_front_back(pri, fb, front, cfg.fni_test_count, rng)
    anns_by = _anns_by_img(inst_data)

    def _upgrade_fpi(rec: FpiPhotoRecord) -> FpiPhotoRecord:
        if depth_estimator is None:
            return rec
        rgb_u8 = _load_rgb(images_dir / rec.file_name)
        depth_m = depth_estimator.predict_depth_m(rgb_u8, cache_key=f"coco_{rec.image_id}")
        mount = find_best_support_mount(rgb_u8, depth_m, anns_by[rec.image_id])
        return rec.model_copy(update=_mount_fields(mount)) if (mount and mount.valid) else rec

    fpi_tr = [_upgrade_fpi(r) for r in old.fpi_train]
    fpi_va = [_upgrade_fpi(r) for r in old.fpi_val]
    fpi_keep = {r.image_id for r in (*fpi_tr, *fpi_va)}
    fpi_burned = _merge_burned(
        old.fpi_test_v1_burned, old.fpi_test, cfg.retired_test_fpi_ids, fpi_keep
    )
    tiers, _ = _fpi_tiers(inst_data, cfg, exclude_ids=fpi_keep | set(fpi_burned))
    fpi_te: list[FpiPhotoRecord] = []
    for tier in tiers:
        for idx in rng.permutation(len(tier)):
            if len(fpi_te) >= cfg.fpi_test_count:
                break
            im = tier[int(idx)]
            if rec := _build_fpi_record(
                im, anns_by[int(im["id"])], images_dir, rng, depth_estimator
            ):
                fpi_te.append(rec)

    return _save_manifest(
        PhotoSplitManifest(
            seed=cfg.seed,
            fni_train=fni_tr,
            fni_val=fni_va,
            fni_test=fni_te,
            fpi_train=fpi_tr,
            fpi_val=fpi_va,
            fpi_test=fpi_te,
            fni_test_v1_burned=fni_burned,
            fpi_test_v1_burned=fpi_burned,
        ),
        cfg.split_path,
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
