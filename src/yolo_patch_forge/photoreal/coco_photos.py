"""COCO val2017 real-photo selection, disjoint train/val/test splits, and sample caching."""

from __future__ import annotations

import json
import zipfile
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import cv2
import numpy as np
import torch
from PIL import Image
from pydantic import BaseModel, ConfigDict

from yolo_patch_forge.photoreal.config import PhotoSplitConfig
from yolo_patch_forge.photoreal.photo_analysis import (
    KP_LEFT_HIP,
    KP_LEFT_SHOULDER,
    KP_RIGHT_HIP,
    KP_RIGHT_SHOULDER,
    PhotoLightingStats,
    build_limb_occlusion_mask,
    compute_homography_grid,
    compute_shirt_plainness_score,
    compute_torso_patch_quad,
    estimate_photo_lighting,
    extract_shirt_shading_and_flow,
    photo_color_and_shirt_luma,
    rasterize_coco_polygons,
    resize_and_letterbox_np,
)

SplitName = Literal["train", "val", "test"]
_PAD_GRAY = 114.0 / 255.0
_ANNOTATION_ZIP = "annotations_trainval2017.zip"
_KEYPOINTS_MEMBER = "annotations/person_keypoints_val2017.json"
_INSTANCES_MEMBER = "annotations/instances_val2017.json"
_FPI_EXCLUDE_IDS = frozenset((5, 9, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 38, 42))
_FPI_URBAN_IDS = frozenset((2, 3, 4, 6, 7, 8, 10, 11, 13, 14, 15, 62, 63, 64, 65, 67)) | frozenset(
    (70, 72, 78, 79, 81, 82)
)
_FPI_SURFACE_IDS = frozenset((15, 62, 63, 65, 67, 72, 82))
_FPI_FOCAL_IDS = frozenset((2, 3, 4, 6, 7, 8, 11, 13, 44, 47, 51, 73, 74, 76, 77, 78)) | frozenset(
    (79, 81, 84, 85, 86)
)


class FniPhotoRecord(BaseModel):
    """Metadata for one qualifying upright-person COCO val2017 photo."""

    model_config = ConfigDict(extra="forbid")

    image_id: int
    file_name: str
    width: int
    height: int
    bbox_xyxy: tuple[float, float, float, float]
    keypoints: list[float]  # 51 floats (17 x 3)
    segmentation: list[list[float]]
    torso_quad: list[list[float]]  # 4 x 2 clockwise TL, TR, BR, BL
    plainness_score: float
    person_count: int


class FpiPhotoRecord(BaseModel):
    """Metadata for one person-free COCO val2017 background photo."""

    model_config = ConfigDict(extra="forbid")

    image_id: int
    file_name: str
    width: int
    height: int
    placement_box_norm: tuple[float, float, float, float]  # x1, y1, x2, y2 in [0, 1]


class PhotoSplitManifest(BaseModel):
    """Frozen, strictly disjoint train/val/test photo splits for FNI and FPI."""

    model_config = ConfigDict(extra="forbid")

    seed: int
    fni_train: list[FniPhotoRecord]
    fni_val: list[FniPhotoRecord]
    fni_test: list[FniPhotoRecord]
    fpi_train: list[FpiPhotoRecord]
    fpi_val: list[FpiPhotoRecord]
    fpi_test: list[FpiPhotoRecord]

    def verify_disjoint(self) -> None:
        """Raise ValueError if any train/val/test splits share an image_id."""
        for label, groups in (
            ("FNI", (self.fni_train, self.fni_val, self.fni_test)),
            ("FPI", (self.fpi_train, self.fpi_val, self.fpi_test)),
        ):
            sets = [{rec.image_id for rec in g} for g in groups]
            if (sets[0] & sets[1]) or (sets[0] & sets[2]) or (sets[1] & sets[2]):
                raise ValueError(f"{label} train/val/test splits overlap on image_id")


@dataclass(frozen=True)
class PreparedFniPhoto:
    """Letterboxed CPU tensors for fast differentiable FNI compositing and benchmarking."""

    image_id: int
    image_srgb: torch.Tensor  # (3, H, W) float16 in [0, 1]
    person_mask: torch.Tensor  # (1, H, W) float16 in [0, 1]
    limb_mask: torch.Tensor  # (1, H, W) float16 in [0, 1]
    shirt_shading: torch.Tensor  # (1, H, W) float16
    shirt_flow: torch.Tensor  # (H, W, 2) float16 in [-1, 1]
    homography_grid: torch.Tensor  # (H, W, 2) float16 in [-1, 1]
    quad_mask: torch.Tensor  # (1, H, W) float16 in {0, 1}
    gt_person_box: tuple[float, float, float, float]  # xyxy in letterboxed pixels
    lighting: PhotoLightingStats


@dataclass(frozen=True)
class PreparedFpiPhoto:
    """Letterboxed CPU tensors for fast differentiable FPI compositing and benchmarking."""

    image_id: int
    image_srgb: torch.Tensor  # (3, H, W) float16 in [0, 1]
    valid_rect: tuple[int, int, int, int]  # (x0, y0, x1, y1) non-letterbox image area
    placement_box: tuple[float, float, float, float]  # default xyxy in letterboxed pixels
    lighting: PhotoLightingStats


def _load_rgb(path: Path) -> np.ndarray:
    with Image.open(path) as pil_img:
        return np.asarray(pil_img.convert("RGB"), dtype=np.uint8)


def _is_qualifying_upright_person(
    ann: dict[str, object],
    img_w: int,
    img_h: int,
    min_height_frac: float,
) -> bool:
    if ann.get("iscrowd", 0):
        return False
    seg = ann.get("segmentation")
    if not isinstance(seg, list) or not seg:
        return False

    bbox = ann["bbox"]
    assert isinstance(bbox, list)
    _, _, bw, bh = (float(v) for v in bbox)
    if bh / max(float(img_h), 1.0) < min_height_frac or bw < 40.0:
        return False

    kp_raw = ann["keypoints"]
    assert isinstance(kp_raw, list)
    kp = np.asarray(kp_raw, dtype=np.float32).reshape(17, 3)
    ls, rs = kp[KP_LEFT_SHOULDER], kp[KP_RIGHT_SHOULDER]
    lh, rh = kp[KP_LEFT_HIP], kp[KP_RIGHT_HIP]
    if min(float(ls[2]), float(rs[2]), float(lh[2]), float(rh[2])) < 2.0:
        return False

    sh_y = 0.5 * (float(ls[1]) + float(rs[1]))
    hip_y = 0.5 * (float(lh[1]) + float(rh[1]))
    torso_h = hip_y - sh_y
    sh_w = abs(float(ls[0]) - float(rs[0]))
    if torso_h < 0.14 * img_h or sh_w < 0.08 * img_w:
        return False
    aspect = sh_w / max(torso_h, 1.0)
    if not (0.38 <= aspect <= 1.55):
        return False

    # Keep all four torso keypoints comfortably inside the frame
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
    anns: list[dict[str, Any]] | None = None,  # Any: raw COCO JSON annotations
) -> tuple[float, float, float, float]:
    """Sample a plausible `[0, 1]` square banner box covering 18-42% of image height."""
    h_frac = float(rng.uniform(0.20, 0.40))
    w_frac = min(0.72, h_frac * (img_h / max(float(img_w), 1.0)))
    max_x1, max_y1 = max(0.94 - w_frac, 0.07), max(0.62 - h_frac, 0.08)
    candidates = []
    for _ in range(12):
        x1, y1 = float(rng.uniform(0.06, max_x1)), float(rng.uniform(0.07, max_y1))
        candidates.append((x1, y1, x1 + w_frac, y1 + h_frac))
    focal_boxes: list[tuple[float, float, float, float]] = []
    for ann in anns or ():
        raw_bbox = ann.get("bbox")
        if not isinstance(raw_bbox, list) or len(raw_bbox) < 4:
            continue
        bx, by, bw, bh = (float(v) for v in raw_bbox[:4])
        box_n = (bx / img_w, by / img_h, (bx + bw) / img_w, (by + bh) / img_h)
        cid = int(ann.get("category_id", -1))
        if cid in _FPI_SURFACE_IDS:
            cx = 0.5 * (box_n[0] + box_n[2]) + float(rng.uniform(-0.08, 0.08))
            sx1 = float(np.clip(cx - 0.5 * w_frac, 0.06, max_x1))
            sy1 = float(np.clip(box_n[1] - 0.80 * h_frac, 0.06, max(0.86 - h_frac, 0.07)))
            candidates.append((sx1, sy1, sx1 + w_frac, sy1 + h_frac))
        if cid in _FPI_FOCAL_IDS:
            focal_boxes.append(box_n)

    if rgb_u8 is None and not focal_boxes:
        bx1, by1, bx2, by2 = candidates[0]
        return (round(bx1, 4), round(by1, 4), round(bx2, 4), round(by2, 4))

    grad_map = gray_map = None
    if rgb_u8 is not None:
        small = cv2.resize(rgb_u8, (96, 96), interpolation=cv2.INTER_AREA)
        gray_map = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
        grad_map = np.hypot(
            cv2.Sobel(gray_map, cv2.CV_32F, 1, 0, ksize=3),
            cv2.Sobel(gray_map, cv2.CV_32F, 0, 1, ksize=3),
        )

    best_box, best_cost = candidates[0], float("inf")
    lower_med = float(np.median(gray_map[48:, :])) if gray_map is not None else 0.5
    for cx1, cy1, cx2, cy2 in candidates:
        cost = float(rng.uniform(0.0, 0.12))
        if grad_map is not None and gray_map is not None:
            ix1, ix2 = max(0, int(cx1 * 96)), min(96, max(int(cx1 * 96) + 1, int(cx2 * 96)))
            iy1, iy2 = max(0, int(cy1 * 96)), min(96, max(int(cy1 * 96) + 1, int(cy2 * 96)))
            grad_m = float(grad_map[iy1:iy2, ix1:ix2].mean())
            luma_m = float(gray_map[iy1:iy2, ix1:ix2].mean())
            cost += grad_m * 3.8
            if luma_m < 0.08 or (cy1 < 0.24 and luma_m > 0.88):
                cost += 1.5
            elif cy1 < 0.32 and grad_m < 0.035 and luma_m > max(0.50, lower_med * 1.25):
                cost += 2.2
        cand_area = max((cx2 - cx1) * (cy2 - cy1), 1e-6)
        for ox1, oy1, ox2, oy2 in focal_boxes:
            iw = max(0.0, min(cx2, ox2) - max(cx1, ox1))
            ih = max(0.0, min(cy2, oy2) - max(cy1, oy1))
            cost += (iw * ih / min(cand_area, max((ox2 - ox1) * (oy2 - oy1), 1e-6))) * 2.5
        if cost < best_cost:
            best_cost, best_box = cost, (cx1, cy1, cx2, cy2)

    bx1, by1, bx2, by2 = best_box
    return (round(bx1, 4), round(by1, 4), round(bx2, 4), round(by2, 4))


def _select_fni_splits(
    kp_data: dict[str, Any],  # Any: raw COCO keypoints JSON dict
    cfg: PhotoSplitConfig,
    rng: np.random.Generator,
) -> tuple[list[FniPhotoRecord], list[FniPhotoRecord], list[FniPhotoRecord]]:
    images_by_id = {int(im["id"]): im for im in kp_data["images"]}
    anns_by_img: defaultdict[int, list[dict[str, Any]]] = defaultdict(list)
    for ann in kp_data["annotations"]:
        anns_by_img[int(ann["image_id"])].append(ann)

    primary: list[FniPhotoRecord] = []
    fallback: list[FniPhotoRecord] = []
    front_by_id: dict[int, bool] = {}
    images_dir = cfg.coco_dir / "images"
    for image_id in sorted(anns_by_img.keys()):
        im = images_by_id[image_id]
        img_w, img_h = int(im["width"]), int(im["height"])
        if min(img_w, img_h) < 300:
            continue
        anns = anns_by_img[image_id]
        qual = [
            a
            for a in anns
            if _is_qualifying_upright_person(a, img_w, img_h, cfg.min_person_height_frac)
        ]
        if not qual:
            continue
        best = max(qual, key=lambda a: float(a["bbox"][2]) * float(a["bbox"][3]))
        img_path = images_dir / str(im["file_name"])
        if not img_path.is_file():
            continue
        x, y, bw, bh = (float(v) for v in best["bbox"])
        kp_list = [float(v) for v in best["keypoints"]]
        kp_arr = np.asarray(kp_list, dtype=np.float32).reshape(17, 3)
        quad = compute_torso_patch_quad(kp_arr, img_w, img_h)
        rgb_u8 = _load_rgb(img_path)
        plain = compute_shirt_plainness_score(rgb_u8, quad)
        sat, med_luma, _ = photo_color_and_shirt_luma(rgb_u8, quad)
        front_by_id[image_id] = bool(
            kp_arr[KP_RIGHT_SHOULDER, 0] < kp_arr[KP_LEFT_SHOULDER, 0]
            and (kp_arr[0, 2] > 0 or kp_arr[1, 2] > 0 or kp_arr[2, 2] > 0)
        )
        rec = FniPhotoRecord(
            image_id=image_id,
            file_name=str(im["file_name"]),
            width=img_w,
            height=img_h,
            bbox_xyxy=(round(x, 2), round(y, 2), round(x + bw, 2), round(y + bh, 2)),
            keypoints=kp_list,
            segmentation=[[float(c) for c in p] for p in best["segmentation"]],
            torso_quad=[[round(float(p[0]), 2), round(float(p[1]), 2)] for p in quad],
            plainness_score=round(plain, 4),
            person_count=len(anns),
        )
        (primary if (sat >= 4.0 and 0.12 <= med_luma <= 0.88) else fallback).append(rec)

    def _fni_key(r: FniPhotoRecord) -> tuple[int, int, float, int]:
        is_fr = 0 if front_by_id.get(r.image_id, False) else 1
        return (0 if r.person_count == 1 else 1, is_fr, r.plainness_score, r.image_id)

    primary.sort(key=_fni_key)
    fallback.sort(key=_fni_key)
    need = cfg.fni_train_count + cfg.fni_val_count + cfg.fni_test_count
    ordered = primary + (fallback if len(primary) < need else [])
    pool = ordered[: min(len(ordered), int(need * 1.4))]
    chosen = [pool[int(i)] for i in rng.permutation(len(pool))[:need]]
    n_tr, n_va = cfg.fni_train_count, cfg.fni_val_count
    te_sorted = sorted(chosen[n_tr + n_va : need], key=_fni_key)
    return chosen[:n_tr], chosen[n_tr : n_tr + n_va], te_sorted


def _select_fpi_splits(
    inst_data: dict[str, Any],  # Any: raw COCO instances JSON dict
    cfg: PhotoSplitConfig,
    rng: np.random.Generator,
) -> tuple[list[FpiPhotoRecord], list[FpiPhotoRecord], list[FpiPhotoRecord]]:
    anns_by_img: defaultdict[int, list[dict[str, Any]]] = defaultdict(list)
    person_ids: set[int] = set()
    for a in inst_data["annotations"]:
        iid = int(a["image_id"])
        anns_by_img[iid].append(a)
        if int(a["category_id"]) == 1:
            person_ids.add(iid)

    images_dir = cfg.coco_dir / "images"
    urban, neutral, rest = [], [], []
    for im in sorted(inst_data["images"], key=lambda x: int(x["id"])):
        iid = int(im["id"])
        if iid in person_ids or min(int(im["width"]), int(im["height"])) < 360:
            continue
        if not (images_dir / str(im["file_name"])).is_file():
            continue
        cids = {int(a["category_id"]) for a in anns_by_img[iid]}
        if cids & _FPI_EXCLUDE_IDS:
            rest.append(im)
        elif cids & _FPI_URBAN_IDS:
            urban.append(im)
        else:
            neutral.append(im)

    need = cfg.fpi_train_count + cfg.fpi_val_count + cfg.fpi_test_count
    selected: list[dict[str, Any]] = []
    for tier in (urban, neutral, rest):
        if len(selected) < need and tier:
            take = need - len(selected)
            selected.extend(tier[int(i)] for i in rng.permutation(len(tier))[:take])

    chosen: list[FpiPhotoRecord] = []
    for im in selected:
        iid, img_w, img_h = int(im["id"]), int(im["width"]), int(im["height"])
        fname = str(im["file_name"])
        box_norm = _sample_fpi_placement_norm(
            rng, img_w, img_h, rgb_u8=_load_rgb(images_dir / fname), anns=anns_by_img[iid]
        )
        rec = FpiPhotoRecord(
            image_id=iid, file_name=fname, width=img_w, height=img_h, placement_box_norm=box_norm
        )
        chosen.append(rec)
    m_tr, m_va = cfg.fpi_train_count, cfg.fpi_val_count
    return chosen[:m_tr], chosen[m_tr : m_tr + m_va], chosen[m_tr + m_va : need]


def build_or_load_splits(cfg: PhotoSplitConfig, *, rebuild: bool = False) -> PhotoSplitManifest:
    """Create or load frozen strictly disjoint COCO val2017 FNI and FPI train/val/test splits."""
    if cfg.split_path.is_file() and not rebuild:
        manifest = PhotoSplitManifest.model_validate_json(cfg.split_path.read_text("utf-8"))
        manifest.verify_disjoint()
        return manifest

    if not (cfg.coco_dir / _ANNOTATION_ZIP).is_file():
        raise FileNotFoundError(f"COCO annotations zip missing at {cfg.coco_dir / _ANNOTATION_ZIP}")
    with zipfile.ZipFile(cfg.coco_dir / _ANNOTATION_ZIP) as zf:
        kp_data = json.loads(zf.read(_KEYPOINTS_MEMBER))
        inst_data = json.loads(zf.read(_INSTANCES_MEMBER))

    rng = np.random.default_rng(cfg.seed)
    fni_tr, fni_va, fni_te = _select_fni_splits(kp_data, cfg, rng)
    fpi_tr, fpi_va, fpi_te = _select_fpi_splits(inst_data, cfg, rng)
    manifest = PhotoSplitManifest(
        seed=cfg.seed,
        fni_train=fni_tr,
        fni_val=fni_va,
        fni_test=fni_te,
        fpi_train=fpi_tr,
        fpi_val=fpi_va,
        fpi_test=fpi_te,
    )
    manifest.verify_disjoint()
    cfg.split_path.parent.mkdir(parents=True, exist_ok=True)
    cfg.split_path.write_text(manifest.model_dump_json(indent=2), encoding="utf-8")

    return manifest


def _fp16_hw(arr: np.ndarray, add_ch: bool = False) -> torch.Tensor:
    return torch.from_numpy((arr[None, ...] if add_ch else arr).copy()).to(torch.float16)


def prepare_fni_photo(
    record: FniPhotoRecord,
    coco_dir: Path,
    img_size: int = 640,
    *,
    remove_shirt_logo: bool = True,
) -> PreparedFniPhoto:
    """Load and pre-process one FNI person photo into letterboxed CPU fp16 tensors."""
    rgb_u8 = _load_rgb(coco_dir / "images" / record.file_name)

    orig_h, orig_w = rgb_u8.shape[:2]
    kp_orig = np.asarray(record.keypoints, dtype=np.float32).reshape(17, 3)
    person_mask_orig = rasterize_coco_polygons(record.segmentation, orig_h, orig_w)
    quad_orig = np.asarray(record.torso_quad, dtype=np.float32).reshape(4, 2)
    limb_mask_orig = build_limb_occlusion_mask(kp_orig, orig_h, orig_w, quad_orig)

    q_min, q_max = quad_orig.min(axis=0), quad_orig.max(axis=0)
    lighting = estimate_photo_lighting(
        rgb_u8,
        (float(q_min[0]), float(q_min[1]), float(q_max[0]), float(q_max[1])),
        subject_mask=person_mask_orig,
    )
    quad_poly = np.zeros((orig_h, orig_w), dtype=np.float32)
    cv2.fillPoly(quad_poly, [np.round(quad_orig).astype(np.int32)], 1.0)
    visible_shirt = quad_poly * person_mask_orig * (1.0 - limb_mask_orig)
    sh_orig, fl_orig = extract_shirt_shading_and_flow(
        rgb_u8, visible_shirt, remove_logo=remove_shirt_logo
    )

    rgb_lb, scale, pad_x, pad_y = resize_and_letterbox_np(
        rgb_u8.astype(np.float32) / 255.0, img_size, pad_value=_PAD_GRAY
    )
    pm_lb, lm_lb, sh_lb, fl_lb = (
        resize_and_letterbox_np(arr, img_size, pad_value=pv)[0]
        for arr, pv in (
            (person_mask_orig, 0.0),
            (limb_mask_orig, 0.0),
            (sh_orig, 1.0),
            (fl_orig, 0.0),
        )
    )
    h_grid, inside = compute_homography_grid(
        quad_orig * scale + np.array([pad_x, pad_y], dtype=np.float32), img_size, img_size
    )
    bx1, by1, bx2, by2 = record.bbox_xyxy
    gt_box = (bx1 * scale + pad_x, by1 * scale + pad_y, bx2 * scale + pad_x, by2 * scale + pad_y)

    return PreparedFniPhoto(
        image_id=record.image_id,
        image_srgb=_fp16_hw(rgb_lb.transpose(2, 0, 1)),
        person_mask=_fp16_hw(pm_lb, True),
        limb_mask=_fp16_hw(lm_lb, True),
        shirt_shading=_fp16_hw(sh_lb, True),
        shirt_flow=_fp16_hw(fl_lb),
        homography_grid=_fp16_hw(h_grid),
        quad_mask=_fp16_hw(inside.astype(np.float32), True),
        gt_person_box=gt_box,
        lighting=lighting,
    )


def prepare_fpi_photo(
    record: FpiPhotoRecord, coco_dir: Path, img_size: int = 640
) -> PreparedFpiPhoto:
    """Load and pre-process one person-free FPI background photo into letterboxed CPU tensors."""
    rgb_u8 = _load_rgb(coco_dir / "images" / record.file_name)

    orig_h, orig_w = rgb_u8.shape[:2]
    nx1, ny1, nx2, ny2 = record.placement_box_norm
    b0, b1, b2, b3 = nx1 * orig_w, ny1 * orig_h, nx2 * orig_w, ny2 * orig_h
    lighting = estimate_photo_lighting(rgb_u8, (b0, b1, b2, b3))
    rgb_lb, scale, pad_x, pad_y = resize_and_letterbox_np(
        rgb_u8.astype(np.float32) / 255.0, img_size, pad_value=_PAD_GRAY
    )
    nw, nh = max(1, int(round(orig_w * scale))), max(1, int(round(orig_h * scale)))
    p_box = (b0 * scale + pad_x, b1 * scale + pad_y, b2 * scale + pad_x, b3 * scale + pad_y)

    return PreparedFpiPhoto(
        image_id=record.image_id,
        image_srgb=_fp16_hw(rgb_lb.transpose(2, 0, 1)),
        valid_rect=(pad_x, pad_y, pad_x + nw, pad_y + nh),
        placement_box=p_box,
        lighting=lighting,
    )
