"""COCO val2017 real-photo records, split manifest, and prepared sample caching."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import cv2
import numpy as np
import torch
from PIL import Image
from pydantic import BaseModel, ConfigDict, Field

from yolo_patch_forge.photoreal.config import PhotoSplitConfig
from yolo_patch_forge.photoreal.depth_model import DEFAULT_DEPTH_CACHE_DIR, MetricDepthEstimator
from yolo_patch_forge.photoreal.depth_surface import (
    MountKind,
    compute_fni_foreground_occluder_mask,
    compute_foreground_occlusion_mask,
)
from yolo_patch_forge.photoreal.photo_analysis import (
    PhotoLightingStats,
    build_limb_occlusion_mask,
    compute_homography_grid,
    compute_torso_patch_quad,
    estimate_photo_lighting,
    extract_shirt_shading_and_flow,
    rasterize_coco_polygons,
    resize_and_letterbox_np,
)
from yolo_patch_forge.photoreal.photo_tensors import PAD_GRAY, fp16_hw, lb_fp16
from yolo_patch_forge.photoreal.shirt_surface import (
    build_torso_height_and_uv,
    decompose_shirt_intrinsic,
    estimate_shirt_mtf_sigma,
    load_fni_depth,
    load_garment_mask,
)
from yolo_patch_forge.photoreal.surface_fit import (
    DEFAULT_SURFACE_CACHE_DIR,
    FittedShirtSurface,
    compute_image_sha256,
    fit_or_load_shirt_surface,
    surface_cache_path,
)

SplitName = Literal["train", "val", "test"]
DEFAULT_PARSING_CACHE_DIR = Path("runs/photoreal/parsing_cache/masks")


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
    mount_kind: MountKind = "wall"
    wall_depth_m: float = 2.5
    plane_abc: tuple[float, float, float] | None = None
    surface_score: float = 0.0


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
    fni_hill_val: list[FniPhotoRecord] = Field(default_factory=list)
    fni_test_v4: list[FniPhotoRecord] = Field(default_factory=list)
    fni_test_v5: list[FniPhotoRecord] = Field(default_factory=list)
    fni_test_v1_burned: list[int] = Field(default_factory=list)
    fni_test_v2_burned: list[int] = Field(default_factory=list)
    fni_test_v4_burned: list[int] = Field(default_factory=list)
    fpi_test_v1_burned: list[int] = Field(default_factory=list)
    fpi_test_v2_burned: list[int] = Field(default_factory=list)

    def photo_lists(
        self,
    ) -> tuple[tuple[str, list[FniPhotoRecord] | list[FpiPhotoRecord] | list[int]], ...]:
        """Every photo list in this manifest, labelled for error messages."""
        return (
            ("FNI train", self.fni_train),
            ("FNI val", self.fni_val),
            ("FNI test", self.fni_test),
            ("FNI hill_val", self.fni_hill_val),
            ("FNI test_v4", self.fni_test_v4),
            ("FNI test_v5", self.fni_test_v5),
            ("FNI test_v1_burned", self.fni_test_v1_burned),
            ("FNI test_v2_burned", self.fni_test_v2_burned),
            ("FNI test_v4_burned", self.fni_test_v4_burned),
            ("FPI train", self.fpi_train),
            ("FPI val", self.fpi_val),
            ("FPI test", self.fpi_test),
            ("FPI test_v1_burned", self.fpi_test_v1_burned),
            ("FPI test_v2_burned", self.fpi_test_v2_burned),
        )

    def verify_disjoint(self) -> None:
        """Raise ValueError if a photo list repeats an image_id or shares one with another list."""
        lists = self.photo_lists()
        ids = [[x if isinstance(x, int) else x.image_id for x in records] for _, records in lists]
        for (label, _), list_ids in zip(lists, ids, strict=True):
            if len(list_ids) != len(set(list_ids)):
                raise ValueError(f"{label} repeats an image_id")
        for i, (label_a, _) in enumerate(lists):
            for j in range(i + 1, len(lists)):
                if set(ids[i]) & set(ids[j]):
                    raise ValueError(f"{label_a} and {lists[j][0]} overlap on image_id")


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
    garment_mask: torch.Tensor | None = None  # (1, H, W) float16 in [0, 1]
    surface_uv_grid: torch.Tensor | None = None  # (H, W, 2) float16 in [-1, 1]
    crease_visibility: torch.Tensor | None = None  # (1, H, W) float16 in [0, 1]
    shirt_albedo_rgb: torch.Tensor | None = None  # (3, H, W) float16 linear RGB
    shirt_shading_lin: torch.Tensor | None = None  # (1, H, W) float16 linear shading
    shirt_specular: torch.Tensor | None = None  # (3, H, W) float16 linear RGB
    shirt_weave_hp: torch.Tensor | None = None  # (1, H, W) float16
    shirt_albedo_luma: float = 0.45
    shirt_mtf_sigma: float = 0.25
    wrinkle_score: float = 0.0
    shirt_shading_rgb: torch.Tensor | None = None  # (3, H, W) float16 linear irradiance
    sh_coeffs: torch.Tensor | None = None  # (9, 3) float32
    torso_depth_m: float = 2.0
    keypoints_lb: tuple[float, ...] | None = None
    arm_mask: torch.Tensor | None = None  # (1, H, W) float16
    fg_occluder_mask: torch.Tensor | None = None  # (1, H, W) float16 nearer than the torso


@dataclass(frozen=True)
class PreparedFpiPhoto:
    """Letterboxed CPU tensors for fast differentiable FPI compositing and benchmarking."""

    image_id: int
    image_srgb: torch.Tensor  # (3, H, W) float16 in [0, 1]
    valid_rect: tuple[int, int, int, int]  # (x0, y0, x1, y1) non-letterbox image area
    placement_box: tuple[float, float, float, float]  # default xyxy in letterboxed pixels
    lighting: PhotoLightingStats
    fg_occluder_mask: torch.Tensor | None = None
    mount_kind: MountKind = "wall"
    wall_depth_m: float = 2.5
    plane_abc: tuple[float, float, float] | None = None


def _load_rgb(path: Path) -> np.ndarray:
    with Image.open(path) as pil_img:
        return np.asarray(pil_img.convert("RGB"), dtype=np.uint8)


def build_or_load_splits(cfg: PhotoSplitConfig, *, rebuild: bool = False) -> PhotoSplitManifest:
    """Create or load frozen strictly disjoint COCO val2017 FNI and FPI train/val/test splits."""
    from yolo_patch_forge.photoreal.split_builder import build_or_load_splits_impl

    return build_or_load_splits_impl(cfg, rebuild=rebuild)


def carve_v2_splits(
    existing_manifest_path: Path,
    cfg: PhotoSplitConfig,
    *,
    depth_estimator: MetricDepthEstimator | None = None,
) -> PhotoSplitManifest:
    """Retire v1 test IDs to `test_v1_burned`, preserve train/val, and build v2 test splits."""
    from yolo_patch_forge.photoreal.split_builder import carve_v2_splits_impl

    return carve_v2_splits_impl(existing_manifest_path, cfg, depth_estimator=depth_estimator)


def carve_v3_fni_splits(
    existing_manifest_path: Path,
    cfg: PhotoSplitConfig,
) -> PhotoSplitManifest:
    """Retire v2 FNI test IDs to `fni_test_v2_burned` and carve wrinkled FNI `test_v3`."""
    from yolo_patch_forge.photoreal.split_builder import carve_v3_fni_splits_impl

    return carve_v3_fni_splits_impl(existing_manifest_path, cfg)


def carve_v3_fpi_poster_splits(
    existing_manifest_path: Path,
    out_manifest_path: Path,
    cfg: PhotoSplitConfig,
    *,
    depth_estimator: MetricDepthEstimator,
    side_cm: float = 101.6,
) -> PhotoSplitManifest:
    """Retire v2 FPI test IDs and carve non-overhanging `side_cm` wall-poster FPI splits."""
    from yolo_patch_forge.photoreal.split_builder import carve_v3_fpi_poster_splits_impl

    return carve_v3_fpi_poster_splits_impl(
        existing_manifest_path,
        out_manifest_path,
        cfg,
        depth_estimator=depth_estimator,
        side_cm=side_cm,
    )


def _scale_box(
    box: tuple[float, float, float, float], scale: float, pad_x: int, pad_y: int
) -> tuple[float, float, float, float]:
    return (
        box[0] * scale + pad_x,
        box[1] * scale + pad_y,
        box[2] * scale + pad_x,
        box[3] * scale + pad_y,
    )


def _can_write_cache(cache_dir: Path) -> bool:
    try:
        cache_dir.mkdir(parents=True, exist_ok=True)
        return os.access(cache_dir, os.W_OK)
    except OSError:
        return False


def prepare_fni_photo(
    record: FniPhotoRecord,
    coco_dir: Path,
    img_size: int = 640,
    *,
    remove_shirt_logo: bool = True,
    width_frac: float | None = None,
    height_aspect: float | None = None,
    depth_cache_dir: Path = DEFAULT_DEPTH_CACHE_DIR,
    parsing_cache_dir: Path = DEFAULT_PARSING_CACHE_DIR,
    surface_cache_dir: Path = DEFAULT_SURFACE_CACHE_DIR,
    use_surface_cache: bool = True,
    surface_device: str = "cpu",
    extra_fg_mask: np.ndarray | None = None,
) -> PreparedFniPhoto:
    """Load and pre-process one FNI person photo into letterboxed CPU fp16 tensors."""
    img_path = coco_dir / "images" / record.file_name
    rgb_full = _load_rgb(img_path)
    orig_h, orig_w = rgb_full.shape[:2]
    kp_orig = np.asarray(record.keypoints, dtype=np.float32).reshape(17, 3)
    quad_orig = (
        compute_torso_patch_quad(
            kp_orig,
            orig_w,
            orig_h,
            width_frac=width_frac if width_frac is not None else 1.12,
            height_aspect=height_aspect if height_aspect is not None else 1.25,
        )
        if (width_frac is not None or height_aspect is not None)
        else np.asarray(record.torso_quad, dtype=np.float32).reshape(4, 2)
    )
    sha = compute_image_sha256(rgb_full, img_path) if use_surface_cache else ""
    work_cap = max(img_size, 1024)
    w_sc = min(1.0, float(work_cap) / max(orig_h, orig_w))
    wh, ww = max(1, round(orig_h * w_sc)), max(1, round(orig_w * w_sc))
    rgb_u8 = (
        cv2.resize(rgb_full, (ww, wh), interpolation=cv2.INTER_AREA) if w_sc < 1.0 else rgb_full
    )
    kp = kp_orig.copy()
    kp[:, :2] *= w_sc
    quad = quad_orig * w_sc
    seg_scaled = [[v * w_sc for v in poly] for poly in record.segmentation]
    person_m = rasterize_coco_polygons(seg_scaled, wh, ww)
    limb_m = build_limb_occlusion_mask(kp, wh, ww, quad)
    q_min, q_max = quad.min(axis=0), quad.max(axis=0)
    torso_box = (float(q_min[0]), float(q_min[1]), float(q_max[0]), float(q_max[1]))
    lighting = estimate_photo_lighting(rgb_u8, torso_box, subject_mask=person_m)
    quad_poly = np.zeros((wh, ww), dtype=np.float32)
    cv2.fillPoly(quad_poly, [np.round(quad).astype(np.int32)], 1.0)
    f_sc = min(1.0, 640.0 / max(wh, ww))
    if f_sc < 1.0:
        fh, fw = max(1, round(wh * f_sc)), max(1, round(ww * f_sc))
        sh, fl = extract_shirt_shading_and_flow(
            cv2.resize(rgb_u8, (fw, fh), interpolation=cv2.INTER_AREA),
            cv2.resize(
                quad_poly * person_m * (1.0 - limb_m), (fw, fh), interpolation=cv2.INTER_AREA
            ),
            remove_logo=remove_shirt_logo,
        )
    else:
        sh, fl = extract_shirt_shading_and_flow(
            rgb_u8, quad_poly * person_m * (1.0 - limb_m), remove_logo=remove_shirt_logo
        )

    garment_m = load_garment_mask(record.image_id, wh, ww, person_m, limb_m, parsing_cache_dir)
    c_path = surface_cache_path(sha, quad_orig, surface_cache_dir) if use_surface_cache else None
    fitted: FittedShirtSurface | None = None
    depth_m_loaded: np.ndarray | None = None
    if c_path is not None:
        is_real = min(orig_h, orig_w) >= 256 and record.image_id != 0
        if c_path.is_file():
            from yolo_patch_forge.photoreal.surface_fit import _load_cache

            fitted = _load_cache(c_path, wh, ww)
        elif is_real and _can_write_cache(surface_cache_dir):
            depth_m_loaded = load_fni_depth(record.image_id, quad, wh, ww, depth_cache_dir)
            use_gpu = surface_device.startswith("cuda") and torch.cuda.is_available()
            fitted = fit_or_load_shirt_surface(
                rgb_u8,
                garment_m,
                quad,
                lighting,
                depth_m_loaded,
                image_sha256=sha,
                cache_dir=surface_cache_dir,
                device=surface_device,
                sfs_steps=100 if use_gpu else 60,
            )

    if fitted is not None:
        uv_np, crease_np = fitted.surface_uv_grid, fitted.crease_visibility
        alb_np, spec_np, weave_np = fitted.albedo_rgb, fitted.specular_rgb, fitted.weave_hp
        s_rgb = fitted.shading_rgb
        s_lum = 0.2126 * s_rgb[..., 0] + 0.7152 * s_rgb[..., 1] + 0.0722 * s_rgb[..., 2]
        sh_lin_np = np.clip(s_lum / max(lighting.exposure_scale, 0.1), 0.08, 2.4).astype(np.float32)
        alb_luma, mtf_sigma = fitted.shirt_albedo_luma, fitted.shirt_mtf_sigma
        w_score, sh_rgb_t = fitted.wrinkle_score, lb_fp16(s_rgb, img_size, 1.0, chw=True)
        sh_coeffs_t = torch.from_numpy(fitted.sh_coeffs).float()
    else:
        if depth_m_loaded is None:
            depth_m_loaded = load_fni_depth(record.image_id, quad, wh, ww, depth_cache_dir)
        intr = decompose_shirt_intrinsic(rgb_u8, garment_m, remove_logo=remove_shirt_logo)
        surf = build_torso_height_and_uv(
            quad, wh, ww, garment_m, intr.shading_lin, lighting.light_dir_xy, depth_m_loaded
        )
        uv_np, crease_np = surf.surface_uv_grid, surf.crease_visibility
        alb_np, sh_lin_np = intr.albedo_rgb, intr.shading_lin
        spec_np, weave_np = intr.specular_rgb, intr.weave_hp
        alb_luma = intr.shirt_albedo_luma
        mtf_sigma = estimate_shirt_mtf_sigma(rgb_u8, garment_m, torso_box)
        w_score, sh_rgb_t, sh_coeffs_t = intr.wrinkle_score, None, None

    d_cache = depth_cache_dir / f"coco_{record.image_id}.npy"
    torso_depth, d_raw = 2.0, None
    if d_cache.is_file():
        d_raw = (
            depth_m_loaded
            if depth_m_loaded is not None
            else load_fni_depth(record.image_id, quad, wh, ww, depth_cache_dir)
        )
        q_mask = quad_poly > 0.5
        if q_mask.any():
            torso_depth = float(np.clip(np.median(d_raw[q_mask]), 0.5, 10.0))
    fg_occ_np = extra_fg_mask
    if d_raw is not None:
        depth_occ = compute_fni_foreground_occluder_mask(d_raw, torso_depth, person_m)
        fg_occ_np = depth_occ if fg_occ_np is None else np.maximum(fg_occ_np, depth_occ)

    rgb_lb, scale, pad_x, pad_y = resize_and_letterbox_np(
        rgb_u8.astype(np.float32) / 255.0, img_size, pad_value=PAD_GRAY
    )
    h_grid, inside = compute_homography_grid(
        quad * scale + np.array([pad_x, pad_y], dtype=np.float32), img_size, img_size
    )
    kp_lb = kp.copy()
    kp_lb[:, 0], kp_lb[:, 1] = kp[:, 0] * scale + pad_x, kp[:, 1] * scale + pad_y
    limb_t = lb_fp16(limb_m, img_size, 0.0, add_ch=True)
    arm_p = next(
        (
            p
            for p in (
                parsing_cache_dir / f"coco_{record.image_id}_arm.png",
                parsing_cache_dir.parent / "arms" / f"coco_{record.image_id}.png",
            )
            if p.is_file()
        ),
        None,
    )
    arm_t = limb_t
    if arm_p is not None and (raw_arm := cv2.imread(str(arm_p), cv2.IMREAD_GRAYSCALE)) is not None:
        if raw_arm.shape != (wh, ww):
            raw_arm = cv2.resize(raw_arm, (ww, wh), interpolation=cv2.INTER_LINEAR)
        arm_t = lb_fp16(
            (raw_arm.astype(np.float32) / 255.0).clip(0.0, 1.0), img_size, 0.0, add_ch=True
        )
    bx_scale = scale * w_sc

    return PreparedFniPhoto(
        image_id=record.image_id,
        image_srgb=fp16_hw(rgb_lb.transpose(2, 0, 1)),
        person_mask=lb_fp16(person_m, img_size, 0.0, add_ch=True),
        limb_mask=limb_t,
        shirt_shading=lb_fp16(sh, img_size, 1.0, add_ch=True),
        shirt_flow=lb_fp16(fl, img_size, 0.0),
        homography_grid=fp16_hw(h_grid),
        quad_mask=fp16_hw(inside.astype(np.float32), True),
        gt_person_box=_scale_box(record.bbox_xyxy, bx_scale, pad_x, pad_y),
        lighting=lighting,
        garment_mask=lb_fp16(garment_m, img_size, 0.0, add_ch=True),
        surface_uv_grid=fp16_hw(resize_and_letterbox_np(uv_np, img_size, pad_value=0.0)[0]),
        crease_visibility=lb_fp16(crease_np, img_size, 1.0, add_ch=True),
        shirt_albedo_rgb=lb_fp16(alb_np, img_size, 0.45, chw=True),
        shirt_shading_lin=lb_fp16(sh_lin_np, img_size, 1.0, add_ch=True),
        shirt_specular=lb_fp16(spec_np, img_size, 0.0, chw=True),
        shirt_weave_hp=lb_fp16(weave_np, img_size, 1.0, add_ch=True),
        shirt_albedo_luma=alb_luma,
        shirt_mtf_sigma=mtf_sigma,
        wrinkle_score=w_score,
        shirt_shading_rgb=sh_rgb_t,
        sh_coeffs=sh_coeffs_t,
        torso_depth_m=torso_depth,
        keypoints_lb=tuple(float(v) for v in kp_lb.reshape(-1)),
        arm_mask=arm_t,
        fg_occluder_mask=(
            lb_fp16(fg_occ_np, img_size, 0.0, add_ch=True) if fg_occ_np is not None else None
        ),
    )


def prepare_fpi_photo(
    record: FpiPhotoRecord,
    coco_dir: Path,
    img_size: int = 640,
    *,
    depth_cache_dir: Path = DEFAULT_DEPTH_CACHE_DIR,
) -> PreparedFpiPhoto:
    """Load and pre-process one person-free FPI background photo into letterboxed CPU tensors."""
    rgb_u8 = _load_rgb(coco_dir / "images" / record.file_name)
    orig_h, orig_w = rgb_u8.shape[:2]
    nx1, ny1, nx2, ny2 = record.placement_box_norm
    raw_box = (nx1 * orig_w, ny1 * orig_h, nx2 * orig_w, ny2 * orig_h)
    lighting = estimate_photo_lighting(rgb_u8, raw_box)
    rgb_lb, scale, pad_x, pad_y = resize_and_letterbox_np(
        rgb_u8.astype(np.float32) / 255.0, img_size, pad_value=PAD_GRAY
    )
    nw, nh = max(1, int(round(orig_w * scale))), max(1, int(round(orig_h * scale)))

    fg_tensor: torch.Tensor | None = None
    if record.plane_abc is not None:
        depth_path = depth_cache_dir / f"coco_{record.image_id}.npy"
        if depth_path.is_file():
            depth_m = np.load(depth_path).astype(np.float32)
            if depth_m.shape == (orig_h, orig_w):
                fg_orig = compute_foreground_occlusion_mask(
                    depth_m, record.plane_abc, record.wall_depth_m
                )
                fg_tensor = lb_fp16(fg_orig, img_size, 0.0, add_ch=True)

    return PreparedFpiPhoto(
        image_id=record.image_id,
        image_srgb=fp16_hw(rgb_lb.transpose(2, 0, 1)),
        valid_rect=(pad_x, pad_y, pad_x + nw, pad_y + nh),
        placement_box=_scale_box(raw_box, scale, pad_x, pad_y),
        lighting=lighting,
        fg_occluder_mask=fg_tensor,
        mount_kind=record.mount_kind,
        wall_depth_m=record.wall_depth_m,
        plane_abc=record.plane_abc,
    )
