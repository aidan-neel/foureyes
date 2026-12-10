"""COCO val2017 real-photo records, split manifest, and prepared sample caching."""

from __future__ import annotations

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
from yolo_patch_forge.photoreal.depth_surface import MountKind, compute_foreground_occlusion_mask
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

SplitName = Literal["train", "val", "test"]
_PAD_GRAY = 114.0 / 255.0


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
    fni_test_v1_burned: list[int] = Field(default_factory=list)
    fpi_test_v1_burned: list[int] = Field(default_factory=list)

    def verify_disjoint(self) -> None:
        """Raise ValueError if any train/val/test/burned splits share an image_id."""
        for label, groups in (
            ("FNI", (self.fni_train, self.fni_val, self.fni_test, self.fni_test_v1_burned)),
            ("FPI", (self.fpi_train, self.fpi_val, self.fpi_test, self.fpi_test_v1_burned)),
        ):
            sets = [{x if isinstance(x, int) else x.image_id for x in g} for g in groups]
            for i in range(len(sets)):
                for j in range(i + 1, len(sets)):
                    if sets[i] & sets[j]:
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
    fg_occluder_mask: torch.Tensor | None = None
    mount_kind: MountKind = "wall"
    wall_depth_m: float = 2.5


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


def _fp16_hw(arr: np.ndarray, add_ch: bool = False) -> torch.Tensor:
    return torch.from_numpy((arr[None, ...] if add_ch else arr).copy()).to(torch.float16)


def prepare_fni_photo(
    record: FniPhotoRecord,
    coco_dir: Path,
    img_size: int = 640,
    *,
    remove_shirt_logo: bool = True,
    width_frac: float | None = None,
    height_aspect: float | None = None,
) -> PreparedFniPhoto:
    """Load and pre-process one FNI person photo into letterboxed CPU fp16 tensors."""
    rgb_u8 = _load_rgb(coco_dir / "images" / record.file_name)
    orig_h, orig_w = rgb_u8.shape[:2]
    kp = np.asarray(record.keypoints, dtype=np.float32).reshape(17, 3)
    person_m = rasterize_coco_polygons(record.segmentation, orig_h, orig_w)
    quad = (
        compute_torso_patch_quad(
            kp,
            orig_w,
            orig_h,
            width_frac=width_frac if width_frac is not None else 1.12,
            height_aspect=height_aspect if height_aspect is not None else 1.25,
        )
        if (width_frac is not None or height_aspect is not None)
        else np.asarray(record.torso_quad, dtype=np.float32).reshape(4, 2)
    )
    limb_m = build_limb_occlusion_mask(kp, orig_h, orig_w, quad)
    q_min, q_max = quad.min(axis=0), quad.max(axis=0)
    lighting = estimate_photo_lighting(
        rgb_u8,
        (float(q_min[0]), float(q_min[1]), float(q_max[0]), float(q_max[1])),
        subject_mask=person_m,
    )
    quad_poly = np.zeros((orig_h, orig_w), dtype=np.float32)
    cv2.fillPoly(quad_poly, [np.round(quad).astype(np.int32)], 1.0)
    sh, fl = extract_shirt_shading_and_flow(
        rgb_u8, quad_poly * person_m * (1.0 - limb_m), remove_logo=remove_shirt_logo
    )

    rgb_lb, scale, pad_x, pad_y = resize_and_letterbox_np(
        rgb_u8.astype(np.float32) / 255.0, img_size, pad_value=_PAD_GRAY
    )
    pm_lb, lm_lb, sh_lb, fl_lb = (
        resize_and_letterbox_np(arr, img_size, pad_value=pv)[0]
        for arr, pv in ((person_m, 0.0), (limb_m, 0.0), (sh, 1.0), (fl, 0.0))
    )
    h_grid, inside = compute_homography_grid(
        quad * scale + np.array([pad_x, pad_y], dtype=np.float32), img_size, img_size
    )
    bx1, by1, bx2, by2 = record.bbox_xyxy

    return PreparedFniPhoto(
        image_id=record.image_id,
        image_srgb=_fp16_hw(rgb_lb.transpose(2, 0, 1)),
        person_mask=_fp16_hw(pm_lb, True),
        limb_mask=_fp16_hw(lm_lb, True),
        shirt_shading=_fp16_hw(sh_lb, True),
        shirt_flow=_fp16_hw(fl_lb),
        homography_grid=_fp16_hw(h_grid),
        quad_mask=_fp16_hw(inside.astype(np.float32), True),
        gt_person_box=(
            bx1 * scale + pad_x,
            by1 * scale + pad_y,
            bx2 * scale + pad_x,
            by2 * scale + pad_y,
        ),
        lighting=lighting,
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
    b0, b1, b2, b3 = nx1 * orig_w, ny1 * orig_h, nx2 * orig_w, ny2 * orig_h
    lighting = estimate_photo_lighting(rgb_u8, (b0, b1, b2, b3))
    rgb_lb, scale, pad_x, pad_y = resize_and_letterbox_np(
        rgb_u8.astype(np.float32) / 255.0, img_size, pad_value=_PAD_GRAY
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
                fg_tensor = _fp16_hw(
                    resize_and_letterbox_np(fg_orig, img_size, pad_value=0.0)[0], True
                )

    return PreparedFpiPhoto(
        image_id=record.image_id,
        image_srgb=_fp16_hw(rgb_lb.transpose(2, 0, 1)),
        valid_rect=(pad_x, pad_y, pad_x + nw, pad_y + nh),
        placement_box=(
            b0 * scale + pad_x,
            b1 * scale + pad_y,
            b2 * scale + pad_x,
            b3 * scale + pad_y,
        ),
        lighting=lighting,
        fg_occluder_mask=fg_tensor,
        mount_kind=record.mount_kind,
        wall_depth_m=record.wall_depth_m,
    )
