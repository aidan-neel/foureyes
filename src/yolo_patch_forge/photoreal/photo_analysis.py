"""Pure geometry and image-analysis primitives for real-photo cloth compositing."""

from __future__ import annotations

import math

import cv2
import numpy as np
import torch

from yolo_patch_forge.photoreal.photo_lighting import (
    PhotoLightingStats,
    estimate_photo_lighting,
    srgb_np_to_linear,
)

__all__ = (
    "PhotoLightingStats",
    "bbox_iou_xyxy",
    "build_limb_occlusion_mask",
    "compute_homography_grid",
    "compute_shirt_plainness_score",
    "compute_torso_patch_quad",
    "estimate_photo_lighting",
    "extract_shirt_shading_and_flow",
    "photo_color_and_shirt_luma",
    "rasterize_coco_polygons",
    "resize_and_letterbox_np",
    "srgb_np_to_linear",
    "tensor_gaussian_blur",
)

# COCO 17-keypoint indices
KP_LEFT_SHOULDER = 5
KP_RIGHT_SHOULDER = 6
KP_LEFT_ELBOW = 7
KP_RIGHT_ELBOW = 8
KP_LEFT_WRIST = 9
KP_RIGHT_WRIST = 10
KP_LEFT_HIP = 11
KP_RIGHT_HIP = 12


def compute_homography_grid(
    quad_px: np.ndarray, img_h: int, img_w: int
) -> tuple[np.ndarray, np.ndarray]:
    """Compute a `(img_h, img_w, 2)` grid in `[-1, 1]` sampling a `[0, 1]^2` drape onto `quad_px`.

    Also returns a `(img_h, img_w)` boolean inside-quad mask.
    `quad_px` has shape `(4, 2)` in clockwise order: `(TL, TR, BR, BL)` in pixel coordinates.
    """
    src = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]], dtype=np.float32)
    h_inv = cv2.getPerspectiveTransform(np.asarray(quad_px, dtype=np.float32).reshape(4, 2), src)
    ys, xs = np.meshgrid(
        np.arange(img_h, dtype=np.float32) + 0.5,
        np.arange(img_w, dtype=np.float32) + 0.5,
        indexing="ij",
    )
    warped = np.stack((xs, ys, np.ones_like(xs)), axis=-1) @ h_inv.T
    uv = warped[..., :2] / np.where(np.abs(warped[..., 2:3]) > 1e-6, warped[..., 2:3], 1e-6)
    inside = (uv[..., 0] >= 0.0) & (uv[..., 0] <= 1.0) & (uv[..., 1] >= 0.0) & (uv[..., 1] <= 1.0)
    return (np.clip(uv, -0.05, 1.05) * 2.0 - 1.0).astype(np.float32), inside


def compute_torso_patch_quad(
    keypoints: np.ndarray,
    img_w: int,
    img_h: int,
    *,
    width_frac: float = 1.12,
    top_offset_frac: float = 0.06,
    height_aspect: float = 1.25,
) -> np.ndarray:
    """Derive a clockwise `(4, 2)` full-shirt quad `(TL, TR, BR, BL)` from COCO keypoints.

    Handles both front-facing and back-facing people cleanly by ordering left/right in image X.
    Maintains a physically plausible 40x50 cm aspect (`height_aspect=1.25`) spanning collar to hem.
    """
    kp = np.asarray(keypoints, dtype=np.float32).reshape(17, 3)
    s_a, s_b = kp[KP_LEFT_SHOULDER, :2], kp[KP_RIGHT_SHOULDER, :2]
    h_a, h_b = kp[KP_LEFT_HIP, :2], kp[KP_RIGHT_HIP, :2]

    sh_l, sh_r = (s_a, s_b) if s_a[0] <= s_b[0] else (s_b, s_a)
    hip_l, hip_r = (h_a, h_b) if h_a[0] <= h_b[0] else (h_b, h_a)
    sh_mid, hip_mid = 0.5 * (sh_l + sh_r), 0.5 * (hip_l + hip_r)
    sh_vec, hip_vec, torso_vec = sh_r - sh_l, hip_r - hip_l, hip_mid - sh_mid
    sh_span, torso_len = float(np.linalg.norm(sh_vec)), float(np.linalg.norm(torso_vec))
    target_h_frac = min(
        0.90, max(0.62, (height_aspect * width_frac * sh_span) / max(torso_len, 1e-4))
    )
    v0 = float(np.clip(top_offset_frac, 0.05, 0.22))
    v1 = min(0.96, v0 + target_h_frac)

    def _row_pair(v: float) -> tuple[np.ndarray, np.ndarray]:
        center = sh_mid + v * torso_vec
        row_vec = (1.0 - v) * sh_vec + v * hip_vec
        half = 0.5 * width_frac * row_vec
        return center - half, center + half

    tl, tr = _row_pair(v0)
    bl, br = _row_pair(v1)
    quad = np.stack((tl, tr, br, bl), axis=0).astype(np.float32)
    quad[:, 0] = np.clip(quad[:, 0], 0.0, float(img_w - 1))
    quad[:, 1] = np.clip(quad[:, 1], 0.0, float(img_h - 1))

    return quad


def rasterize_coco_polygons(polygons: list[list[float]], img_h: int, img_w: int) -> np.ndarray:
    """Rasterize COCO segmentation polygon lists into a float32 mask in `[0, 1]`."""
    mask = np.zeros((img_h, img_w), dtype=np.uint8)
    for poly in polygons:
        if len(poly) >= 6:
            cv2.fillPoly(
                mask,
                [np.round(np.asarray(poly, dtype=np.float32).reshape(-1, 2)).astype(np.int32)],
                255,
            )
    return mask.astype(np.float32) / 255.0


def _draw_tapered_capsule(
    canvas: np.ndarray, p0: np.ndarray, p1: np.ndarray, r0: float, r1: float
) -> None:
    steps = max(int(math.ceil(float(np.linalg.norm(p1 - p0)) / max(min(r0, r1) * 0.4, 1.0))), 2)
    for t in np.linspace(0.0, 1.0, steps):
        pt = p0 * (1.0 - t) + p1 * t
        cv2.circle(
            canvas,
            (int(round(pt[0])), int(round(pt[1]))),
            max(int(round(r0 * (1.0 - t) + r1 * t)), 1),
            255,
            -1,
        )


def build_limb_occlusion_mask(
    keypoints: np.ndarray, img_h: int, img_w: int, torso_quad: np.ndarray
) -> np.ndarray:
    """Build a soft float32 `[0, 1]` mask for forearms/hands/crossing arms occluding the torso."""
    kp = np.asarray(keypoints, dtype=np.float32).reshape(17, 3)
    torso_w = float(np.linalg.norm(torso_quad[1] - torso_quad[0]))
    base_r = max(0.145 * torso_w, 4.5)
    canvas = np.zeros((img_h, img_w), dtype=np.uint8)
    torso_x0, torso_x1 = (
        float(torso_quad[:, 0].min()) + 0.12 * torso_w,
        float(torso_quad[:, 0].max()) - 0.12 * torso_w,
    )

    for sh_i, el_i, wr_i in (
        (KP_LEFT_SHOULDER, KP_LEFT_ELBOW, KP_LEFT_WRIST),
        (KP_RIGHT_SHOULDER, KP_RIGHT_ELBOW, KP_RIGHT_WRIST),
    ):
        sh, el, wr = kp[sh_i], kp[el_i], kp[wr_i]
        if el[2] > 0 and wr[2] > 0:
            _draw_tapered_capsule(canvas, el[:2], wr[:2], base_r * 1.10, base_r * 0.88)
            hand_vec = wr[:2] - el[:2]
            hand_len = float(np.linalg.norm(hand_vec))
            if hand_len > 1.0:
                h_dir = hand_vec / hand_len
                _draw_tapered_capsule(
                    canvas, wr[:2], wr[:2] + h_dir * (base_r * 1.25), base_r * 0.96, base_r * 0.92
                )
                tip = wr[:2] + h_dir * (base_r * 1.75)
                cv2.circle(
                    canvas,
                    (int(round(tip[0])), int(round(tip[1]))),
                    max(int(round(base_r * 0.72)), 2),
                    255,
                    -1,
                )
        # An arm hanging at the side projects its elbow outside the torso; only a lifted or
        # closed arm puts the elbow over the chest, and only then may it occlude the print.
        if sh[2] > 0 and el[2] > 0 and torso_x0 <= float(el[0]) <= torso_x1:
            _draw_tapered_capsule(
                canvas, sh[:2] * 0.58 + el[:2] * 0.42, el[:2], base_r * 1.10, base_r * 1.05
            )

    mask = canvas.astype(np.float32) / 255.0
    blur_sigma = max(0.0014 * max(img_h, img_w), 0.75)
    ksize = int(round(blur_sigma * 4.0)) * 2 + 1
    if mask.max() > 0.0:
        mask = cv2.GaussianBlur(mask, (ksize, ksize), blur_sigma)
    return np.clip(mask, 0.0, 1.0)


def _quad_inside(shape_hw: tuple[int, int], quad_px: np.ndarray) -> np.ndarray:
    mask = np.zeros(shape_hw, dtype=np.uint8)
    cv2.fillPoly(mask, [np.round(quad_px).astype(np.int32)], 255)
    return mask > 0


def _grad_mag(gray: np.ndarray) -> np.ndarray:
    return np.hypot(
        cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    )


def photo_color_and_shirt_luma(
    rgb_u8: np.ndarray, quad_px: np.ndarray
) -> tuple[float, float, float]:
    """Return `(mean_channel_diff_u8, median_shirt_srgb_luma, sharpness_e_raw)`."""
    rgb_f = rgb_u8.astype(np.float32)
    sat = float(
        np.mean(np.abs(rgb_f[..., 0] - rgb_f[..., 1]) + np.abs(rgb_f[..., 1] - rgb_f[..., 2]))
    )
    gray = cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    e_raw = float(np.mean(np.abs(gray - cv2.GaussianBlur(gray, (3, 3), 0.8))))
    inside = _quad_inside(rgb_u8.shape[:2], quad_px)
    if not inside.any():
        return sat, 0.0, e_raw
    srgb = rgb_f[inside] / 255.0
    return (
        sat,
        float(np.median(0.2126 * srgb[:, 0] + 0.7152 * srgb[:, 1] + 0.0722 * srgb[:, 2])),
        e_raw,
    )


def compute_shirt_plainness_score(rgb_u8: np.ndarray, quad_px: np.ndarray) -> float:
    """Lower score = plainer, sharp, well-lit color shirt inside `quad_px`."""
    inside = _quad_inside(rgb_u8.shape[:2], quad_px)
    if not inside.any():
        return 10.0

    sat, med_luma, e_raw = photo_color_and_shirt_luma(rgb_u8, quad_px)
    gray = cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    grad = _grad_mag(gray)
    lab = cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2LAB).astype(np.float32) / 255.0
    color_std = float(np.std(lab[inside, 1]) + np.std(lab[inside, 2]))
    tone_pen = (
        (0.18 - med_luma) * 14.0 + (2.5 if med_luma < 0.12 else 0.0)
        if med_luma < 0.18
        else (med_luma - 0.88) * 14.0
        if med_luma > 0.88
        else max(0.0, 0.28 - med_luma) * 1.6
    )
    gmean = float(np.mean(grad[inside]))
    return (
        gmean * 2.5
        + color_std * 3.0
        + max(0.0, 5.0 - sat) * 1.2
        + max(0.0, 0.012 - e_raw) * 180.0
        + tone_pen
    )


def _ksize(sigma: float) -> tuple[int, int]:
    k = int(round(sigma * 3.0)) * 2 + 1
    return (k, k)


def extract_shirt_shading_and_flow(
    rgb_u8: np.ndarray,
    torso_mask: np.ndarray,
    *,
    remove_logo: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute real-shirt intrinsic shading `(H, W)` and fold displacement flow `(H, W, 2)`.

    When `remove_logo=True`, anomalous high-contrast ink/logo pixels inside the torso are
    inpainted out of the luminance shading field so old T-shirt logos do not bleed through
    the printed patch while natural folds, cotton micro-weave, and shadows are preserved.
    """
    h, w = rgb_u8.shape[:2]
    rgb_lin = srgb_np_to_linear(rgb_u8.astype(np.float32) / 255.0)
    luma = 0.2126 * rgb_lin[..., 0] + 0.7152 * rgb_lin[..., 1] + 0.0722 * rgb_lin[..., 2]
    valid = torso_mask > 0.35

    if not valid.any():
        return np.ones((h, w), dtype=np.float32), np.zeros((h, w, 2), dtype=np.float32)

    luma_clean = luma.copy()
    if remove_logo:
        lab = cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2LAB).astype(np.float32)
        med_ab = np.median(lab[valid, 1:], axis=0)
        med_l = float(np.median(lab[valid, 0]))
        chroma_dist = np.linalg.norm(lab[..., 1:] - med_ab[None, None, :], axis=-1)
        l_dev = np.abs(lab[..., 0] - med_l)
        sharp = _grad_mag(luma) > 0.14
        logo_mask = valid & ((chroma_dist > 22.0) | ((l_dev > 48.0) & sharp))
        logo_frac = float(logo_mask.sum()) / max(float(valid.sum()), 1.0)
        if 0.005 < logo_frac < 0.55:
            logo_u8 = cv2.dilate(logo_mask.astype(np.uint8) * 255, np.ones((5, 5), np.uint8))
            luma_u8 = np.clip(luma * 255.0, 0, 255).astype(np.uint8)
            inpainted = (
                cv2.inpaint(luma_u8, logo_u8, 7, cv2.INPAINT_TELEA).astype(np.float32) / 255.0
            )
            rep = logo_u8 > 0
            luma_clean[rep] = inpainted[rep]

    sigma_s = max(min(h, w) * 0.0040, 1.0)
    luma_smooth = cv2.GaussianBlur(luma_clean, _ksize(sigma_s), sigma_s)
    sigma_c = max(min(h, w) * 0.045, 7.0)
    luma_coarse = cv2.GaussianBlur(luma_smooth, _ksize(sigma_c), sigma_c)

    base_luma = float(np.percentile(luma_smooth[valid], 65))
    safe_base = max(base_luma, 0.08)
    coarse_sh = np.clip(1.0 + 0.95 * (luma_coarse / safe_base - 1.0), 0.20, 1.85)
    fold_sh = np.clip(1.0 + 1.70 * (luma_smooth / np.maximum(luma_coarse, 0.03) - 1.0), 0.22, 1.90)
    snr_trust = float(np.clip((base_luma - 0.05) / 0.15, 0.0, 1.0))
    weave = np.clip((luma_clean - luma_smooth) / safe_base, -0.15, 0.15)
    shading = np.clip(coarse_sh * fold_sh + 0.60 * snr_trust * weave, 0.15, 1.98).astype(np.float32)
    if base_luma < 0.08:
        t = base_luma / 0.08
        shading = (t * shading + (1.0 - t) * np.clip(shading, 0.65, 1.25)).astype(np.float32)

    sigma_1, sigma_2 = max(min(h, w) * 0.008, 1.5), max(min(h, w) * 0.024, 3.5)
    log_l = np.log(np.clip(luma_smooth, 0.02, 1.5))
    b1 = cv2.GaussianBlur(log_l, _ksize(sigma_1), sigma_1)
    b2 = cv2.GaussianBlur(log_l, _ksize(sigma_2), sigma_2)
    log_band = 0.55 * (log_l - b1) + 0.65 * (b1 - b2)
    fx = cv2.Sobel(log_band, cv2.CV_32F, 1, 0, ksize=3)
    fy = cv2.Sobel(log_band, cv2.CV_32F, 0, 1, ksize=3)
    scale = float(np.percentile(np.hypot(fx[valid], fy[valid]), 90)) + 1e-4
    flow = np.clip(
        np.stack((fx / scale, fy / scale), axis=-1) * (0.45 + 0.55 * snr_trust), -1.0, 1.0
    )
    flow = cv2.GaussianBlur(flow * valid[..., None].astype(np.float32), _ksize(sigma_s), sigma_s)

    return shading, flow.astype(np.float32)


def bbox_iou_xyxy(
    a: tuple[float, float, float, float], b: tuple[float, float, float, float]
) -> float:
    """Intersection-over-Union of two `(x1, y1, x2, y2)` bounding boxes."""
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    inter = max(0.0, min(ax2, bx2) - max(ax1, bx1)) * max(0.0, min(ay2, by2) - max(ay1, by1))
    if inter <= 0.0:
        return 0.0
    ua = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1) + max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    return inter / max(ua - inter, 1e-8)


def resize_and_letterbox_np(
    arr: np.ndarray, img_size: int, *, pad_value: float = 0.0, interpolation: int = cv2.INTER_LINEAR
) -> tuple[np.ndarray, float, int, int]:
    """Letterbox an `(H, W)` or `(H, W, C)` numpy array to `(img_size, img_size, ...)`."""
    h, w = arr.shape[:2]
    scale = img_size / float(max(h, w))
    nw, nh = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
    resized = cv2.resize(arr, (nw, nh), interpolation=interpolation)
    pad_x, pad_y = (img_size - nw) // 2, (img_size - nh) // 2
    shape = (img_size, img_size) if arr.ndim == 2 else (img_size, img_size, arr.shape[2])
    canvas = np.full(shape, pad_value, dtype=arr.dtype)
    canvas[pad_y : pad_y + nh, pad_x : pad_x + nw] = resized
    return canvas, scale, pad_x, pad_y


def tensor_gaussian_blur(img: torch.Tensor, sigma: float) -> torch.Tensor:
    """Separable differentiable Gaussian blur for `(B, C, H, W)` tensors."""
    if sigma < 0.25:
        return img
    rad = max(1, min(int(math.ceil(2.5 * sigma)), min(img.shape[-2:]) - 1))
    coords = torch.arange(-rad, rad + 1, device=img.device, dtype=img.dtype)
    k = torch.exp(-(coords * coords) / (2.0 * sigma * sigma))
    k = k / k.sum()
    c = img.shape[1]
    padded = torch.nn.functional.pad(img, (rad, rad, rad, rad), mode="reflect")
    blurred = torch.nn.functional.conv2d(padded, k.view(1, 1, 1, -1).expand(c, 1, 1, -1), groups=c)
    return torch.nn.functional.conv2d(blurred, k.view(1, 1, -1, 1).expand(c, 1, -1, 1), groups=c)
