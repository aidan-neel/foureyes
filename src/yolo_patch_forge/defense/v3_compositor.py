"""Matched physical-transfer compositor for defense v3 patches and benign textures."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from yolo_patch_forge.defense.v4_physical_aug import (
    apply_v4_post_composite,
    apply_v4_pre_warp,
)

Box = tuple[float, float, float, float]
SIZE_BUCKET_RANGES: dict[str, tuple[float, float]] = {
    "tiny": (12.0, 24.0),
    "small": (24.0, 48.0),
    "medium": (48.0, 96.0),
    "large": (96.0, 220.0),
}
SIZE_BUCKET_PROBS: tuple[tuple[str, float], ...] = (
    ("tiny", 0.20),
    ("small", 0.25),
    ("medium", 0.30),
    ("large", 0.25),
)
SHAPE_PROBS: tuple[tuple[str, float], ...] = (
    ("quad", 0.50),
    ("circle", 0.25),
    ("ellipse", 0.15),
    ("polygon", 0.10),
)
INK_FLOOR, INK_CEIL = 0.04, 0.92
MIN_VISIBLE_PIXELS = 100
MIN_GEOMETRY_PIXELS = 120


@dataclass(frozen=True)
class PhysicalCompositeSpec:
    """Every sampled physical-print and optics parameter used for one composite."""

    size_bucket: str
    size: float
    shape: str
    center: tuple[float, float]
    rotation_deg: float
    corner_jitter: float
    paper_border: bool
    border_frac: float
    occluder: bool
    occluder_fraction: float
    occluder_angle: float
    occluder_offset: float
    occluder_kind: str
    ink_floor: float
    ink_ceil: float
    wb_gain: tuple[float, float, float]
    contrast: float
    saturation: float
    uneven_light: bool
    light_strength: float
    light_angle: float
    blur_sigma: float
    grayscale: bool
    jpeg_quality: int | None
    noise_std: float | None


def _weighted_choice(rng: np.random.Generator, choices: tuple[tuple[str, float], ...]) -> str:
    value = rng.uniform()
    for name, weight in choices:
        if value < weight:
            return name
        value -= weight

    return choices[-1][0]


def _clamp_center(value: float, low: float, high: float) -> float:
    return 0.5 * (low + high) if high <= low else float(np.clip(value, low, high))


def _sample_spec(
    rng: np.random.Generator,
    anchor: Box | None,
    bounds: Box,
    size_bucket: str | None,
    shape: str | None,
    apply_post: bool,
    v4_physical: bool = False,
) -> PhysicalCompositeSpec:
    left, top, right, bottom = bounds
    bucket = size_bucket or ("v4" if v4_physical else _weighted_choice(rng, SIZE_BUCKET_PROBS))
    if v4_physical and size_bucket is None:
        size = float(np.exp(rng.uniform(np.log(24.0), np.log(420.0))))
    elif bucket in SIZE_BUCKET_RANGES:
        low, high = SIZE_BUCKET_RANGES[bucket]
        size = float(rng.uniform(low, high))
    else:
        raise ValueError(f"unknown size bucket {bucket!r}")
    limit = min(right - left, bottom - top) * 0.95
    if anchor is not None:
        ax1, ay1, ax2, ay2 = anchor
        limit = min(limit, max(ax2 - ax1, ay2 - ay1, 1.0))
    if limit > 0:
        size = min(size, limit)
    shape_name = shape or _weighted_choice(rng, SHAPE_PROBS)
    if shape_name not in {"quad", "circle", "ellipse", "polygon"}:
        raise ValueError(f"unknown shape {shape_name!r}")
    half = size * 0.35
    lo_x, hi_x = min(left + half, right - half), max(left + half, right - half)
    lo_y, hi_y = min(top + half, bottom - half), max(top + half, bottom - half)
    if anchor is not None:
        ax1, ay1, ax2, ay2 = anchor
        alx, ahx = max(lo_x, min(ax1, ax2)), min(hi_x, max(ax1, ax2))
        aly, ahy = max(lo_y, min(ay1, ay2)), min(hi_y, max(ay1, ay2))
        lo_x, hi_x = (alx, ahx) if alx <= ahx else (min(alx, ahx), min(alx, ahx))
        lo_y, hi_y = (aly, ahy) if aly <= ahy else (min(aly, ahy), min(aly, ahy))
    cx = lo_x if lo_x >= hi_x else _clamp_center(rng.uniform(lo_x, hi_x), lo_x, hi_x)
    cy = lo_y if lo_y >= hi_y else _clamp_center(rng.uniform(lo_y, hi_y), lo_y, hi_y)
    if shape_name == "quad":
        rotation = float(rng.uniform(-25.0, 25.0))
    elif shape_name == "ellipse":
        rotation = float(rng.uniform(-180.0, 180.0))
    else:
        rotation = float(rng.uniform(-35.0, 35.0))
    jitter = float(rng.uniform(0.04, 0.18))
    paper_border = shape_name == "quad" and rng.uniform() < (0.40 if v4_physical else 0.25)
    if paper_border:
        border_frac = float(rng.uniform(0.03, 0.25) if v4_physical else rng.uniform(0.025, 0.075))
    else:
        border_frac = 0.0
    occluder = rng.uniform() < 0.25
    occ_fraction = float(rng.uniform(0.05, 0.40)) if occluder else 0.0
    occ_angle = float(rng.uniform(0.0, np.pi)) if occluder else 0.0
    occ_offset = float(rng.uniform(-0.35, 0.35)) if occluder else 0.0
    occ_kind = str(rng.choice(("bar", "arm", "strap", "shadow"))) if occluder else "none"
    temp = float(rng.uniform(-1.0, 1.0)) * 0.055
    contrast = float(rng.uniform(0.35, 1.10)) if rng.uniform() < 0.35 else 1.0
    saturation = float(rng.uniform(0.15, 1.20)) if rng.uniform() < 0.30 else 1.0
    uneven = rng.uniform() < 0.30
    light_strength = float(rng.uniform(0.10, 0.35)) if uneven else 0.0
    light_angle = float(rng.uniform(0.0, 2.0 * np.pi))
    blur = float(rng.uniform(0.3, 1.5)) if rng.uniform() < 0.25 else 0.0
    grayscale = rng.uniform() < 0.10
    jpeg_quality = None
    noise_std = None
    if apply_post:
        choice = rng.uniform()
        if choice < 0.40:
            pass
        elif choice < 0.70:
            jpeg_quality = int(rng.integers(45, 96))
        elif choice < 0.95:
            noise_std = float(rng.uniform(0.005, 0.02))
        else:
            jpeg_quality = int(rng.integers(45, 96))
            noise_std = float(rng.uniform(0.005, 0.02))

    return PhysicalCompositeSpec(
        size_bucket=bucket,
        size=size,
        shape=shape_name,
        center=(cx, cy),
        rotation_deg=rotation,
        corner_jitter=jitter,
        paper_border=paper_border,
        border_frac=border_frac,
        occluder=occluder,
        occluder_fraction=occ_fraction,
        occluder_angle=occ_angle,
        occluder_offset=occ_offset,
        occluder_kind=occ_kind,
        ink_floor=INK_FLOOR,
        ink_ceil=INK_CEIL,
        wb_gain=(1.0 + temp, 1.0, 1.0 - temp),
        contrast=contrast,
        saturation=saturation,
        uneven_light=uneven,
        light_strength=light_strength,
        light_angle=light_angle,
        blur_sigma=blur,
        grayscale=grayscale,
        jpeg_quality=jpeg_quality,
        noise_std=noise_std,
    )


def sample_physical_spec(
    seed: int,
    anchor: Box | None = None,
    bounds: Box | None = None,
    size_bucket: str | None = None,
    shape: str | None = None,
    apply_post: bool = True,
    frame_size: int = 640,
) -> PhysicalCompositeSpec:
    """Sample the physical-transfer parameters for one seed."""
    region = bounds or (0.0, 0.0, float(frame_size), float(frame_size))

    return _sample_spec(np.random.default_rng(seed), anchor, region, size_bucket, shape, apply_post)


def _lit_texture(texture: np.ndarray, spec: PhysicalCompositeSpec) -> np.ndarray:
    tex = np.clip(texture.astype(np.float64), 0.0, 1.0)
    printed = spec.ink_floor + (spec.ink_ceil - spec.ink_floor) * tex
    printed = printed * np.asarray(spec.wb_gain, dtype=np.float64)[None, None, :]
    printed = 0.5 + (printed - 0.5) * spec.contrast
    luma = np.tensordot(printed, np.array([0.299, 0.587, 0.114]), axes=([2], [0]))
    printed = luma[..., None] + (printed - luma[..., None]) * spec.saturation
    if spec.uneven_light:
        rows, cols = np.mgrid[0 : tex.shape[0], 0 : tex.shape[1]].astype(np.float64)
        u = cols / max(1, tex.shape[1] - 1) * 2.0 - 1.0
        v = rows / max(1, tex.shape[0] - 1) * 2.0 - 1.0
        angle = spec.light_angle
        ramp = np.cos(angle) * u + np.sin(angle) * v
        normal = -np.sin(angle) * u + np.cos(angle) * v
        band = np.exp(-((normal - 0.25) ** 2) / 0.18)
        fold = np.sin(v * 7.0 + angle) * 0.5
        shade = 1.0 + spec.light_strength * (0.45 * ramp - 0.35 * band + 0.15 * fold)
        printed = printed * np.clip(shade, 0.35, 1.45)[..., None]

    return np.clip(printed, 0.0, 1.0).astype(np.float32)


def _rotated_rect(center: tuple[float, float], rx: float, ry: float, angle: float) -> np.ndarray:
    ca, sa = np.cos(angle), np.sin(angle)
    corners = np.array([[-rx, -ry], [rx, -ry], [rx, ry], [-rx, ry]], dtype=np.float64)
    rotation = np.array([[ca, -sa], [sa, ca]], dtype=np.float64)

    return (corners @ rotation.T + np.asarray(center)).astype(np.float32)


def _shape_geometry(
    spec: PhysicalCompositeSpec,
    rng: np.random.Generator,
    size: float,
    frame_size: int,
    res: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Texture warp, geometric printed alpha, and outer-paper alpha for the shape."""
    cx, cy = spec.center
    angle = np.deg2rad(spec.rotation_deg)
    side = size
    src = np.asarray([[0, 0], [res, 0], [res, res], [0, res]], dtype=np.float32)
    ones = np.ones((res, res), dtype=np.float32)
    if spec.shape == "quad":
        corners = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]], dtype=np.float64) * side / 2
        corners += rng.uniform(-spec.corner_jitter, spec.corner_jitter, size=(4, 2)) * side
        ca, sa = np.cos(angle), np.sin(angle)
        rotation = np.array([[ca, -sa], [sa, ca]], dtype=np.float64)
        outer = (corners @ rotation.T + [cx, cy]).astype(np.float32)
        center = np.asarray([cx, cy], dtype=np.float32)
        factor = 1.0 - 2.0 * spec.border_frac if spec.paper_border else 1.0
        printed = center + (outer - center) * factor
        warp = cv2.getPerspectiveTransform(src, printed)
        outer_warp = cv2.getPerspectiveTransform(src, outer)
        alpha_printed = cv2.warpPerspective(
            ones, warp, (frame_size, frame_size), flags=cv2.INTER_LINEAR
        )
        alpha_outer = cv2.warpPerspective(
            ones, outer_warp, (frame_size, frame_size), flags=cv2.INTER_LINEAR
        )

        return warp, alpha_printed, alpha_outer

    if spec.shape == "circle":
        rx = ry = side / 2.0
    elif spec.shape == "ellipse":
        rx = side / 2.0 * float(rng.uniform(0.82, 1.08))
        ry = side / 2.0 * float(rng.uniform(0.55, 0.98))
        area = np.pi * rx * ry
        if area < MIN_GEOMETRY_PIXELS:
            scale = float(np.sqrt(MIN_GEOMETRY_PIXELS / max(1.0, area)))
            rx, ry = rx * scale, ry * scale
    else:
        rx = ry = side / 2.0 * float(rng.uniform(0.85, 1.05))
    corners = _rotated_rect((cx, cy), rx, ry, angle)
    corners += rng.uniform(-0.06, 0.06, size=(4, 2)).astype(np.float32) * side
    warp = cv2.getPerspectiveTransform(src, corners)
    alpha = np.zeros((frame_size, frame_size), dtype=np.float32)
    if spec.shape == "circle":
        radius = int(round(side / 2.0)) + 1
        cv2.circle(alpha, (int(round(cx)), int(round(cy))), radius, 1.0, -1, lineType=cv2.LINE_AA)
    elif spec.shape == "ellipse":
        cv2.ellipse(
            alpha,
            (int(round(cx)), int(round(cy))),
            (int(round(rx)), int(round(ry))),
            float(spec.rotation_deg),
            0,
            360,
            1.0,
            -1,
            lineType=cv2.LINE_AA,
        )
    else:
        count = int(rng.integers(5, 9))
        ang = np.linspace(0, 2 * np.pi, count, endpoint=False) + rng.uniform(0, 2 * np.pi)
        radii = side / 2.0 * rng.uniform(0.72, 1.02, size=count)
        points = np.stack([cx + radii * np.cos(ang), cy + radii * np.sin(ang)], axis=1)
        cv2.fillPoly(alpha, [points.astype(np.int32)], 1.0, lineType=cv2.LINE_AA)
    if float(alpha.sum()) < MIN_GEOMETRY_PIXELS:
        return _shape_geometry(spec, rng, size * 1.18, frame_size, res)

    return warp, alpha, alpha


def _occluder(
    rng: np.random.Generator,
    spec: PhysicalCompositeSpec,
    mask: np.ndarray,
    background: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    area = int(mask.sum())
    target = min(spec.occluder_fraction * area, max(0.0, area - MIN_VISIBLE_PIXELS))
    if target <= 0:
        return None
    rows, cols = np.nonzero(mask)
    x0, x1 = int(cols.min()), int(cols.max()) + 1
    y0, y1 = int(rows.min()), int(rows.max()) + 1
    local = mask[y0:y1, x0:x1]
    height, width = local.shape
    length = int(2 * max(height, width)) + 4
    angle = spec.occluder_angle
    normal = np.array([-np.sin(angle), np.cos(angle)])
    direction = np.array([np.cos(angle), np.sin(angle)])
    center = np.array(
        [
            width / 2.0 + spec.occluder_offset * width * normal[0],
            height / 2.0 + spec.occluder_offset * height * normal[1],
        ]
    )

    def rect(thickness: float) -> np.ndarray:
        half_t = max(0.5, thickness / 2.0)
        pts = np.asarray(
            [
                center - direction * length + normal * half_t,
                center + direction * length + normal * half_t,
                center + direction * length - normal * half_t,
                center - direction * length - normal * half_t,
            ],
            np.int32,
        )
        canvas = np.zeros((height, width), np.uint8)
        cv2.fillPoly(canvas, [pts], 1, lineType=cv2.LINE_AA)

        return canvas > 0

    low, high = 0.5, float(max(height, width))
    best = rect(high)
    for _ in range(11):
        mid = 0.5 * (low + high)
        candidate = rect(mid)
        if int((candidate & local).sum()) >= target:
            best = candidate
            high = mid
        else:
            low = mid
    occluded_local = best & local
    if int((local & ~occluded_local).sum()) < MIN_VISIBLE_PIXELS:
        return None
    full = np.zeros_like(mask, dtype=bool)
    full[y0:y1, x0:x1] = occluded_local
    ring = (
        background[
            max(0, y0 - 4) : min(background.shape[0], y1 + 4),
            max(0, x0 - 4) : min(background.shape[1], x1 + 4),
        ]
        .reshape(-1, 3)
        .astype(np.float32)
    )
    scene = np.median(ring, axis=0) if len(ring) else np.array([80.0, 80.0, 80.0], np.float32)
    if spec.occluder_kind == "shadow":
        colour, opacity = scene * 0.32, 0.78
    else:
        colour = scene * float(rng.uniform(0.45, 0.8))
        if rng.uniform() < 0.35:
            colour = np.array([35.0, 32.0, 30.0]) * float(rng.uniform(0.7, 1.2))
        opacity = 0.94
    gradient = np.linspace(0.82, 1.12, max(1, width), dtype=np.float32)
    patch = np.zeros_like(background, dtype=np.float32)
    patch[y0:y1, x0:x1] = colour[None, None, :] * gradient[None, :, None]
    alpha = np.zeros(background.shape[:2], dtype=np.float32)
    alpha[full] = opacity

    return full, patch, alpha


def composite_physical(
    background: np.ndarray,
    texture: np.ndarray,
    seed: int,
    anchor: Box | None = None,
    bounds: Box | None = None,
    size_bucket: str | None = None,
    shape: str | None = None,
    apply_post: bool = True,
    v4_physical: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Composite one `(R, R, 3)` float texture onto a letterboxed background.

    Returns the `(H, W, 3)` uint8 image and the boolean mask of visible printed pixels.
    The same path is used for every adversarial patch and benign texture.
    """
    if background.ndim != 3 or background.shape[2] != 3:
        raise ValueError("background must be an (H, W, 3) uint8 array")
    if background.shape[0] != background.shape[1]:
        raise ValueError("background must be a square letterboxed frame")
    frame = background.shape[0]
    rng = np.random.default_rng(seed)
    region = bounds or (0.0, 0.0, float(frame), float(frame))
    spec = _sample_spec(rng, anchor, region, size_bucket, shape, apply_post, v4_physical)
    geometry_rng = np.random.default_rng(
        (seed * 6364136223846793005 + 1442695040888963407) & (2**32 - 1)
    )
    lit = _lit_texture(texture, spec)
    is_dark = False
    if v4_physical:
        lit, is_dark = apply_v4_pre_warp(lit, rng)
    res = int(lit.shape[0])
    warp, alpha_printed, alpha_outer = _shape_geometry(spec, geometry_rng, spec.size, frame, res)
    if spec.size < res:
        target_res = max(8, min(res, int(round(spec.size * 1.25))))
        lit = cv2.resize(lit, (target_res, target_res), interpolation=cv2.INTER_AREA)
        warp = warp @ np.diag([res / target_res, res / target_res, 1.0])
    base = background.astype(np.float32) / 255.0
    if spec.paper_border:
        paper = np.asarray([0.93, 0.92, 0.90], dtype=np.float32)
        grain = geometry_rng.normal(0.0, 0.012, size=(frame, frame, 1)).astype(np.float32)
        paper_rgb = np.clip(paper[None, None, :] + grain, 0.78, 1.0)
        base = base * (1.0 - alpha_outer[..., None]) + paper_rgb * alpha_outer[..., None]
    warped = cv2.warpPerspective(
        lit, warp, (frame, frame), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
    )
    if spec.blur_sigma > 0:
        alpha_blend = cv2.GaussianBlur(alpha_printed, (0, 0), spec.blur_sigma)
        warped = cv2.GaussianBlur(warped, (0, 0), spec.blur_sigma)
    else:
        alpha_blend = alpha_printed
    premult = np.clip(warped, 0.0, 1.0) * alpha_blend[..., None]
    image = base * (1.0 - alpha_blend[..., None]) + premult
    mask = alpha_printed > 0.5
    if spec.occluder:
        occluded = _occluder(geometry_rng, spec, mask, background)
        if occluded is not None:
            occ_full, occ_patch, occ_alpha = occluded
            image = image * (1.0 - occ_alpha[..., None]) + occ_patch * occ_alpha[..., None]
            mask = mask & ~occ_full
    image = np.nan_to_num(image, nan=0.0, posinf=1.0, neginf=0.0)
    image = np.clip(image, 0.0, 1.0)
    if v4_physical:
        image = apply_v4_post_composite(image, mask, rng, is_dark=is_dark)
    if spec.noise_std is not None:
        noise = geometry_rng.normal(0.0, spec.noise_std, size=image.shape).astype(np.float32)
        image = np.clip(image + noise, 0.0, 1.0)
    if spec.jpeg_quality is not None:
        bgr = cv2.cvtColor(np.clip(image * 255.0 + 0.5, 0, 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
        ok, encoded = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, int(spec.jpeg_quality)])
        if not ok:
            raise RuntimeError("OpenCV failed to JPEG-encode composited frame")
        decoded = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
        if decoded is None:
            raise RuntimeError("OpenCV failed to decode composited JPEG")
        image = cv2.cvtColor(decoded, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    if spec.grayscale:
        gray = image @ np.array([0.299, 0.587, 0.114], dtype=np.float32)
        image = np.repeat(gray[..., None], 3, axis=2)
    image = np.nan_to_num(image, nan=0.0, posinf=1.0, neginf=0.0)
    result = np.clip(image * 255.0 + 0.5, 0, 255).astype(np.uint8)

    return result, mask
