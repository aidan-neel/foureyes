"""Symmetric physical-camera and webcam degradations for defense v4 composites."""

from __future__ import annotations

import cv2
import numpy as np

_LUMA = np.array([0.299, 0.587, 0.114], dtype=np.float32)


def apply_v4_pre_warp(lit: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray, bool]:
    """Degrade the printed patch texture before geometric warp; return `(lit, is_dark)`."""
    image = np.clip(lit.astype(np.float32), 0.0, 1.0)
    is_dark = False
    if rng.uniform() < 0.35:
        exposure = float(np.exp(rng.uniform(np.log(0.10), np.log(1.0))))
        image = image * exposure
        is_dark = exposure < 0.45
    if rng.uniform() < 0.40:
        gamma = float(rng.uniform(0.5, 2.2))
        image = np.power(np.clip(image, 0.0, 1.0), gamma)
    if rng.uniform() < 0.50:
        contrast = float(rng.uniform(0.30, 1.10))
        image = 0.5 + (image - 0.5) * contrast
    if rng.uniform() < 0.50:
        saturation = float(rng.uniform(0.3, 1.3))
        luma = image @ _LUMA
        image = luma[..., None] + (image - luma[..., None]) * saturation
    if rng.uniform() < 0.30:
        veil = float(rng.uniform(0.05, 0.35))
        if rng.uniform() < 0.5:
            image = image + veil
        else:
            height, width = image.shape[:2]
            ramp = np.linspace(0.0, 1.0, width, dtype=np.float32)[None, :, None]
            if rng.uniform() < 0.5:
                ramp = np.linspace(0.0, 1.0, height, dtype=np.float32)[:, None, None]
            elif rng.uniform() < 0.5:
                ramp = ramp[::-1]
            image = image + veil * ramp

    return np.ascontiguousarray(np.clip(image, 0.0, 1.0), dtype=np.float32), is_dark


def _motion_blur(image: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    size = int(rng.integers(1, 11)) * 2 + 1
    angle = float(rng.uniform(0.0, np.pi))
    kernel = np.zeros((size, size), dtype=np.float32)
    center = (size - 1) / 2.0
    dx, dy = np.cos(angle) * center, np.sin(angle) * center
    point1 = (int(round(center - dx)), int(round(center - dy)))
    point2 = (int(round(center + dx)), int(round(center + dy)))
    cv2.line(kernel, point1, point2, 1.0, thickness=1)
    total = float(kernel.sum())
    if total <= 0:
        kernel[size // 2, size // 2] = 1.0
    else:
        kernel /= total

    return cv2.filter2D(image, -1, kernel, borderType=cv2.BORDER_REFLECT)


def apply_v4_post_composite(
    image: np.ndarray, mask: np.ndarray, rng: np.random.Generator, *, is_dark: bool
) -> np.ndarray:
    """Apply whole-frame webcam degradations after patch compositing."""
    frame = np.clip(image.astype(np.float32), 0.0, 1.0)
    bright_prob = 0.20 if is_dark else 0.10
    if rng.uniform() < bright_prob:
        gain = float(rng.uniform(1.2, 2.5))
        sigma = max(1.0, frame.shape[0] / 160.0)
        feather = cv2.GaussianBlur((~mask).astype(np.float32), (0, 0), sigma)
        frame = np.clip(frame * (1.0 + (gain - 1.0) * feather[..., None]), 0.0, 1.0)
    if rng.uniform() < 0.40:
        red_gain = float(rng.uniform(0.75, 1.3))
        blue_gain = float(rng.uniform(0.75, 1.3))
        frame = np.clip(
            frame * np.array([red_gain, 1.0, blue_gain], dtype=np.float32)[None, None, :],
            0.0,
            1.0,
        )
    if rng.uniform() < 0.35:
        sigma = float(rng.uniform(0.5, 4.0))
        frame = cv2.GaussianBlur(frame, (0, 0), sigma)
    if rng.uniform() < 0.25:
        frame = _motion_blur(frame, rng)
    if rng.uniform() < 0.60:
        noise_std = float(rng.uniform(0.005, 0.035))
        noise = rng.normal(0.0, noise_std, size=frame.shape).astype(np.float32)
        frame = np.clip(frame + noise, 0.0, 1.0)
        quality = int(rng.integers(40, 96))
        bgr = cv2.cvtColor(np.clip(frame * 255.0 + 0.5, 0, 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
        ok, encoded = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, quality])
        if not ok:
            raise RuntimeError("OpenCV failed to JPEG-encode v4 degradation")
        decoded = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
        if decoded is None:
            raise RuntimeError("OpenCV failed to decode v4 JPEG")
        frame = cv2.cvtColor(decoded, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0

    return np.ascontiguousarray(np.clip(frame, 0.0, 1.0), dtype=np.float32)
