"""Camera-pipeline post-processing applied identically to every positive and negative image."""

from __future__ import annotations

import hashlib

import cv2
import numpy as np

JPEG_QUALITY = (50, 95)
RESIZE_SCALE = (0.6, 1.0)
NOISE_STD = (0.0, 0.02)


def seed_for(*parts: str) -> int:
    """Stable 63-bit seed from string parts, so a sample's post-processing never changes."""
    digest = hashlib.sha256("/".join(parts).encode()).hexdigest()

    return int(digest[:15], 16)


def postprocess(image: np.ndarray, seed: int) -> np.ndarray:
    """Resize jitter, sensor noise, then JPEG at a random quality, on an `(H, W, 3)` uint8 image.

    The output keeps the input size, so pixel masks stay aligned.
    """
    rng = np.random.default_rng(seed)
    height, width = image.shape[:2]
    scale = rng.uniform(*RESIZE_SCALE)
    small = (max(1, round(width * scale)), max(1, round(height * scale)))
    shrunk = cv2.resize(image, small, interpolation=cv2.INTER_AREA)
    restored = cv2.resize(shrunk, (width, height), interpolation=cv2.INTER_LINEAR)

    noise = rng.normal(0.0, rng.uniform(*NOISE_STD) * 255.0, size=restored.shape)
    noisy = np.clip(restored.astype(np.float64) + noise, 0, 255).astype(np.uint8)

    quality = int(rng.integers(JPEG_QUALITY[0], JPEG_QUALITY[1] + 1))
    bgr = cv2.cvtColor(noisy, cv2.COLOR_RGB2BGR)
    ok, encoded = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise RuntimeError(f"OpenCV failed to JPEG-encode a {width}x{height} image")

    decoded = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
    if decoded is None:
        raise RuntimeError(f"OpenCV failed to decode its own JPEG at quality {quality}")

    return cv2.cvtColor(decoded, cv2.COLOR_BGR2RGB)
