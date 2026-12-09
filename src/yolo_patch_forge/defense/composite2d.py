"""2D print-and-place compositor shared by adversarial patches and benign textures.

A texture is printed (ink floor and ceiling), warped onto a random quad, lit with a gain, colour
cast and shading ramp, softened with defocus blur, and alpha-blended onto a background photo.
"""

from __future__ import annotations

import cv2
import numpy as np

SIDE_FRACTION = (0.08, 0.32)
CORNER_JITTER = 0.15
ROTATION_DEG = 25.0
INK_FLOOR, INK_CEIL = 0.05, 0.92
GAIN = (0.55, 1.25)
COLOUR_CAST = 0.08
SHADING = 0.18
BLUR_SIGMA = (0.0, 1.4)
MASK_ALPHA = 0.5


Box = tuple[float, float, float, float]


def _quad(rng: np.random.Generator, size: int, anchor: Box | None, bounds: Box) -> np.ndarray:
    side = size * rng.uniform(*SIDE_FRACTION)
    if anchor is None:
        left, top, right, bottom = bounds
        side = min(side, 0.8 * (right - left), 0.8 * (bottom - top))
        cx = rng.uniform(left + side / 2, right - side / 2)
        cy = rng.uniform(top + side / 2, bottom - side / 2)
    else:
        x1, y1, x2, y2 = anchor
        side = min(side, 0.6 * max(x2 - x1, y2 - y1))
        cx = rng.uniform(x1 + 0.3 * (x2 - x1), x2 - 0.3 * (x2 - x1))
        cy = rng.uniform(y1 + 0.25 * (y2 - y1), y1 + 0.6 * (y2 - y1))

    side = max(side, 12.0)
    corners = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]], dtype=np.float64) * side / 2
    corners += rng.uniform(-CORNER_JITTER, CORNER_JITTER, size=(4, 2)) * side
    angle = np.deg2rad(rng.uniform(-ROTATION_DEG, ROTATION_DEG))
    rotation = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])

    return (corners @ rotation.T + [cx, cy]).astype(np.float32)


def _lit_print(texture: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    printed = INK_FLOOR + (INK_CEIL - INK_FLOOR) * texture
    gain = rng.uniform(*GAIN) * (1.0 + rng.uniform(-COLOUR_CAST, COLOUR_CAST, size=3))
    ramp = np.linspace(-1.0, 1.0, texture.shape[0])
    angle = rng.uniform(0.0, 2 * np.pi)
    shading = 1.0 + SHADING * rng.uniform() * (
        np.cos(angle) * ramp[None, :] + np.sin(angle) * ramp[:, None]
    )

    return printed * gain * shading[..., None]


def composite_texture(
    background: np.ndarray,
    texture: np.ndarray,
    seed: int,
    anchor: Box | None = None,
    bounds: Box | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Composite a `(R, R, 3)` float texture onto an `(S, S, 3)` uint8 background.

    `anchor` (an object box) places the texture on that object, as a worn FNI patch would sit;
    otherwise its centre stays inside `bounds` (the photo area of a letterboxed frame).
    Returns the uint8 image and the bool mask of pixels the texture covers.
    """
    rng = np.random.default_rng(seed)
    size = background.shape[0]
    bounds = bounds or (0.0, 0.0, float(size), float(size))
    res = texture.shape[0]
    source = np.array([[0, 0], [res, 0], [res, res], [0, res]], dtype=np.float32)
    warp = cv2.getPerspectiveTransform(source, _quad(rng, size, anchor, bounds))
    lit = _lit_print(texture.astype(np.float64), rng).astype(np.float32)
    warped = cv2.warpPerspective(lit, warp, (size, size), flags=cv2.INTER_LINEAR)
    alpha = cv2.warpPerspective(
        np.ones((res, res), np.float32), warp, (size, size), flags=cv2.INTER_LINEAR
    )

    sigma = rng.uniform(*BLUR_SIGMA)
    if sigma > 0.3:
        warped = cv2.GaussianBlur(warped, (0, 0), sigma)
        alpha = cv2.GaussianBlur(alpha, (0, 0), sigma)

    base = background.astype(np.float32) / 255.0
    premultiplied = np.minimum(np.clip(warped, 0.0, None), alpha[..., None])
    blended = base * (1.0 - alpha[..., None]) + premultiplied
    image = np.clip(blended * 255.0 + 0.5, 0, 255).astype(np.uint8)

    return image, alpha > MASK_ALPHA
