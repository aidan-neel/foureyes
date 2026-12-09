"""Test-only benign print families: realistic shirt and poster designs no fit split ever sees.

Reporting false alarms on families the detector never trained on measures whether it learned
"adversarial" or only "not one of the eleven training families".
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Literal

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

UnseenFamily = Literal["camo", "floral", "tie_dye", "halftone_photo", "band_logo", "leopard"]
UNSEEN_FAMILIES: tuple[UnseenFamily, ...] = (
    "camo",
    "floral",
    "tie_dye",
    "halftone_photo",
    "band_logo",
    "leopard",
)

_SIZE = 256
_CAMO_PALETTES = (
    ((0.33, 0.36, 0.22), (0.52, 0.48, 0.32), (0.20, 0.22, 0.14), (0.42, 0.30, 0.20)),
    ((0.76, 0.67, 0.50), (0.60, 0.50, 0.36), (0.45, 0.36, 0.26), (0.85, 0.78, 0.62)),
    ((0.35, 0.38, 0.42), (0.55, 0.57, 0.60), (0.18, 0.19, 0.22), (0.75, 0.76, 0.78)),
)
_BAND_WORDS = ("THE VOIDS", "NIGHT OWL", "ROCK 1999", "STATIC", "IRON MOTH", "TOUR 26", "NEON")
Generator = Callable[[np.random.Generator, list[Path]], np.ndarray]


def _colour(rng: np.random.Generator, low: float = 0.0, high: float = 1.0) -> np.ndarray:
    return rng.uniform(low, high, size=3)


def _rgb255(colour: np.ndarray) -> tuple[int, int, int]:
    red, green, blue = (int(round(float(c) * 255)) for c in np.clip(colour, 0.0, 1.0))

    return red, green, blue


def _smooth_noise(rng: np.random.Generator, cells: int) -> np.ndarray:
    coarse = rng.normal(size=(cells, cells)).astype(np.float32)

    return cv2.resize(coarse, (_SIZE, _SIZE), interpolation=cv2.INTER_CUBIC)


def _camo(rng: np.random.Generator, _: list[Path]) -> np.ndarray:
    palette = np.asarray(_CAMO_PALETTES[int(rng.integers(len(_CAMO_PALETTES)))])
    field = sum(_smooth_noise(rng, cells) / cells**0.5 for cells in (4, 8, 16))
    levels = np.quantile(field, np.cumsum(rng.dirichlet(np.ones(len(palette))))[:-1])
    index = np.digitize(field, levels)

    return palette[index]


def _floral(rng: np.random.Generator, _: list[Path]) -> np.ndarray:
    canvas = np.full((_SIZE, _SIZE, 3), _rgb255(_colour(rng, 0.5, 1.0)), dtype=np.uint8)
    leaf = _rgb255(np.array([0.15, 0.45, 0.2]) * rng.uniform(0.7, 1.2))
    for _ in range(int(rng.integers(6, 16))):
        centre = tuple(int(v) for v in rng.integers(0, _SIZE, size=2))
        radius = int(rng.integers(10, 30))
        petal = _rgb255(_colour(rng))
        for angle in np.linspace(0, 360, int(rng.integers(5, 9)), endpoint=False):
            offset = np.deg2rad(angle)
            tip = (
                int(centre[0] + 0.6 * radius * np.cos(offset)),
                int(centre[1] + 0.6 * radius * np.sin(offset)),
            )
            cv2.ellipse(canvas, tip, (radius // 2, radius // 5), angle, 0, 360, leaf, -1)
            cv2.ellipse(canvas, centre, (radius, radius // 3), angle, 0, 360, petal, -1)

        cv2.circle(canvas, centre, max(3, radius // 4), _rgb255(_colour(rng, 0.6, 1.0)), -1)

    return canvas.astype(np.float64) / 255.0


def _tie_dye(rng: np.random.Generator, _: list[Path]) -> np.ndarray:
    steps = np.arange(_SIZE) / _SIZE - rng.uniform(0.3, 0.7)
    x, y = np.meshgrid(steps, steps)
    radius, angle = np.hypot(x, y), np.arctan2(y, x)
    phase = angle / (2 * np.pi) + rng.uniform(2.0, 6.0) * radius + 0.08 * _smooth_noise(rng, 6)
    colours = np.asarray([_colour(rng, 0.2, 1.0) for _ in range(int(rng.integers(3, 6)))])
    position = (phase % 1.0) * len(colours)
    low = np.floor(position).astype(int) % len(colours)
    blend = (position - np.floor(position))[..., None]
    mixed = colours[low] * (1 - blend) + colours[(low + 1) % len(colours)] * blend

    return cv2.GaussianBlur(mixed, (0, 0), 1.5)


def _halftone_photo(rng: np.random.Generator, photos: list[Path]) -> np.ndarray:
    if not photos:
        raise ValueError("halftone_photo needs at least one test-only photo")

    with Image.open(photos[int(rng.integers(len(photos)))]) as opened:
        grey = np.asarray(opened.convert("L").resize((_SIZE, _SIZE)), dtype=np.float64) / 255.0

    pitch = int(rng.integers(5, 10))
    ink, paper = _colour(rng, 0.0, 0.4), _colour(rng, 0.8, 1.0)
    rows, cols = np.mgrid[0:_SIZE, 0:_SIZE]
    cell_y, cell_x = rows // pitch * pitch + pitch // 2, cols // pitch * pitch + pitch // 2
    darkness = 1.0 - grey[np.clip(cell_y, 0, _SIZE - 1), np.clip(cell_x, 0, _SIZE - 1)]
    inside = np.hypot(rows - cell_y, cols - cell_x) < 0.75 * pitch * np.sqrt(darkness)

    return np.where(inside[..., None], ink, paper)


def _band_logo(rng: np.random.Generator, _: list[Path]) -> np.ndarray:
    side = _SIZE * 2
    background = _colour(rng, 0.0, 0.25)
    image = Image.new("RGB", (side, side), _rgb255(background))
    draw = ImageDraw.Draw(image)
    accent = _rgb255(_colour(rng, 0.5, 1.0))
    centre = side / 2
    draw.ellipse((side * 0.12, side * 0.12, side * 0.88, side * 0.88), outline=accent, width=14)
    points = int(rng.integers(5, 8))
    angles = np.linspace(0, 2 * np.pi, 2 * points, endpoint=False) + rng.uniform(0, np.pi)
    radii = np.where(np.arange(2 * points) % 2, side * 0.12, side * 0.3)
    star = [
        (centre + r * np.cos(a), centre + r * np.sin(a)) for r, a in zip(radii, angles, strict=True)
    ]
    draw.polygon(star, fill=_rgb255(_colour(rng, 0.4, 1.0)))
    font = ImageFont.load_default(size=float(side * rng.uniform(0.1, 0.15)))
    for row, word in zip((0.2, 0.82), rng.choice(_BAND_WORDS, size=2, replace=False), strict=True):
        draw.text((centre, side * row), str(word), fill=accent, font=font, anchor="mm")

    resized = image.resize((_SIZE, _SIZE), Image.Resampling.LANCZOS)

    return np.asarray(resized, dtype=np.float64) / 255.0


def _leopard(rng: np.random.Generator, _: list[Path]) -> np.ndarray:
    base = np.array([0.80, 0.62, 0.36]) * rng.uniform(0.85, 1.1)
    canvas = np.full((_SIZE, _SIZE, 3), _rgb255(base), dtype=np.uint8)
    dark, inner = _rgb255(base * 0.15), _rgb255(base * 0.75)
    for _ in range(int(rng.integers(18, 34))):
        cx, cy = (int(v) for v in rng.integers(0, _SIZE, size=2))
        radius = int(rng.integers(8, 18))
        axes = (radius, int(radius * rng.uniform(0.6, 1.0)))
        cv2.ellipse(canvas, (cx, cy), axes, float(rng.uniform(0, 180)), 0, 360, inner, -1)
        for start in np.sort(rng.uniform(0, 360, size=int(rng.integers(3, 6)))):
            sweep = float(rng.uniform(35, 70))
            arc_end = float(start + sweep)
            cv2.ellipse(canvas, (cx, cy), axes, 0, float(start), arc_end, dark, 4)

    return canvas.astype(np.float64) / 255.0


UNSEEN_GENERATORS: dict[str, Generator] = {
    "camo": _camo,
    "floral": _floral,
    "tie_dye": _tie_dye,
    "halftone_photo": _halftone_photo,
    "band_logo": _band_logo,
    "leopard": _leopard,
}


def unseen_texture(family: str, seed: int, photos: list[Path]) -> np.ndarray:
    """One `(256, 256, 3)` float32 texture in `[0, 1]`; `photos` must be test-only images."""
    generator = UNSEEN_GENERATORS.get(family)
    if generator is None:
        raise ValueError(f"unknown unseen family {family!r}; choose one of {UNSEEN_FAMILIES}")

    texture = generator(np.random.default_rng(seed), photos)

    return np.clip(texture, 0.0, 1.0).astype(np.float32)
