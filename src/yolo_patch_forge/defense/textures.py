"""Benign textures for negatives: natural photo crops, plain colours, signs, QR-like, graffiti.

Every negative goes through the same compositing and post-processing as the adversarial
patches, so a detector can only separate them by what the texture looks like.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Literal

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from yolo_patch_forge.dataset_gen.benign import BENIGN_FAMILIES, render_benign_texture
from yolo_patch_forge.defense.textures_unseen import UNSEEN_FAMILIES, unseen_texture

TEXTURE_SIZE = 256

TextureFamily = Literal[
    "photo_crop",
    "plain",
    "text_sign",
    "qr_like",
    "graffiti",
    "stripes",
    "plaid",
    "polka_dots",
    "badge_poster",
    "gradient",
    "checker",
]
TEXTURE_FAMILIES: tuple[TextureFamily, ...] = (
    "photo_crop",
    "plain",
    "text_sign",
    "qr_like",
    "graffiti",
    "stripes",
    "plaid",
    "polka_dots",
    "badge_poster",
    "gradient",
    "checker",
)
HARD_FAMILIES: tuple[TextureFamily, ...] = ("graffiti", "stripes", "checker", "plaid", "polka_dots")
_WORDS = ("NO PARKING", "EXIT", "OPEN 24H", "FRESH", "AREA 51", "SALE", "LOBBY", "B2", "CAUTION")
_SUPERSAMPLE = 2


def _random_colour(rng: np.random.Generator) -> tuple[int, int, int]:
    red, green, blue = (int(c) for c in rng.integers(0, 256, size=3))

    return red, green, blue


def _plain(rng: np.random.Generator) -> np.ndarray:
    colour = np.asarray(_random_colour(rng), dtype=np.float64) / 255.0
    grain = rng.normal(0.0, 0.015, size=(TEXTURE_SIZE, TEXTURE_SIZE, 1))

    return np.broadcast_to(colour, (TEXTURE_SIZE, TEXTURE_SIZE, 3)) + grain


def _text_sign(rng: np.random.Generator) -> np.ndarray:
    side = TEXTURE_SIZE * _SUPERSAMPLE
    image = Image.new("RGB", (side, side), _random_colour(rng))
    draw = ImageDraw.Draw(image)
    for _ in range(int(rng.integers(1, 4))):
        word = str(rng.choice(_WORDS))
        font = ImageFont.load_default(size=float(side * rng.uniform(0.1, 0.24)))
        x, y = (float(v) for v in rng.uniform(0.15, 0.85, size=2) * side)
        draw.text((x, y), word, fill=_random_colour(rng), font=font, anchor="mm")

    if rng.uniform() < 0.5:
        draw.rectangle((side * 0.03, side * 0.03, side * 0.97, side * 0.97), outline=0, width=8)

    resized = image.resize((TEXTURE_SIZE, TEXTURE_SIZE), Image.Resampling.LANCZOS)

    return np.asarray(resized, dtype=np.float64) / 255.0


def _finder(grid: np.ndarray, row: int, col: int) -> None:
    grid[row : row + 7, col : col + 7] = 1.0
    grid[row + 1 : row + 6, col + 1 : col + 6] = 0.0
    grid[row + 2 : row + 5, col + 2 : col + 5] = 1.0


def _qr_like(rng: np.random.Generator) -> np.ndarray:
    cells = int(rng.choice((21, 25, 29)))
    grid = (rng.uniform(size=(cells, cells)) < 0.5).astype(np.float64)
    for row, col in ((0, 0), (0, cells - 7), (cells - 7, 0)):
        _finder(grid, row, col)

    quiet = np.pad(1.0 - grid, 2, constant_values=1.0)
    image = cv2.resize(quiet, (TEXTURE_SIZE, TEXTURE_SIZE), interpolation=cv2.INTER_NEAREST)

    return np.repeat(image[..., None], 3, axis=2)


def _graffiti(rng: np.random.Generator) -> np.ndarray:
    canvas = np.full((TEXTURE_SIZE, TEXTURE_SIZE, 3), _random_colour(rng), dtype=np.uint8)
    for _ in range(int(rng.integers(6, 16))):
        points = rng.integers(0, TEXTURE_SIZE, size=(int(rng.integers(3, 8)), 2))
        thickness = int(rng.integers(3, 18))
        cv2.polylines(canvas, [points.astype(np.int32)], False, _random_colour(rng), thickness)

    for _ in range(int(rng.integers(20, 80))):
        center = tuple(int(v) for v in rng.integers(0, TEXTURE_SIZE, size=2))
        cv2.circle(canvas, center, int(rng.integers(1, 5)), _random_colour(rng), -1)

    return canvas.astype(np.float64) / 255.0


_PROCEDURAL: dict[str, Callable[[np.random.Generator], np.ndarray]] = {
    "plain": _plain,
    "text_sign": _text_sign,
    "qr_like": _qr_like,
    "graffiti": _graffiti,
}


def photo_crop(photo: Path, rng: np.random.Generator) -> np.ndarray:
    """A random square crop of a natural photo, resized to the texture size."""
    with Image.open(photo) as opened:
        image = opened.convert("RGB")

    width, height = image.size
    side = int(min(width, height) * rng.uniform(0.3, 0.8))
    left = int(rng.integers(0, width - side + 1))
    top = int(rng.integers(0, height - side + 1))
    crop = image.crop((left, top, left + side, top + side))
    resized = crop.resize((TEXTURE_SIZE, TEXTURE_SIZE), Image.Resampling.LANCZOS)

    return np.asarray(resized, dtype=np.float64) / 255.0


def benign_texture(family: str, seed: int, photos: list[Path]) -> np.ndarray:
    """One `(256, 256, 3)` float texture in `[0, 1]`; `photos` feeds the `photo_crop` family.

    `photos` must come from the same split as the scene, so test textures never reuse
    training pixels.
    """
    rng = np.random.default_rng(seed)
    if family == "photo_crop":
        if not photos:
            raise ValueError("photo_crop needs at least one photo from this split's pool")
        texture = photo_crop(photos[int(rng.integers(len(photos)))], rng)
    elif family in _PROCEDURAL:
        texture = _PROCEDURAL[family](rng)
    elif family in BENIGN_FAMILIES:
        rendered = render_benign_texture(family, TEXTURE_SIZE, seed)[0]
        texture = rendered.permute(1, 2, 0).numpy()
    else:
        raise ValueError(f"unknown texture family {family!r}; choose one of {TEXTURE_FAMILIES}")

    return np.clip(texture, 0.0, 1.0).astype(np.float32)


def family_of(texture_id: str) -> str:
    """Family name inside a texture id like `dust2_fni:graffiti:<view>:0`."""
    return texture_id.split(":")[1]


def is_unseen_family(family: str) -> bool:
    """True for the test-only families no fit split may contain."""
    return family in UNSEEN_FAMILIES


def any_texture(family: str, seed: int, photos: list[Path]) -> np.ndarray:
    """A seen (fit and test) or unseen (test-only) benign texture."""
    if is_unseen_family(family):
        return unseen_texture(family, seed, photos)

    return benign_texture(family, seed, photos)
