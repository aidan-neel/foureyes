"""Hard benign negatives: graphics that look like placards but carry no adversarial signal."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

_IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}
_WORDS = ("OPEN", "SALE", "EXIT", "CAFE", "INFO", "PARK", "NEWS", "TAXI", "STAFF", "ROOM 4")
_SUPERSAMPLE = 4


def _palette(rng: np.random.Generator, count: int) -> np.ndarray:
    """Distinct saturated-to-muted colors, spaced around the hue circle."""
    hues = (rng.uniform() + np.arange(count) / count) % 1.0
    saturation = rng.uniform(0.25, 0.95, size=count)
    value = rng.uniform(0.25, 0.95, size=count)
    value[0] = rng.uniform(0.8, 0.95)
    channels = [(n + hues * 6.0) % 6.0 for n in (5.0, 3.0, 1.0)]
    ramps = [np.clip(np.minimum(k, 4.0 - k), 0.0, 1.0) for k in channels]

    return np.stack([value - value * saturation * ramp for ramp in ramps], axis=1)


def _rgb(color: np.ndarray) -> tuple[int, int, int]:
    red, green, blue = (int(round(float(channel) * 255)) for channel in color)

    return red, green, blue


def _coordinates(size: int) -> tuple[np.ndarray, np.ndarray]:
    steps = (np.arange(size) + 0.5) / size
    x, y = np.meshgrid(steps, steps)

    return x, y


def _stripes(size: int, rng: np.random.Generator) -> np.ndarray:
    x, y = _coordinates(size)
    angle = rng.uniform(0.0, np.pi)
    along = x * np.cos(angle) + y * np.sin(angle)
    colors = _palette(rng, int(rng.integers(2, 5)))
    bands = np.floor(along * rng.uniform(5.0, 16.0)).astype(int)

    return colors[bands % len(colors)]


def _plaid(size: int, rng: np.random.Generator) -> np.ndarray:
    colors = _palette(rng, 4)
    repeats = int(rng.integers(2, 5))
    widths = rng.integers(1, 6, size=8)
    sett = np.repeat(rng.integers(0, len(colors), size=len(widths)), widths)
    positions = (np.arange(size) * repeats * len(sett) // size) % len(sett)
    threads = colors[sett[positions]]
    weave = 1.0 - 0.08 * ((np.add.outer(np.arange(size), np.arange(size)) // 2) % 2)

    return 0.5 * (threads[None, :, :] + threads[:, None, :]) * weave[..., None]


def _polka_dots(size: int, rng: np.random.Generator) -> np.ndarray:
    x, y = _coordinates(size)
    background, dot = _palette(rng, 2)
    cells = rng.uniform(3.0, 8.0)
    row = np.floor(y * cells)
    u = (x * cells + 0.5 * (row % 2)) % 1.0 - 0.5
    v = (y * cells) % 1.0 - 0.5
    inside = np.hypot(u, v) < rng.uniform(0.2, 0.38)

    return np.where(inside[..., None], dot, background)


def _gradient(size: int, rng: np.random.Generator) -> np.ndarray:
    x, y = _coordinates(size)
    top_left, top_right, bottom_left, bottom_right = _palette(rng, 4)
    top = top_left + (top_right - top_left) * x[..., None]
    bottom = bottom_left + (bottom_right - bottom_left) * x[..., None]

    return top + (bottom - top) * y[..., None]


def _checker(size: int, rng: np.random.Generator) -> np.ndarray:
    x, y = _coordinates(size)
    cells = int(rng.integers(4, 13))
    parity = (np.floor(x * cells) + np.floor(y * cells)).astype(int) % 2

    return _palette(rng, 2)[parity]


def _badge_poster(size: int, rng: np.random.Generator) -> np.ndarray:
    background, accent, ink = (_rgb(color) for color in _palette(rng, 3))
    side = size * _SUPERSAMPLE
    image = Image.new("RGB", (side, side), background)
    draw = ImageDraw.Draw(image)
    draw.rectangle(
        (side * 0.04, side * 0.04, side * 0.96, side * 0.96), outline=ink, width=side // 40
    )
    draw.rectangle((side * 0.1, side * 0.66, side * 0.9, side * 0.86), fill=accent)

    radius = side * rng.uniform(0.16, 0.22)
    center_x, center_y = side * 0.5, side * 0.36
    badge = (center_x - radius, center_y - radius, center_x + radius, center_y + radius)
    draw.ellipse(badge, fill=accent, outline=ink, width=side // 60)

    headline, caption = (str(word) for word in rng.choice(_WORDS, size=2, replace=False))
    for text, height, scale in ((headline, 0.36, 0.1), (caption, 0.76, 0.13)):
        font = ImageFont.load_default(size=side * scale)
        draw.text((center_x, side * height), text, fill=ink, font=font, anchor="mm")

    resized = image.resize((size, size), Image.Resampling.LANCZOS)

    return np.asarray(resized, dtype=np.float64) / 255.0


BENIGN_FAMILIES: dict[str, Callable[[int, np.random.Generator], np.ndarray]] = {
    "stripes": _stripes,
    "plaid": _plaid,
    "polka_dots": _polka_dots,
    "badge_poster": _badge_poster,
    "gradient": _gradient,
    "checker": _checker,
}


def render_benign_texture(family: str, resolution: int, seed: int) -> torch.Tensor:
    """One procedural graphic as a `(1, 3, resolution, resolution)` float32 tensor in `[0, 1]`."""
    generator = BENIGN_FAMILIES.get(family)
    if generator is None:
        choices = ", ".join(BENIGN_FAMILIES)
        raise ValueError(f"unknown benign family {family!r}; choose one of {choices}")

    pixels = generator(resolution, np.random.default_rng(seed)).clip(0.0, 1.0)
    chw = np.ascontiguousarray(pixels.transpose(2, 0, 1), dtype=np.float32)

    return torch.from_numpy(chw).unsqueeze(0)


def _overlay_files(directory: Path | None, limit: int, rng: np.random.Generator) -> list[Path]:
    if directory is None or not directory.is_dir():
        return []

    files = sorted(p for p in directory.iterdir() if p.suffix.lower() in _IMAGE_SUFFIXES)
    picks = rng.permutation(len(files))[:limit]

    return [files[int(i)] for i in sorted(picks)]


def generate_benign_textures(
    output_dir: Path,
    count: int = 16,
    resolution: int = 256,
    seed: int = 42,
    apricot_benign_dir: Path | None = None,
) -> list[tuple[str, Path]]:
    """Write `count` benign PNGs to `output_dir/benign_textures` and return `(id, path)` pairs.

    Up to half come from the real overlays in `apricot_benign_dir`; the rest cycle through the
    procedural families. The same arguments always produce the same files.
    """
    folder = output_dir / "benign_textures"
    folder.mkdir(parents=True, exist_ok=True)
    overlays = _overlay_files(apricot_benign_dir, count // 2, np.random.default_rng(seed))

    textures: list[tuple[str, Path]] = []
    for index, source in enumerate(overlays):
        with Image.open(source) as opened:
            image = opened.convert("RGB").resize((resolution, resolution), Image.Resampling.LANCZOS)
        texture_id = f"benign_{index:03d}_apricot_{source.stem}"
        textures.append((texture_id, folder / f"{texture_id}.png"))
        image.save(textures[-1][1])

    families = list(BENIGN_FAMILIES)
    for index in range(len(overlays), count):
        family = families[(index - len(overlays)) % len(families)]
        texture = render_benign_texture(family, resolution, seed * 1000 + index)
        pixels = texture[0].mul(255.0).round().byte().permute(1, 2, 0).numpy()
        texture_id = f"benign_{index:03d}_{family}"
        textures.append((texture_id, folder / f"{texture_id}.png"))
        Image.fromarray(pixels).save(textures[-1][1])

    return textures
