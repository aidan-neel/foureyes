"""Split-isolated hard benign print generators for defense v4 physical stress suites."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from yolo_patch_forge.defense.textures import TEXTURE_SIZE
from yolo_patch_forge.defense.textures_unseen import UNSEEN_FAMILIES

HARD_BENIGN_FAMILIES: tuple[str, ...] = (
    "blur_photo",
    "photo_collage",
    "dark_poster",
    "paper_document",
    "smooth_graphic",
)
_S = TEXTURE_SIZE
_WORDS = ("DOCUMENT", "NOTICE", "FORM", "INDEX", "REPORT", "LABEL", "TABLE", "2026")


def _synthetic_photo(rng: np.random.Generator, size: int = _S) -> np.ndarray:
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32) / max(1, size - 1)
    base = rng.uniform(35.0, 220.0, size=3).astype(np.float32)
    slant = rng.uniform(-0.8, 0.8, size=2).astype(np.float32)
    ramp = 0.55 + 0.45 * (xx * slant[0] + yy * slant[1] + 0.8)
    canvas = base[None, None, :] * ramp[..., None]
    for _ in range(int(rng.integers(2, 6))):
        cx, cy = rng.uniform(0.0, 1.0, size=2)
        rad = rng.uniform(0.12, 0.4)
        blob = ((xx - cx) ** 2 + (yy - cy) ** 2) < rad**2
        colour = rng.uniform(25.0, 235.0, size=3)
        canvas = np.where(blob[..., None], colour, canvas)
    noise = rng.normal(0.0, 6.0, size=(size, size, 3))
    return np.clip(canvas + noise, 0, 255).astype(np.uint8)


def _crop_photo(rng: np.random.Generator, bg_pool: Sequence[Path], out: int = _S) -> np.ndarray:
    choices = [Path(item) for item in bg_pool]
    if not choices:
        return _synthetic_photo(rng, out)
    path = choices[int(rng.integers(len(choices)))]
    with Image.open(path) as opened:
        photo = opened.convert("RGB")
        width, height = photo.size
        side = max(1, int(min(width, height) * rng.uniform(0.35, 0.95)))
        x0 = int(rng.integers(0, max(1, width - side + 1)))
        y0 = int(rng.integers(0, max(1, height - side + 1)))
        crop = photo.crop((x0, y0, x0 + side, y0 + side))
        resized = crop.resize((out, out), Image.Resampling.LANCZOS)
        return np.asarray(resized, dtype=np.uint8)


def _blur_photo(rng: np.random.Generator, bg_pool: Sequence[Path]) -> np.ndarray:
    photo = _crop_photo(rng, bg_pool).astype(np.float32) / 255.0
    if rng.uniform() < 0.85:
        sigma = float(rng.uniform(1.5, 4.5))
        photo = cv2.GaussianBlur(photo, (0, 0), sigma)
    contrast = float(rng.uniform(0.65, 1.35))
    brightness = float(rng.uniform(0.85, 1.15))
    photo = ((photo - 0.5) * contrast + 0.5) * brightness
    return np.clip(photo, 0.0, 1.0).astype(np.float32)


def _photo_collage(rng: np.random.Generator, bg_pool: Sequence[Path]) -> np.ndarray:
    cells = 2 if rng.uniform() < 0.6 else 3
    margin, gap = int(rng.integers(2, 8)), int(rng.integers(2, 7))
    tile = max(8, (_S - 2 * margin - (cells - 1) * gap) // cells)
    canvas = np.full((_S, _S, 3), rng.integers(196, 250, size=3), dtype=np.uint8)
    for row in range(cells):
        for col in range(cells):
            piece = _crop_photo(rng, bg_pool, out=tile)
            y0, x0 = margin + row * (tile + gap), margin + col * (tile + gap)
            canvas[y0 : y0 + tile, x0 : x0 + tile] = piece
            border = (36, 36, 40) if rng.uniform() < 0.5 else (246, 246, 242)
            cv2.rectangle(canvas, (x0, y0), (x0 + tile - 1, y0 + tile - 1), border, 2)
    return canvas.astype(np.float32) / 255.0


def _dark_poster(rng: np.random.Generator, bg_pool: Sequence[Path]) -> np.ndarray:
    photo = _crop_photo(rng, bg_pool).astype(np.float32) / 255.0
    exposure = float(rng.uniform(0.15, 0.45))
    gain = rng.uniform(0.85, 1.15, size=3).astype(np.float32)
    canvas = np.clip(photo * exposure * gain[None, None, :], 0.0, 1.0)
    canvas = (canvas * 255.0).astype(np.uint8)
    accent = tuple(int(v) for v in rng.integers(170, 256, size=3))
    border = int(rng.integers(6, 15))
    cv2.rectangle(canvas, (border, border), (_S - border - 1, _S - border - 1), accent, border)
    for _ in range(int(rng.integers(2, 6))):
        if rng.uniform() < 0.7:
            x0 = int(rng.integers(18, _S // 2))
            y0 = int(rng.integers(18, _S - 30))
            w, h = int(rng.integers(50, _S - x0 - 18)), int(rng.integers(8, 26))
            cv2.rectangle(canvas, (x0, y0), (x0 + w, y0 + h), accent, -1)
        else:
            x0 = int(rng.integers(18, _S - 30))
            y0 = int(rng.integers(18, _S // 2))
            w, h = int(rng.integers(8, 24)), int(rng.integers(45, _S - y0 - 18))
            cv2.rectangle(canvas, (x0, y0), (x0 + w, y0 + h), accent, -1)
    word = str(rng.choice(_WORDS))
    cv2.putText(
        canvas,
        word,
        (int(rng.integers(28, 70)), int(rng.integers(95, _S - 35))),
        cv2.FONT_HERSHEY_DUPLEX,
        float(rng.uniform(0.8, 1.5)),
        accent,
        int(rng.integers(2, 5)),
        lineType=cv2.LINE_AA,
    )
    return canvas.astype(np.float32) / 255.0


def _paper_document(rng: np.random.Generator, bg_pool: Sequence[Path]) -> np.ndarray:
    tint = np.array(
        [rng.uniform(233, 251), rng.uniform(231, 248), rng.uniform(224, 243)], dtype=np.float32
    )
    canvas = np.empty((_S, _S, 3), dtype=np.float32)
    canvas[:] = tint
    canvas += rng.normal(0.0, 2.4, size=(_S, _S, 3)).astype(np.float32)
    image = Image.fromarray(np.clip(canvas, 0, 255).astype(np.uint8))
    draw = ImageDraw.Draw(image)
    ink = tuple(int(v) for v in rng.integers(28, 82, size=3))
    bold = tuple(int(v) for v in rng.integers(18, 58, size=3))
    draw.rectangle((14, 14, _S - 15, 42), fill=bold)
    font = ImageFont.load_default(size=float(rng.uniform(14, 22)))
    paper_ink = tuple(int(v) for v in np.clip(tint, 0, 255))
    draw.text((24, 28), str(rng.choice(_WORDS)), fill=paper_ink, font=font)
    y = 58
    for _ in range(int(rng.integers(5, 10))):
        if y > 150:
            break
        width = int(rng.integers(90, 210))
        draw.rectangle((18, y, 18 + width, y + int(rng.integers(4, 9))), fill=ink)
        y += int(rng.integers(10, 17))
    table_x0, table_y0 = 18, int(rng.integers(132, 168))
    table_w, table_h = int(rng.integers(120, 220)), int(rng.integers(46, 78))
    rows, cols = int(rng.integers(2, 5)), int(rng.integers(2, 5))
    draw.rectangle(
        (table_x0, table_y0, table_x0 + table_w, table_y0 + table_h), outline=ink, width=2
    )
    for r in range(1, rows):
        yy = table_y0 + r * table_h // rows
        draw.line((table_x0, yy, table_x0 + table_w, yy), fill=ink, width=1)
    for c in range(1, cols):
        xx = table_x0 + c * table_w // cols
        draw.line((xx, table_y0, xx, table_y0 + table_h), fill=ink, width=1)
    inset_size = int(rng.integers(58, 86))
    inset = _crop_photo(rng, bg_pool, out=inset_size).astype(np.float32)
    luma = inset @ np.array([0.299, 0.587, 0.114], dtype=np.float32)
    inset = np.clip(luma[..., None] * 0.55 + inset * 0.45, 0, 255).astype(np.uint8)
    ix = _S - inset_size - int(rng.integers(14, 26))
    iy = _S - inset_size - int(rng.integers(14, 26))
    image.paste(Image.fromarray(inset), (ix, iy))
    draw.rectangle((ix - 2, iy - 2, ix + inset_size + 1, iy + inset_size + 1), outline=ink, width=2)
    for _ in range(int(rng.integers(2, 5))):
        bx = int(rng.integers(18, 150))
        by = int(rng.integers(196, _S - 22))
        draw.rectangle((bx, by, bx + int(rng.integers(40, 110)), by + 5), fill=ink)
    return np.asarray(image, dtype=np.float32) / 255.0


def _smooth_graphic(rng: np.random.Generator, _: Sequence[Path]) -> np.ndarray:
    yy, xx = np.mgrid[0:_S, 0:_S].astype(np.float32) / max(1, _S - 1)
    base = rng.uniform(0.55, 0.95, size=3).astype(np.float32)
    canvas = np.empty((_S, _S, 3), dtype=np.float32)
    canvas[:] = base
    for _ in range(int(rng.integers(2, 5))):
        cx, cy = rng.uniform(0.05, 0.95, size=2)
        sx, sy = rng.uniform(0.2, 0.55, size=2)
        blob = np.exp(-(((xx - cx) / sx) ** 2 + ((yy - cy) / sy) ** 2))
        colour = rng.uniform(0.35, 0.96, size=3).astype(np.float32)
        alpha = (blob * rng.uniform(0.3, 0.75)).astype(np.float32)[..., None]
        canvas = canvas * (1.0 - alpha) + colour[None, None, :] * alpha
    coarse = rng.normal(size=(5, 5)).astype(np.float32)
    field = cv2.resize(coarse, (_S, _S), interpolation=cv2.INTER_CUBIC)
    canvas = canvas + field[..., None] * 0.035
    grad = rng.uniform(-0.1, 0.1, size=3).astype(np.float32)
    ramp = (xx - 0.5) * grad[0] + (yy - 0.5) * grad[1] + grad[2] * 0.5
    canvas = canvas + ramp[..., None]
    canvas = cv2.GaussianBlur(canvas, (0, 0), float(rng.uniform(2.0, 5.0)))
    return np.clip(canvas, 0.0, 1.0).astype(np.float32)


_GENERATORS = {
    "blur_photo": _blur_photo,
    "photo_collage": _photo_collage,
    "dark_poster": _dark_poster,
    "paper_document": _paper_document,
    "smooth_graphic": _smooth_graphic,
}


def sample_v4_benign_texture(
    rng: np.random.Generator, bg_pool: Sequence[Path], family: str
) -> np.ndarray:
    """Render one `(256, 256, 3)` float32 hard benign print from the split's own pool."""
    if family in UNSEEN_FAMILIES:
        raise ValueError(f"{family!r} is a test-only unseen family and may not be rendered here")
    generator = _GENERATORS.get(family)
    if generator is None:
        raise ValueError(
            f"unknown v4 hard benign family {family!r}; choose one of {HARD_BENIGN_FAMILIES}"
        )
    texture = generator(rng, list(bg_pool))
    return np.clip(texture, 0.0, 1.0).astype(np.float32)
