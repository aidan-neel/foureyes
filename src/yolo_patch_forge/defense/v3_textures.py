"""Permitted benign texture families for defense v3.

The ten train families and four validation-only unseen families are deliberately far from the
six test-only `UNSEEN_FAMILIES` (camo, floral, tie_dye, halftone_photo, band_logo, leopard).
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from yolo_patch_forge.defense.textures import TEXTURE_FAMILIES, TEXTURE_SIZE, benign_texture
from yolo_patch_forge.defense.textures_unseen import UNSEEN_FAMILIES

V3_TRAIN_FAMILIES: tuple[str, ...] = (
    "photo_collage",
    "product_packaging",
    "street_map",
    "geometric_mosaic",
    "typography_poster",
    "abstract_strokes",
    "woven_fabric",
    "comic_blocks",
    "color_noise_art",
    "circuit_board",
)
V3_VAL_UNSEEN_FAMILIES: tuple[str, ...] = (
    "val_stained_glass",
    "val_barcode_label",
    "val_wood_grain",
    "val_pixel_art",
)
V3_FAMILIES: tuple[str, ...] = V3_TRAIN_FAMILIES + V3_VAL_UNSEEN_FAMILIES
_S = TEXTURE_SIZE

_WORDS = ("SALE", "NEW", "CITY", "ART", "LIVE", "EXPO", "MODE", "WAVE", "2026", "SHOP")


def _rgb(rng: np.random.Generator, low: int = 0, high: int = 256) -> tuple[int, int, int]:
    r, g, b = (int(v) for v in rng.integers(low, high, size=3))
    return r, g, b


def _float(image: np.ndarray) -> np.ndarray:
    return np.clip(image.astype(np.float64) / 255.0, 0.0, 1.0)


def _smooth(rng: np.random.Generator, cells: int, size: int = _S) -> np.ndarray:
    coarse = rng.normal(size=(cells, cells)).astype(np.float32)
    return cv2.resize(coarse, (size, size), interpolation=cv2.INTER_CUBIC)


def _pil_canvas(size: int, colour: tuple[int, int, int]) -> tuple[Image.Image, ImageDraw.ImageDraw]:
    image = Image.new("RGB", (size, size), colour)
    return image, ImageDraw.Draw(image)


def _photo_collage(rng: np.random.Generator, photos: Sequence[Path]) -> np.ndarray:
    canvas = np.full((_S, _S, 3), _rgb(rng, 190, 256), dtype=np.uint8)
    cells = [(0, 0), (128, 0), (0, 128), (128, 128)]
    if rng.uniform() < 0.35:
        cells = [(0, 0), (85, 0), (170, 0), (0, 128), (85, 128), (170, 128)]
        w, h = 86, 128
    else:
        w, h = 128, 128
    for idx, (left, top) in enumerate(cells):
        pad = int(rng.integers(1, 4))
        if photos:
            with Image.open(photos[int(rng.integers(len(photos)))]) as opened:
                photo = opened.convert("RGB")
                width, height = photo.size
                side = int(min(width, height) * rng.uniform(0.35, 0.9))
                x0 = int(rng.integers(0, max(1, width - side + 1)))
                y0 = int(rng.integers(0, max(1, height - side + 1)))
                tile = photo.crop((x0, y0, x0 + side, y0 + side))
                tile = tile.resize((w - 2 * pad, h - 2 * pad), Image.Resampling.LANCZOS)
                tile_px = np.asarray(tile, dtype=np.uint8)
        else:
            base = rng.integers(20, 235, size=3).astype(np.float64)
            grad = np.linspace(0.75, 1.25, w - 2 * pad)[None, :, None]
            noise = rng.normal(0.0, 5.0, size=(h - 2 * pad, w - 2 * pad, 3))
            tile_px = np.clip(base * grad + noise, 0, 255).astype(np.uint8)
        canvas[top + pad : top + h - pad, left + pad : left + w - pad] = tile_px
        if idx % 2 == 0:
            cv2.rectangle(canvas, (left, top), (left + w - 1, top + h - 1), (245, 245, 245), 2)
    return canvas


def _product_packaging(rng: np.random.Generator, _: Sequence[Path]) -> np.ndarray:
    canvas = np.full((_S, _S, 3), _rgb(rng, 150, 235), dtype=np.uint8)
    for row in range(int(rng.integers(3, 5))):
        y0 = row * _S // 4 + int(rng.integers(2, 10))
        x = int(rng.integers(0, 12))
        while x < _S - 24:
            width = int(rng.integers(30, 70))
            height = int(rng.integers(38, 62))
            box_col = _rgb(rng, 30, 250)
            cv2.rectangle(canvas, (x, y0), (min(_S - 1, x + width), y0 + height), box_col, -1)
            cv2.rectangle(canvas, (x, y0), (min(_S - 1, x + width), y0 + height), (25, 25, 25), 2)
            label = (245, 245, 245) if sum(box_col) < 520 else (30, 30, 30)
            cv2.rectangle(canvas, (x + 4, y0 + 5), (x + width - 4, y0 + height // 3), label, -1)
            for bar in range(0, width - 12, max(3, width // 9)):
                bx = x + 6 + bar
                cv2.line(canvas, (bx, y0 + height - 12), (bx, y0 + height - 4), label, 1)
            x += width + int(rng.integers(4, 14))
    return canvas


def _street_map(rng, _):
    canvas = np.full((_S, _S, 3), _rgb(rng, 225, 255), dtype=np.uint8)
    greens = ((120, 190, 110), (170, 215, 140))
    blocks = ((230, 210, 180), (215, 195, 195), (190, 205, 225))
    for _ in range(int(rng.integers(5, 11))):
        x, y = (int(v) for v in rng.integers(0, _S - 25, size=2))
        w, h = int(rng.integers(25, 90)), int(rng.integers(25, 90))
        colour = (
            greens[int(rng.integers(2))] if rng.uniform() < 0.3 else blocks[int(rng.integers(3))]
        )
        if rng.uniform() < 0.12:
            colour = (90, 150, 220)
        cv2.rectangle(canvas, (x, y), (min(_S, x + w), min(_S, y + h)), colour, -1)
    for _ in range(int(rng.integers(3, 6))):
        pos, width = int(rng.integers(20, _S - 20)), int(rng.integers(5, 11))
        cv2.line(canvas, (0, pos), (_S, pos + int(rng.integers(-14, 15))), (245, 245, 245), width)
        for x in range(0, _S, 18):
            cv2.line(canvas, (x, pos), (x + 8, pos), _rgb(rng, 30, 90), 1)
    for _ in range(int(rng.integers(2, 5))):
        p1 = tuple(int(v) for v in rng.integers(0, _S, size=2))
        p2 = p1[0] + int(rng.integers(-90, 91)), p1[1] + int(rng.integers(-90, 91))
        cv2.line(canvas, p1, p2, (245, 245, 245), int(rng.integers(4, 8)))
    image = Image.fromarray(canvas)
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default(size=float(int(rng.integers(12, 22))))
    for _ in range(4):
        x, y = (int(v) for v in rng.integers(10, _S - 10, size=2))
        draw.text((x, y), str(rng.choice(_WORDS)), fill=(40, 40, 45), font=font, anchor="mm")
    return np.asarray(image, dtype=np.uint8)


def _geometric_mosaic(rng: np.random.Generator, _: Sequence[Path]) -> np.ndarray:
    canvas = np.full((_S, _S, 3), _rgb(rng, 20, 245), dtype=np.uint8)
    cells = int(rng.choice((4, 5, 6, 8)))
    step = _S / cells
    for row in range(cells):
        for col in range(cells):
            x0, y0 = int(col * step), int(row * step)
            x1, y1 = int((col + 1) * step), int((row + 1) * step)
            colour, mode = _rgb(rng, 15, 250), int(rng.integers(3))
            tri = ((x0, y0), (x1, y0), (x0, y1)) if mode == 0 else ((x1, y0), (x1, y1), (x0, y1))
            pts = ((x0, y0), (x1, y0), (x1, y1), (x0, y1)) if mode == 2 else tri
            cv2.fillPoly(canvas, [np.array(pts, np.int32)], colour)
    for _ in range(int(rng.integers(4, 10))):
        p1 = tuple(int(v) for v in rng.integers(0, _S, size=2))
        p2 = tuple(int(v) for v in rng.integers(0, _S, size=2))
        cv2.line(canvas, p1, p2, _rgb(rng, 0, 40), int(rng.integers(1, 4)))
    return canvas


def _typography_poster(rng: np.random.Generator, _: Sequence[Path]) -> np.ndarray:
    side = _S * 2
    image, draw = _pil_canvas(side, _rgb(rng, 15, 245))
    for row in range(int(rng.integers(2, 5))):
        y0 = row * side // 4
        draw.rectangle((0, y0, side, y0 + side // 8), fill=_rgb(rng, 20, 250))
    for _ in range(int(rng.integers(1, 4))):
        word = str(rng.choice(_WORDS))
        font = ImageFont.load_default(size=float(side * rng.uniform(0.22, 0.55)))
        x, y = (float(v) for v in rng.uniform(0.2, 0.8, size=2) * side)
        draw.text((x, y), word, fill=_rgb(rng, 0, 255), font=font, anchor="mm")
    for _ in range(int(rng.integers(8, 20))):
        x0, y0 = (int(v) for v in rng.integers(0, side, size=2))
        draw.rectangle(
            (x0, y0, x0 + int(rng.integers(20, 140)), y0 + int(rng.integers(4, 22))), fill=_rgb(rng)
        )
    draw.rectangle((4, 4, side - 5, side - 5), outline=(20, 20, 20), width=10)
    return np.asarray(image.resize((_S, _S), Image.Resampling.LANCZOS), dtype=np.uint8)


def _abstract_strokes(rng: np.random.Generator, _: Sequence[Path]) -> np.ndarray:
    canvas = np.full((_S, _S, 3), _rgb(rng, 10, 220), dtype=np.uint8)
    for _ in range(int(rng.integers(8, 22))):
        points = rng.integers(0, _S, size=(int(rng.integers(4, 10)), 2)).astype(np.int32)
        colour = _rgb(rng, 15, 255)
        thickness = int(rng.integers(4, 28))
        cv2.polylines(canvas, [points], False, colour, thickness, lineType=cv2.LINE_AA)
        if rng.uniform() < 0.4:
            cv2.polylines(canvas, [points], False, _rgb(rng, 220, 256), max(1, thickness // 4))
    for _ in range(int(rng.integers(10, 40))):
        centre = tuple(int(v) for v in rng.integers(0, _S, size=2))
        cv2.circle(canvas, centre, int(rng.integers(2, 10)), _rgb(rng), -1)
    return canvas


def _woven_fabric(rng: np.random.Generator, _: Sequence[Path]) -> np.ndarray:
    rows, cols = np.mgrid[0:_S, 0:_S].astype(np.float32)
    freq = float(rng.uniform(18.0, 34.0))
    warp = cols * 2 * np.pi * freq / _S + 0.15 * _smooth(rng, 6)
    weft = rows * 2 * np.pi * freq / _S + 0.15 * _smooth(rng, 6)
    over = ((rows // max(2, int(_S / freq)) + cols // max(2, int(_S / freq))) % 2).astype(
        np.float32
    )
    thread_a = np.array(_rgb(rng, 60, 245), dtype=np.float32)
    thread_b = np.array(_rgb(rng, 30, 210), dtype=np.float32)
    weave = np.cos(warp) * over + np.cos(weft) * (1.0 - over)
    shade = 0.72 + 0.28 * weave
    warp_colour = np.sin(cols * 2 * np.pi / 9 + rng.uniform(0, 6))[..., None] * 18.0
    base = np.where(over[..., None] > 0.5, thread_a, thread_b)
    texture = base * shade[..., None] + warp_colour + rng.normal(0.0, 5.0, size=(_S, _S, 3))
    return np.clip(texture, 0, 255).astype(np.uint8)


def _comic_blocks(rng, _):
    side = _S * 2
    image, draw = _pil_canvas(side, (240, 240, 235))
    cx0, cy0 = int(side * rng.uniform(0.35, 0.65)), int(side * rng.uniform(0.35, 0.65))
    panels = ((0, 0, cx0, cy0), (cx0, 0, side, cy0), (0, cy0, cx0, side), (cx0, cy0, side, side))
    for x0, y0, x1, y1 in panels:
        draw.rectangle((x0, y0, x1, y1), fill=_rgb(rng, 30, 250), outline=(10, 10, 10), width=10)
        cx, cy, colour = (x0 + x1) // 2, (y0 + y1) // 2, _rgb(rng, 10, 255)
        kind = int(rng.integers(3))
        if kind == 0:
            draw.ellipse(
                (cx - 45, cy - 45, cx + 45, cy + 45), fill=colour, outline=(0, 0, 0), width=5
            )
        elif kind == 1:
            ang = np.linspace(0, 5.5, 9)
            draw.polygon(
                [(cx + int(70 * np.sin(a)), cy + int(70 * np.cos(a))) for a in ang],
                fill=colour,
                outline=(0, 0, 0),
            )
        else:
            draw.rectangle(
                (x0 + 18, cy - 30, x1 - 18, cy + 30),
                fill=(250, 250, 250),
                outline=(0, 0, 0),
                width=5,
            )
            draw.line((cx, y0 + 10, cx, y1 - 10), fill=(0, 0, 0), width=8)
    font = ImageFont.load_default(size=float(side * 0.045))
    draw.text(
        (side / 2, side * 0.5), str(rng.choice(_WORDS)), fill=(0, 0, 0), font=font, anchor="mm"
    )
    draw.text(
        (side * 0.2, side * 0.86),
        str(rng.choice(_WORDS)),
        fill=(250, 250, 250),
        font=font,
        anchor="mm",
    )
    return np.asarray(image.resize((_S, _S), Image.Resampling.LANCZOS), dtype=np.uint8)


def _color_noise_art(rng: np.random.Generator, _: Sequence[Path]) -> np.ndarray:
    field = sum(_smooth(rng, cells) / cells**0.45 for cells in (4, 8, 16, 32))
    palette = np.asarray(
        [_rgb(rng, 20, 250) for _ in range(int(rng.integers(4, 8)))], dtype=np.float64
    )
    unit = (field - field.min()) / max(1e-6, float(field.max() - field.min()))
    levels = np.quantile(unit, np.linspace(0, 1, len(palette) + 1)[1:-1])
    index = np.digitize(unit, levels)
    texture = palette[index] + rng.normal(0.0, 7.0, size=(_S, _S, 3))
    swirl = cv2.GaussianBlur(texture.astype(np.float32), (0, 0), 1.2)
    return np.clip(swirl, 0, 255).astype(np.uint8)


def _circuit_board(rng, _):
    board = _rgb(rng, 12, 70)
    if sum(board) < 110:
        board = (max(board[0], 22), min(160, max(board[1], 85)), max(board[2], 45))
    canvas = np.full((_S, _S, 3), board, dtype=np.uint8)
    traces = ((210, 175, 65), (120, 220, 150), (205, 205, 170))
    for _ in range(int(rng.integers(12, 26))):
        x, y = int(rng.integers(8, _S - 8)), int(rng.integers(8, _S - 8))
        pts = [(x, y)]
        for _ in range(int(rng.integers(1, 4))):
            if rng.uniform() < 0.6:
                x = int(rng.integers(8, _S - 8))
            else:
                y = int(rng.integers(8, _S - 8))
            pts.append((x, y))
        width = int(rng.integers(1, 3))
        cv2.polylines(canvas, [np.array(pts, np.int32)], False, traces[int(rng.integers(3))], width)
        for px, py in (pts[0], pts[-1]):
            cv2.circle(canvas, (px, py), width + 2, traces[0], -1)
            cv2.circle(canvas, (px, py), 1, board, -1)
    for _ in range(int(rng.integers(2, 5))):
        x0, y0 = int(rng.integers(10, _S - 45)), int(rng.integers(10, _S - 45))
        w, h = int(rng.integers(28, 52)), int(rng.integers(18, 38))
        cv2.rectangle(canvas, (x0, y0), (x0 + w, y0 + h), (20, 22, 26), -1)
        for pin in range(x0 + 4, x0 + w - 2, 5):
            cv2.line(canvas, (pin, y0 - 3), (pin, y0), (190, 190, 195), 1)
            cv2.line(canvas, (pin, y0 + h), (pin, y0 + h + 3), (190, 190, 195), 1)
        text = f"U{int(rng.integers(1, 99))}"
        cv2.putText(
            canvas,
            text,
            (x0 + 3, y0 + h // 2 + 4),
            cv2.FONT_HERSHEY_PLAIN,
            0.55,
            (150, 155, 165),
            1,
        )
    return canvas


def _val_stained_glass(rng: np.random.Generator, _: Sequence[Path]) -> np.ndarray:
    side = _S * 2
    canvas = np.full((side, side, 3), (18, 18, 22), dtype=np.uint8)
    cols, rows = int(rng.integers(3, 6)), int(rng.integers(3, 6))
    xs = np.linspace(0, side, cols + 1)
    ys = np.linspace(0, side, rows + 1)
    xs[1:-1] += rng.uniform(-0.22, 0.22, size=cols - 1) * side / cols
    ys[1:-1] += rng.uniform(-0.22, 0.22, size=rows - 1) * side / rows
    for row in range(rows):
        for col in range(cols):
            x0, x1 = xs[col], xs[col + 1]
            y0, y1 = ys[row], ys[row + 1]
            colour = np.array(_rgb(rng, 35, 255), dtype=np.float64)
            yy, xx = np.mgrid[0:side, 0:side]
            glow = 0.72 + 0.35 * np.sin((xx + yy) * 0.008 + rng.uniform(0, 6))
            panel = np.clip(colour * glow[..., None] + rng.normal(0, 4, (side, side, 3)), 0, 255)
            region = ((xx >= x0) & (xx <= x1) & (yy >= y0) & (yy <= y1)).astype(np.uint8)
            canvas = np.where(region[..., None] > 0, panel.astype(np.uint8), canvas)
            cv2.rectangle(canvas, (int(x0), int(y0)), (int(x1), int(y1)), (16, 16, 20), 7)
    for _ in range(int(rng.integers(2, 5))):
        p1, p2 = rng.integers(0, side, size=(2, 2))
        cv2.line(canvas, tuple(p1), tuple(p2), (16, 16, 20), 6)
    return np.asarray(Image.fromarray(canvas).resize((_S, _S), Image.Resampling.LANCZOS), np.uint8)


def _val_barcode_label(rng: np.random.Generator, _: Sequence[Path]) -> np.ndarray:
    side = _S * 2
    image, draw = _pil_canvas(side, (242, 240, 234))
    header = _rgb(rng, 20, 200)
    draw.rectangle((side * 0.06, side * 0.08, side * 0.94, side * 0.25), fill=header)
    draw.rectangle(
        (side * 0.04, side * 0.04, side * 0.96, side * 0.96), outline=(25, 25, 25), width=8
    )
    word = str(rng.choice(("SHOP", "PRICE", "CODE", "LABEL", "ITEM", "BATCH")))
    font = ImageFont.load_default(size=float(side * 0.09))
    draw.text((side * 0.5, side * 0.165), word, fill=(250, 250, 250), font=font, anchor="mm")
    x = side * 0.12
    while x < side * 0.88:
        width = int(rng.integers(3, 12))
        if rng.uniform() < 0.55:
            draw.rectangle((x, side * 0.32, x + width, side * 0.72), fill=(15, 15, 15))
        x += width + int(rng.integers(2, 8))
    digits = "".join(str(int(v)) for v in rng.integers(0, 10, size=int(rng.integers(8, 13))))
    font = ImageFont.load_default(size=float(side * 0.075))
    draw.text((side * 0.5, side * 0.81), digits, fill=(20, 20, 20), font=font, anchor="mm")
    return np.asarray(image.resize((_S, _S), Image.Resampling.LANCZOS), dtype=np.uint8)


def _val_wood_grain(rng: np.random.Generator, _: Sequence[Path]) -> np.ndarray:
    canvas = np.zeros((_S, _S, 3), dtype=np.uint8)
    planks = int(rng.integers(3, 6))
    base = np.array(_rgb(rng, 100, 205), dtype=np.float64)
    rows, cols = np.mgrid[0:_S, 0:_S].astype(np.float32)
    for plank in range(planks):
        x0, x1 = plank * _S // planks, (plank + 1) * _S // planks
        knot_x = rng.uniform(x0, x1)
        knot_y = rng.uniform(30, _S - 30)
        dist = np.hypot((cols - knot_x) * 0.55, rows - knot_y)
        grain = np.sin(dist * rng.uniform(0.25, 0.5) + rng.uniform(0, 6))
        streak = np.sin(cols * rng.uniform(0.15, 0.4) + rng.uniform(0, 6))
        shade = 0.78 + 0.14 * grain + 0.08 * streak
        tint = (
            base
            * rng.uniform(0.78, 1.18)
            * np.array([1.0, rng.uniform(0.65, 0.95), rng.uniform(0.35, 0.65)])
        )
        panel = tint[None, None, :] * shade[..., None]
        mask = (cols >= x0) & (cols < x1)
        canvas = np.where(mask[..., None], np.clip(panel, 0, 255).astype(np.uint8), canvas)
        cv2.line(canvas, (x0, 0), (x0, _S), (35, 22, 12), 3)
        cv2.ellipse(canvas, (int(knot_x), int(knot_y)), (7, 11), 20.0, 0, 360, (45, 28, 14), 2)
    texture = canvas.astype(np.float32) + rng.normal(0.0, 4.0, size=(_S, _S, 3))
    return np.clip(texture, 0, 255).astype(np.uint8)


def _val_pixel_art(rng, _):
    cells = int(rng.choice((12, 16, 20, 24)))
    grid = rng.integers(0, 6, size=(cells, cells))
    palette = np.asarray([_rgb(rng, 10, 255) for _ in range(6)], dtype=np.uint8)
    palette[0] = _rgb(rng, 15, 90)
    yy, xx = np.mgrid[0:cells, 0:cells]
    for _ in range(int(rng.integers(4, 10))):
        x0, y0 = (int(v) for v in rng.integers(0, cells, size=2))
        span = cells // 2 + 3
        x1, y1 = (
            min(cells, x0 + int(rng.integers(2, span))),
            min(cells, y0 + int(rng.integers(2, span))),
        )
        colour, kind = int(rng.integers(1, 6)), int(rng.integers(3))
        if kind == 0:
            grid[y0:y1, x0:x1] = np.where(rng.uniform(size=(y1 - y0, x1 - x0)) < 0.25, 0, colour)
        elif kind == 1:
            cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
            rad = max(1.0, min(x1 - x0, y1 - y0) / 2)
            grid[(xx - cx) ** 2 + (yy - cy) ** 2 <= rad**2] = colour
        else:
            grid[y0:y1, x0:x1] = colour
            grid[y0 : y0 + 1, x0:x1] = 0
            grid[y0:y1, x0 : x0 + 1] = 0
    image = Image.fromarray(palette[grid]).resize((_S, _S), Image.Resampling.NEAREST)
    return np.asarray(image, dtype=np.uint8)


Generator = Callable[[np.random.Generator, Sequence[Path]], np.ndarray]
_V3_GENERATORS: dict[str, Generator] = {
    "photo_collage": _photo_collage,
    "product_packaging": _product_packaging,
    "street_map": _street_map,
    "geometric_mosaic": _geometric_mosaic,
    "typography_poster": _typography_poster,
    "abstract_strokes": _abstract_strokes,
    "woven_fabric": _woven_fabric,
    "comic_blocks": _comic_blocks,
    "color_noise_art": _color_noise_art,
    "circuit_board": _circuit_board,
    "val_stained_glass": _val_stained_glass,
    "val_barcode_label": _val_barcode_label,
    "val_wood_grain": _val_wood_grain,
    "val_pixel_art": _val_pixel_art,
}


def is_val_unseen_family(family: str) -> bool:
    return family in V3_VAL_UNSEEN_FAMILIES


def v3_benign_texture(family: str, seed: int, photos: Sequence[Path] = ()) -> np.ndarray:
    if family in UNSEEN_FAMILIES:
        raise ValueError(f"{family!r} is a test-only unseen family and may not be rendered here")
    if family in TEXTURE_FAMILIES:
        return benign_texture(family, seed, list(photos))
    generator = _V3_GENERATORS.get(family)
    if generator is None:
        raise ValueError(
            f"unknown v3 texture family {family!r}; choose one of {V3_FAMILIES + TEXTURE_FAMILIES}"
        )
    rendered = generator(np.random.default_rng(seed), list(photos))
    return np.clip(_float(rendered), 0.0, 1.0).astype(np.float32)
