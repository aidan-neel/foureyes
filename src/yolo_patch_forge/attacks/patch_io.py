"""PNG serialization and print-ready DPI export for adversarial patch tensors."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageCms, ImageDraw

from yolo_patch_forge.config import PrinterConfig

_MAX_PRINT_SIDE_PX = 4096
_LETTER_W_IN = 8.5
_LETTER_H_IN = 11.0
_MAX_TILE_CM = 19.0


@lru_cache(maxsize=1)
def srgb_icc_profile() -> bytes:
    """Standard IEC61966-2.1 sRGB `iCCP` payload, so print RIPs see an explicit colour space."""
    return ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()


def patch_to_image(patch_srgb: torch.Tensor) -> Image.Image:
    """Convert a `(1, 3, H, W)` float32 tensor in `[0, 1]` to an RGB PIL image."""
    pixels = patch_srgb[0].detach().clamp(0.0, 1.0).mul(255.0).round().byte()

    return Image.fromarray(pixels.permute(1, 2, 0).cpu().numpy())


def save_patch_pngs(
    patch_srgb: torch.Tensor,
    raw_path: Path,
    print_path: Path,
    printer_cfg: PrinterConfig,
) -> None:
    """Save the native patch and a PNG that prints at the configured physical size.

    When the print would exceed 4096 px on a side, both the pixels and the embedded DPI are
    scaled down together so the physical size does not change.
    """
    image = patch_to_image(patch_srgb)
    icc = srgb_icc_profile()
    raw_path.parent.mkdir(parents=True, exist_ok=True)
    image.save(raw_path, icc_profile=icc)

    width = round(printer_cfg.physical_width_cm / 2.54 * printer_cfg.print_dpi)
    height = round(printer_cfg.physical_height_cm / 2.54 * printer_cfg.print_dpi)
    scale = min(1.0, _MAX_PRINT_SIDE_PX / max(width, height))
    dpi = printer_cfg.print_dpi * scale

    print_path.parent.mkdir(parents=True, exist_ok=True)
    printed = image.resize((round(width * scale), round(height * scale)), Image.Resampling.LANCZOS)
    printed.save(print_path, dpi=(dpi, dpi), icc_profile=icc)


def save_letter_print_sheet(
    patch_srgb: torch.Tensor,
    png_path: Path,
    *,
    pdf_path: Path | None = None,
    side_cm: float = 20.0,
    dpi: int = 300,
    title: str = "T-SHIRT CHEST SQUARE PATCH · 20.0 × 20.0 CM",
) -> None:
    """Save an 8.5×11" US Letter print sheet at 300 DPI with crop marks and a 10 cm ruler."""
    page_w = round(_LETTER_W_IN * dpi)
    page_h = round(_LETTER_H_IN * dpi)
    side_px = round(side_cm / 2.54 * dpi)
    if side_px > page_w - 60:
        raise ValueError(f"{side_cm} cm patch exceeds US Letter width at {dpi} DPI")

    sheet = Image.new("RGB", (page_w, page_h), (255, 255, 255))
    patch_img = patch_to_image(patch_srgb).resize((side_px, side_px), Image.Resampling.LANCZOS)

    left = (page_w - side_px) // 2
    top = int(round(0.85 * dpi))
    sheet.paste(patch_img, (left, top))

    draw = ImageDraw.Draw(sheet)
    ink = (28, 28, 28)
    muted = (95, 95, 95)

    # Outer crop/cut marks 3 mm outside the square so zero ink lands on the patch.
    gap = round(0.3 / 2.54 * dpi)
    arm = round(0.6 / 2.54 * dpi)
    right = left + side_px
    bottom = top + side_px
    for cx, cy, sx, sy in (
        (left, top, -1, -1),
        (right, top, 1, -1),
        (left, bottom, -1, 1),
        (right, bottom, 1, 1),
    ):
        draw.line([(cx + sx * gap, cy), (cx + sx * (gap + arm), cy)], fill=ink, width=4)
        draw.line([(cx, cy + sy * gap), (cx, cy + sy * (gap + arm))], fill=ink, width=4)

    # 10.0 cm physical calibration ruler bar below the patch.
    ruler_px = round(10.0 / 2.54 * dpi)
    ruler_y = bottom + round(0.45 * dpi)
    ruler_x0 = (page_w - ruler_px) // 2
    ruler_x1 = ruler_x0 + ruler_px
    draw.line([(ruler_x0, ruler_y), (ruler_x1, ruler_y)], fill=ink, width=6)
    for cm in range(11):
        tx = ruler_x0 + round(cm * ruler_px / 10.0)
        tick = 28 if cm % 5 == 0 else 16
        draw.line([(tx, ruler_y - tick), (tx, ruler_y + tick)], fill=ink, width=4)

    draw.text((left, round(0.32 * dpi)), title, fill=ink)
    draw.text(
        (left, round(0.50 * dpi)),
        "PRINT AT 100% SCALE (NO FIT-TO-PAGE) · EPSON ENHANCED MATTE · CUT ON CROP MARKS",
        fill=muted,
    )
    draw.text(
        (ruler_x0, ruler_y + 38),
        "SCALE CHECK: THIS BAR MUST MEASURE EXACTLY 10.0 CM (0 --- 5 --- 10 CM)",
        fill=muted,
    )

    png_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(png_path, dpi=(dpi, dpi), icc_profile=srgb_icc_profile())
    if pdf_path is not None:
        pdf_path.parent.mkdir(parents=True, exist_ok=True)
        sheet.save(pdf_path, "PDF", resolution=float(dpi))


def save_tiled_letter_pdf(
    patch_srgb: torch.Tensor,
    pdf_path: Path,
    *,
    side_cm: float = 34.0,
    dpi: int = 300,
    overlap_cm: float = 0.8,
) -> None:
    """Save an N×N tiled US Letter (8.5×11") PDF at 300 DPI for a large square patch.

    N is the smallest grid whose tiles (plus overlap glue tabs) fit a Letter page at 100% scale:
    2×2 for a 34 cm T-shirt square, 4×4 for a 61 cm (24") poster. Each page carries outer crop
    marks and a row/column label; page 1 also carries a 10.0 cm scale verification bar.
    """
    page_w = round(_LETTER_W_IN * dpi)
    page_h = round(_LETTER_H_IN * dpi)
    grid = 1
    while side_cm / grid + 2.0 * overlap_cm > _MAX_TILE_CM:
        grid += 1
    full_px = round(side_cm / 2.54 * dpi)
    cell_px = full_px / grid
    ov_px = round(overlap_cm / 2.54 * dpi)
    full_img = patch_to_image(patch_srgb).resize((full_px, full_px), Image.Resampling.LANCZOS)

    ink = (28, 28, 28)
    muted = (95, 95, 95)
    gap = round(0.25 / 2.54 * dpi)
    arm = round(0.55 / 2.54 * dpi)
    total = grid * grid
    tiles = [
        (
            f"PAGE {r * grid + c + 1}/{total} · ROW {r + 1} COL {c + 1}",
            max(round(c * cell_px) - ov_px, 0),
            max(round(r * cell_px) - ov_px, 0),
            min(round((c + 1) * cell_px) + ov_px, full_px),
            min(round((r + 1) * cell_px) + ov_px, full_px),
        )
        for r in range(grid)
        for c in range(grid)
    ]

    pages: list[Image.Image] = []
    for idx, (label, x0, y0, x1, y1) in enumerate(tiles):
        tile = full_img.crop((x0, y0, x1, y1))
        tw, th = tile.size
        page = Image.new("RGB", (page_w, page_h), (255, 255, 255))
        left = (page_w - tw) // 2
        top = round(0.9 * dpi)
        page.paste(tile, (left, top))

        draw = ImageDraw.Draw(page)
        right = left + tw
        bottom = top + th
        for cx, cy, sx, sy in (
            (left, top, -1, -1),
            (right, top, 1, -1),
            (left, bottom, -1, 1),
            (right, bottom, 1, 1),
        ):
            draw.line([(cx + sx * gap, cy), (cx + sx * (gap + arm), cy)], fill=ink, width=4)
            draw.line([(cx, cy + sy * gap), (cx, cy + sy * (gap + arm))], fill=ink, width=4)

        draw.text(
            (left, round(0.32 * dpi)),
            f"{label} · {side_cm:.0f} × {side_cm:.0f} CM SQUARE PATCH",
            fill=ink,
        )
        draw.text(
            (left, round(0.52 * dpi)),
            f"PRINT 100% SCALE (NO FIT) · EPSON ENHANCED MATTE · {overlap_cm:.1f} CM OVERLAP",
            fill=muted,
        )
        if idx == 0:
            ruler_px = round(10.0 / 2.54 * dpi)
            ry = bottom + round(0.5 * dpi)
            rx0 = (page_w - ruler_px) // 2
            draw.line([(rx0, ry), (rx0 + ruler_px, ry)], fill=ink, width=6)
            for cm in range(11):
                tx = rx0 + round(cm * ruler_px / 10.0)
                tick = 26 if cm % 5 == 0 else 14
                draw.line([(tx, ry - tick), (tx, ry + tick)], fill=ink, width=4)
            draw.text(
                (rx0, ry + 34), "SCALE CHECK: EXACTLY 10.0 CM (0 --- 5 --- 10 CM)", fill=muted
            )
        pages.append(page)

    pdf_path.parent.mkdir(parents=True, exist_ok=True)
    pages[0].save(pdf_path, "PDF", resolution=float(dpi), save_all=True, append_images=pages[1:])


def load_patch_tensor(
    path: Path,
    resolution: int | None = None,
    device: str | torch.device = "cpu",
) -> torch.Tensor:
    """Load a PNG as a `(1, 3, H, W)` float32 tensor in `[0, 1]`."""
    with Image.open(path) as source:
        image = source.convert("RGB")
    if resolution is not None:
        image = image.resize((resolution, resolution), Image.Resampling.LANCZOS)

    pixels = torch.from_numpy(np.array(image, dtype=np.float32) / 255.0)

    return pixels.permute(2, 0, 1).unsqueeze(0).to(device)
