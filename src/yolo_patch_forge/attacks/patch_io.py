"""PNG serialization and print-ready DPI export for adversarial patch tensors."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from PIL import Image

from yolo_patch_forge.config import PrinterConfig

_MAX_PRINT_SIDE_PX = 4096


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
    raw_path.parent.mkdir(parents=True, exist_ok=True)
    image.save(raw_path)

    width = round(printer_cfg.physical_width_cm / 2.54 * printer_cfg.print_dpi)
    height = round(printer_cfg.physical_height_cm / 2.54 * printer_cfg.print_dpi)
    scale = min(1.0, _MAX_PRINT_SIDE_PX / max(width, height))
    dpi = printer_cfg.print_dpi * scale

    print_path.parent.mkdir(parents=True, exist_ok=True)
    printed = image.resize((round(width * scale), round(height * scale)), Image.Resampling.LANCZOS)
    printed.save(print_path, dpi=(dpi, dpi))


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
