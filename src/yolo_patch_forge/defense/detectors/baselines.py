"""Training-free patch detectors: local gradient energy, local entropy, and colourfulness.

Each maps a `(B, 3, H, W)` image batch in `[0, 1]` to a `(B, 1, H, W)` score map (higher means
more patch-like) computed over sliding windows, and scores an image by its map's peak.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Literal

import torch
import torch.nn.functional as F

from yolo_patch_forge.sim3d.isp import luminance

BaselineName = Literal["gradient_energy", "local_entropy", "colourfulness"]

WINDOW = 32
STRIDE = 8
ENTROPY_BINS = 16
_SOBEL_X = torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]]) / 8.0
_EPS = 1e-6


def _windowed(values: torch.Tensor) -> torch.Tensor:
    return F.avg_pool2d(values, WINDOW, STRIDE, padding=WINDOW // 2, count_include_pad=False)


def _to_input_size(pooled: torch.Tensor, height: int, width: int) -> torch.Tensor:
    return F.interpolate(pooled, size=(height, width), mode="bilinear", align_corners=False)


def gradient_energy_map(images: torch.Tensor) -> torch.Tensor:
    """LGS-style map: windowed mean Sobel magnitude, normalised by the image's median energy.

    Dividing by the image's own median window energy keeps a busy photo from looking like a
    patch everywhere; a patch stands out as a window far above its surroundings.
    """
    gray = luminance(images)
    kernel_x = _SOBEL_X.to(images).view(1, 1, 3, 3)
    kernel_y = kernel_x.transpose(2, 3)
    padded = F.pad(gray, (1, 1, 1, 1), mode="replicate")
    magnitude = torch.hypot(F.conv2d(padded, kernel_x), F.conv2d(padded, kernel_y))
    pooled = _windowed(magnitude)
    median = pooled.flatten(1).median(dim=1).values.view(-1, 1, 1, 1)
    normalised = pooled / (median + 0.01)

    return _to_input_size(normalised, *images.shape[-2:])


def local_entropy_map(images: torch.Tensor) -> torch.Tensor:
    """Jedi-style map: Shannon entropy (bits) of the luma histogram in each window."""
    gray = luminance(images).clamp(0.0, 1.0)
    bins = (gray * ENTROPY_BINS).long().clamp(max=ENTROPY_BINS - 1)
    entropy = torch.zeros_like(_windowed(gray))
    for index in range(ENTROPY_BINS):
        share = _windowed((bins == index).to(images.dtype))
        entropy -= share * torch.log2(share + _EPS)

    return _to_input_size(entropy, *images.shape[-2:])


def colourfulness_map(images: torch.Tensor) -> torch.Tensor:
    """Hasler-Suesstrunk colourfulness of each window: chroma spread plus mean chroma."""
    red, green, blue = images[:, 0:1], images[:, 1:2], images[:, 2:3]
    rg = red - green
    yb = 0.5 * (red + green) - blue
    spread = torch.zeros_like(_windowed(rg))
    offset = torch.zeros_like(spread)
    for channel in (rg, yb):
        mean = _windowed(channel)
        spread += (_windowed(channel * channel) - mean * mean).clamp_min(0.0)
        offset += mean * mean

    colourfulness = spread.sqrt() + 0.3 * offset.sqrt()

    return _to_input_size(colourfulness, *images.shape[-2:])


BASELINES: dict[BaselineName, Callable[[torch.Tensor], torch.Tensor]] = {
    "gradient_energy": gradient_energy_map,
    "local_entropy": local_entropy_map,
    "colourfulness": colourfulness_map,
}


def peak_score(maps: torch.Tensor) -> torch.Tensor:
    """Image score of a `(B, 1, H, W)` map: its maximum, shape `(B,)`."""
    return maps.flatten(1).amax(dim=1)
