"""Learned per-pixel patch segmenters (torchvision) and how a frozen one turns images into maps.

`SegnetInference` holds everything test scoring needs besides the weights: the architecture,
the test-time upscale (tiny far-range shirt patches get more pixels), and the image-score rule.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import torch
import torch.nn.functional as F
from pydantic import BaseModel
from torch import nn
from torchvision.models import MobileNet_V3_Large_Weights, ResNet50_Weights
from torchvision.models.segmentation import (
    deeplabv3_mobilenet_v3_large,
    deeplabv3_resnet50,
    fcn_resnet50,
    lraspp_mobilenet_v3_large,
)

SegArch = Literal["lraspp_mnv3", "deeplabv3_mnv3", "deeplabv3_r50", "fcn_r50"]
TOPK_PIXELS = 256
_MEAN = (0.485, 0.456, 0.406)
_STD = (0.229, 0.224, 0.225)


def _build(arch: SegArch, pretrained_backbone: bool) -> nn.Module:
    mobile = MobileNet_V3_Large_Weights.IMAGENET1K_V1 if pretrained_backbone else None
    resnet = ResNet50_Weights.IMAGENET1K_V1 if pretrained_backbone else None
    if arch == "lraspp_mnv3":
        return lraspp_mobilenet_v3_large(weights=None, weights_backbone=mobile, num_classes=1)

    if arch == "deeplabv3_mnv3":
        return deeplabv3_mobilenet_v3_large(weights=None, weights_backbone=mobile, num_classes=1)

    if arch == "deeplabv3_r50":
        return deeplabv3_resnet50(weights=None, weights_backbone=resnet, num_classes=1)

    return fcn_resnet50(weights=None, weights_backbone=resnet, num_classes=1)


class PatchSegNet(nn.Module):
    """Maps `(B, 3, H, W)` images in `[0, 1]` to `(B, 1, H, W)` patch logits."""

    mean: torch.Tensor
    std: torch.Tensor

    def __init__(self, arch: SegArch = "lraspp_mnv3", pretrained_backbone: bool = True) -> None:
        super().__init__()
        self.arch = arch
        self.net = _build(arch, pretrained_backbone)
        self.register_buffer("mean", torch.tensor(_MEAN).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor(_STD).view(1, 3, 1, 1), persistent=False)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.net((images - self.mean) / self.std)["out"]


class SegnetInference(BaseModel):
    """How a frozen segmenter scores images: architecture, test-time upscale, top-k score."""

    arch: SegArch = "lraspp_mnv3"
    upscale: float = 1.0
    topk: int = TOPK_PIXELS


def topk_score(logits: torch.Tensor, k: int = TOPK_PIXELS) -> torch.Tensor:
    """Image score: mean of the `k` highest pixel logits, shape `(B,)`.

    Logits, not probabilities: a confident segmenter pushes many maps to probability exactly
    1.0 in float32, which ties patches with false alarms at the top of the ranking.
    """
    flat = logits.flatten(1)

    return flat.topk(min(k, flat.shape[1]), dim=1).values.mean(dim=1)


def save_segnet(model: PatchSegNet, path: Path) -> None:
    """Save weights with the architecture name, so loading never has to guess it."""
    torch.save({"arch": model.arch, "state_dict": model.state_dict()}, path)


def load_segnet(checkpoint: Path, device: str) -> PatchSegNet:
    """A trained segmenter in eval mode; v1 checkpoints (bare state dicts) are LR-ASPP."""
    payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
    arch: SegArch = "lraspp_mnv3"
    if "state_dict" in payload:
        arch, payload = payload["arch"], payload["state_dict"]

    model = PatchSegNet(arch, pretrained_backbone=False)
    model.load_state_dict(payload)

    return model.to(device).eval()


def segnet_logits(model: PatchSegNet, images: torch.Tensor, upscale: float) -> torch.Tensor:
    """`(B, 1, H, W)` float32 patch logits, run at `upscale` times the input size."""
    height, width = images.shape[-2:]
    if upscale != 1.0:
        size = (round(height * upscale), round(width * upscale))
        images = F.interpolate(images, size=size, mode="bilinear", align_corners=False)

    with torch.autocast(images.device.type, dtype=torch.bfloat16):
        logits = model(images).float()

    if upscale == 1.0:
        return logits

    return F.interpolate(logits, size=(height, width), mode="bilinear", align_corners=False)
