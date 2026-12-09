"""Learned per-pixel patch segmenter: torchvision LR-ASPP on a MobileNetV3-Large backbone."""

from __future__ import annotations

from pathlib import Path

import torch
from torch import nn
from torchvision.models import MobileNet_V3_Large_Weights
from torchvision.models.segmentation import lraspp_mobilenet_v3_large

TOPK_PIXELS = 256
_MEAN = (0.485, 0.456, 0.406)
_STD = (0.229, 0.224, 0.225)


class PatchSegNet(nn.Module):
    """Maps `(B, 3, H, W)` images in `[0, 1]` to `(B, 1, H, W)` patch logits."""

    mean: torch.Tensor
    std: torch.Tensor

    def __init__(self, pretrained_backbone: bool = True) -> None:
        super().__init__()
        weights = MobileNet_V3_Large_Weights.IMAGENET1K_V1 if pretrained_backbone else None
        self.net = lraspp_mobilenet_v3_large(weights=None, weights_backbone=weights, num_classes=1)
        self.register_buffer("mean", torch.tensor(_MEAN).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor(_STD).view(1, 3, 1, 1), persistent=False)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.net((images - self.mean) / self.std)["out"]


def topk_score(probs: torch.Tensor, k: int = TOPK_PIXELS) -> torch.Tensor:
    """Image score: mean of the `k` highest pixel probabilities, shape `(B,)`."""
    flat = probs.flatten(1)

    return flat.topk(min(k, flat.shape[1]), dim=1).values.mean(dim=1)


def load_segnet(checkpoint: Path, device: str) -> PatchSegNet:
    """A trained segmenter in eval mode; the backbone is never re-downloaded for loading."""
    model = PatchSegNet(pretrained_backbone=False)
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))

    return model.to(device).eval()
