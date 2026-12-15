"""Clean-image reconstruction and stride-two residual evidence."""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from yolo_patch_forge.defense.detectors.v3_signals import _mean, _standardize
from yolo_patch_forge.defense.v3_schema import DEFENSE_V3_DIR

AE_CHECKPOINT = DEFENSE_V3_DIR / "recon_ae" / "best_ae.pt"


def _down(inputs: int, outputs: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(inputs, outputs, 4, 2, 1, bias=False),
        nn.BatchNorm2d(outputs),
        nn.SiLU(),
    )


def _up(inputs: int, outputs: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(inputs, 4 * outputs, 3, padding=1, bias=False),
        nn.PixelShuffle(2),
        nn.BatchNorm2d(outputs),
        nn.SiLU(),
    )


class CleanReconAE(nn.Module):
    residual_scale: Tensor

    def __init__(self) -> None:
        super().__init__()
        self.encoder = nn.Sequential(_down(3, 16), _down(16, 32), _down(32, 48), _down(48, 32))
        self.decoder = nn.Sequential(
            _up(32, 48),
            _up(48, 32),
            _up(32, 16),
            nn.Conv2d(16, 12, 3, padding=1),
            nn.PixelShuffle(2),
            nn.Sigmoid(),
        )
        self.register_buffer("residual_scale", torch.ones(()))

    def forward(self, images: Tensor) -> Tensor:
        h, w = images.shape[-2:]
        if h % 16 or w % 16:
            images = F.pad(images, (0, -w % 16, 0, -h % 16), mode="replicate")

        return self.decoder(self.encoder(images))[..., :h, :w]


def mask_blocks(images: Tensor, probability: float = 0.25, block: int = 16) -> Tensor:
    h, w = images.shape[-2:]
    means = F.avg_pool2d(images, block, ceil_mode=True)
    masked = torch.rand_like(means[:, :1]) < probability
    replacement = F.interpolate(means, scale_factor=block)[..., :h, :w]
    mask = F.interpolate(masked.float(), scale_factor=block)[..., :h, :w]

    return torch.where(mask.bool(), replacement, images)


def reconstruction_loss(reconstructed: Tensor, images: Tensor) -> Tensor:
    delta = reconstructed.float() - images.float()
    loss = delta.abs().mean()

    for scale in (1, 2, 4):
        x = delta if scale == 1 else F.avg_pool2d(delta, scale)
        for axis in (-1, -2):
            loss = loss + 0.25 * x.diff(dim=axis).abs().mean()

    return loss


def residual_magnitudes(images: Tensor, reconstructed: Tensor) -> Tensor:
    delta = images.float() - reconstructed.float()
    red, green, blue = delta.unbind(1)
    rgb = delta.abs().mean(1)
    chroma = ((red - green).abs() + (0.5 * (red + green) - blue).abs()) * 0.5
    gray = delta.mean(1)
    dx = gray.diff(dim=2, append=gray[:, :, -1:])
    dy = gray.diff(dim=1, append=gray[:, -1:, :])
    gradient = 0.5 * (dx.abs() + dy.abs())

    return F.avg_pool2d(torch.stack((rgb, gradient, chroma), 1), 2, ceil_mode=True)


def raw_residual(errors: Tensor) -> Tensor:
    return _mean(errors[:, :1] + errors[:, 1:2], 3)


class ReconAEExtractor:
    """External frozen model. The segmenter owns only its gated projection."""

    channels = 4

    def __init__(
        self, checkpoint: Path = AE_CHECKPOINT, *, model: CleanReconAE | None = None
    ) -> None:
        if model is None:
            model = CleanReconAE()
            payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
            model.load_state_dict(payload["state_dict"])

        self.model = model.eval().requires_grad_(False)
        nn.utils.convert_conv2d_weight_memory_format(self.model, torch.channels_last)

    @torch.no_grad()
    def __call__(self, images: Tensor) -> Tensor:
        if self.model.residual_scale.device != images.device:
            self.model.to(images.device)

        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=images.is_cuda):
            reconstructed = self.model(images)

        errors = residual_magnitudes(images, reconstructed)
        moments = torch.cat((errors, errors.square()), dim=1)
        # Overlapping 8px windows spaced 4px apart span a 48px neighborhood.
        pooled = F.avg_pool2d(moments, 4, 2, 1, ceil_mode=True, count_include_pad=False)
        local = F.interpolate(_mean(pooled, 11), size=errors.shape[-2:], mode="bilinear")
        center, second = local.chunk(2, dim=1)
        z = _standardize(errors, center, second, 0.005)
        absolute = raw_residual(errors) / self.model.residual_scale.clamp_min(1e-4)

        return torch.cat((z, absolute), dim=1)

    def ae_anomaly_score(self, images: Tensor) -> Tensor:
        features = self(images)
        evidence = features[:, :3].mean(1, keepdim=True) + features[:, 3:]
        size = min(8, *features.shape[-2:])

        return F.avg_pool2d(evidence, size, stride=max(1, size // 2)).flatten(1).amax(1)


def ae_anomaly_score(images: Tensor, checkpoint: Path = AE_CHECKPOINT) -> Tensor:
    return ReconAEExtractor(checkpoint).ae_anomaly_score(images)
