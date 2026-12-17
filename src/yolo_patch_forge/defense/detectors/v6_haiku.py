"""Haiku ultra-fast backbones, frozen/recalibrated BatchNorm, and Conv-BN folding."""

from __future__ import annotations

import copy
from collections.abc import Iterable

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torchvision import models
from torchvision.models._utils import IntermediateLayerGetter

from yolo_patch_forge.defense.detectors.v3_signals import pool_peaks


class FusedHaikuGuard(nn.Module):
    """Single-input pure-PyTorch Haiku guard returning (probabilities, pool12 score)."""

    def __init__(self, model: nn.Module) -> None:
        super().__init__()
        self.model = model

    def forward(self, images: Tensor) -> tuple[Tensor, Tensor]:
        logits = self.model(images)
        return logits.sigmoid(), pool_peaks(logits, (12,))[:, 0]


def _conv_bn_relu(
    in_ch: int, out_ch: int, stride: int = 1, momentum: float = 0.01
) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(in_ch, out_ch, 3, stride=stride, padding=1, bias=False),
        nn.BatchNorm2d(out_ch, momentum=momentum),
        nn.ReLU(inplace=True),
    )


class ResNet18TinyFPN(nn.Module):
    """ImageNet-pretrained 4-stage ResNet18 with foldable 32-ch stride-4 FPN."""

    def __init__(
        self,
        pretrained: bool = True,
        *,
        dec_ch: int = 32,
        freeze_backbone_bn: bool = True,
    ) -> None:
        super().__init__()
        weights = models.ResNet18_Weights.DEFAULT if pretrained else None
        base = models.resnet18(weights=weights)
        self.backbone = IntermediateLayerGetter(
            base, {"layer1": "0", "layer2": "1", "layer3": "2", "layer4": "3"}
        )
        self.freeze_backbone_bn = freeze_backbone_bn
        self.lateral = nn.ModuleList(nn.Conv2d(c, dec_ch, 1) for c in (512, 256, 128, 64))
        self.smooth = nn.Sequential(
            nn.Conv2d(dec_ch, dec_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(dec_ch),
            nn.ReLU(inplace=True),
        )
        self.head = nn.Conv2d(dec_ch, 1, 1)

    def train(self, mode: bool = True) -> ResNet18TinyFPN:
        super().train(mode)
        if mode and self.freeze_backbone_bn:
            for mod in self.backbone.modules():
                if isinstance(mod, nn.BatchNorm2d):
                    mod.eval()
        return self

    def forward(self, x: Tensor) -> Tensor:
        stages = list(self.backbone(x).values())
        top: Tensor | None = None
        for feat, lat in zip(reversed(stages), self.lateral, strict=True):
            proj = lat(feat)
            top = (
                proj
                if top is None
                else proj + F.interpolate(top, size=feat.shape[-2:], mode="nearest")
            )
        assert top is not None
        return self.head(self.smooth(top))


class _TurboBackbone(nn.Module):
    def __init__(
        self,
        widths: tuple[int, ...] = (16, 32, 64, 128, 192),
        extra_blocks: tuple[int, ...] = (0, 1, 2, 4, 1),
        momentum: float = 0.01,
    ) -> None:
        super().__init__()
        self.stem = _conv_bn_relu(3, widths[0], stride=2, momentum=momentum)
        self.stages = nn.ModuleList()
        in_ch = widths[0]
        for width, extras in zip(widths[1:], extra_blocks[1:], strict=True):
            blocks = [_conv_bn_relu(in_ch, width, stride=2, momentum=momentum)]
            blocks.extend(
                _conv_bn_relu(width, width, stride=1, momentum=momentum) for _ in range(extras)
            )
            self.stages.append(nn.Sequential(*blocks))
            in_ch = width

    def forward(self, x: Tensor) -> list[Tensor]:
        feat = self.stem(x)
        outputs: list[Tensor] = []
        for stage in self.stages:
            feat = stage(feat)
            outputs.append(feat)
        return outputs


class Turbo512Net(nn.Module):
    """Pure 3x3+1x1 Conv-BN-ReLU stride-4 network (1.35M folded params, ANE-native)."""

    def __init__(
        self,
        widths: tuple[int, ...] = (16, 32, 64, 128, 192),
        extra_blocks: tuple[int, ...] = (0, 1, 2, 4, 1),
        *,
        dec_ch: int = 32,
        bn_momentum: float = 0.01,
        freeze_bn: bool = False,
    ) -> None:
        super().__init__()
        self.freeze_bn = freeze_bn
        self.backbone = _TurboBackbone(widths, extra_blocks, momentum=bn_momentum)
        self.lateral = nn.ModuleList(nn.Conv2d(c, dec_ch, 1) for c in reversed(widths[1:]))
        self.smooth = _conv_bn_relu(dec_ch, dec_ch, stride=1, momentum=bn_momentum)
        self.head = nn.Conv2d(dec_ch, 1, 1)

    def train(self, mode: bool = True) -> Turbo512Net:
        super().train(mode)
        if mode and self.freeze_bn:
            for mod in self.modules():
                if isinstance(mod, nn.BatchNorm2d):
                    mod.eval()
        return self

    def forward(self, x: Tensor) -> Tensor:
        stages = self.backbone(x)
        top: Tensor | None = None
        for feat, lat in zip(reversed(stages), self.lateral, strict=True):
            proj = lat(feat)
            top = (
                proj
                if top is None
                else proj + F.interpolate(top, size=feat.shape[-2:], mode="nearest")
            )
        assert top is not None
        return self.head(self.smooth(top))


def _fold_module_inplace(module: nn.Module) -> None:
    children = list(module.named_children())
    idx = 0
    while idx < len(children):
        name, child = children[idx]
        if (
            idx + 1 < len(children)
            and isinstance(child, nn.Conv2d)
            and isinstance(children[idx + 1][1], nn.BatchNorm2d)
        ):
            bn_name, bn = children[idx + 1]
            fused = nn.utils.fuse_conv_bn_eval(child, bn)
            setattr(module, name, fused)
            setattr(module, bn_name, nn.Identity())
            idx += 2
            continue
        _fold_module_inplace(child)
        idx += 1


def fold_bn_eval(module: nn.Module) -> nn.Module:
    """Return an FP32 eval copy with every Conv2d+BatchNorm2d pair algebraically fused."""
    folded = copy.deepcopy(module).eval().float()
    _fold_module_inplace(folded)
    remaining = [name for name, m in folded.named_modules() if isinstance(m, nn.BatchNorm2d)]
    if remaining:
        raise RuntimeError(f"unfolded BatchNorm2d modules remain: {remaining[:5]}")
    return folded


@torch.inference_mode()
def recalibrate_bn(
    model: nn.Module,
    loader: Iterable[tuple[Tensor, ...]],
    device: torch.device | str,
    *,
    max_batches: int = 100,
    only_decoder: bool = False,
    input_size: int | None = None,
) -> int:
    """Cumulatively recompute BN running stats on EMA weights using train-only batches."""
    target_device = torch.device(device)
    backbone_bns: set[nn.Module] = set()
    if only_decoder:
        net = getattr(model, "net", model)
        backbone = getattr(net, "backbone", None)
        if backbone is not None:
            backbone_bns = {m for m in backbone.modules() if isinstance(m, nn.BatchNorm2d)}

    targets = [
        m for m in model.modules() if isinstance(m, nn.BatchNorm2d) and m not in backbone_bns
    ]
    if not targets:
        return 0

    was_training = model.training
    saved_momentum = [m.momentum for m in targets]
    model.eval()
    for bn in targets:
        bn.reset_running_stats()
        bn.momentum = None
        bn.train()

    batches = 0
    for batch in loader:
        images = batch[0].to(target_device, non_blocking=True)
        if input_size is not None and images.shape[-2:] != (input_size, input_size):
            images = F.interpolate(
                images, size=(input_size, input_size), mode="bilinear", align_corners=False
            )
        with torch.autocast(target_device.type, enabled=False):
            model(images.float())
        batches += 1
        if batches >= max_batches:
            break

    for bn, mom in zip(targets, saved_momentum, strict=True):
        bn.momentum = mom
        bn.eval()
    if was_training:
        model.train()
    return batches
