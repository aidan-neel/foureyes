"""Exact algebraic collapse of the linear FPN projection and head into per-level 1x1 heads.

`_FPN` ends in `project` (1x1, no activation), bilinear upsampling and `head` (1x1). All three
are linear, and bilinear resizing commutes with 1x1 channel mixing (its weights sum to one, so
constants pass through unchanged). The 32-channel projection therefore folds into one scalar
head per pyramid level, applied at native resolution before upsampling, plus a scalar RGB head.
"""

from __future__ import annotations

import copy

import torch
from torch import Tensor, nn

from yolo_patch_forge.defense.detectors.segnet_v3 import _FPN, _resize


class CollapsedFPN(nn.Module):
    """`_FPN` with `project` and the fused half of `head` folded into per-level scalar heads."""

    def __init__(
        self,
        backbone: nn.Module,
        lateral: nn.ModuleList,
        smooth: nn.ModuleList,
        rgb: nn.Module,
        level_heads: nn.ModuleList,
        rgb_head: nn.Conv2d,
        *,
        swin: bool,
    ) -> None:
        super().__init__()
        if not len(lateral) == len(smooth) == len(level_heads):
            raise ValueError("lateral, smooth and level_heads need one entry per pyramid level")
        self.backbone = backbone
        self.lateral = lateral
        self.smooth = smooth
        self.rgb = rgb
        self.level_heads = level_heads
        self.rgb_head = rgb_head
        self.swin = swin

    @classmethod
    def from_fpn(cls, fpn: _FPN) -> CollapsedFPN:
        """Fold `fpn.project` and `fpn.head` exactly; shares the backbone and stems by reference."""
        project, head = fpn.project, fpn.head
        fused_channels = project.out_channels
        levels = len(fpn.lateral)
        width = project.in_channels // levels
        if project.in_channels != levels * width or head.in_channels != fused_channels + 16:
            raise ValueError("unexpected _FPN projection or head shape")
        if project.bias is None or head.bias is None:
            raise ValueError("collapse expects biased project and head convolutions")

        dtype = head.weight.dtype
        with torch.no_grad():
            w_h = head.weight[0, :fused_channels, 0, 0].double()
            w_p = project.weight[:, :, 0, 0].double()
            w_eq = w_h @ w_p
            b_eq = head.bias[0].double() + w_h @ project.bias.double()

            level_heads = nn.ModuleList()
            for i in range(levels):
                conv = nn.Conv2d(width, 1, 1, bias=False)
                conv.weight.copy_(w_eq[i * width : (i + 1) * width].view(1, width, 1, 1))
                level_heads.append(conv)

            rgb_head = nn.Conv2d(head.in_channels - fused_channels, 1, 1, bias=True)
            rgb_head.weight.copy_(head.weight[:, fused_channels:].double())
            rgb_head.bias.copy_(b_eq.view(1))

        device = head.weight.device
        return cls(
            fpn.backbone,
            fpn.lateral,
            fpn.smooth,
            fpn.rgb,
            level_heads.to(device=device, dtype=dtype),
            rgb_head.to(device=device, dtype=dtype),
            swin=fpn.swin,
        )

    def forward(self, x: Tensor) -> Tensor:
        stages = list(self.backbone(x).values())
        levels = []
        top = None

        for stage, lateral, smooth, level_head in zip(
            reversed(stages), self.lateral, self.smooth, self.level_heads, strict=True
        ):
            feature = lateral(stage.permute(0, 3, 1, 2) if self.swin else stage)
            top = feature if top is None else feature + _resize(top, feature.shape[-2:])
            levels.append(level_head(smooth(top)))

        size = levels[-1].shape[-2:]
        fused = levels[-1]
        for level in levels[:-1]:
            fused = fused + _resize(level, size)
        rgb = self.rgb(x)

        return _resize(fused, rgb.shape[-2:]) + self.rgb_head(rgb)


def collapse_fpn_eval(model: nn.Module) -> nn.Module:
    """Return an eval copy with every `_FPN` replaced by its exact `CollapsedFPN` equivalent.

    Models without an `_FPN` decoder (e.g. `ResNet18TinyFPN`) come back as a plain eval copy.
    """
    clone = copy.deepcopy(model).eval()
    if isinstance(clone, _FPN):
        return CollapsedFPN.from_fpn(clone).eval()

    targets = [(name, m) for name, m in clone.named_modules() if isinstance(m, _FPN)]
    for name, fpn in targets:
        parent_name, _, attr = name.rpartition(".")
        parent = clone.get_submodule(parent_name) if parent_name else clone
        setattr(parent, attr, CollapsedFPN.from_fpn(fpn).eval())

    return clone
