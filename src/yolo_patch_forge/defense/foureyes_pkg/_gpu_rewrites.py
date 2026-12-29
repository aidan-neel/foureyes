"""Batch-one NHWC SwinV2 export for the Core ML GPU backend."""

import math
from copy import deepcopy

import torch
from torch import nn
from torch.nn import functional as F

from ..detectors.segnet_v3 import _resize
from ._ane_rewrites import rewrite_groupnorm_rank4, rewrite_swin_ane


def _shift(x, offset):
    x = torch.cat((x[:, offset:], x[:, :offset]), 1)
    return torch.cat((x[:, :, offset:], x[:, :, :offset]), 2)


class _PatchMerging(nn.Module):
    def __init__(self, merge, size):
        super().__init__()
        self.size, self.dim = size, merge.dim
        self.reduction, self.norm = merge.reduction, merge.norm

    def forward(self, x):
        # Interleave the rows first to preserve torchvision's 00,10,01,11 order.
        half = self.size // 2
        x = x.reshape(half, 2, self.size, self.dim).transpose(1, 2)
        return self.norm(self.reduction(x.reshape(1, half, half, 4 * self.dim)))


class _GPUAttention(nn.Module):
    def __init__(self, attention, size, use_sdpa):
        from .export import _StaticAttention

        super().__init__()
        a = (
            attention
            if isinstance(attention, _StaticAttention)
            else _StaticAttention(attention, size)
        )
        self.size, self.side, self.window = size, a.side, a.window
        self.pad, self.shift, self.heads = a.padding, a.shift, a.heads
        self.qkv, self.proj = a.qkv, a.projection
        self.use_sdpa = use_sdpa
        self.eps = a.eps
        self.norm_floor = math.sqrt(self.eps)
        self.register_buffer("bias", a.bias)
        self.register_buffer("scale", a.scale.reshape(1, self.heads, 1, 1))
        self.register_buffer(
            "attn_bias", a.relative + a.mask.to(a.relative) if a.shift else a.relative
        )

    def _normalize(self, x):
        # Bound squares by one. Below sqrt(eps), rescaling by that floor makes
        # clamp_min(eps) on the squared norm equivalent to the original norm floor.
        x = x / x.abs().amax(-1, keepdim=True).clamp_min(self.norm_floor)
        return x * torch.rsqrt((x * x).sum(-1, keepdim=True).clamp_min(self.eps))

    def forward(self, x):
        w, b, c = self.window, self.side // self.window, self.qkv.in_features
        if self.pad:
            x = F.pad(x, (0, 0, 0, self.pad, 0, self.pad))
        if self.shift:
            x = _shift(x, self.shift)
        windows = x.reshape(b, w, b, w * c).transpose(1, 2).reshape(b * b, w * w, c)
        qkv = F.linear(windows, self.qkv.weight, self.bias)
        qkv = qkv.reshape(b * b, w * w, 3 * self.heads, c // self.heads).transpose(1, 2)
        qk, v = qkv.split((2 * self.heads, self.heads), 1)
        q, k = self._normalize(qk).chunk(2, 1)
        # coremltools 9 decomposes explicit scales. Cancel MIL's 1/sqrt(d)
        # in the constant per-head scale so the traced graph retains fused SDPA.
        fused = self.use_sdpa and torch.jit.is_tracing()
        q = q * (self.scale * math.sqrt(c // self.heads) if fused else self.scale)
        if self.use_sdpa:
            y = F.scaled_dot_product_attention(
                q, k, v, attn_mask=self.attn_bias, scale=None if fused else 1.0
            )
        else:
            scores = q @ k.transpose(-2, -1) + self.attn_bias
            y = scores.softmax(-1) @ v
        y = self.proj(y.transpose(1, 2).reshape(b * b, w * w, c))
        x = y.reshape(b, b, w, w * c).transpose(1, 2).reshape(1, self.side, self.side, c)
        if self.shift:
            x = _shift(x, -self.shift)
        return x[:, : self.size, : self.size] if self.pad else x


def rewrite_swin_gpu(model, size, *, use_sdpa=True):
    """Specialize a private, collapsed SwinV2 copy for a single full-frame resolution."""
    if model.arch != "swinv2_t_fpn" or size <= 0 or size % 32:
        raise ValueError("Expected swinv2_t_fpn with a positive size divisible by 32")
    backbone = model.net.backbone
    for level, index in enumerate((1, 3, 5, 7)):
        grid = size // (4 << level)
        if level:
            key = str(index - 1)
            backbone[key] = _PatchMerging(backbone[key], 2 * grid)
        for block in backbone[str(index)]:
            block.attn = _GPUAttention(block.attn, grid, use_sdpa)
    return model.eval()


class _HeteroSecondaryFront(nn.Module):
    def __init__(self, model, split_k):
        super().__init__()
        self.register_buffer("mean", model.mean)
        self.register_buffer("std", model.std)
        net = model.net
        bb = net.backbone
        self.stage1 = nn.Sequential(bb["0"], bb["1"])
        self.stage2 = nn.Sequential(bb["2"], bb["3"])
        self.stage3 = nn.Sequential(bb["4"], bb["5"][:split_k])
        # CollapsedFPN indexes lateral projections from coarsest to finest.
        self.lateral0, self.lateral1 = net.lateral[3], net.lateral[2]
        self.rgb, self.rgb_head = net.rgb, net.rgb_head

    def forward(self, rgb):
        x = (rgb - self.mean) / self.std
        s0 = self.stage1(x)
        s1 = self.stage2(s0)
        x3 = self.stage3(s1)
        lat0 = self.lateral0(s0.permute(0, 3, 1, 2))
        lat1 = self.lateral1(s1.permute(0, 3, 1, 2))
        rgb_out = self.rgb_head(self.rgb(x))
        return lat0, lat1, rgb_out, x3.permute(0, 3, 1, 2)


class _HeteroSecondaryTail(nn.Module):
    def __init__(self, model, size, split_k):
        super().__init__()
        net = model.net
        bb = net.backbone
        self.stage3 = bb["5"][split_k:]
        self.stage4 = nn.Sequential(bb["6"], bb["7"])
        self.lateral = net.lateral[:2]
        self.smooth, self.level_heads = net.smooth, net.level_heads
        self.grid = (size // 4, size // 4)
        self.yolo_branch = model.yolo_branch
        self.forensic_branch = model.forensic_branch
        self.fusion = model.fusion

    def forward(
        self, lat0, lat1, rgb_out, x3_nchw, yolo_p3, yolo_p4, yolo_p5, yolo_stats, forensic_7ch
    ):
        from ._export_opt import fuse_full

        s2 = self.stage3(x3_nchw)
        s3 = self.stage4(s2)
        lateral = (self.lateral[0](s3), self.lateral[1](s2), lat1, lat0)
        top = None
        levels = []
        for feature, smooth, head in zip(lateral, self.smooth, self.level_heads, strict=True):
            top = feature if top is None else feature + _resize(top, feature.shape[-2:])
            levels.append(head(smooth(top)))
        fused = levels[-1]
        for level in levels[:-1]:
            fused = fused + _resize(level, fused.shape[-2:])
        coarse = _resize(_resize(fused, rgb_out.shape[-2:]) + rgb_out, self.grid)
        return fuse_full(self, coarse, yolo_p3, yolo_p4, yolo_p5, yolo_stats, forensic_7ch)


@torch.no_grad()
def build_hetero_secondary(model, size, opt):
    """Cut the full-frame Swin at a stage 3 block boundary, with an NCHW handoff."""
    from ._export_opt import _stage_inputs

    split_k = int(opt.r16_hetero)
    gpu = rewrite_swin_gpu(deepcopy(model), size, use_sdpa=opt.r15_gpu_backbone != "batched")
    front = _HeteroSecondaryFront(gpu, split_k).eval()
    ane = rewrite_swin_ane(deepcopy(model), size, broadcast_norm=True, split_heads=True)
    tail = _HeteroSecondaryTail(ane, size, split_k).eval()
    if opt.r11_groupnorm != "none":
        rewrite_groupnorm_rank4(front, opt.r11_groupnorm)
        rewrite_groupnorm_rank4(tail, opt.r11_groupnorm)

    outputs = ["lat0", "lat1", "rgb_out", "x3_nchw"]
    shared = _stage_inputs(size, secondary=True, roi=False, is_v11=True)
    tensors = front(shared.pop("rgb"))
    return front, outputs, tail, dict(zip(outputs, tensors, strict=True)) | shared
