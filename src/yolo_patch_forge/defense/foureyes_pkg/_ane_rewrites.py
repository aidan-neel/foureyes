"""In-place inference rewrites for fixed-size, batch-one FourEyes export after collapse_fpn_eval."""

import math
from copy import deepcopy

import torch
import torch.nn.functional as F
from torch import nn
from torchvision.models.convnext import CNBlock, LayerNorm2d
from torchvision.models.swin_transformer import PatchMergingV2

from ..detectors.segnet_v3 import _resize
from ..detectors.v7_fpn_collapse import CollapsedFPN
from ..detectors.v11_evidence import _PAD_VAL, BoundedEvidenceFusion, SafeForensicBranch


def _conv(weight, bias=None, stride=1):
    out, channels, kernel, _ = weight.shape
    layer = nn.Conv2d(channels, out, kernel, stride, bias=bias is not None, device="meta")
    layer.weight = nn.Parameter(weight.contiguous(), requires_grad=False)
    if bias is not None:
        layer.bias = nn.Parameter(bias, requires_grad=False)
    return layer


def _pointwise(linear):
    return _conv(linear.weight[:, :, None, None], linear.bias)


def _standardize(x, dims, eps, scale, guard):
    d = x - x.mean(dims, keepdim=True)
    if guard:
        # Late downsampling layers can exceed 1300. Keep squares below the FP16 limit.
        scale = scale / (d.abs().amax(dims, keepdim=True) * (scale / 128)).clamp_min(1.0)
    d = d * scale
    return d * torch.rsqrt(d.square().mean(dims, keepdim=True) + eps * (scale * scale))


class _ChannelNorm(nn.Module):
    def __init__(self, norm, scale=1, guard=False):
        super().__init__()
        self.eps, self.scale, self.guard = norm.eps, scale, guard
        self.weight, self.bias = norm.weight, norm.bias

    def forward(self, x):
        y = _standardize(x, 1, self.eps, self.scale, self.guard)
        if self.weight is None:
            return y
        return y * self.weight[:, None, None] + self.bias[:, None, None]


class _PackedCNBlock(nn.Module):
    def __init__(self, block):
        super().__init__()
        self.block = block.block
        self.layer_scale = block.layer_scale

    def forward(self, x):
        y = self.block[0](x)
        z = y.flatten(2).unsqueeze(2)
        for i in range(1, 5):
            z = self.block[i](z)
        return x + self.layer_scale * z.reshape_as(y)


def rewrite_convnext_pointwise(model, *, pack_mlp: bool = False):
    backbone = model.net.backbone
    for name, block in list(backbone.named_modules()):
        if not isinstance(block, CNBlock):
            continue
        seq = block.block
        if isinstance(seq[3], nn.Linear):
            norm = seq[1] if isinstance(seq[1], _ChannelNorm) else _ChannelNorm(seq[2])
            block.block = nn.Sequential(
                seq[0], norm, _pointwise(seq[3]), seq[4], _pointwise(seq[5])
            )
            block.layer_scale = nn.Parameter(block.layer_scale.reshape(1, -1, 1, 1), False)
        if pack_mlp:
            backbone.set_submodule(name, _PackedCNBlock(block))
    return model.eval()


class _CoarseFPN(CollapsedFPN):
    def __init__(self, net):
        super().__init__(
            net.backbone,
            net.lateral,
            net.smooth,
            net.rgb,
            net.level_heads,
            net.rgb_head,
            swin=net.swin,
        )
        self.register_buffer(
            "kernel", net.rgb_head.weight.new_tensor([0.125, 0.75, 0.125]).reshape(1, 1, 1, 3)
        )

    def forward(self, x):
        top = None
        levels = []
        for i, stage in enumerate(reversed(list(self.backbone(x).values()))):
            lat = self.lateral[i](stage.permute(0, 3, 1, 2) if self.swin else stage)
            top = lat if top is None else lat + _resize(top, lat.shape[-2:])
            levels.append(self.level_heads[i](self.smooth[i](top)))
        fused = levels[-1]
        for level in levels[:-1]:
            fused = fused + _resize(level, fused.shape[-2:])
        fused = F.conv2d(F.pad(fused, (1, 1, 1, 1), "replicate"), self.kernel)
        fused = F.conv2d(fused, self.kernel.transpose(2, 3))
        return fused + F.avg_pool2d(self.rgb_head(self.rgb(x)), 2)


class _MeanPad(nn.Module):
    def __init__(self, mean):
        super().__init__()
        self.values = mean.flatten().tolist()

    def forward(self, x):
        return torch.cat(
            [F.pad(c, (1,) * 4, value=v) for c, v in zip(x.chunk(3, 1), self.values, strict=True)],
            1,
        )


@torch.no_grad()
def rewrite_convnext_norm_and_stems(model, *, fp16_safe_eps: bool = True):
    """Return stride-four appearance logits. Supports either backbone, with or without R6."""
    net = model.net
    scale = 8 if fp16_safe_eps else 1
    for name, layer in list(net.backbone.named_modules()):
        if isinstance(layer, LayerNorm2d):
            net.backbone.set_submodule(name, _ChannelNorm(layer, scale, True))
        if isinstance(layer, (CNBlock, _PackedCNBlock)):
            seq = layer.block
            if isinstance(seq[3], nn.Linear):
                seq[1], seq[2] = _ChannelNorm(seq[2], scale), seq[1]
                expand = seq[3]
            else:
                expand = seq[2]
            norm = seq[1]
            norm.scale = scale
            w = expand.weight.flatten(1).double()
            expand.bias.add_(w @ norm.bias.double())
            expand.weight.copy_((w * norm.weight).reshape_as(expand.weight))
            norm.weight = norm.bias = None

    for stem in (net.backbone["0"], net.rgb[0]):
        conv = stem[0]
        w = conv.weight.double() / model.std
        bias = -(w * model.mean).sum((1, 2, 3))
        if conv.bias is not None:
            bias += conv.bias
        folded = _conv(w.to(conv.weight), bias.to(conv.weight), conv.stride)
        stem[0] = nn.Sequential(_MeanPad(model.mean), folded) if conv.padding[0] else folded
    model.mean.zero_()
    model.std.fill_(1)
    model.net = _CoarseFPN(net)
    return model.eval()


def _shift(x, n):
    x = torch.cat((x[:, :, n:], x[:, :, :n]), 2)
    return torch.cat((x[:, :, :, n:], x[:, :, :, :n]), 3)


class _WindowAttention(nn.Module):
    def __init__(self, attention, size, broadcast_norm, split_heads):
        from .export import _StaticAttention

        super().__init__()
        a = (
            attention
            if isinstance(attention, _StaticAttention)
            else _StaticAttention(attention, size)
        )
        self.size, self.pad, self.shift = size, a.padding, a.shift
        self.blocks, self.channels = a.side // 8, a.qkv.in_features
        self.heads, self.split = a.heads, split_heads
        self.broadcast, self.eps = broadcast_norm, a.eps
        self.qkv = _conv(a.qkv.weight[:, :, None, None], a.bias)
        self.proj = _pointwise(a.projection)
        self.register_buffer("scale", a.scale.reshape(-1, 1, 1, 1))
        self.register_buffer("relative", a.relative.transpose(0, 1))
        if self.shift:
            self.register_buffer("mask", a.mask.transpose(0, 1))

    def _normalize(self, x):
        if self.broadcast:
            return x / torch.linalg.vector_norm(x, dim=-1, keepdim=True).clamp_min(self.eps)
        return F.normalize(x, dim=-1, eps=self.eps)

    def _attend(self, q, k, v, scale, bias):
        def tokens(t):
            return t.reshape(-1, 32, self.blocks**2, 64).permute(0, 2, 3, 1)

        q, k, v = tokens(q), tokens(k), tokens(v)
        logits = (self._normalize(q) @ self._normalize(k).transpose(2, 3)) * scale + bias
        if self.shift:
            logits = logits + self.mask
        out = logits.softmax(-1) @ v
        return out.permute(0, 3, 1, 2).reshape(1, -1, self.blocks**2, 64)

    def forward(self, x):
        b, c = self.blocks, self.channels
        if self.pad:
            x = F.pad(x, (0, self.pad, 0, self.pad))
        if self.shift:
            x = _shift(x, self.shift)
        x = x.reshape(c * b, 8, b, 8).transpose(1, 2).reshape(1, c, b * b, 64)
        q, k, v = self.qkv(x).chunk(3, 1)
        if self.split:
            parts = [t.chunk(self.heads, 1) for t in (q, k, v)]
            parts.extend(t.chunk(self.heads, 0) for t in (self.scale, self.relative))
            x = torch.cat([self._attend(*args) for args in zip(*parts, strict=True)], 1)
        else:
            x = self._attend(q, k, v, self.scale, self.relative)
        x = self.proj(x).reshape(c * b, b, 8, 8).transpose(1, 2).reshape(1, c, b * 8, b * 8)
        if self.shift:
            x = _shift(x, -self.shift)
        return x[:, :, : self.size, : self.size]


def rewrite_swin_ane(model, size, *, broadcast_norm=False, split_heads=False):
    if size % 32:
        raise ValueError("Swin export requires size divisible by 32")
    net = model.net
    stem = net.backbone["0"]
    net.backbone["0"] = nn.Sequential(stem[0], _ChannelNorm(stem[2], 4))
    for i in (1, 3, 5, 7):
        grid = size // (4 << (i // 2))
        for block in net.backbone[str(i)]:
            block.attn = _WindowAttention(block.attn, grid, broadcast_norm, split_heads)
            block.norm1 = _ChannelNorm(block.norm1, 4, i == 7)
            block.norm2 = _ChannelNorm(block.norm2, 4, i == 7)
            mlp = block.mlp
            block.mlp = nn.Sequential(_pointwise(mlp[0]), mlp[1], _pointwise(mlp[3]))
        merge = net.backbone[str(i - 1)]
        if isinstance(merge, PatchMergingV2):
            # torchvision concatenates 00,10,01,11 (column before row).
            w = merge.reduction.weight.reshape(-1, 2, 2, merge.dim).permute(0, 3, 2, 1)
            net.backbone[str(i - 1)] = nn.Sequential(
                _conv(w, stride=2), _ChannelNorm(merge.norm, 4, True)
            )
    net.swin = False
    return model.eval()


class _GroupNorm(nn.Module):
    def __init__(self, layer, mode):
        super().__init__()
        self.groups, self.eps, self.mode = layer.num_groups, layer.eps, mode
        self.weight, self.bias = layer.weight, layer.bias

    def forward(self, x):
        z = x.reshape(x.size(0), self.groups, -1, x.size(3))
        if self.mode == "instance_norm":
            z = F.instance_norm(z * 4, eps=self.eps * 16)
        else:
            z = _standardize(z, (2, 3), self.eps, 4, True)
        return z.reshape_as(x) * self.weight[:, None, None] + self.bias[:, None, None]


def rewrite_groupnorm_rank4(model, mode="explicit"):
    if mode not in ("explicit", "instance_norm"):
        raise ValueError(f"Unknown group normalization mode {mode}")
    for name, mod in list(model.named_modules()):
        if isinstance(mod, nn.GroupNorm):
            model.set_submodule(name, _GroupNorm(mod, mode))
    return model.eval()


class _RoIFusion(BoundedEvidenceFusion):
    def forward(self, rgb_logits_s4, evidence_feats):
        # Discard legacy _Stage's placeholder during tracing. New callers can omit it.
        return super().forward(rgb_logits_s4, evidence_feats[-2:])


def prune_roi_fusion(model):
    """Only for a private RoI copy. Supply [forensic features, tanh(aux/4)] to fusion."""
    old = model.fusion
    if old.conv[0].in_channels != 51:
        raise ValueError("Expected v13 fusion with 51 inputs")
    fusion = _RoIFusion(18, old.bound, old.neg_scale)
    fusion.conv, fusion.out = deepcopy(old.conv), old.out
    conv = fusion.conv[0]
    conv.in_channels = 18
    conv.weight = nn.Parameter(torch.cat((conv.weight[:, :1], conv.weight[:, 34:]), 1), False)
    model.fusion = fusion
    return model.eval()


class _SpatialAttention(nn.Module):
    def __init__(self, attn):
        super().__init__()
        self.qkv, self.pe, self.proj = attn.qkv, attn.pe, attn.proj
        self.heads, self.key, self.dim = attn.num_heads, attn.key_dim, attn.head_dim
        self.scale = attn.scale

    def forward(self, x):
        values, results = [], []
        for head in self.qkv(x).chunk(self.heads, 1):
            q, k, v = head.split((self.key, self.key, self.dim), 1)
            q, k = (t.reshape(1, 1, self.key, -1) for t in (q, k))
            scores = ((q.transpose(2, 3) @ k) * self.scale).softmax(-1)
            values.append(v)
            results.append((v.reshape(1, 1, self.dim, -1) @ scores.transpose(2, 3)).reshape_as(v))
        return self.proj(torch.cat(results, 1) + self.pe(torch.cat(values, 1)))


class _TanhSiLU(nn.Module):
    def forward(self, x):
        return x * (0.5 + 0.5 * torch.tanh(0.5 * x))


def rewrite_yolo11n_ane(detector, *, tanh_silu=False):
    """Preserve the stem through layer 4. Apply optional tanh SiLU from layer 5 onward."""
    from ultralytics.nn.modules import Bottleneck, C3k2
    from ultralytics.nn.modules.block import C3k

    from yolo_patch_forge.fourspeed.py_opt import FoldedBottleneckC3k2, FusedC3k

    # Folding the first two bottlenecks amplifies roundoff past 1e-4 on gray letterboxes.
    for i, layer in enumerate(detector.model[5:], 5):
        if not isinstance(layer, C3k2) or len(layer.m) != 1:
            continue
        inner = layer.m[0]
        if isinstance(inner, C3k):
            layer.m[0] = FusedC3k(inner).to(inner.cv1.conv.weight)
        elif isinstance(inner, Bottleneck) and inner.add:
            folded = FoldedBottleneckC3k2(layer)
            folded.i, folded.f = layer.i, layer.f
            detector.model[i] = folded
    psa = detector.model[10].m[0]
    psa.attn = _SpatialAttention(psa.attn)
    if tanh_silu:
        for mod in detector.model[5:].modules():
            if isinstance(getattr(mod, "act", None), nn.SiLU):
                mod.act = _TanhSiLU()
    return detector.eval()


def _correction(size, k, stride=1, pad=None):
    ones = torch.ones(1, 1, size, size)
    return F.avg_pool2d(ones, k, stride, k // 2 if pad is None else pad).reciprocal()


def _top2(probs):
    a, b = probs.chunk(2, 1)
    best, second = torch.maximum(a, b), torch.minimum(a, b)
    # 40 -> 20 -> 10 -> 5. Zero-padded leaves cannot exceed any probability.
    for width in (40, 20, 10, 5, 4, 2):
        if width == 5:
            best, second = (F.pad(t, (0, 0, 0, 0, 0, 3)) for t in (best, second))
        a, b = best.chunk(2, 1)
        c, d = second.chunk(2, 1)
        best = torch.maximum(a, b)
        second = torch.maximum(torch.minimum(a, b), torch.maximum(c, d))
    return best, best - second


class _ScaleStats(nn.Module):
    def __init__(self, size):
        super().__init__()
        self.register_buffer("edge3", _correction(size, 3))
        self.register_buffer("edge11", _correction(size, 11))

    def forward(self, f, logits):
        peak = f.abs().amax(1, keepdim=True)
        scale = peak.clamp_min(1.0)
        norm = ((f / scale).square().sum(1, True) + 1e-4 / scale / scale).sqrt() * scale
        ln = norm.log1p()
        ratio = (peak / (f.abs().mean(1, True) + 1e-4)).log1p()
        best, margin = _top2(logits.sigmoid())
        lp = logits.clamp_max(0.0) - (-logits.abs()).exp().log1p()
        floor = math.log(1e-4)
        shift = lp.amax(1, True).clamp_min(floor) - math.log(256)
        mass = (lp - shift).exp()
        total = torch.maximum(mass.sum(1, True), (floor - shift).exp())
        log_dist = (lp - shift - total.log()).clamp_min(math.log(1e-6))
        entropy = -(mass / total * log_dist).sum(1, True) / math.log(80)
        hits = ((logits + 2.2) * 2).sigmoid().sum(1, True)
        pooled = F.avg_pool2d(torch.cat((ln, best, hits), 1), 3, 1, 1) * self.edge3
        wide = F.avg_pool2d(torch.cat((ln, best), 1), 11, 1, 5) * self.edge11
        contrast, confidence = (pooled[:, :2] - wide).chunk(2, 1)
        return torch.cat(
            (
                ln.clamp(0, 8),
                contrast.clamp(-4, 4),
                ratio.clamp(0, 6),
                best,
                margin,
                entropy.clamp(0, 1.5),
                pooled[:, 2:].log1p().clamp(0, 4),
                confidence.clamp(-1, 1),
            ),
            1,
        )


class ANEStatistics(nn.Module):
    def __init__(self, size=576):
        super().__init__()
        self.scales = nn.ModuleList(_ScaleStats(size // s) for s in (8, 16, 32))

    def forward(self, features, scores):
        stats = []
        for layer, f, logits in zip(self.scales, features, scores, strict=True):
            maps = layer(f, logits)
            stats.append(_resize(maps, features[0].shape[-2:]) if stats else maps)
        return torch.cat(stats, 1)


class _Moments(nn.Module):
    def __init__(self, ratio_scale):
        super().__init__()
        self.register_buffer(
            "scale", torch.tensor([1.0] * 6 + [float(ratio_scale)]).view(1, 7, 1, 1)
        )

    def forward(self, local, valid):
        residual, high, edges, low, mean, sq = local.split((3, 1, 2, 1, 2, 2), 1)
        var = (sq - mean.square()).sum(1, True).clamp_min(0.0)
        stats = torch.cat((residual, edges, var, high / (low + 1e-3)), 1) / self.scale
        # Center before pooling to limit cancellation on flat, high-energy signals.
        stats = stats - stats.mean((2, 3), keepdim=True)
        masked = stats * valid
        packed = torch.cat((valid, masked, masked * stats), 1)
        row = F.avg_pool2d(packed, (1, 11), 1, (0, 5))
        sums = F.avg_pool2d(row, (11, 1), 1, (5, 0))
        moments = sums[:, 1:] / sums[:, :1].clamp_min(1e-3)
        m1, m2 = moments.chunk(2, 1)
        eps = 1e-3 / self.scale.square()
        z = (stats - m1) * torch.rsqrt((m2 - m1.square()).clamp_min(0.0) + eps)
        return z.clamp(-3.0, 3.0) * valid


class _FP32Moments(_Moments):
    """Exclude this scope in the Core ML FP16 op selector for mixed precision export."""

    def forward(self, local, valid):
        return super().forward(local.float(), valid.float())


class ANESafeForensicBranch(SafeForensicBranch):
    def __init__(self, size=576, *, ratio_scale=4.0, fp32_moments: bool = True):
        super().__init__()
        if isinstance(ratio_scale, bool):
            ratio_scale = 4.0 if ratio_scale else 1.0
        if not math.isfinite(ratio_scale) or ratio_scale <= 0:
            raise ValueError("Expected a finite positive ratio divisor")
        self.register_buffer("edge", _correction(size // 2, 4, 2, 1))
        self.moments = (_FP32Moments if fp32_moments else _Moments)(ratio_scale)

    def forward(self, images):
        active = ((images - _PAD_VAL).abs().amax(1, True) > 2e-3).to(images.dtype)
        valid = (F.avg_pool2d(active, 4) > 0.25).to(images.dtype)
        r, g, b = images.chunk(3, 1)
        chroma = torch.cat((r - g, (r + g) * 0.5 - b), 1)
        gray = images.mean(1, True)
        pooled = F.avg_pool2d(torch.cat((chroma, chroma.square(), gray), 1), 2)
        fine = F.conv2d(F.pad(gray, (2,) * 4, "replicate"), self.filters, stride=2)
        coarse = F.conv2d(F.pad(pooled[:, 4:], (1,) * 4, "replicate"), self.coarse)
        fx, fy = fine[:, 4:].chunk(2, 1)
        cx, cy = coarse.chunk(2, 1)
        energy = torch.cat((fx.square() + fy.square(), cx.square() + cy.square()), 1)
        signals = torch.cat(
            (fine[:, :4].square(), (energy + 1e-4).sqrt(), energy[:, 1:], pooled[:, :4]), 1
        )
        local = F.avg_pool2d(signals, 4, 2, 1) * self.edge
        return self.moments(local, valid)
