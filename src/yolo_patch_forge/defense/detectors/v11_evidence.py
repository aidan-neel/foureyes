"""FP32-safe Forensics, supervised YOLO11n decoder, and bounded residual fusion for Defense v11."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from yolo_patch_forge.defense.detectors.v11_yolo_features import V11YoloRaw
from yolo_patch_forge.defense.v3_letterbox import PAD_GRAY

_PAD_VAL = PAD_GRAY / 255.0


def _gn_block(in_ch: int, out_ch: int, groups: int = 8) -> nn.Sequential:
    g = min(groups, out_ch)
    while out_ch % g != 0 and g > 1:
        g -= 1
    return nn.Sequential(
        nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
        nn.GroupNorm(g, out_ch),
        nn.GELU(),
    )


class SafeForensicBranch(nn.Module):
    """Letterbox-aware, FP32-safe 7-channel local forensic discrepancy extractor at stride 4.

    Fixes v3's `ForensicDiscrepancyBranch` underflow (`1e-4**2 = 1e-8` -> 0 in FP16) and prevents
    constant-114 letterbox bars from contaminating local 11x11 neighborhood mean/variance.
    """

    channels = 7
    filters: Tensor
    coarse: Tensor

    def __init__(self) -> None:
        super().__init__()
        srm = (
            torch.tensor(
                [
                    [-1, 2, -2, 2, -1],
                    [2, -6, 8, -6, 2],
                    [-2, 8, -12, 8, -2],
                    [2, -6, 8, -6, 2],
                    [-1, 2, -2, 2, -1],
                ],
                dtype=torch.float32,
            )
            / 12.0
        )
        cross = torch.tensor([[-1, 2, -1], [2, -4, 2], [-1, 2, -1]], dtype=torch.float32) / 4.0
        horiz = torch.tensor([[0, 0, 0], [1, -2, 1], [0, 0, 0]], dtype=torch.float32) / 2.0
        laplace = torch.tensor([[0, 1, 0], [1, -4, 1], [0, 1, 0]], dtype=torch.float32) / 4.0
        sobel = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=torch.float32) / 4.0
        small = torch.stack([cross, horiz, laplace, sobel, sobel.T])[:, None]
        filters = torch.cat([srm[None, None], F.pad(small, (1, 1, 1, 1))])
        self.register_buffer("filters", filters, persistent=False)
        self.register_buffer("coarse", small[-2:].clone(), persistent=False)

    def forward(self, images: Tensor) -> Tensor:
        with torch.autocast(images.device.type, enabled=False):
            return self._compute(images.float())

    def _compute(self, images: Tensor) -> Tensor:
        h, w = images.shape[-2:]
        if h % 4 or w % 4:
            images = F.pad(images, (0, -w % 4, 0, -h % 4), mode="replicate")
        # Active viewport mask (1.0 on real image pixels, 0.0 on constant-114 letterbox bars)
        not_bar = ((images - _PAD_VAL).abs().amax(dim=1, keepdim=True) > 2e-3).float()
        active_s4 = F.avg_pool2d(not_bar, 4, stride=4)
        valid = (active_s4 > 0.25).float()

        r, g, b = images.chunk(3, dim=1)
        chroma = torch.cat([r - g, 0.5 * (r + g) - b], dim=1)
        gray = images.mean(1, keepdim=True)
        pooled_s2 = F.avg_pool2d(torch.cat([chroma, chroma.square(), gray], dim=1), 2)
        moments, low = pooled_s2[:, :4], pooled_s2[:, 4:5]
        fine = F.conv2d(F.pad(gray, (2,) * 4, mode="replicate"), self.filters.float(), stride=2)
        coarse = F.conv2d(F.pad(low, (1,) * 4, mode="replicate"), self.coarse.float())
        gradients = torch.cat([fine[:, 4:], coarse], dim=1)
        energy = gradients.unflatten(1, (2, 2)).square().sum(2)
        magnitude = torch.sqrt(energy + 1e-4)
        signals = torch.cat([fine[:, :4].square(), magnitude, energy[:, 1:], moments], dim=1)

        local = F.avg_pool2d(signals, 4, stride=2, padding=1, count_include_pad=False)
        residual, high, edges, low_e, c_mean, c_sq = local.split([3, 1, 2, 1, 2, 2], dim=1)
        c_var = (c_sq - c_mean.square()).sum(1, keepdim=True).clamp_min(0.0)
        ratio = high / (low_e + 1e-3)
        stats = torch.cat([residual, edges, c_var, ratio], dim=1)

        # Single fused 15-channel 11x11 masked neighborhood standardization
        sv = stats * valid
        packed = torch.cat([valid, sv, sv * stats], dim=1)
        p11 = F.avg_pool2d(packed, 11, stride=1, padding=5, count_include_pad=False)
        w_sum = p11[:, :1].clamp_min(1e-3)
        inv_w = w_sum.reciprocal()
        m1 = p11[:, 1:8] * inv_w
        m2 = p11[:, 8:15] * inv_w
        var = (m2 - m1.square()).clamp_min(0.0)
        z = ((stats - m1) * torch.rsqrt(var + 1e-3)).clamp(-3.0, 3.0)
        return z * valid


class V11YoloBranch(nn.Module):
    """Trainable stride-8 YOLO11n evidence decoder with independent auxiliary segmentation head."""

    out_channels = 32

    def __init__(self) -> None:
        super().__init__()
        self.proj_p3 = nn.Sequential(
            nn.Conv2d(64, 32, 1, bias=False), nn.GroupNorm(8, 32), nn.GELU()
        )
        self.proj_p4 = nn.Sequential(
            nn.Conv2d(128, 24, 1, bias=False), nn.GroupNorm(8, 24), nn.GELU()
        )
        self.proj_p5 = nn.Sequential(
            nn.Conv2d(256, 16, 1, bias=False), nn.GroupNorm(8, 16), nn.GELU()
        )
        self.stat_norm = nn.GroupNorm(8, 24)
        # 32 + 24 + 16 + 24 = 96 channels at stride 8
        self.decoder = nn.Sequential(_gn_block(96, 64), _gn_block(64, self.out_channels))
        self.aux_head = nn.Conv2d(self.out_channels, 1, 1)

    def forward(self, raw: V11YoloRaw) -> tuple[Tensor, Tensor]:
        h8, w8 = raw.stats.shape[-2:]
        dt = self.aux_head.weight.dtype
        f3 = self.proj_p3(raw.p3.to(dt))
        f4 = F.interpolate(
            self.proj_p4(raw.p4.to(dt)), size=(h8, w8), mode="bilinear", align_corners=False
        )
        f5 = F.interpolate(
            self.proj_p5(raw.p5.to(dt)), size=(h8, w8), mode="bilinear", align_corners=False
        )
        st = self.stat_norm(raw.stats.to(dt))
        feat = self.decoder(torch.cat([f3, f4, f5, st], dim=1))
        aux_logits = self.aux_head(feat)
        return feat, aux_logits


class V11ForensicBranch(nn.Module):
    """Trainable stride-4 forensic decoder with independent auxiliary segmentation head."""

    out_channels = 16

    def __init__(self) -> None:
        super().__init__()
        self.extractor = SafeForensicBranch()
        self.decoder = nn.Sequential(
            _gn_block(SafeForensicBranch.channels, 16, groups=4),
            _gn_block(16, self.out_channels, groups=4),
        )
        self.aux_head = nn.Conv2d(self.out_channels, 1, 1)

    def forward(
        self,
        images: Tensor,
        *,
        drop_mask: Tensor | None = None,
        raw_forensics: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        raw = (raw_forensics if raw_forensics is not None else self.extractor(images)).to(
            self.aux_head.weight.dtype
        )
        if drop_mask is not None:
            raw = raw * drop_mask.to(raw.dtype)
        feat = self.decoder(raw)
        return feat, self.aux_head(feat)


class BoundedEvidenceFusion(nn.Module):
    """Bounded residual evidence fusion: L_final = L_rgb + bound * tanh(residual / bound).

    Avoids v3's dead zero-gamma initialization by using small random init (std=1e-3, bias=0)
    so initial output matches L_rgb while gradients flow immediately on step 1.
    """

    def __init__(self, in_channels: int, bound: float = 4.0, neg_scale: float = 1.0) -> None:
        super().__init__()
        self.bound = float(bound)
        self.neg_scale = float(neg_scale)
        self.conv = _gn_block(in_channels, 32, groups=8)
        self.out = nn.Conv2d(32, 1, 1)
        nn.init.normal_(self.out.weight, mean=0.0, std=1e-3)
        nn.init.zeros_(self.out.bias)

    def forward(self, rgb_logits_s4: Tensor, evidence_feats: list[Tensor]) -> Tensor:
        size = rgb_logits_s4.shape[-2:]
        aligned = [torch.tanh(rgb_logits_s4 / 4.0)]
        for feat in evidence_feats:
            if feat.shape[-2:] != size:
                feat = F.interpolate(feat, size=size, mode="bilinear", align_corners=False)
            aligned.append(feat)
        raw_res = self.out(self.conv(torch.cat(aligned, dim=1)))
        bounded = self.bound * torch.tanh(raw_res / self.bound)
        if self.neg_scale != 1.0:
            bounded = bounded.clamp_min(0.0) + self.neg_scale * bounded.clamp_max(0.0)
        return rgb_logits_s4 + bounded
