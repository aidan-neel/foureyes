"""Pure-PyTorch DINOv2-S/14 backbone with a lightweight FPN patch decoder."""

from __future__ import annotations

import math
from collections.abc import Sequence

import torch
import torch.nn.functional as F
from torch import Tensor, nn

_DINOV2_URL = "https://dl.fbaipublicfiles.com/dinov2/dinov2_vits14/dinov2_vits14_pretrain.pth"


def _resize(x: Tensor, size: Sequence[int]) -> Tensor:
    return F.interpolate(x, size=list(size), mode="bilinear", align_corners=False)


def _block(inputs: int, channels: int, stride: int = 1) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(inputs, channels, 3, stride, 1, bias=False),
        nn.GroupNorm(8, channels),
        nn.GELU(),
    )


class _LayerScale(nn.Module):
    def __init__(self, dim: int, init_value: float = 1e-5) -> None:
        super().__init__()
        self.gamma = nn.Parameter(torch.full((dim,), init_value))

    def forward(self, x: Tensor) -> Tensor:
        return x * self.gamma


class _Attention(nn.Module):
    def __init__(self, dim: int, num_heads: int) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.qkv = nn.Linear(dim, dim * 3, bias=True)
        self.proj = nn.Linear(dim, dim, bias=True)

    def forward(self, x: Tensor) -> Tensor:
        batch, tokens, dim = x.shape
        qkv = self.qkv(x).reshape(batch, tokens, 3, self.num_heads, self.head_dim)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        attn = F.scaled_dot_product_attention(q, k, v)
        attn = attn.transpose(1, 2).reshape(batch, tokens, dim)

        return self.proj(attn)


class _Mlp(nn.Module):
    def __init__(self, dim: int, hidden: int) -> None:
        super().__init__()
        self.fc1 = nn.Linear(dim, hidden)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden, dim)

    def forward(self, x: Tensor) -> Tensor:
        return self.fc2(self.act(self.fc1(x)))


class _Block(nn.Module):
    def __init__(self, dim: int, num_heads: int, mlp_ratio: float) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = _Attention(dim, num_heads)
        self.ls1 = _LayerScale(dim)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = _Mlp(dim, int(dim * mlp_ratio))
        self.ls2 = _LayerScale(dim)

    def forward(self, x: Tensor) -> Tensor:
        x = x + self.ls1(self.attn(self.norm1(x)))
        x = x + self.ls2(self.mlp(self.norm2(x)))

        return x


class _PatchEmbed(nn.Module):
    def __init__(self, patch_size: int, dim: int) -> None:
        super().__init__()
        self.proj = nn.Conv2d(3, dim, kernel_size=patch_size, stride=patch_size)

    def forward(self, x: Tensor) -> Tensor:
        return self.proj(x)


class ViTSmall14(nn.Module):
    """Official DINOv2 ViT-S/14 layout with bicubic positional interpolation."""

    def __init__(
        self,
        pretrained: bool = False,
        *,
        embed_dim: int = 384,
        depth: int = 12,
        num_heads: int = 6,
        patch_size: int = 14,
        mlp_ratio: float = 4.0,
        img_size: int = 518,
    ) -> None:
        super().__init__()
        self.embed_dim = embed_dim
        self.patch_size = patch_size
        self.img_size = img_size
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        grid = img_size // patch_size
        self.pos_embed = nn.Parameter(torch.zeros(1, 1 + grid * grid, embed_dim))
        self.patch_embed = _PatchEmbed(patch_size, embed_dim)
        self.blocks = nn.ModuleList(_Block(embed_dim, num_heads, mlp_ratio) for _ in range(depth))
        self.norm = nn.LayerNorm(embed_dim)
        self._init_weights()
        if pretrained:
            self._load_official_weights()

    def _init_weights(self) -> None:
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.trunc_normal_(module.weight, std=0.02)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight, mode="fan_out")
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.LayerNorm):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)

    def _load_official_weights(self) -> None:
        state = torch.hub.load_state_dict_from_url(_DINOV2_URL, map_location="cpu")
        result = self.load_state_dict(state, strict=False)
        if result.missing_keys:
            raise RuntimeError(
                f"DINOv2 checkpoint is missing weights: {sorted(result.missing_keys)[:8]}"
            )

    def _pos_tokens(self, gh: int, gw: int, dtype: torch.dtype) -> Tensor:
        if gh * gw + 1 == self.pos_embed.shape[1]:
            return self.pos_embed.to(dtype=dtype)

        grid = int(round(math.sqrt(self.pos_embed.shape[1] - 1)))
        cls_pos = self.pos_embed[:, :1]
        patch_pos = self.pos_embed[:, 1:].reshape(1, grid, grid, self.embed_dim)
        patch_pos = patch_pos.permute(0, 3, 1, 2).float()
        patch_pos = F.interpolate(patch_pos, size=(gh, gw), mode="bicubic", align_corners=False)
        patch_pos = patch_pos.permute(0, 2, 3, 1).reshape(1, gh * gw, self.embed_dim)

        return torch.cat([cls_pos, patch_pos.to(dtype=dtype)], dim=1)

    def forward_taps(self, x: Tensor, taps: Sequence[int]) -> list[Tensor]:
        batch = x.shape[0]
        x = self.patch_embed(x)
        gh, gw = x.shape[-2:]
        x = x.flatten(2).transpose(1, 2)
        cls = self.cls_token.to(dtype=x.dtype).expand(batch, -1, -1)
        x = torch.cat([cls, x], dim=1) + self._pos_tokens(gh, gw, x.dtype)
        wanted = set(taps)
        captured: dict[int, Tensor] = {}

        for index, block in enumerate(self.blocks):
            x = block(x)
            if index in wanted:
                captured[index] = x

        return [self.norm(captured[index]) for index in taps]

    def forward(self, x: Tensor) -> Tensor:
        return self.forward_taps(x, (len(self.blocks) - 1,))[-1]


class DinoV2FPN(nn.Module):
    """DINOv2-S/14 feature taps fused with a stride-2 RGB detail branch."""

    taps = (2, 5, 8, 11)
    width = 96

    def __init__(self, pretrained: bool = False) -> None:
        super().__init__()
        self.backbone = ViTSmall14(pretrained=pretrained)
        self.lateral = nn.ModuleList(
            nn.Conv2d(self.backbone.embed_dim, self.width, 1) for _ in self.taps
        )
        self.smooth = nn.ModuleList(_block(self.width, self.width) for _ in self.taps)
        self.project = nn.Conv2d(len(self.taps) * self.width, 32, 1)
        self.rgb = nn.Sequential(_block(3, 16, 2), _block(16, 16))
        self.head = nn.Conv2d(48, 1, 1)

    def forward(self, x: Tensor) -> Tensor:
        h, w = x.shape[-2:]
        pad_h, pad_w = -h % 14, -w % 14
        if pad_h or pad_w:
            x = F.pad(x, (0, pad_w, 0, pad_h))

        tokens = self.backbone.forward_taps(x, self.taps)
        gh, gw = (h + pad_h) // 14, (w + pad_w) // 14
        features = [
            token[:, 1:].transpose(1, 2).reshape(len(x), self.backbone.embed_dim, gh, gw)
            for token in tokens
        ]
        pyramid = []
        top = None

        for stage, lateral, smooth in zip(
            reversed(features), self.lateral, self.smooth, strict=True
        ):
            feature = lateral(stage)
            top = feature if top is None else feature + _resize(top, feature.shape[-2:])
            pyramid.append(smooth(top))

        size = pyramid[-1].shape[-2:]
        fused = self.project(torch.cat([_resize(p, size) for p in pyramid], dim=1))
        rgb = self.rgb(x[:, :, :h, :w])

        return self.head(torch.cat([_resize(fused, rgb.shape[-2:]), rgb], dim=1))
