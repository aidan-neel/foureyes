"""Exact algebraic collapse of the linear FPN projection and head into per-level 1x1 heads.

`_FPN` ends in `project` (1x1, no activation), bilinear upsampling and `head` (1x1). All three
are linear, and bilinear resizing commutes with 1x1 channel mixing (its weights sum to one, so
constants pass through unchanged). The 32-channel projection therefore folds into one scalar
head per pyramid level, applied at native resolution before upsampling, plus a scalar RGB head.
"""

from __future__ import annotations

import copy
import math

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torchvision.models.swin_transformer import ShiftedWindowAttentionV2

from yolo_patch_forge.defense.detectors.segnet_v3 import _FPN, _resize

# Smallest normal FP16 is 2^-14 (~6.1e-5); subnormals flush to 0 on FTZ/ANE hardware.
SWINV2_FP16_NORM_EPS = 1e-4


def _fp16_safe_shifted_window_attention_v2(
    x: Tensor,
    qkv_weight: Tensor,
    proj_weight: Tensor,
    relative_position_bias: Tensor,
    window_size: list[int],
    num_heads: int,
    shift_size: list[int],
    *,
    qkv_bias: Tensor | None,
    proj_bias: Tensor | None,
    logit_scale: Tensor,
    eps: float = SWINV2_FP16_NORM_EPS,
) -> Tensor:
    """Eval-mode SwinV2 shifted window cosine attention with FP16/ANE-safe normalization eps."""
    b, h, w, c = x.shape
    pad_r = (window_size[1] - w % window_size[1]) % window_size[1]
    pad_b = (window_size[0] - h % window_size[0]) % window_size[0]
    padded = F.pad(x, (0, 0, 0, pad_r, 0, pad_b))
    _, pad_h, pad_w, _ = padded.shape

    sh = [
        0 if window_size[0] >= pad_h else shift_size[0],
        0 if window_size[1] >= pad_w else shift_size[1],
    ]
    if sh[0] > 0 or sh[1] > 0:
        padded = torch.roll(padded, shifts=(-sh[0], -sh[1]), dims=(1, 2))

    num_windows = (pad_h // window_size[0]) * (pad_w // window_size[1])
    win = padded.view(
        b, pad_h // window_size[0], window_size[0], pad_w // window_size[1], window_size[1], c
    )
    win = win.permute(0, 1, 3, 2, 4, 5).reshape(b * num_windows, window_size[0] * window_size[1], c)

    if qkv_bias is not None:
        qkv_bias = qkv_bias.clone()
        length = qkv_bias.numel() // 3
        qkv_bias[length : 2 * length].zero_()
    qkv = F.linear(win, qkv_weight, qkv_bias)
    qkv = qkv.reshape(win.size(0), win.size(1), 3, num_heads, c // num_heads).permute(2, 0, 3, 1, 4)
    q, k, v = qkv[0], qkv[1], qkv[2]

    attn = F.normalize(q, dim=-1, eps=eps) @ F.normalize(k, dim=-1, eps=eps).transpose(-2, -1)
    attn = attn * torch.clamp(logit_scale, max=math.log(100.0)).exp()
    attn = attn + relative_position_bias

    if sh[0] > 0 or sh[1] > 0:
        attn_mask = win.new_zeros((pad_h, pad_w))
        h_slices = ((0, -window_size[0]), (-window_size[0], -sh[0]), (-sh[0], None))
        w_slices = ((0, -window_size[1]), (-window_size[1], -sh[1]), (-sh[1], None))
        count = 0
        for hs in h_slices:
            for ws in w_slices:
                attn_mask[hs[0] : hs[1], ws[0] : ws[1]] = count
                count += 1
        attn_mask = attn_mask.view(
            pad_h // window_size[0], window_size[0], pad_w // window_size[1], window_size[1]
        )
        attn_mask = attn_mask.permute(0, 2, 1, 3).reshape(
            num_windows, window_size[0] * window_size[1]
        )
        attn_mask = attn_mask.unsqueeze(1) - attn_mask.unsqueeze(2)
        attn_mask = attn_mask.masked_fill(attn_mask != 0, -100.0).masked_fill(attn_mask == 0, 0.0)
        attn = attn.view(
            win.size(0) // num_windows, num_windows, num_heads, win.size(1), win.size(1)
        )
        attn = (attn + attn_mask.unsqueeze(1).unsqueeze(0)).view(
            -1, num_heads, win.size(1), win.size(1)
        )

    attn = F.softmax(attn, dim=-1)
    out = attn.matmul(v).transpose(1, 2).reshape(win.size(0), win.size(1), c)
    out = F.linear(out, proj_weight, proj_bias)
    out = out.view(
        b, pad_h // window_size[0], pad_w // window_size[1], window_size[0], window_size[1], c
    )
    out = out.permute(0, 1, 3, 2, 4, 5).reshape(b, pad_h, pad_w, c)
    if sh[0] > 0 or sh[1] > 0:
        out = torch.roll(out, shifts=(sh[0], sh[1]), dims=(1, 2))
    return out[:, :h, :w, :].contiguous()


def _build_shift_mask(
    pad_h: int,
    pad_w: int,
    window_size: list[int],
    shift_size: list[int],
    device: torch.device,
    dtype: torch.dtype,
) -> Tensor:
    """Build additive shifted-window mask of shape (num_windows, 1, N, N)."""
    num_windows = (pad_h // window_size[0]) * (pad_w // window_size[1])
    attn_mask = torch.zeros((pad_h, pad_w), device=device, dtype=torch.float32)
    h_slices = ((0, -window_size[0]), (-window_size[0], -shift_size[0]), (-shift_size[0], None))
    w_slices = ((0, -window_size[1]), (-window_size[1], -shift_size[1]), (-shift_size[1], None))
    count = 0
    for hs in h_slices:
        for ws in w_slices:
            attn_mask[hs[0] : hs[1], ws[0] : ws[1]] = count
            count += 1
    attn_mask = attn_mask.view(
        pad_h // window_size[0], window_size[0], pad_w // window_size[1], window_size[1]
    )
    attn_mask = attn_mask.permute(0, 2, 1, 3).reshape(num_windows, window_size[0] * window_size[1])
    diff = attn_mask.unsqueeze(1) - attn_mask.unsqueeze(2)
    masked = diff.masked_fill(diff != 0, -100.0).masked_fill(diff == 0, 0.0)
    return masked.unsqueeze(1).to(dtype=dtype)


class FP16SafeShiftedWindowAttentionV2(nn.Module):
    """Eval replacement for `ShiftedWindowAttentionV2` with FP16/ANE-safe SDPA & cached biases."""

    _qkv_bias: Tensor | None
    _rpb: Tensor
    _scale: Tensor

    def __init__(self, src: ShiftedWindowAttentionV2, eps: float = SWINV2_FP16_NORM_EPS) -> None:
        super().__init__()
        self.src = src
        self.eps = float(eps)
        self._bias_cache: dict[tuple[int, int, str, torch.dtype], Tensor] = {}
        with torch.no_grad():
            if src.qkv.bias is not None:
                qb = src.qkv.bias.detach().clone()
                length = qb.numel() // 3
                qb[length : 2 * length].zero_()
                self.register_buffer("_qkv_bias", qb, persistent=False)
            else:
                self._qkv_bias = None
            rpb = src.get_relative_position_bias().detach().clone()
            self.register_buffer("_rpb", rpb, persistent=False)
            scale = torch.clamp(src.logit_scale.detach(), max=math.log(100.0)).exp().clone()
            self.register_buffer("_scale", scale, persistent=False)

    def _get_attn_bias(
        self,
        pad_h: int,
        pad_w: int,
        sh: list[int],
        b: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> Tensor:
        rpb = self._rpb.to(device=device, dtype=dtype)
        if sh[0] == 0 and sh[1] == 0:
            return rpb
        key = (pad_h, pad_w, str(device), dtype)
        combined = self._bias_cache.get(key)
        if combined is None:
            shift = _build_shift_mask(pad_h, pad_w, self.src.window_size, sh, device, dtype)
            combined = rpb + shift  # (num_windows, num_heads, N, N)
            if not torch.jit.is_tracing():
                self._bias_cache[key] = combined
        return combined if b == 1 else combined.repeat(b, 1, 1, 1)

    def forward(self, x: Tensor) -> Tensor:
        s = self.src
        if torch.jit.is_tracing():
            return _fp16_safe_shifted_window_attention_v2(
                x,
                s.qkv.weight,
                s.proj.weight,
                s.get_relative_position_bias(),
                s.window_size,
                s.num_heads,
                s.shift_size,
                qkv_bias=s.qkv.bias,
                proj_bias=s.proj.bias,
                logit_scale=s.logit_scale,
                eps=self.eps,
            )
        b, h, w, c = x.shape
        ws = s.window_size
        pad_r = (ws[1] - w % ws[1]) % ws[1]
        pad_b = (ws[0] - h % ws[0]) % ws[0]
        padded = F.pad(x, (0, 0, 0, pad_r, 0, pad_b)) if (pad_r or pad_b) else x
        _, pad_h, pad_w, _ = padded.shape

        sh = [
            0 if ws[0] >= pad_h else s.shift_size[0],
            0 if ws[1] >= pad_w else s.shift_size[1],
        ]
        if sh[0] > 0 or sh[1] > 0:
            padded = torch.roll(padded, shifts=(-sh[0], -sh[1]), dims=(1, 2))

        nh_w, nw_w = pad_h // ws[0], pad_w // ws[1]
        num_windows = nh_w * nw_w
        n_tok = ws[0] * ws[1]
        win = padded.view(b, nh_w, ws[0], nw_w, ws[1], c)
        win = win.permute(0, 1, 3, 2, 4, 5).reshape(b * num_windows, n_tok, c)

        qb = self._qkv_bias
        qkv = F.linear(
            win,
            s.qkv.weight.to(win.dtype) if s.qkv.weight.dtype != win.dtype else s.qkv.weight,
            qb.to(win.dtype) if (qb is not None and qb.dtype != win.dtype) else qb,
        )
        qkv = qkv.reshape(b * num_windows, n_tok, 3, s.num_heads, c // s.num_heads).permute(
            2, 0, 3, 1, 4
        )
        q, k, v = qkv[0], qkv[1], qkv[2]
        scale = self._scale.to(device=q.device, dtype=q.dtype)
        q = F.normalize(q, dim=-1, eps=self.eps) * scale
        k = F.normalize(k, dim=-1, eps=self.eps)
        attn_bias = self._get_attn_bias(pad_h, pad_w, sh, b, q.device, q.dtype)
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_bias, scale=1.0)
        out = out.transpose(1, 2).reshape(b * num_windows, n_tok, c)
        pb = s.proj.bias
        out = F.linear(
            out,
            s.proj.weight.to(out.dtype) if s.proj.weight.dtype != out.dtype else s.proj.weight,
            pb.to(out.dtype) if (pb is not None and pb.dtype != out.dtype) else pb,
        )
        out = out.view(b, nh_w, nw_w, ws[0], ws[1], c)
        out = out.permute(0, 1, 3, 2, 4, 5).reshape(b, pad_h, pad_w, c)
        if sh[0] > 0 or sh[1] > 0:
            out = torch.roll(out, shifts=(sh[0], sh[1]), dims=(1, 2))
        return out[:, :h, :w, :].contiguous() if (pad_r or pad_b) else out


def patch_swinv2_fp16_normalize(model: nn.Module, eps: float = SWINV2_FP16_NORM_EPS) -> nn.Module:
    """Wrap `ShiftedWindowAttentionV2` in-place so padded non-512 inputs stay finite in FP16."""
    targets = [
        (name, m) for name, m in model.named_modules() if isinstance(m, ShiftedWindowAttentionV2)
    ]
    for name, attn in targets:
        parent_name, _, attr = name.rpartition(".")
        if parent_name.endswith(".src"):
            continue
        parent = model.get_submodule(parent_name) if parent_name else model
        setattr(parent, attr, FP16SafeShiftedWindowAttentionV2(attn, eps=eps))
    return model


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
    """Return an eval copy with every `_FPN` collapsed and SwinV2 normalize patched for FP16/ANE.

    Models without an `_FPN` decoder (e.g. `ResNet18TinyFPN`) come back as a plain eval copy.
    """
    clone = copy.deepcopy(model).eval()
    if isinstance(clone, _FPN):
        return patch_swinv2_fp16_normalize(CollapsedFPN.from_fpn(clone).eval())

    targets = [(name, m) for name, m in clone.named_modules() if isinstance(m, _FPN)]
    for name, fpn in targets:
        parent_name, _, attr = name.rpartition(".")
        parent = clone.get_submodule(parent_name) if parent_name else clone
        setattr(parent, attr, CollapsedFPN.from_fpn(fpn).eval())

    return patch_swinv2_fp16_normalize(clone)
