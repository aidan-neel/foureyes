"""Rounds 1-2 PyTorch-level FP16 NHWC + guarded reductions + algebraic fusion + CUDA Graphs."""

from __future__ import annotations

import copy
import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from ultralytics import YOLO


class GuardedAttention(nn.Module):
    """C2PSA Attention with FP32 score/softmax guard (or SDPA) and NHWC-friendly ops."""

    def __init__(self, orig: nn.Module, use_sdpa: bool = False) -> None:
        super().__init__()
        self.num_heads = int(orig.num_heads)
        self.head_dim = int(orig.head_dim)
        self.key_dim = int(orig.key_dim)
        self.scale = float(orig.scale)
        self.use_sdpa = use_sdpa
        self.qkv = copy.deepcopy(orig.qkv)
        self.proj = copy.deepcopy(orig.proj)
        self.pe = copy.deepcopy(orig.pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        n = h * w
        qkv = self.qkv(x)
        q, k, v = qkv.reshape(b, self.num_heads, self.key_dim * 2 + self.head_dim, n).split(
            [self.key_dim, self.key_dim, self.head_dim], dim=2
        )
        v_img = v.reshape(b, c, h, w)
        if self.use_sdpa:
            # SDPA requires identical qk/v or supports unequal v dim on PyTorch 2.11!
            q_t = q.transpose(-2, -1)
            k_t = k.transpose(-2, -1)
            v_t = v.transpose(-2, -1)
            out = F.scaled_dot_product_attention(q_t, k_t, v_t, scale=self.scale)
            out = out.transpose(-2, -1).reshape(b, c, h, w)
        else:
            qf = q.float() * self.scale
            kf = k.float()
            attn = torch.matmul(qf.transpose(-2, -1), kf).softmax(dim=-1)
            out = torch.matmul(v.float(), attn.transpose(-2, -1)).to(x.dtype).reshape(b, c, h, w)
        out = out + self.pe(v_img)
        return self.proj(out)


class GuardedDetect(nn.Module):
    """YOLO11s Detect head with FP32 DFL softmax/decode/sigmoid and static cached anchors."""

    def __init__(self, orig: nn.Module, img_size: int = 640) -> None:
        super().__init__()
        self.nc = int(orig.nc)
        self.nl = int(orig.nl)
        self.reg_max = int(orig.reg_max)
        self.no = self.nc + self.reg_max * 4
        self.cv2 = copy.deepcopy(orig.cv2)
        self.cv3 = copy.deepcopy(orig.cv3)
        self.register_buffer("stride", orig.stride.detach().float().clone())
        self.register_buffer(
            "dfl_bins", torch.arange(self.reg_max, dtype=torch.float32).view(1, 1, self.reg_max, 1)
        )
        # Precompute static anchors & strides for 640x640 (P3=80, P4=40, P5=20)
        anchors_list = []
        strides_list = []
        for s in self.stride.tolist():
            g = int(img_size // int(s))
            sy = torch.arange(g, dtype=torch.float32) + 0.5
            sx = torch.arange(g, dtype=torch.float32) + 0.5
            gy, gx = torch.meshgrid(sy, sx, indexing="ij")
            anchors_list.append(torch.stack((gx, gy), dim=-1).reshape(-1, 2))
            strides_list.append(torch.full((g * g, 1), float(s), dtype=torch.float32))
        self.register_buffer("anchors", torch.cat(anchors_list, dim=0).transpose(0, 1).contiguous())
        self.register_buffer(
            "strides_grid", torch.cat(strides_list, dim=0).transpose(0, 1).contiguous()
        )

    def forward(self, feats: list[torch.Tensor]) -> torch.Tensor:
        b = feats[0].shape[0]
        box_outs = [
            self.cv2[i](feats[i]).float().reshape(b, 4 * self.reg_max, -1) for i in range(self.nl)
        ]
        cls_outs = [self.cv3[i](feats[i]).float().reshape(b, self.nc, -1) for i in range(self.nl)]
        box_cat = torch.cat(box_outs, dim=2)  # [B, 64, 8400] FP32
        cls_cat = torch.cat(cls_outs, dim=2)  # [B, 80, 8400] FP32

        # Exact FP32 DFL softmax + expectation
        dfl = box_cat.view(b, 4, self.reg_max, -1).softmax(dim=2)
        dist = (dfl * self.dfl_bins).sum(dim=2)  # [B, 4, 8400]
        lt, rb = dist.chunk(2, dim=1)
        anc = self.anchors.unsqueeze(0)
        x1y1 = anc - lt
        x2y2 = anc + rb
        cxy = (x1y1 + x2y2) * 0.5
        wh = x2y2 - x1y1
        dbox = torch.cat((cxy, wh), dim=1) * self.strides_grid.unsqueeze(0)
        scores = cls_cat.sigmoid()
        return torch.cat((dbox, scores), dim=1)


class FusedC3k(nn.Module):
    """Exact horizontal fusion of C3k.cv1 + C3k.cv2 into a single 1x1 Conv+SiLU."""

    def __init__(self, orig: nn.Module) -> None:
        super().__init__()
        c_in = orig.cv1.conv.in_channels
        c1 = orig.cv1.conv.out_channels
        c2 = orig.cv2.conv.out_channels
        self.c1 = c1
        self.c2 = c2
        fused = nn.Conv2d(c_in, c1 + c2, kernel_size=1, stride=1, padding=0, bias=True)
        with torch.no_grad():
            fused.weight[:c1].copy_(orig.cv1.conv.weight)
            fused.weight[c1:].copy_(orig.cv2.conv.weight)
            fused.bias[:c1].copy_(orig.cv1.conv.bias)
            fused.bias[c1:].copy_(orig.cv2.conv.bias)
        self.cv12 = fused
        self.act = nn.SiLU(inplace=True)
        self.m = copy.deepcopy(orig.m)
        self.cv3 = copy.deepcopy(orig.cv3)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.act(self.cv12(x))
        a, b = y.split((self.c1, self.c2), dim=1)
        return self.cv3(torch.cat((self.m(a), b), dim=1))


class FoldedBottleneckC3k2(nn.Module):
    """Exact algebraic residual-add folding in single-Bottleneck C3k2 blocks.

    y0, y1 = cv1(x).chunk(2, 1)
    y2 = y1 + delta  (delta = b.cv2(b.cv1(y1)))
    cv2([y0, y1, y1 + delta]) == cv2'([y0, y1, delta]) where W1' = W1 + W2!
    Eliminates residual add kernel and buffer dependency with 0 mathematical error.
    """

    def __init__(self, orig: nn.Module) -> None:
        super().__init__()
        self.c = int(orig.c)
        self.cv1 = copy.deepcopy(orig.cv1)
        b = orig.m[0]
        self.b_cv1 = copy.deepcopy(b.cv1)
        self.b_cv2 = copy.deepcopy(b.cv2)
        self.cv2 = copy.deepcopy(orig.cv2)
        with torch.no_grad():
            w = self.cv2.conv.weight  # [Cout, 3*c, 1, 1]
            c = self.c
            w[:, c : 2 * c].add_(w[:, 2 * c : 3 * c])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y0, y1 = self.cv1(x).chunk(2, dim=1)
        delta = self.b_cv2(self.b_cv1(y1))
        return self.cv2(torch.cat((y0, y1, delta), dim=1))


def build_yolo11s_fp16(
    weights_path: str = "weights/yolo11s.pt",
    device: torch.device | None = None,
    channels_last: bool = True,
    guarded: bool = True,
    algebraic_fusion: bool = False,
    use_sdpa: bool = False,
) -> nn.Module:
    """Load fused YOLO11s, apply FP16/NHWC + guards + optional exact algebraic fusions."""
    dev = torch.device("cuda:0") if device is None else device
    model = build_fused_yolo11s(weights_path, guarded, algebraic_fusion, use_sdpa)
    model = model.to(device=dev, dtype=torch.float16)
    if guarded:
        # Keep Detect anchors/strides/dfl_bins in FP32
        det = model.model[23]
        det.stride = det.stride.float()
        det.dfl_bins = det.dfl_bins.float()
        det.anchors = det.anchors.float()
        det.strides_grid = det.strides_grid.float()

    if channels_last:
        model = model.to(memory_format=torch.channels_last)
    return model


def build_fused_yolo11s(weights_path, guarded=True, algebraic_fusion=True, use_sdpa=False):
    yolo = YOLO(weights_path)
    model = yolo.model.eval()
    model.fuse()

    if guarded:
        # Replace C2PSA attention & Detect head BEFORE casting to FP16
        c2psa = model.model[10]
        c2psa.m[0].attn = GuardedAttention(c2psa.m[0].attn, use_sdpa=use_sdpa)
        orig_det = model.model[23]
        new_det = GuardedDetect(orig_det, img_size=640)
        new_det.i = orig_det.i
        new_det.f = orig_det.f
        model.model[23] = new_det

    if algebraic_fusion:
        for idx in range(len(model.model)):
            mod = model.model[idx]
            if mod.__class__.__name__ == "C3k2" and len(mod.m) == 1:
                inner = mod.m[0]
                if inner.__class__.__name__ == "Bottleneck" and getattr(inner, "add", False):
                    new_mod = FoldedBottleneckC3k2(mod)
                    new_mod.i = mod.i
                    new_mod.f = mod.f
                    model.model[idx] = new_mod
                elif inner.__class__.__name__ == "C3k":
                    mod.m[0] = FusedC3k(inner)

    return model


class CudaGraphYoloRunner:
    """Static-shape CUDA Graph wrapper for zero-CPU-overhead model execution."""

    def __init__(
        self,
        model: nn.Module,
        batch_size: int,
        channels_last: bool = True,
        dtype: torch.dtype = torch.float16,
        device: torch.device | None = None,
    ) -> None:
        self.model = model
        self.batch_size = batch_size
        self.channels_last = channels_last
        self.dtype = dtype
        dev = torch.device("cuda:0") if device is None else device
        self.device = dev

        mem_fmt = torch.channels_last if channels_last else torch.contiguous_format
        self.static_x = torch.zeros((batch_size, 3, 640, 640), device=dev, dtype=dtype).to(
            memory_format=mem_fmt
        )

        # Warmup on non-default stream to finalize cuDNN algorithms before capture
        stream = torch.cuda.Stream(device=dev)
        stream.wait_stream(torch.cuda.current_stream(dev))
        with torch.cuda.stream(stream), torch.inference_mode():
            for _ in range(10):
                out = self.model(self.static_x)
                _ = out[0] if isinstance(out, (tuple, list)) else out
        torch.cuda.current_stream(device).wait_stream(stream)
        torch.cuda.synchronize(device)

        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph), torch.inference_mode():
            out = self.model(self.static_x)
            self.static_y = out[0] if isinstance(out, (tuple, list)) else out
        torch.cuda.synchronize(device)

    @torch.inference_mode()
    def replay_static(self) -> torch.Tensor:
        self.graph.replay()
        return self.static_y

    @torch.inference_mode()
    def run(self, x: torch.Tensor) -> torch.Tensor:
        self.static_x.copy_(x)
        self.graph.replay()
        return self.static_y


@torch.inference_mode()
def audit_fp16_finite(model: nn.Module, x: torch.Tensor) -> dict[str, Any]:
    """Verify all 87 convs and top-level modules produce finite outputs on real input."""
    bad: list[str] = []
    max_abs = 0.0
    hooks = []

    def make_hook(name: str):
        def _hook(_mod: nn.Module, _inp: Any, out: Any) -> None:
            nonlocal max_abs
            tensors = out if isinstance(out, (tuple, list)) else [out]
            for t in tensors:
                if isinstance(t, torch.Tensor):
                    if not torch.isfinite(t).all().item():
                        bad.append(name)
                    else:
                        v = float(t.detach().float().abs().max().item())
                        if v > max_abs:
                            max_abs = v

        return _hook

    for name, mod in model.named_modules():
        if isinstance(mod, nn.Conv2d):
            hooks.append(mod.register_forward_hook(make_hook(name)))
    try:
        out = model(x)
        pred = out[0] if isinstance(out, (tuple, list)) else out
        out_finite = bool(torch.isfinite(pred).all().item())
    finally:
        for h in hooks:
            h.remove()
    return {
        "all_convs_finite": len(bad) == 0,
        "output_finite": out_finite,
        "nonfinite_layers": bad,
        "max_activation_abs": round(max_abs, 3),
        "fp16_headroom_ratio": round(65504.0 / max(max_abs, 1e-6), 2),
    }


def round_pad_int(val: float) -> tuple[int, int]:
    return int(math.floor(val - 0.1 + 0.5)), int(math.floor(val + 0.1 + 0.5))
