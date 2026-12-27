"""PyTorch reference interpreter for validating FourSpeed static IR + binary weights."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .py_opt import build_yolo11s_fp16


@torch.inference_mode()
def verify_ir_against_pytorch(ir_path: Path, bin_path: Path) -> dict[str, float]:
    """Reference interpreter verifying exported IR + binary weights match PyTorch R2."""
    manifest = json.loads(ir_path.read_text())
    blob = bin_path.read_bytes()
    device = torch.device("cuda:0")

    ref_model = build_yolo11s_fp16(
        device=device, channels_last=True, guarded=True, algebraic_fusion=True
    )
    x = torch.randn(1, 3, 640, 640, device=device, dtype=torch.float16).clamp(0, 1)
    x_nhwc = x.to(memory_format=torch.channels_last)
    ref_out = ref_model(x_nhwc).float()

    tensors: dict[int, torch.Tensor] = {manifest["input_tensor"]: x}
    for op in manifest["ops"]:
        kind = op["op"]
        if kind in ("conv", "dwconv"):
            w_np = np.frombuffer(
                blob, dtype=np.float16, count=op["w_fp16_bytes"] // 2, offset=op["w_fp16_off"]
            ).reshape(op["cout"], op["k"], op["k"], op["cin"] // op["groups"])
            w = torch.from_numpy(np.transpose(w_np, (0, 3, 1, 2)).copy()).to(device)
            b_np = np.frombuffer(blob, dtype=np.float32, count=op["cout"], offset=op["b_fp32_off"])
            bias = torch.from_numpy(b_np.copy()).to(device=device, dtype=torch.float16)
            y = F.conv2d(
                tensors[op["in"]],
                w,
                bias,
                stride=op["stride"],
                padding=op["pad"],
                groups=op["groups"],
            )
            if op["act"] == "silu":
                y = F.silu(y)
            if op["add_in"] is not None:
                y = y + tensors[op["add_in"]]
            tensors[op["out"]] = y
        elif kind == "split2":
            a, bb = tensors[op["in"]].split((op["c0"], op["c1"]), dim=1)
            tensors[op["out0"]] = a
            tensors[op["out1"]] = bb
        elif kind == "slice_hi":
            tensors[op["out"]] = tensors[op["in"]][:, op["c0"] : op["c0"] + op["c1"]]
        elif kind == "up2x_add_silu":
            hi = tensors[op["ins"][0]]
            lo = F.interpolate(tensors[op["ins"][1]], scale_factor=2.0, mode="nearest")
            tensors[op["out"]] = F.silu(hi + lo)
        elif kind == "concat":
            tensors[op["out"]] = torch.cat([tensors[i] for i in op["ins"]], dim=1)
        elif kind == "upsample2x":
            tensors[op["out"]] = F.interpolate(tensors[op["in"]], scale_factor=2.0, mode="nearest")
        elif kind == "sppf_pool":
            y0 = tensors[op["in"]]
            p1 = F.max_pool2d(y0, kernel_size=op["k"], stride=1, padding=op["k"] // 2)
            p2 = F.max_pool2d(p1, kernel_size=op["k"], stride=1, padding=op["k"] // 2)
            p3 = F.max_pool2d(p2, kernel_size=op["k"], stride=1, padding=op["k"] // 2)
            tensors[op["out"]] = torch.cat([y0, p1, p2, p3], dim=1)
        elif kind == "c2psa_attn":
            qkv = tensors[op["qkv_in"]]
            bs, _, h, w = qkv.shape
            nh, kd, hd = op["num_heads"], op["key_dim"], op["head_dim"]
            q, k, v = qkv.reshape(bs, nh, kd * 2 + hd, h * w).split([kd, kd, hd], dim=2)
            attn = torch.matmul((q.float() * op["scale"]).transpose(-2, -1), k.float()).softmax(-1)
            out = torch.matmul(v.float(), attn.transpose(-2, -1)).half().reshape(bs, nh * hd, h, w)
            pw_np = np.frombuffer(
                blob,
                dtype=np.float16,
                count=op["pe_w_fp16_bytes"] // 2,
                offset=op["pe_w_fp16_off"],
            ).reshape(nh * hd, 3, 3, 1)
            pw = torch.from_numpy(np.transpose(pw_np, (0, 3, 1, 2)).copy()).to(device)
            pb_np = np.frombuffer(blob, dtype=np.float32, count=nh * hd, offset=op["pe_b_fp32_off"])
            pb = torch.from_numpy(pb_np.copy()).to(device=device, dtype=torch.float16)
            pe = F.conv2d(v.reshape(bs, nh * hd, h, w), pw, pb, stride=1, padding=1, groups=nh * hd)
            tensors[op["out"]] = out + pe
        elif kind == "detect_decode":
            bs = tensors[op["box_ins"][0]].shape[0]
            bxs = [tensors[i].float().reshape(bs, 64, -1) for i in op["box_ins"]]
            cls = [tensors[i].float().reshape(bs, 80, -1) for i in op["cls_ins"]]
            box_cat = torch.cat(bxs, dim=2)
            cls_cat = torch.cat(cls, dim=2)
            bins = torch.arange(16, device=device, dtype=torch.float32).view(1, 1, 16, 1)
            dist = (box_cat.view(bs, 4, 16, -1).softmax(dim=2) * bins).sum(dim=2)
            ancs, strs = [], []
            for s, g in zip(op["strides"], op["grids"], strict=True):
                sy = torch.arange(g, device=device, dtype=torch.float32) + 0.5
                sx = torch.arange(g, device=device, dtype=torch.float32) + 0.5
                gy, gx = torch.meshgrid(sy, sx, indexing="ij")
                ancs.append(torch.stack((gx, gy), dim=-1).reshape(-1, 2))
                strs.append(torch.full((g * g, 1), float(s), device=device, dtype=torch.float32))
            anc = torch.cat(ancs, dim=0).T.unsqueeze(0)
            stg = torch.cat(strs, dim=0).T.unsqueeze(0)
            lt, rb = dist.chunk(2, dim=1)
            x1y1, x2y2 = anc - lt, anc + rb
            dbox = torch.cat(((x1y1 + x2y2) * 0.5, x2y2 - x1y1), dim=1) * stg
            tensors[op["out"]] = torch.cat((dbox, cls_cat.sigmoid()), dim=1)
        else:
            raise ValueError(kind)

    ir_out = tensors[manifest["output_tensor"]].float()
    box_diff = (ref_out[:, :4, :] - ir_out[:, :4, :]).abs()
    cls_diff = (ref_out[:, 4:, :] - ir_out[:, 4:, :]).abs()
    return {
        "box_max_diff": float(box_diff.max().item()),
        "box_mean_diff": float(box_diff.mean().item()),
        "cls_max_diff": float(cls_diff.max().item()),
        "cls_mean_diff": float(cls_diff.mean().item()),
    }
