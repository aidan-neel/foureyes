"""Exact static IR & binary weight exporter for bare-metal YOLO11s C++/CUDA engine."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

from yolo_patch_forge.fourspeed.ir_builder import _IRBuilder
from yolo_patch_forge.fourspeed.py_opt import (
    FoldedBottleneckC3k2,
    FusedC3k,
    build_yolo11s_fp16,
)


def export_yolo11s_ir(
    weights_path: str = "weights/yolo11s.pt",
    out_dir: Path = Path("runs/fourspeed"),
    v2_opt: bool = False,
) -> tuple[Path, Path]:
    """Export algebraically-fused YOLO11s static IR JSON and aligned binary weights."""
    out_dir.mkdir(parents=True, exist_ok=True)
    model = build_yolo11s_fp16(
        weights_path=weights_path,
        device=torch.device("cpu"),
        channels_last=False,
        guarded=True,
        algebraic_fusion=True,
    )

    b = _IRBuilder()
    inp_id = b.add_tensor("input", 3, 640, 640, "fp16")
    saved: dict[int, int] = {}
    deferred_up: dict[int, int] = {}  # module idx -> pre-upsample tensor id
    deferred_cat: dict[int, tuple[int, int]] = {}  # concat idx -> (lo_pre_up_id, hi_skip_id)
    cur = inp_id

    for idx, mod in enumerate(model.model):
        cls = mod.__class__.__name__
        f = mod.f
        if f != -1:
            cur_in: Any = (
                saved[f] if isinstance(f, int) else [cur if j == -1 else saved[j] for j in f]
            )
        else:
            cur_in = cur

        # R5 pre-upsample 1x1 split: defer Upsample(11,14) + Concat(12,15) into C3k2.cv1(13,16)!
        if v2_opt and cls == "Upsample" and idx in (11, 14):
            deferred_up[idx] = cur_in
            saved[idx] = cur_in
            cur = cur_in
            continue
        if v2_opt and cls == "Concat" and idx in (12, 15):
            lo_id = deferred_up[idx - 1]
            hi_id = saved[f[1]]
            deferred_cat[idx] = (lo_id, hi_id)
            saved[idx] = hi_id
            cur = hi_id
            continue

        if cls == "Conv":
            cur = b.add_conv(f"m{idx}.conv", cur_in, mod.conv, act="silu")
        elif isinstance(mod, FoldedBottleneckC3k2):
            if v2_opt and (idx - 1) in deferred_cat:
                lo_id, hi_id = deferred_cat[idx - 1]
                c_lo = b.tensors[lo_id]["c"]
                w_all = mod.cv1.conv.weight.detach().float().cpu().numpy()
                b_all = mod.cv1.conv.bias.detach().float().cpu().numpy()
                u = b.add_conv_raw(
                    f"m{idx}.cv1_up",
                    lo_id,
                    w_all[:, :c_lo],
                    np.zeros_like(b_all),
                    act="none",
                )
                s = b.add_conv_raw(f"m{idx}.cv1_skip", hi_id, w_all[:, c_lo:], b_all, act="none")
                x = b.add_up2x_add_silu(f"m{idx}.cv1_merge", s, u)
            else:
                x = b.add_conv(f"m{idx}.cv1", cur_in, mod.cv1.conv, act="silu")
            if v2_opt:
                y1 = b.add_slice_hi(f"m{idx}.slice", x, mod.c, mod.c)
                d1 = b.add_conv(f"m{idx}.b_cv1", y1, mod.b_cv1.conv, act="silu")
                d2 = b.add_conv(f"m{idx}.b_cv2", d1, mod.b_cv2.conv, act="silu")
                cat = b.add_concat(f"m{idx}.cat", [x, d2])
            else:
                y0, y1 = b.add_split2(f"m{idx}.split", x, mod.c, mod.c)
                d1 = b.add_conv(f"m{idx}.b_cv1", y1, mod.b_cv1.conv, act="silu")
                d2 = b.add_conv(f"m{idx}.b_cv2", d1, mod.b_cv2.conv, act="silu")
                cat = b.add_concat(f"m{idx}.cat", [y0, y1, d2])
            cur = b.add_conv(f"m{idx}.cv2", cat, mod.cv2.conv, act="silu")
        elif cls == "C3k2":
            x = b.add_conv(f"m{idx}.cv1", cur_in, mod.cv1.conv, act="silu")
            if v2_opt:
                y1 = b.add_slice_hi(f"m{idx}.slice", x, mod.c, mod.c)
            else:
                y0, y1 = b.add_split2(f"m{idx}.split", x, mod.c, mod.c)
            inner = mod.m[0]
            assert isinstance(inner, FusedC3k)
            z = b.add_conv(f"m{idx}.c3k.cv12", y1, inner.cv12, act="silu")
            a, skip = b.add_split2(f"m{idx}.c3k.split", z, inner.c1, inner.c2)
            t = a
            for bi, bn in enumerate(inner.m):
                t1 = b.add_conv(f"m{idx}.c3k.b{bi}.cv1", t, bn.cv1.conv, act="silu")
                t = b.add_conv(
                    f"m{idx}.c3k.b{bi}.cv2",
                    t1,
                    bn.cv2.conv,
                    act="silu",
                    add_id=t if bn.add else None,
                )
            c3k_cat = b.add_concat(f"m{idx}.c3k.cat", [t, skip])
            y2 = b.add_conv(f"m{idx}.c3k.cv3", c3k_cat, inner.cv3.conv, act="silu")
            cat = b.add_concat(f"m{idx}.cat", [x, y2] if v2_opt else [y0, y1, y2])
            cur = b.add_conv(f"m{idx}.cv2", cat, mod.cv2.conv, act="silu")
        elif cls == "SPPF":
            x = b.add_conv(f"m{idx}.cv1", cur_in, mod.cv1.conv, act="silu")
            p = b.add_sppf_pool(f"m{idx}.pool", x, k=5, n=3)
            cur = b.add_conv(f"m{idx}.cv2", p, mod.cv2.conv, act="silu")
        elif cls == "C2PSA":
            x = b.add_conv(f"m{idx}.cv1", cur_in, mod.cv1.conv, act="silu")
            a, bb = b.add_split2(f"m{idx}.split", x, mod.c, mod.c)
            blk = mod.m[0]
            qkv = b.add_conv(f"m{idx}.attn.qkv", bb, blk.attn.qkv.conv, act="none")
            att = b.add_c2psa_attn(
                f"m{idx}.attn.core",
                qkv,
                blk.attn.pe.conv,
                blk.attn.num_heads,
                blk.attn.key_dim,
                blk.attn.head_dim,
                blk.attn.scale,
            )
            bb1 = b.add_conv(f"m{idx}.attn.proj", att, blk.attn.proj.conv, act="none", add_id=bb)
            ff1 = b.add_conv(f"m{idx}.ffn.0", bb1, blk.ffn[0].conv, act="silu")
            bb2 = b.add_conv(f"m{idx}.ffn.1", ff1, blk.ffn[1].conv, act="none", add_id=bb1)
            cat = b.add_concat(f"m{idx}.cat", [a, bb2])
            cur = b.add_conv(f"m{idx}.cv2", cat, mod.cv2.conv, act="silu")
        elif cls == "Upsample":
            cur = b.add_upsample2x(f"m{idx}.up", cur_in)
        elif cls == "Concat":
            cur = b.add_concat(f"m{idx}.cat", cur_in)
        elif cls == "GuardedDetect":
            box_ids = []
            cls_ids = []
            for si in range(mod.nl):
                feat = cur_in[si]
                # cv2: Conv3x3+SiLU -> Conv3x3+SiLU -> Conv1x1(none)
                bx = b.add_conv(f"m{idx}.cv2.{si}.0", feat, mod.cv2[si][0].conv, act="silu")
                bx = b.add_conv(f"m{idx}.cv2.{si}.1", bx, mod.cv2[si][1].conv, act="silu")
                bx = b.add_conv(f"m{idx}.cv2.{si}.2", bx, mod.cv2[si][2], act="none")
                box_ids.append(bx)
                # cv3: (DWConv3x3+SiLU -> PW1x1+SiLU) x2 -> Conv1x1(none)
                cx = b.add_conv(f"m{idx}.cv3.{si}.0.dw", feat, mod.cv3[si][0][0].conv, act="silu")
                cx = b.add_conv(f"m{idx}.cv3.{si}.0.pw", cx, mod.cv3[si][0][1].conv, act="silu")
                cx = b.add_conv(f"m{idx}.cv3.{si}.1.dw", cx, mod.cv3[si][1][0].conv, act="silu")
                cx = b.add_conv(f"m{idx}.cv3.{si}.1.pw", cx, mod.cv3[si][1][1].conv, act="silu")
                cx = b.add_conv(f"m{idx}.cv3.{si}.2", cx, mod.cv3[si][2], act="none")
                cls_ids.append(cx)
            out_id = b.add_tensor("output", 84, 1, 8400, "fp32")
            b.ops.append(
                {
                    "id": len(b.ops),
                    "op": "detect_decode",
                    "name": f"m{idx}.decode",
                    "box_ins": box_ids,
                    "cls_ins": cls_ids,
                    "out": out_id,
                    "reg_max": mod.reg_max,
                    "nc": mod.nc,
                    "strides": [8, 16, 32],
                    "grids": [80, 40, 20],
                }
            )
            cur = out_id
        else:
            raise ValueError(f"Unsupported module: {idx} {cls}")

        saved[idx] = cur

    # Compute exact tensor lifetimes (first_write, last_read) for static arena planning
    last_use = {t["id"]: 0 for t in b.tensors}
    for op in b.ops:
        oid = op["id"]
        ins: list[int] = []
        if "in" in op:
            ins.append(op["in"])
        if op.get("add_in") is not None:
            ins.append(op["add_in"])
        if "ins" in op:
            ins.extend(op["ins"])
        if "qkv_in" in op:
            ins.append(op["qkv_in"])
        if "box_ins" in op:
            ins.extend(op["box_ins"])
        if "cls_ins" in op:
            ins.extend(op["cls_ins"])
        for tid in ins:
            last_use[tid] = max(last_use[tid], oid)
    for t in b.tensors:
        t["last_use_op"] = last_use[t["id"]]

    suffix = "_v2" if v2_opt else ""
    bin_path = out_dir / f"yolo11s_weights{suffix}.bin"
    ir_path = out_dir / f"yolo11s_ir{suffix}.json"
    bin_path.write_bytes(bytes(b.blob))
    manifest = {
        "model": "yolo11s",
        "img_size": 640,
        "weights_file": str(bin_path.resolve()),
        "weights_bytes": len(b.blob),
        "input_tensor": inp_id,
        "output_tensor": cur,
        "num_tensors": len(b.tensors),
        "num_ops": len(b.ops),
        "tensors": b.tensors,
        "ops": b.ops,
    }
    ir_path.write_text(json.dumps(manifest, indent=2) + "\n")
    return ir_path, bin_path


if __name__ == "__main__":
    import sys

    from .ir_ref import verify_ir_against_pytorch

    v2 = "--v2" in sys.argv
    ir_p, bin_p = export_yolo11s_ir(v2_opt=v2)
    diff = verify_ir_against_pytorch(ir_p, bin_p)
    manifest = json.loads(ir_p.read_text())
    op_counts: dict[str, int] = {}
    for op in manifest["ops"]:
        op_counts[op["op"]] = op_counts.get(op["op"], 0) + 1
    print(
        f"Exported IR: {ir_p} ({manifest['num_ops']} ops, "
        f"{manifest['num_tensors']} tensors, {manifest['weights_bytes'] / 1e6:.2f} MB)"
    )
    print("Op counts:", op_counts)
    print("Verification vs PyTorch R2:", diff)
