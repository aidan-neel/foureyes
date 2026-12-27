"""Static IR tensor/op builder and 256-byte-aligned binary weight packer."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch.nn as nn


class _IRBuilder:
    def __init__(self) -> None:
        self.tensors: list[dict[str, Any]] = []
        self.ops: list[dict[str, Any]] = []
        self.blob = bytearray()

    def _align(self, align: int = 256) -> int:
        rem = len(self.blob) % align
        if rem:
            self.blob.extend(b"\x00" * (align - rem))
        return len(self.blob)

    def pack_array(self, arr: np.ndarray) -> tuple[int, int]:
        off = self._align(256)
        raw = np.ascontiguousarray(arr).tobytes()
        self.blob.extend(raw)
        return off, len(raw)

    def add_tensor(self, name: str, c: int, h: int, w: int, dtype: str = "fp16") -> int:
        tid = len(self.tensors)
        self.tensors.append({"id": tid, "name": name, "c": c, "h": h, "w": w, "dtype": dtype})
        return tid

    def add_conv(
        self,
        name: str,
        in_id: int,
        conv: nn.Conv2d,
        act: str = "silu",
        add_id: int | None = None,
    ) -> int:
        ti = self.tensors[in_id]
        cin, h_in, w_in = ti["c"], ti["h"], ti["w"]
        k = int(conv.kernel_size[0])
        stride = int(conv.stride[0])
        pad = int(conv.padding[0])
        groups = int(conv.groups)
        cout = int(conv.out_channels)
        h_out = (h_in + 2 * pad - k) // stride + 1
        w_out = (w_in + 2 * pad - k) // stride + 1

        # Store weights in KRSC (NHWC filter) FP16: [Cout, k, k, Cin/groups]
        w_nchw = conv.weight.detach().float().cpu().numpy()
        w_krsc = np.transpose(w_nchw, (0, 2, 3, 1)).astype(np.float16)
        w_off, w_bytes = self.pack_array(w_krsc)

        # Store FP32 weights too for fallback/audit? Only FP32 bias + FP16 bias needed (tiny)
        b_f32 = (
            conv.bias.detach().float().cpu().numpy()
            if conv.bias is not None
            else np.zeros((cout,), dtype=np.float32)
        )
        b_f32_off, b_f32_bytes = self.pack_array(b_f32.astype(np.float32))
        b_f16_off, b_f16_bytes = self.pack_array(b_f32.astype(np.float16))

        out_id = self.add_tensor(f"{name}.out", cout, h_out, w_out, "fp16")
        self.ops.append(
            {
                "id": len(self.ops),
                "op": "dwconv" if groups == cin and cin > 1 else "conv",
                "name": name,
                "in": in_id,
                "out": out_id,
                "add_in": add_id,
                "cin": cin,
                "cout": cout,
                "h_in": h_in,
                "w_in": w_in,
                "h_out": h_out,
                "w_out": w_out,
                "k": k,
                "stride": stride,
                "pad": pad,
                "groups": groups,
                "act": act,
                "w_fp16_off": w_off,
                "w_fp16_bytes": w_bytes,
                "b_fp32_off": b_f32_off,
                "b_fp32_bytes": b_f32_bytes,
                "b_fp16_off": b_f16_off,
                "b_fp16_bytes": b_f16_bytes,
            }
        )
        return out_id

    def add_split2(self, name: str, in_id: int, c0: int, c1: int) -> tuple[int, int]:
        ti = self.tensors[in_id]
        o0 = self.add_tensor(f"{name}.a", c0, ti["h"], ti["w"], "fp16")
        o1 = self.add_tensor(f"{name}.b", c1, ti["h"], ti["w"], "fp16")
        self.ops.append(
            {
                "id": len(self.ops),
                "op": "split2",
                "name": name,
                "in": in_id,
                "out0": o0,
                "out1": o1,
                "c0": c0,
                "c1": c1,
                "h": ti["h"],
                "w": ti["w"],
            }
        )
        return o0, o1

    def add_concat(self, name: str, in_ids: list[int]) -> int:
        cs = [self.tensors[i]["c"] for i in in_ids]
        h, w = self.tensors[in_ids[0]]["h"], self.tensors[in_ids[0]]["w"]
        out_id = self.add_tensor(f"{name}.out", sum(cs), h, w, "fp16")
        self.ops.append(
            {
                "id": len(self.ops),
                "op": "concat",
                "name": name,
                "ins": in_ids,
                "cs": cs,
                "out": out_id,
                "h": h,
                "w": w,
            }
        )
        return out_id

    def add_slice_hi(self, name: str, in_id: int, c0: int, c1: int) -> int:
        ti = self.tensors[in_id]
        out_id = self.add_tensor(f"{name}.hi", c1, ti["h"], ti["w"], "fp16")
        self.ops.append(
            {
                "id": len(self.ops),
                "op": "slice_hi",
                "name": name,
                "in": in_id,
                "out": out_id,
                "c0": c0,
                "c1": c1,
                "h": ti["h"],
                "w": ti["w"],
            }
        )
        return out_id

    def add_conv_raw(
        self,
        name: str,
        in_id: int,
        w_nchw: np.ndarray,
        b_f32: np.ndarray,
        stride: int = 1,
        pad: int = 0,
        act: str = "none",
        add_id: int | None = None,
    ) -> int:
        ti = self.tensors[in_id]
        cin, h_in, w_in = ti["c"], ti["h"], ti["w"]
        cout, _, k, _ = w_nchw.shape
        h_out = (h_in + 2 * pad - k) // stride + 1
        w_out = (w_in + 2 * pad - k) // stride + 1
        w_krsc = np.transpose(w_nchw, (0, 2, 3, 1)).astype(np.float16)
        w_off, w_bytes = self.pack_array(w_krsc)
        b_f32_off, b_f32_bytes = self.pack_array(b_f32.astype(np.float32))
        b_f16_off, b_f16_bytes = self.pack_array(b_f32.astype(np.float16))
        out_id = self.add_tensor(f"{name}.out", cout, h_out, w_out, "fp16")
        self.ops.append(
            {
                "id": len(self.ops),
                "op": "conv",
                "name": name,
                "in": in_id,
                "out": out_id,
                "add_in": add_id,
                "cin": cin,
                "cout": cout,
                "h_in": h_in,
                "w_in": w_in,
                "h_out": h_out,
                "w_out": w_out,
                "k": k,
                "stride": stride,
                "pad": pad,
                "groups": 1,
                "act": act,
                "w_fp16_off": w_off,
                "w_fp16_bytes": w_bytes,
                "b_fp32_off": b_f32_off,
                "b_fp32_bytes": b_f32_bytes,
                "b_fp16_off": b_f16_off,
                "b_fp16_bytes": b_f16_bytes,
            }
        )
        return out_id

    def add_up2x_add_silu(self, name: str, hi_id: int, lo_id: int) -> int:
        ti = self.tensors[hi_id]
        out_id = self.add_tensor(f"{name}.out", ti["c"], ti["h"], ti["w"], "fp16")
        self.ops.append(
            {
                "id": len(self.ops),
                "op": "up2x_add_silu",
                "name": name,
                "ins": [hi_id, lo_id],
                "out": out_id,
                "c": ti["c"],
                "h": ti["h"],
                "w": ti["w"],
            }
        )
        return out_id

    def add_upsample2x(self, name: str, in_id: int) -> int:
        ti = self.tensors[in_id]
        out_id = self.add_tensor(f"{name}.out", ti["c"], ti["h"] * 2, ti["w"] * 2, "fp16")
        self.ops.append(
            {
                "id": len(self.ops),
                "op": "upsample2x",
                "name": name,
                "in": in_id,
                "out": out_id,
                "c": ti["c"],
                "h_in": ti["h"],
                "w_in": ti["w"],
            }
        )
        return out_id

    def add_sppf_pool(self, name: str, in_id: int, k: int = 5, n: int = 3) -> int:
        ti = self.tensors[in_id]
        out_id = self.add_tensor(f"{name}.out", ti["c"] * (n + 1), ti["h"], ti["w"], "fp16")
        self.ops.append(
            {
                "id": len(self.ops),
                "op": "sppf_pool",
                "name": name,
                "in": in_id,
                "out": out_id,
                "c": ti["c"],
                "h": ti["h"],
                "w": ti["w"],
                "k": k,
                "n": n,
            }
        )
        return out_id

    def add_c2psa_attn(
        self,
        name: str,
        qkv_id: int,
        pe_conv: nn.Conv2d,
        num_heads: int,
        key_dim: int,
        head_dim: int,
        scale: float,
    ) -> int:
        ti = self.tensors[qkv_id]
        c = num_heads * head_dim
        w_krsc = np.transpose(pe_conv.weight.detach().float().cpu().numpy(), (0, 2, 3, 1)).astype(
            np.float16
        )
        w_off, w_bytes = self.pack_array(w_krsc)
        b_f32 = pe_conv.bias.detach().float().cpu().numpy().astype(np.float32)
        b_off, b_bytes = self.pack_array(b_f32)
        out_id = self.add_tensor(f"{name}.out", c, ti["h"], ti["w"], "fp16")
        self.ops.append(
            {
                "id": len(self.ops),
                "op": "c2psa_attn",
                "name": name,
                "qkv_in": qkv_id,
                "out": out_id,
                "c": c,
                "h": ti["h"],
                "w": ti["w"],
                "num_heads": num_heads,
                "key_dim": key_dim,
                "head_dim": head_dim,
                "scale": scale,
                "pe_w_fp16_off": w_off,
                "pe_w_fp16_bytes": w_bytes,
                "pe_b_fp32_off": b_off,
                "pe_b_fp32_bytes": b_bytes,
            }
        )
        return out_id
