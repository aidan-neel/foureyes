"""Export static MLPrograms on macOS with the Xcode developer directory selected.

coremltools 9 uses scalar conversion removed in NumPy 2.4. For export only, run
    uv pip install --target /tmp/fs-ct-np numpy==2.3.5
    PYTHONPATH=/tmp/fs-ct-np:src python -m yolo_patch_forge.fourspeed.coreml_export
"""

import hashlib
import json
import subprocess
from pathlib import Path

import coremltools as ct
import numpy as np
import torch

from .py_opt import GuardedAttention, GuardedDetect, build_fused_yolo11s

ROOT = Path("runs/fourspeed")


class SpatialAttention(GuardedAttention):
    def forward(self, x):
        b, c, h, w = x.shape
        # Split channels before flattening so every intermediate stays rank four.
        values = []
        results = []
        for head in self.qkv(x).chunk(self.num_heads, 1):
            q, k, v = head.split([self.key_dim, self.key_dim, self.head_dim], 1)
            values.append(v)
            q = q.reshape(b, 1, self.key_dim, h * w)
            k = k.reshape(b, 1, self.key_dim, h * w)
            scores = ((q * self.scale).transpose(2, 3) @ k).softmax(-1)
            results.append(
                (v.reshape(b, 1, self.head_dim, h * w) @ scores.transpose(2, 3)).reshape(
                    b, self.head_dim, h, w
                )
            )
        return self.proj(torch.cat(results, 1) + self.pe(torch.cat(values, 1)))


class TanhSiLU(torch.nn.Module):
    def forward(self, x):
        # Avoid the M2 ANE fused SiLU approximation without changing the weights.
        return x * (torch.tanh(x * 0.5) * 0.5 + 0.5)


class RawHeads(GuardedDetect):
    def forward(self, feats):
        return tuple(branch[i](x) for branch in (self.cv2, self.cv3) for i, x in enumerate(feats))


@torch.no_grad()
def export(r, b, *, guard_decode=True):
    if r not in (6, 7, 8) or b not in (1, 8):
        raise ValueError("Expected R6/R7/R8 and B1/B8")
    weights = ROOT / "yolo11s.pt"
    if (
        hashlib.sha256(weights.read_bytes()).hexdigest()
        != json.loads((ROOT / "mps_rounds.json").read_text())["R0"]["weights_sha256"]
    ):
        raise ValueError("R0 checkpoint mismatch")
    model = build_fused_yolo11s(str(weights)).eval()
    if r == 8:
        model.model[0].act = TanhSiLU()
        for module in model.model[10:17].modules():
            if isinstance(getattr(module, "act", None), torch.nn.SiLU):
                module.act = TanhSiLU()
    outputs = [ct.TensorType(name="decoded", dtype=np.float32)]
    # The original multi-head reshape produces incorrect ANE predictions at B8.
    if r >= 7 or b == 8:
        block = model.model[10].m[0]
        attn = SpatialAttention(block.attn).eval()
        sample = torch.randn(b, attn.num_heads * attn.head_dim, 20, 20)
        torch.testing.assert_close(attn(sample), block.attn(sample))
        block.attn = attn
    if r >= 7:
        head = model.model[23]
        raw = RawHeads(head).eval()
        raw.i, raw.f = head.i, head.f
        model.model[23] = raw
        outputs = [ct.TensorType(name=f"head{i}", dtype=np.float16) for i in range(6)]
    x = torch.zeros(b, 3, 640, 640)
    traced = torch.jit.trace(model, x)
    precision = ct.precision.FLOAT16
    if r == 6 and guard_decode:
        # Keep DFL, anchor arithmetic and sigmoid in FP32 after joining scales.
        def use_half(op):
            return not any(out.rank and out.shape[-1] == 8400 for out in op.outputs)

        precision = ct.transform.FP16ComputePrecision(op_selector=use_half)
    package = ct.convert(
        traced,
        inputs=[ct.TensorType(name="rgb", shape=x.shape, dtype=np.float16)],
        outputs=outputs,
        convert_to="mlprogram",
        compute_precision=precision,
        minimum_deployment_target=ct.target.macOS15,
        skip_model_load=True,
    )
    path = ROOT / "coreml" / f"yolo11s_r{r}_b{b}.mlpackage"
    path.parent.mkdir(exist_ok=True)
    package.save(str(path))
    subprocess.run(["xcrun", "coremlcompiler", "compile", path, path.parent], check=True)


if __name__ == "__main__":
    torch.manual_seed(0)
    for batch in (1, 8):
        for version in (6, 7, 8):
            export(version, batch)
