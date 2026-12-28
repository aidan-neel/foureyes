"""Optional YOLO11s R9 export. All conversion dependencies stay off the inference path."""

import argparse
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory


def _prepare(model, modules, split, stem):
    import torch
    from torch import nn

    class FusedC3k(nn.Module):
        def __init__(self, orig):
            super().__init__()
            a, b = orig.cv1.conv, orig.cv2.conv
            self.sizes = (a.out_channels, b.out_channels)
            self.cv12 = nn.Conv2d(a.in_channels, sum(self.sizes), 1)
            self.cv12.weight.copy_(torch.cat((a.weight, b.weight)))
            self.cv12.bias.copy_(torch.cat((a.bias, b.bias)))
            self.act = nn.SiLU(inplace=True)
            self.m, self.cv3 = orig.m, orig.cv3

        def forward(self, x):
            a, b = self.act(self.cv12(x)).split(self.sizes, 1)
            return self.cv3(torch.cat((self.m(a), b), 1))

    class FoldedBottleneckC3k2(nn.Module):
        def __init__(self, orig):
            super().__init__()
            self.i, self.f = orig.i, orig.f
            self.cv1, self.cv2 = orig.cv1, orig.cv2
            self.b_cv1, self.b_cv2 = orig.m[0].cv1, orig.m[0].cv2
            # Fold the residual into the middle input of the final projection.
            c, w = orig.c, self.cv2.conv.weight
            w[:, c : 2 * c].add_(w[:, 2 * c : 3 * c])

        def forward(self, x):
            a, b = self.cv1(x).chunk(2, 1)
            return self.cv2(torch.cat((a, b, self.b_cv2(self.b_cv1(b))), 1))

    class SpatialAttention(nn.Module):
        def __init__(self, orig):
            super().__init__()
            self.num_heads, self.head_dim = orig.num_heads, orig.head_dim
            self.key_dim, self.scale = orig.key_dim, orig.scale
            self.qkv, self.proj, self.pe = orig.qkv, orig.proj, orig.pe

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

    class Stem(nn.Module):
        def forward(self, x):
            if stem == "exp":
                return x / (1 + torch.exp(-x))
            return x * torch.sigmoid(x)

    class Projection(nn.Module):
        def __init__(self, layer, channels):
            super().__init__()
            self.low, self.high = (
                nn.Conv2d(n, layer.conv.out_channels, 1, bias=i == 0)
                for i, n in enumerate((channels, layer.conv.in_channels - channels))
            )
            self.low.weight.copy_(layer.conv.weight[:, :channels])
            self.low.bias.copy_(layer.conv.bias)
            self.high.weight.copy_(layer.conv.weight[:, channels:])
            self.act = layer.act

        def forward(self, pair):
            a, b = pair
            return self.act(nn.functional.interpolate(self.low(a), scale_factor=2) + self.high(b))

    class RawHeads(nn.Module):
        def __init__(self, orig):
            super().__init__()
            self.i, self.f = orig.i, orig.f
            self.cv2, self.cv3 = orig.cv2, orig.cv3

        def forward(self, feats):
            heads = tuple(
                branch[i](x) for branch in (self.cv2, self.cv3) for i, x in enumerate(feats)
            )

            return heads + tuple(x.amax(dim=1, keepdim=True) for x in heads[3:])

    model.eval()
    layers = model.model
    head = layers[-1]
    if getattr(head, "nc", None) != 80:
        raise ValueError("The decoder requires exactly 80 classes (nc=80)")
    if (
        len(layers) != 24
        or type(head).__name__ != "Detect"
        or head.reg_max != 16
        or layers[0].conv.out_channels != 32
        or type(layers[10]).__name__ != "C2PSA"
    ):
        raise ValueError("Expected a standard YOLO11s detection checkpoint")
    model.fuse()
    for i, layer in enumerate(layers):
        if type(layer).__name__ != "C3k2" or len(layer.m) != 1:
            continue
        inner = layer.m[0]
        if type(inner).__name__ == "Bottleneck" and inner.add:
            layers[i] = FoldedBottleneckC3k2(layer)
        elif type(inner).__name__ == "C3k":
            layer.m[0] = FusedC3k(inner)
    for i in modules:
        for module in layers[i].modules():
            if isinstance(getattr(module, "act", None), nn.SiLU):
                module.act = Stem() if i == 0 and stem != "tanh" else TanhSiLU()
    if split:
        for i, channels in ((13, 512), (16, 256)):
            for j in (i - 2, i - 1):
                old = layers[j]
                layers[j] = nn.Identity()
                layers[j].i, layers[j].f = old.i, old.f
            layers[i].cv1 = Projection(layers[i].cv1, channels)
    block = layers[10].m[0]
    block.attn = SpatialAttention(block.attn)
    layers[23] = RawHeads(head)
    return model.eval()


def export_weights(weights_pt, out_dir=None):
    """Compile a trusted checkpoint to a .mlmodelc directory and return its path."""
    return _compile(weights_pt, out_dir, (0, 10, 13, 16), False, False, "tanh")


def _compile(weights_pt, out_dir, modules, image, split, stem):
    weights = Path(weights_pt).expanduser().resolve(strict=True)
    dest = Path(out_dir).expanduser() if out_dir else weights.with_suffix(".mlmodelc")
    if weights.suffix != ".pt" or dest.suffix != ".mlmodelc":
        raise ValueError("Expected a .pt input file and .mlmodelc output directory")
    if dest.exists() and not (dest / "coremldata.bin").is_file():
        raise FileExistsError(f"Refusing to replace unrelated path {dest}")

    import coremltools as ct
    import numpy as np
    import torch
    from ultralytics import YOLO

    with torch.no_grad():
        model = _prepare(YOLO(str(weights)).model, modules, split, stem)
        x = torch.zeros(1, 3, 640, 640)
        traced = torch.jit.trace(model, x)
    package = ct.convert(
        traced,
        inputs=[
            ct.ImageType(name="rgb", shape=x.shape, scale=1 / 255)
            if image
            else ct.TensorType(name="rgb", shape=x.shape, dtype=np.float16)
        ],
        outputs=[ct.TensorType(name=f"head{i}", dtype=np.float16) for i in range(6)]
        + [ct.TensorType(name=f"p{i}_max", dtype=np.float16) for i in (3, 4, 5)],
        convert_to="mlprogram",
        compute_precision=ct.precision.FLOAT16,
        minimum_deployment_target=ct.target.macOS15,
        skip_model_load=True,
    )
    dest.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=dest.parent) as tmp:
        path = Path(tmp) / "model.mlpackage"
        package.save(str(path))
        subprocess.run(["xcrun", "coremlcompiler", "compile", path, tmp], check=True)
        backup = Path(tmp) / "previous"
        if dest.exists():
            dest.rename(backup)
        try:
            path.with_suffix(".mlmodelc").rename(dest)
        except OSError:
            if backup.exists():
                backup.rename(dest)
            raise
    return dest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights_pt")
    parser.add_argument("--out", help="Destination .mlmodelc directory")
    args = parser.parse_args()
    print(export_weights(args.weights_pt, args.out))
