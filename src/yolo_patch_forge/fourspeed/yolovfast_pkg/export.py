"""Optional Ultralytics Detect export. All conversion dependencies stay off the inference path."""

import argparse
import json
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

from . import _meta


def _tanh_indices(layers, selection):
    if selection == "auto":
        indices = {0}
        for i, layer in enumerate(layers):
            if type(layer).__name__ == "C2PSA" or any(
                type(m).__name__ == "AAttn" for m in layer.modules()
            ):
                indices.add(i)
            if (
                i >= 2
                and type(layers[i - 2]).__name__ == "Upsample"
                and type(layers[i - 1]).__name__ == "Concat"
            ):
                indices.add(i)
        return sorted(indices)
    if not isinstance(selection, (list, tuple)) or any(
        type(i) is not int or not 0 <= i < len(layers) for i in selection
    ):
        raise ValueError("Expected 'auto' or a sequence of valid layer indices")
    return sorted(set(selection))


def _metadata(model, name, imgsz, tanh_modules, end2end):
    layers = model.model
    head = layers[-1]
    if type(head).__name__ != "Detect":
        raise ValueError(f"Expected a Detect head, got {type(head).__name__}")
    one2one = all(getattr(head, k, None) is not None for k in ("one2one_cv2", "one2one_cv3"))
    # Some YOLO26 checkpoints predate Detect._end2end. Restore the YAML intent
    # before fuse() permanently removes the inactive branch.
    if end2end is None:
        end2end = bool(
            getattr(head, "end2end", False)
            or (one2one and model.yaml.get("end2end") and not hasattr(head, "_end2end"))
        )
    if end2end and not one2one:
        raise ValueError("No one-to-one Detect branch")
    if one2one:
        head.end2end = end2end
    if not end2end and head.cv2 is None:
        raise ValueError("No one-to-many Detect branch")
    strides = [int(round(float(s))) for s in head.stride.tolist()]
    if len(strides) != int(head.nl) or not strides or min(strides) <= 0:
        raise ValueError("Invalid Detect strides")
    nc = int(head.nc)
    return _meta.validate(
        dict(
            format_version=2,
            model_name=name,
            imgsz=imgsz,
            nc=nc,
            reg_max=int(head.reg_max),
            end2end=end2end,
            strides=strides,
            grid_sizes=[imgsz // s for s in strides],
            names=[model.names[i] for i in range(nc)],
            agnostic_nms=bool(getattr(head, "agnostic_nms", False)),
            tanh_modules=_tanh_indices(layers, tanh_modules),
        )
    )


def _branches(head, end2end):
    if end2end:
        return head.one2one_cv2, head.one2one_cv3
    return head.cv2, head.cv3


def _rewrite(model, meta):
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
            self.i, self.f = getattr(orig, "i", None), getattr(orig, "f", None)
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
            self.key_dim = getattr(orig, "key_dim", self.head_dim)
            self.scale = getattr(orig, "scale", self.head_dim**-0.5)
            self.area = getattr(orig, "area", 1)
            self.qkv, self.proj, self.pe = orig.qkv, orig.proj, orig.pe

        def forward(self, x):
            b, _, h, w = x.shape
            tokens = h * w // self.area
            # Split channels before flattening so every intermediate stays rank four.
            values = []
            results = []
            for head in self.qkv(x).chunk(self.num_heads, 1):
                q, k, v = head.split([self.key_dim, self.key_dim, self.head_dim], 1)
                values.append(v)
                q = q.reshape(b, self.key_dim, self.area, tokens).transpose(1, 2)
                k = k.reshape(b, self.key_dim, self.area, tokens).transpose(1, 2)
                v = v.reshape(b, self.head_dim, self.area, tokens).transpose(1, 2)
                scores = ((q * self.scale).transpose(2, 3) @ k).softmax(-1)
                results.append(
                    (v @ scores.transpose(2, 3)).transpose(1, 2).reshape(b, self.head_dim, h, w)
                )
            return self.proj(torch.cat(results, 1) + self.pe(torch.cat(values, 1)))

    class TanhSiLU(torch.nn.Module):
        def forward(self, x):
            # Avoid the M2 ANE fused SiLU approximation without changing the weights.
            return x * (torch.tanh(x * 0.5) * 0.5 + 0.5)

    class RawHeads(nn.Module):
        def __init__(self, orig):
            super().__init__()
            self.i, self.f = getattr(orig, "i", None), getattr(orig, "f", None)
            self.cv2, self.cv3 = _branches(orig, meta["end2end"])

        def forward(self, feats):
            heads = tuple(
                branch[i](x) for branch in (self.cv2, self.cv3) for i, x in enumerate(feats)
            )

            return heads + tuple(x.amax(dim=1, keepdim=True) for x in heads[len(feats) :])

    layers = model.model
    layers[-1] = RawHeads(layers[-1])
    for parent in list(layers.modules()):
        for key, layer in parent.named_children():
            kind = type(layer).__name__
            if kind in ("Attention", "AAttn"):
                setattr(parent, key, SpatialAttention(layer))
            if kind != "C3k2":
                continue
            for j, inner in enumerate(layer.m):
                if type(inner).__name__ == "C3k" and all(
                    isinstance(cv.conv, nn.Conv2d)
                    and isinstance(cv.act, nn.SiLU)
                    and cv.conv.bias is not None
                    for cv in (inner.cv1, inner.cv2)
                ):
                    layer.m[j] = FusedC3k(inner)
            if len(layer.m) == 1 and type(layer.m[0]).__name__ == "Bottleneck" and layer.m[0].add:
                setattr(parent, key, FoldedBottleneckC3k2(layer))
    for i in meta["tanh_modules"]:
        for module in layers[i].modules():
            if isinstance(getattr(module, "act", None), nn.SiLU):
                module.act = TanhSiLU()
    return model.eval()


def _probe(model, x):
    import torch

    peak = 0.0

    def check(module, args, output):
        nonlocal peak
        if isinstance(output, torch.Tensor):
            lo, hi = torch.aminmax(output)
            value = max(abs(float(lo)), abs(float(hi)))
            if not value < 65504:
                raise ValueError(f"FP16 overflow in {type(module).__name__}: {value}")
            peak = max(peak, value)

    hooks = [m.register_forward_hook(check) for m in model.modules()]
    try:
        return model(x), peak
    finally:
        for h in hooks:
            h.remove()


def _prepare(model, meta, x):
    import torch

    model.eval().fuse(verbose=False)
    # Capture the actual branch outputs before changing any residual weights.
    refs = {}
    branches = [m for branch in _branches(model.model[-1], meta["end2end"]) for m in branch]

    def capture(module, args, output):
        refs[module] = output

    hooks = [m.register_forward_hook(capture) for m in branches]
    try:
        _, before = _probe(model, x)
    finally:
        for h in hooks:
            h.remove()
    model = _rewrite(model, meta)
    outputs, after = _probe(model, x)
    nl = len(meta["strides"])
    # Ultralytics runs the two branches in different orders across versions.
    expected = [refs[m] for m in branches]
    if len(expected) != 2 * nl:
        raise ValueError("Unexpected Detect branch output count")
    for actual, ref in zip(outputs[: 2 * nl], expected, strict=True):
        torch.testing.assert_close(actual, ref, atol=0.002, rtol=0.0002)
    print(f"FP32 activation peaks before/after rewrite: {before:g} / {after:g}")
    return model


def _verify(path, x):
    import numpy as np

    from .detector import Detector

    pixels = (x[0].permute(1, 2, 0).numpy() * 255).astype(np.uint8)
    with Detector(path) as detector:
        detector(pixels)
        peak = np.max([np.abs(a).max() for a in detector._ctx.views])
        if not float(peak) < 65504:
            raise ValueError(f"Invalid compiled FP16 head peak: {peak}")
        print(f"Core ML FP16 head peak: {float(peak):g}")


def export_weights(weights_pt, out_dir=None, *, imgsz=640, tanh_modules="auto", end2end=None):
    """Compile a trusted Ultralytics Detect checkpoint to a .mlmodelc directory."""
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
        model = YOLO(str(weights)).model
        meta = _metadata(model, weights.stem, imgsz, tanh_modules, end2end)
        x = torch.rand(1, 3, imgsz, imgsz, generator=torch.Generator().manual_seed(0))
        model = _prepare(model, meta, x)
        traced = torch.jit.trace(model, x, check_trace=False)
    package = ct.convert(
        traced,
        inputs=[ct.TensorType(name="rgb", shape=x.shape, dtype=np.float16)],
        outputs=[
            ct.TensorType(name=f"head{i}", dtype=np.float16)
            for i in range(3 * len(meta["strides"]))
        ],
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
        compiled = path.with_suffix(".mlmodelc")
        (compiled / _meta.FILENAME).write_text(json.dumps(meta, indent=2) + "\n")
        _verify(compiled, x)
        backup = Path(tmp) / "previous"
        if dest.exists():
            dest.rename(backup)
        try:
            compiled.rename(dest)
        except OSError:
            if backup.exists():
                backup.rename(dest)
            raise
    return dest


def _parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights_pt")
    parser.add_argument("--out", help="Destination .mlmodelc directory")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--tanh-modules", nargs="*", type=int)
    parser.add_argument("--end2end", action=argparse.BooleanOptionalAction)
    args = parser.parse_args(argv)
    if args.tanh_modules is None:
        args.tanh_modules = "auto"
    return args


if __name__ == "__main__":
    args = _parse_args()
    print(
        export_weights(
            args.weights_pt,
            args.out,
            imgsz=args.imgsz,
            tanh_modules=args.tanh_modules,
            end2end=args.end2end,
        )
    )
