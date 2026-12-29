"""Compile trusted local Ultralytics Detect weights for Apple Silicon or CUDA/CPU."""

import argparse
import copy
import ctypes
import hashlib
import json
import shutil
import sys
import zipfile
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from torch import nn

from .detector import FILENAME, Detector, _is_apple_silicon, metadata


def _raw(model):
    raw = model.model if hasattr(getattr(model, "model", None), "model") else model
    if not isinstance(raw, nn.Module) or not hasattr(raw, "model"):
        raise TypeError("Expected a YOLO instance or a module with a Detect head")
    return raw


def fingerprint(model, **options):
    raw = _raw(model)
    key = hashlib.sha256(json.dumps(_metadata(raw, "", **options), sort_keys=True).encode())
    for name, value in sorted(raw.state_dict().items()):
        key.update(json.dumps([name, list(value.shape), str(value.dtype)]).encode())
        key.update(value.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy())
    return Path(getattr(raw, "pt_path", None) or type(raw).__name__).stem, key


def _tanh_indices(layers, selection):
    if selection == "auto":
        kinds = [type(m).__name__ for m in layers]
        indices = {0}
        for i, layer in enumerate(layers):
            attention = any(type(m).__name__ in ("C2PSA", "AAttn") for m in layer.modules())
            if attention or kinds[max(0, i - 2) : i] == ["Upsample", "Concat"]:
                indices.add(i)
        return sorted(indices)
    valid = isinstance(selection, (list, tuple))
    if not valid or any(type(i) is not int or not 0 <= i < len(layers) for i in selection):
        raise ValueError("Expected 'auto' or valid layer indices")
    return sorted(set(selection))


def _metadata(model, name, imgsz, tanh_modules, end2end):
    head = model.model[-1]
    if type(head).__name__ not in ("Detect", "v10Detect"):
        raise ValueError(f"Expected a Detect head, got {type(head).__name__}")
    dual = all(getattr(head, k, None) is not None for k in ("one2one_cv2", "one2one_cv3"))
    if end2end is None:
        legacy = dual and not hasattr(head, "_end2end")
        default = legacy and getattr(model, "yaml", {}).get("end2end")
        end2end = bool(getattr(head, "end2end", False) or default)
    if end2end and not dual:
        raise ValueError("No one-to-one Detect branch")
    if not end2end and head.cv2 is None:
        raise ValueError("No one-to-many Detect branch")
    strides = [round(s) for s in head.stride.tolist()]
    if len(strides) != head.nl or not strides or min(strides) <= 0:
        raise ValueError("Invalid Detect strides")
    nc, names = int(head.nc), getattr(model, "names", None)
    labels = [names[i] if names else str(i) for i in range(nc)]
    agnostic = bool(getattr(head, "agnostic_nms", False))
    layers = _tanh_indices(model.model, tanh_modules)
    return metadata(name, imgsz, nc, int(head.reg_max), strides, labels, end2end, agnostic, layers)


def _rewrite(model, meta, branches):
    class FusedC3k(nn.Module):
        def __init__(self, orig):
            super().__init__()
            a, b = orig.cv1.conv, orig.cv2.conv
            self.sizes = (a.out_channels, b.out_channels)
            self.cv12 = nn.Conv2d(a.in_channels, sum(self.sizes), 1)
            self.cv12.weight.copy_(torch.cat((a.weight, b.weight)))
            self.cv12.bias.copy_(torch.cat((a.bias, b.bias)))
            self.act, self.m, self.cv3 = orig.cv1.act, orig.m, orig.cv3

        def forward(self, x):
            a, b = self.act(self.cv12(x)).split(self.sizes, 1)
            return self.cv3(torch.cat((self.m(a), b), 1))

    class FoldedBottleneckC3k2(nn.Sequential):
        def __init__(self, orig):
            super().__init__(orig)
            self.i, self.f = getattr(orig, "i", None), getattr(orig, "f", None)
            orig.m[0].add = False
            c, w = orig.c, orig.cv2.conv.weight
            w[:, c : 2 * c].add_(w[:, 2 * c : 3 * c])

    class SpatialAttention(nn.Sequential):
        def forward(self, x):
            layer = self[0]
            area, dim = getattr(layer, "area", 1), layer.head_dim
            key, scale = getattr(layer, "key_dim", dim), getattr(layer, "scale", dim**-0.5)
            values, results = [], []
            for head in layer.qkv(x).chunk(layer.num_heads, 1):
                q, k, v = head.split([key, key, dim], 1)
                values.append(v)
                parts = ((q, key), (k, key), (v, dim))
                q, k, v = (t.reshape(1, d, area, -1).transpose(1, 2) for t, d in parts)
                scores = ((q * scale).transpose(2, 3) @ k).softmax(-1)
                out = (v @ scores.transpose(2, 3)).transpose(1, 2)
                results.append(out.reshape_as(values[-1]))
            return layer.proj(torch.cat(results, 1) + layer.pe(torch.cat(values, 1)))

    class TanhSiLU(nn.Module):
        def forward(self, x):
            return x * (torch.tanh(x * 0.5) * 0.5 + 0.5)

    class RawHeads(nn.Module):
        def __init__(self, orig):
            super().__init__()
            self.i, self.f = getattr(orig, "i", None), getattr(orig, "f", None)
            self.cv2, self.cv3 = branches

        def forward(self, feats):
            heads = tuple(m[i](x) for m in (self.cv2, self.cv3) for i, x in enumerate(feats))
            return heads + tuple(x.amax(1, keepdim=True) for x in heads[len(feats) :])

    layers = model.model
    layers[-1] = RawHeads(layers[-1])

    def fusable(cv):
        conv = cv.conv
        return isinstance(conv, nn.Conv2d) and conv.bias is not None and isinstance(cv.act, nn.SiLU)

    for path, layer in list(layers.named_modules()):
        kind = type(layer).__name__
        if kind in ("Attention", "AAttn"):
            layers.set_submodule(path, SpatialAttention(layer))
        if kind != "C3k2":
            continue
        for j, m in enumerate(layer.m):
            if type(m).__name__ == "C3k" and fusable(m.cv1) and fusable(m.cv2):
                layer.m[j] = FusedC3k(m)
        if len(layer.m) == 1 and type(layer.m[0]).__name__ == "Bottleneck" and layer.m[0].add:
            layers.set_submodule(path, FoldedBottleneckC3k2(layer))
    for i in meta["tanh_modules"]:
        for module in layers[i].modules():
            if isinstance(getattr(module, "act", None), nn.SiLU):
                module.act = TanhSiLU()
    model.eval()


def _prepare(model, meta, x):
    head = model.model[-1]
    if hasattr(head, "one2one_cv2"):
        head.end2end = meta["end2end"]
    if hasattr(model, "fuse"):
        model.eval().fuse(verbose=False)
    groups = (head.one2one_cv2, head.one2one_cv3) if meta["end2end"] else (head.cv2, head.cv3)
    branches = [m for group in groups for m in group]
    refs = {}

    def check(module, args, output):
        if isinstance(output, torch.Tensor) and not float(output.abs().max()) < 65504:
            raise ValueError(f"FP16 overflow in {type(module).__name__}")
        if module in branches:
            refs[module] = output

    def probe():
        with ExitStack() as hooks:
            for m in model.modules():
                hooks.enter_context(m.register_forward_hook(check))
            return model(x)

    probe()
    expected = [refs[m] for m in branches]
    _rewrite(model, meta, groups)
    actual = list(probe()[: 2 * len(meta["strides"])])
    torch.testing.assert_close(actual, expected, atol=0.002, rtol=0.0002)
    return model


def _verify(path, x, target):
    backend = "coreml" if target == "coreml" else ("cuda" if torch.cuda.is_available() else "cpu")
    with Detector(path, backend=backend) as detector:
        detector((x[0].permute(1, 2, 0).numpy() * 255).astype(np.uint8))
        views = detector._ctx.views if backend == "coreml" else detector._ctx.forward()
        if not all(float(np.abs(a).max()) < 65504 for a in views):
            raise ValueError("Invalid compiled FP16 heads")


def _strip_debug_pkl(path):
    """Remove TorchScript .debug_pkl entries so archives carry zero local filesystem paths."""
    tmp = path.with_suffix(".ts.tmp")
    with zipfile.ZipFile(path, "r") as src, zipfile.ZipFile(tmp, "w") as dst:
        for info in src.infolist():
            if not info.filename.endswith(".debug_pkl"):
                dst.writestr(info, src.read(info.filename))
    tmp.replace(path)


def _replace_dir(compiled, dest, tmp):
    if not dest.exists():
        return compiled.rename(dest)
    if sys.platform == "darwin":
        if ctypes.CDLL(None, use_errno=True).renamex_np(bytes(compiled), bytes(dest), 2):
            raise OSError(ctypes.get_errno(), f"Cannot replace {dest}")
        return dest
    backup = Path(tmp) / "previous"
    dest.rename(backup)
    try:
        compiled.rename(dest)
    except OSError:
        if backup.exists():
            backup.rename(dest)
        raise
    shutil.rmtree(backup, ignore_errors=True)
    return dest


def export_weights(
    model_or_pt, out_dir=None, *, imgsz=640, tanh_modules="auto", end2end=None, target="auto"
):
    live = not isinstance(model_or_pt, (str, Path))
    source = getattr(_raw(model_or_pt), "pt_path", None) if live else model_or_pt
    weights = Path(source).expanduser().resolve() if source else None
    if not live and (not weights or weights.suffix != ".pt" or not weights.is_file()):
        raise FileNotFoundError("Expected a local .pt file")
    if not out_dir and not weights:
        raise ValueError("Pass out_dir for a model without a checkpoint path")
    if target == "auto":
        if out_dir and Path(out_dir).suffix == ".torch":
            target = "torch"
        elif out_dir and Path(out_dir).suffix == ".mlmodelc":
            target = "coreml"
        else:
            target = "both" if _is_apple_silicon() else "torch"
    if target == "both":
        if not _is_apple_silicon():
            raise RuntimeError(
                "Building both formats requires Apple Silicon, coremltools and Xcode"
            )
        dest = Path(out_dir).expanduser() if out_dir else weights.with_suffix(".yolovfast")
        if dest.suffix in (".mlmodelc", ".torch"):
            raise ValueError("Use a parent directory for both formats")
        if dest.exists() and (not dest.is_dir() or any(dest.iterdir())):
            raise FileExistsError(f"Use a new or empty directory for both formats: {dest}")
        dest.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=dest.parent) as tmp:
            bundle = Path(tmp) / "bundle"
            for fmt, ext in (("coreml", ".mlmodelc"), ("torch", ".torch")):
                export_weights(
                    model_or_pt,
                    bundle / ("model" + ext),
                    imgsz=imgsz,
                    tanh_modules=tanh_modules,
                    end2end=end2end,
                    target=fmt,
                )
            bundle.replace(dest)
        return dest
    if target not in ("coreml", "torch"):
        raise ValueError(f"Expected target 'auto', 'both', 'coreml', or 'torch', got {target!r}")
    ext = ".mlmodelc" if target == "coreml" else ".torch"
    dest = Path(out_dir).expanduser() if out_dir else weights.with_suffix(ext)
    if dest.suffix != ext:
        raise ValueError(f"Expected a {ext} output directory")
    markers = ("coremldata.bin", FILENAME) if target == "coreml" else ("model.ts", FILENAME)
    if dest.exists() and not any((dest / f).is_file() for f in markers):
        raise FileExistsError(f"Refusing to replace unrelated path {dest}")

    if live:
        model = copy.deepcopy(_raw(model_or_pt)).cpu().float().eval()
    else:
        from ultralytics import YOLO

        model = YOLO(str(weights)).model
    name = weights.stem if weights else type(model).__name__
    meta_tanh = () if target == "torch" else tanh_modules
    meta = _metadata(model, name, imgsz, meta_tanh, end2end)
    with torch.no_grad():
        x = torch.rand(1, 3, imgsz, imgsz, generator=torch.Generator().manual_seed(0))
        traced = torch.jit.trace(_prepare(model, meta, x), x, check_trace=False)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=dest.parent) as tmp:
        compiled = Path(tmp) / f"model{ext}"
        if target == "coreml":
            import coremltools as ct

            count = 3 * len(meta["strides"])
            package = ct.convert(
                traced,
                inputs=[ct.TensorType(name="rgb", shape=x.shape, dtype=np.float16)],
                outputs=[ct.TensorType(name=f"head{i}", dtype=np.float16) for i in range(count)],
                minimum_deployment_target=ct.target.macOS15,
                skip_model_load=True,
            )
            ct.models.utils.compile_model(package.package_path, str(compiled))
        else:
            compiled.mkdir()
            ts_path = compiled / "model.ts"
            traced.half().save(str(ts_path))
            _strip_debug_pkl(ts_path)
        (compiled / FILENAME).write_text(json.dumps(meta, indent=2) + "\n")
        _verify(compiled, x, target)
        _replace_dir(compiled, dest, tmp)
    return dest


def _parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model_or_pt")
    parser.add_argument(
        "--out",
        dest="out_dir",
        help="Output directory for both formats, or a .mlmodelc or .torch directory",
    )
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--tanh-modules", nargs="*", type=int, default=None)
    parser.add_argument("--end2end", action=argparse.BooleanOptionalAction)
    parser.add_argument("--target", default="auto", choices=("auto", "both", "coreml", "torch"))
    return parser.parse_args(argv, namespace=argparse.Namespace(tanh_modules="auto"))


if __name__ == "__main__":
    print(export_weights(**vars(_parse_args())))
