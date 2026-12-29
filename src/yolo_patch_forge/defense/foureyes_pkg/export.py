"""Build fixed-shape Core ML and TorchScript bundles from the frozen Forge catalog."""

import argparse
import copy
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional

from yolo_patch_forge.defense.detectors.segnet_v3 import load_v3_models
from yolo_patch_forge.defense.detectors.segnet_v11 import PatchSegNetV11
from yolo_patch_forge.defense.detectors.v6_haiku import fold_bn_eval
from yolo_patch_forge.defense.detectors.v7_fpn_collapse import _build_shift_mask, collapse_fpn_eval
from yolo_patch_forge.defense.detectors.v11_yolo_features import (
    YOLO_WEIGHTS,
    _load_v11_yolo_detector,
)
from yolo_patch_forge.defense.local_catalog import MODEL_SPECS

from ._ane_rewrites import ANEStatistics, _RoIFusion
from ._export_opt import (
    DEFAULT_FOUREYES_V1_SPEC,
    EVIDENCE,
    ExportOpt,
    _SecondaryBackbone,
    _SecondaryHead,
    _stage_inputs,
    _Statistics,
    coarse_grid,
    convert,
    fuse_full,
    prepare,
)
from ._export_opt import _half_precision as _half_precision
from ._gpu_rewrites import build_hetero_secondary
from ._names import MODEL_NAMES, SOURCE_TIERS, source_tier

TIERS = tuple(MODEL_NAMES)
SHA256 = {
    "v8_fable": "b34b099a265d5df4c8b938c21465b8a18cff4420f2e78988043b3d263dd5a186",
    "v6_haiku": "84336e148431966f16d2dcf2c54b32bf7ee2125d94e8b7aed5774fc02f9edb86",
    "v13_fable": "d76dc54e663575db0020e5f842629e4339231763fcf407511cff4e67c74c894b",
    "yolo11n": "0ebbc80d4a7680d14987a577cd21342b65ecfd94632bd9a8da63ae6417644ee1",
}


def _digest(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def _resize(tensor, size):
    return functional.interpolate(tensor, size=size, mode="bilinear", align_corners=False)


class _StaticAttention(nn.Module):
    """Use v7's zeroed key bias without tracing in-place updates or rank-six tensors."""

    def __init__(self, attention, size):
        super().__init__()
        source = attention.src
        self.window = source.window_size[0]
        self.shift = source.shift_size[0] if size > self.window else 0
        self.heads = source.num_heads
        self.padding = -size % self.window
        self.side = size + self.padding
        self.qkv = source.qkv
        self.projection = source.proj
        self.eps = attention.eps
        self.register_buffer("bias", attention._qkv_bias)
        self.register_buffer("relative", attention._rpb)
        self.register_buffer("scale", attention._scale)
        if self.shift:
            mask = _build_shift_mask(
                self.side,
                self.side,
                source.window_size,
                source.shift_size,
                torch.device("cpu"),
                torch.float32,
            )
            self.register_buffer("mask", mask)

    def forward(self, pixels):
        side, window = self.side, self.window
        blocks = side // window
        channels = self.qkv.in_features
        if self.padding:
            pixels = functional.pad(pixels, (0, 0, 0, self.padding, 0, self.padding))
        if self.shift:
            pixels = torch.roll(pixels, (-self.shift, -self.shift), (1, 2))
        windows = pixels.reshape(blocks, window, blocks, window, channels).transpose(1, 2)
        tokens = windows.reshape(blocks**2, window**2, channels)
        projected = functional.linear(tokens, self.qkv.weight, self.bias)
        heads = projected.reshape(blocks**2, window**2, 3, self.heads, channels // self.heads)
        query, key, value = heads.permute(2, 0, 3, 1, 4).unbind(0)
        query = functional.normalize(query, dim=-1, eps=self.eps)
        key = functional.normalize(key, dim=-1, eps=self.eps)
        scores = (query @ key.transpose(-2, -1)) * self.scale + self.relative
        if self.shift:
            scores = scores + self.mask
        attended = (scores.softmax(-1) @ value).transpose(1, 2).reshape(tokens.shape)
        result = self.projection(attended).reshape(blocks, blocks, window, window, channels)
        pixels = result.transpose(1, 2).reshape(1, side, side, channels)
        if self.shift:
            pixels = torch.roll(pixels, (self.shift, self.shift), (1, 2))
        return pixels[:, : side - self.padding, : side - self.padding]


def _specialize_swin(model, size):
    for level, index in enumerate((1, 3, 5, 7)):
        for block in model.net.backbone[str(index)]:
            block.attn = _StaticAttention(block.attn, size // (4 << level))


class _Stage(nn.Module):
    """Expose the native fused grid before the final two reference interpolations."""

    def __init__(self, model, detector, share, roi, size=576, *, opt=None):
        super().__init__()
        if opt is not None:
            model, detector = prepare(model, detector, roi, size, opt)
            if (
                model.arch == "swinv2_t_fpn"
                and not opt.use_swin_ane(roi)
                and opt.r15_gpu_backbone in ("none", "native")
            ):
                _specialize_swin(model, size)
        self.model = model
        self.detector = detector
        self.stats = ANEStatistics(size) if opt and opt.r13_ane_stats else _Statistics()
        self.share = share
        self.roi = roi
        self.size = int(size)
        self.grid = self.size // 4

    def forward(self, rgb, *shared):
        model = self.model
        if model.arch == "resnet18_tinyfpn":
            return _resize(model.net(rgb), (self.size, self.size))
        if not isinstance(model, PatchSegNetV11):
            return model(rgb, skip_yolo=self.roi)
        grid = self.grid
        coarse = coarse_grid(model, rgb, grid)
        if self.detector is not None:
            features, scores = self.detector(rgb)
            shared = (*features, self.stats(features, scores), model.forensic_branch.extractor(rgb))
        if self.roi:
            raw = model.forensic_branch.extractor(rgb)
            features, aux = model.forensic_branch(rgb, raw_forensics=raw)
            evidence = [features, torch.tanh(aux / 4)]
            if not isinstance(model.fusion, _RoIFusion):
                evidence.insert(
                    0, coarse.new_zeros((1, model.yolo_branch.out_channels + 1, grid, grid))
                )
            return model.fusion(coarse, evidence)
        logits = fuse_full(model, coarse, *shared)
        return (logits, *shared) if self.share else logits


def _clone_swin_shared(model, size):
    """Shallow-clone SwinV2 structure for a target size while sharing every parameter tensor."""
    if model.arch != "swinv2_t_fpn":
        return model
    cloned = copy.copy(model)
    net = copy.copy(model.net)
    backbone = copy.copy(model.net.backbone)
    backbone._modules = dict(model.net.backbone._modules)
    for level, index in enumerate((1, 3, 5, 7)):
        seq = copy.copy(backbone._modules[str(index)])
        seq._modules = dict(seq._modules)
        for key, block in seq._modules.items():
            blk = copy.copy(block)
            blk._modules = dict(block._modules)
            blk._modules["attn"] = _StaticAttention(block.attn, size // (4 << level))
            seq._modules[key] = blk
        backbone._modules[str(index)] = seq
    net._modules = dict(model.net._modules)
    net._modules["backbone"] = backbone
    cloned._modules = dict(model._modules)
    cloned._modules["net"] = net
    return cloned


class _MultiStage(nn.Module):
    """Weight-shared full + roi wrapper traced into one self-contained TorchScript file."""

    class _FP32(nn.Module):
        def forward(self, rgb):
            with torch.autocast("cuda", enabled=False), torch.autocast("cpu", enabled=False):
                return self.extractor(rgb.float())

    def __init__(self, model, detector, share, full_size, roi_size=None):
        super().__init__()
        from ._ane_rewrites import prune_roi_fusion, rewrite_convnext_norm_and_stems

        model, detector = copy.deepcopy((model, detector))
        if isinstance(model, PatchSegNetV11):
            # Keep native LayerNorm and NHWC MLPs. Folding their affine terms would
            # require storing 23M extra FP32 values for lossless ConvNeXt export.
            backbone = model.net.backbone
            model.net.backbone = nn.ModuleDict({"0": nn.Sequential(backbone["0"][0])})
            rewrite_convnext_norm_and_stems(model)
            backbone["0"][0] = model.net.backbone["0"][0]
            model.net.backbone = backbone
            # Tracing alone drops autocast contexts. Script the FP32 boundary.
            safe = self._FP32()
            example = torch.zeros(1, 3, full_size, full_size)
            safe.extractor = torch.jit.trace(
                model.forensic_branch.extractor, example, check_trace=False
            )
            model.forensic_branch.extractor = torch.jit.script(safe)
        self.full_stage = _Stage(
            _clone_swin_shared(model, full_size), detector, share, roi=False, size=full_size
        )
        self.roi_stage = None
        if roi_size:
            roi = _clone_swin_shared(model, roi_size)
            if isinstance(roi, PatchSegNetV11):
                roi = copy.copy(roi)
                roi._modules = dict(roi._modules)
                roi.fusion = copy.deepcopy(roi.fusion)
                prune_roi_fusion(roi)
            self.roi_stage = _Stage(roi, None, False, roi=True, size=roi_size)

    def full(self, rgb, *shared):
        return self.full_stage(rgb, *shared)

    def roi(self, rgb):
        return self.roi_stage(rgb)


def _compile(package, target_dir):
    root = package.parent
    subprocess.run(["xcrun", "coremlcompiler", "compile", str(package), str(root)], check=True)
    filename = package.with_suffix(".mlmodelc").name
    shutil.move(root / filename, target_dir / filename)
    return filename


def _compile_coreml(model, detector, name, spec, compress, target_dir, opt):
    import coremltools as ct

    secondary = name == "secondary"
    share = detector is not None and spec.cascade_gray_zone is not None
    is_v11 = isinstance(model, PatchSegNetV11)
    split = secondary and opt.split_secondary
    standalone = opt.r8_standalone or split
    functions = {"full": spec.input_size}
    if spec.use_roi or spec.name == "v8_fable":
        functions["roi"] = 320
    meta = {
        "name": name,
        "functions": list(functions),
        "shared_outputs": list(EVIDENCE) if share else [],
    }
    if standalone:
        meta.update(layout="standalone", files={})
    else:
        descriptor = ct.utils.MultiFunctionDescriptor()
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        for function, size in functions.items():
            roi = function == "roi"
            inputs = _stage_inputs(size, secondary, roi, is_v11)
            if split and not roi:
                rgb = {"rgb": inputs.pop("rgb")}
                if opt.r16_hetero != "none":
                    front, names, tail, head = build_hetero_secondary(model, size, opt)
                else:
                    net = _Stage(model, None, False, False, size, opt=opt).model
                    front, names = _SecondaryBackbone(net, size), ["coarse_s4"]
                    tail = _SecondaryHead(net)
                    head = {"coarse_s4": torch.zeros(1, 1, size // 4, size // 4), **inputs}
                meta["split_files"] = {}
                for part, module, args, outputs in (
                    ("backbone", front, rgb, names),
                    ("head", tail, head, ["logits_s4"]),
                ):
                    package = root / f"{name}_{part}_full.mlpackage"
                    convert(module, args, outputs, compress, opt).save(str(package))
                    meta["split_files"][part] = _compile(package, target_dir)
                continue
            stage = _Stage(model, detector, share and not roi, roi, size, opt=opt)
            outputs = ["logits_s4" if is_v11 else "logits"]
            if stage.share:
                outputs.extend(EVIDENCE)
            package = root / f"{name}_{function}.mlpackage"
            convert(stage, inputs, outputs, compress, opt).save(str(package))
            if standalone:
                meta["files"][function] = _compile(package, target_dir)
            else:
                descriptor.add_function(str(package), "main", function)
        if not standalone:
            descriptor.default_function_name = "full"
            package = root / f"{name}.mlpackage"
            ct.utils.save_multifunction(descriptor, str(package))
            _compile(package, target_dir)
    return meta


def _strip_debug_pkl(path):
    """Remove TorchScript .debug_pkl entries so archives carry zero local filesystem paths."""
    tmp = path.with_suffix(".ts.tmp")
    with zipfile.ZipFile(path, "r") as src, zipfile.ZipFile(tmp, "w") as dst:
        for info in src.infolist():
            if not info.filename.endswith(".debug_pkl"):
                dst.writestr(info, src.read(info.filename))
    tmp.replace(path)


def _compile_torch(model, detector, name, spec, target_dir):
    secondary = name == "secondary"
    share = detector is not None and spec.cascade_gray_zone is not None
    roi_size = 320 if spec.use_roi or spec.name == "v8_fable" else None
    is_v11 = isinstance(model, PatchSegNetV11)
    wrapper = _MultiStage(model, detector, share, spec.input_size, roi_size).eval()
    full = _stage_inputs(spec.input_size, secondary, False, is_v11)
    example_inputs = {"full": tuple(full.values())}
    if roi_size:
        example_inputs["roi"] = (torch.rand(1, 3, roi_size, roi_size),)
    traced = torch.jit.trace_module(wrapper, example_inputs, check_trace=False)

    # Only pack FP16-exact v13 tensors to preserve fused weights and attention biases.
    def pack(tensor):
        if not tensor.is_floating_point():
            return tensor
        half = tensor.half()
        return half if not is_v11 or tensor.equal(half.float()) else tensor

    ts_path = target_dir / f"{name}.ts"
    traced._apply(pack).save(str(ts_path))
    _strip_debug_pkl(ts_path)
    if is_v11:
        tmp = ts_path.with_suffix(".ts.tmp")
        with (
            zipfile.ZipFile(ts_path) as src,
            zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED, compresslevel=1) as dst,
        ):
            for entry in src.namelist():
                dst.writestr(entry, src.read(entry))
        tmp.replace(ts_path)
    return {
        "name": name,
        "functions": list(example_inputs),
        "shared_outputs": list(EVIDENCE) if share else [],
    }


@torch.no_grad()
def export_model(
    checkpoint,
    out_dir,
    *,
    tier="auto",
    yolo_weights=None,
    compress="fp16",
    target="auto",
    add_to=False,
    opt=None,
):
    """Export a catalog checkpoint to Core ML (.mlmodelc), TorchScript (.ts), or both."""
    checkpoint, out_dir = Path(checkpoint), Path(out_dir)
    if target == "auto":
        is_mac_arm = sys.platform == "darwin" and platform.machine() == "arm64"
        target = "both" if is_mac_arm and not add_to else "torch"
    if target not in ("coreml", "torch", "both"):
        raise ValueError(f"Expected target auto, coreml, torch, or both; got {target!r}")
    digest = _digest(checkpoint)
    tier = source_tier(tier)
    if tier == "auto":
        tier = next(
            (key for key in TIERS if SHA256[key] == digest),
            source_tier(checkpoint.stem),
        )
    if tier not in TIERS or compress not in ("fp16", "w8"):
        raise ValueError(f"Expected a catalog tier {TIERS} and fp16 or w8")
    if tier in SHA256 and digest != SHA256[tier]:
        raise ValueError(f"Incorrect SHA-256 for {tier}")
    if not isinstance(opt, ExportOpt):
        spec_opt = opt or os.environ.get("FOUREYES_EXPORT_OPT", "")
        if not spec_opt and tier == "v13_fable" and target != "torch" and compress == "fp16":
            spec_opt = DEFAULT_FOUREYES_V1_SPEC
        opt = ExportOpt.from_spec(spec_opt)
    if opt != ExportOpt() and target == "torch":
        raise ValueError("Export options require --target coreml or both")
    if opt.r17_compress != "none" and compress != "fp16":
        raise ValueError("Selective R17 compression cannot be combined with global w8")
    if opt.split_secondary and tier != "v13_fable":
        raise ValueError("Split secondary requires v13_fable")
    spec = MODEL_SPECS[tier]
    yolo = Path(yolo_weights or YOLO_WEIGHTS)
    detector = None
    if tier.startswith("v13"):
        if _digest(yolo) != SHA256["yolo11n"]:
            raise ValueError("Incorrect SHA-256 for yolo11n")
        detector = _load_v11_yolo_detector(yolo).eval()
    models = load_v3_models([checkpoint], "cpu")
    if len(models) != (2 if spec.cascade_gray_zone else 1):
        raise ValueError("Checkpoint model count disagrees with tier")
    if add_to:
        if target != "torch" or not (out_dir / "foureyes_meta.json").is_file():
            raise ValueError("--add-to requires --target torch and an existing bundle directory")
        for index, model in enumerate(models):
            model = fold_bn_eval(model) if spec.is_haiku else collapse_fpn_eval(model)
            name = ("primary", "secondary")[index]
            _compile_torch(model, detector if index == 0 else None, name, spec, out_dir)
        return out_dir
    meta = {
        key: getattr(spec, key)
        for key in (
            "input_size",
            "thr_at_5",
            "thr_at_1",
            "pixel_threshold",
            "flagged_pixel_threshold",
            "fusion_mode",
            "cascade_gray_zone",
            "cascade_fade_width",
        )
    }
    meta.update(
        model=MODEL_NAMES[tier],
        label=MODEL_NAMES[tier],
        source_tier=tier,
        weights=spec.weights or [1 / len(models)] * len(models),
        dilation_px=12,
        checkpoint_sha256=digest,
        compression=compress,
        stages=[],
        roi=dict(
            trigger_prob=0.06,
            max_rois=2,
            crop_size=160,
            roi_input_size=320,
            blend_alpha=spec.roi_alpha,
            skip_above_logit=4.0,
        )
        if spec.use_roi
        else None,
    )
    if opt != ExportOpt():
        meta["export_opt"] = opt.to_dict()
    if spec.is_haiku:
        meta["normalization"] = [
            models[0].mean.flatten().tolist(),
            models[0].std.flatten().tolist(),
        ]
    if out_dir.exists() and any(out_dir.iterdir()):
        raise FileExistsError(out_dir)
    out_dir.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out_dir.parent) as temp:
        bundle = Path(temp) / "bundle"
        bundle.mkdir()
        for index, model in enumerate(models):
            model = fold_bn_eval(model) if spec.is_haiku else collapse_fpn_eval(model)
            name = ("primary", "secondary")[index]
            det = detector if index == 0 else None
            stage = None
            if target in ("coreml", "both"):
                stage = _compile_coreml(model, det, name, spec, compress, bundle, opt)
            if target in ("torch", "both"):
                torch_stage = _compile_torch(model, det, name, spec, bundle)
                stage = stage or torch_stage
            meta["stages"].append(stage)
        (bundle / "foureyes_meta.json").write_text(json.dumps(meta, indent=2) + "\n")
        bundle.replace(out_dir)
    return out_dir


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint")
    parser.add_argument("out_dir")
    parser.add_argument(
        "--tier", "--model", default="auto", choices=("auto", *SOURCE_TIERS, *TIERS)
    )
    parser.add_argument("--yolo-weights")
    parser.add_argument("--compress", default="fp16", choices=("fp16", "w8"))
    parser.add_argument("--target", default="auto", choices=("auto", "coreml", "torch", "both"))
    parser.add_argument(
        "--opt", default="", help="Core ML rewrites (defaults to FOUREYES_EXPORT_OPT)"
    )
    parser.add_argument("--add-to", action="store_true")
    export_model(**vars(parser.parse_args()))
