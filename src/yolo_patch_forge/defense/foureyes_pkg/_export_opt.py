"""Opt-in, per-function rewrites and conversion for fixed-shape Core ML exports."""

import copy
import os
from dataclasses import asdict, dataclass, fields
from functools import partial

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from ..detectors.segnet_v3 import _resize
from ..detectors.segnet_v11 import PatchSegNetV11
from ..detectors.v11_yolo_features import V11YoloRaw, _scale_class_stats, _scale_feature_stats
from . import _ane_rewrites as ane
from ._gpu_rewrites import rewrite_swin_gpu

EVIDENCE = ("yolo_p3", "yolo_p4", "yolo_p5", "yolo_stats", "forensic_7ch")
DEFAULT_FOUREYES_V1_SPEC = (
    "r6,r8,r9,r10_broadcast,r10_split,r11_roi,r12,r13_stats,"
    "r13_forensics=fp16_moments_r4,r14_rgb_fp16,r14_resize,r16_hetero=2"
)
_CONVNEXT_ONLY = ("w8_sym_late", "lut8_g32", "lut6_g32")
_MODES = {
    "r11_groupnorm": ("none", "explicit", "instance_norm"),
    "r13_ane_forensics": ("none", "fp32_moments", "fp16_moments", "fp16_moments_r4"),
    "r15_gpu_backbone": ("none", "native", "batched", "sdpa"),
    "r16_hetero": ("none", "0", "1", "2", "3"),
    "r17_compress": (
        "none",
        "w8_sym_all",
        "w8_late",
        "w8_sym_late",
        "lut8_late",
        "lut8_g32",
        "lut6_g32",
    ),
}
_ALIASES = {
    "r6": "r6_convnext_1x1",
    "r6_pack": "r6_pack_mlp",
    "r7": "r7_convnext_norm_stem_fpn",
    "r8": "r8_standalone",
    "r9": "r9_swin_ane",
    "r10_broadcast": "r10_swin_broadcast",
    "r10_split": "r10_swin_split_heads",
    "r10_split_heads": "r10_swin_split_heads",
    "r11_gn": "r11_groupnorm",
    "r11_roi": "r11_roi_prune",
    "r12": "r12_yolo_ane",
    "r12_tanh": "r12_yolo_tanh_silu",
    "r12_tanh_silu": "r12_yolo_tanh_silu",
    "r13_stats": "r13_ane_stats",
    "r13_forensics": "r13_ane_forensics",
    "r14_resize": "r14_in_graph_resize",
    "r15_split": "r15_split_secondary",
    "r15_gpu_bb": "r15_gpu_backbone",
    "r17_w8": "r17_compress=w8_late",
    "r17_w8_sym_all": "r17_compress=w8_sym_all",
    "r17_w8_sym": "r17_compress=w8_sym_late",
    "r17_lut8_g32": "r17_compress=lut8_g32",
    "r17_lut6_g32": "r17_compress=lut6_g32",
    "r17_lut8": "r17_compress=lut8_late",
}


@dataclass(frozen=True)
class ExportOpt:
    r6_convnext_1x1: bool = False
    r6_pack_mlp: bool = False
    r7_convnext_norm_stem_fpn: bool = False
    r8_standalone: bool = False
    r9_swin_ane: bool = False
    r10_swin_broadcast: bool = False
    r10_swin_split_heads: bool = False
    r11_groupnorm: str = "none"
    r11_roi_prune: bool = False
    r12_yolo_ane: bool = False
    r12_yolo_tanh_silu: bool = False
    r13_ane_stats: bool = False
    r13_ane_forensics: str = "none"
    r14_rgb_fp16: bool = False
    r14_in_graph_resize: bool = False
    r15_split_secondary: bool = False
    r15_gpu_backbone: str = "none"
    r16_hetero: str = "none"
    r17_compress: str = "none"

    def __post_init__(self):
        for field in fields(self):
            value = getattr(self, field.name)
            if field.name in _MODES:
                if value not in _MODES[field.name]:
                    raise ValueError(f"Invalid {field.name} mode {value!r}")
            elif not isinstance(value, bool):
                raise ValueError(f"Expected a boolean for {field.name}")

    @classmethod
    def from_spec(cls, spec_str=""):
        spec = spec_str or os.environ.get("FOUREYES_EXPORT_OPT", "")
        valid = {field.name for field in fields(cls)}
        values = {}
        for token in spec.lower().split(","):
            token = token.strip()
            if token in ("", "none", "baseline"):
                continue
            key, sep, value = _ALIASES.get(token, token).partition("=")
            key = _ALIASES.get(key.strip(), key.strip())
            if key not in valid or bool(sep) != (key in _MODES):
                raise ValueError(f"Invalid export option {token!r}")
            value = value.strip() if sep else True
            if key in values and values[key] != value:
                raise ValueError(f"Conflicting options for {key}")
            values[key] = value
        return cls(**values)

    def to_dict(self):
        return asdict(self)

    @property
    def split_secondary(self):
        return self.r15_split_secondary or self.r16_hetero != "none"

    @property
    def swin_ane(self):
        return self.r9_swin_ane or self.r10_swin_broadcast or self.r10_swin_split_heads

    def use_swin_ane(self, roi):
        return self.swin_ane and not (self.r15_gpu_backbone != "none" and not roi)


def prepare(model, detector, roi, size, opt):
    """Never specialize the original model, which also backs other sizes and TorchScript."""
    model = copy.deepcopy(model)
    detector = None if roi else copy.deepcopy(detector)
    pointwise = (
        opt.r6_convnext_1x1
        or opt.r6_pack_mlp
        or opt.r17_compress in (*_CONVNEXT_ONLY, "w8_sym_all")
    )
    if pointwise and model.arch.startswith("convnext"):
        ane.rewrite_convnext_pointwise(model, pack_mlp=opt.r6_pack_mlp)
    if isinstance(model, PatchSegNetV11):
        if opt.r7_convnext_norm_stem_fpn:
            ane.rewrite_convnext_norm_and_stems(model)
        if roi and opt.r11_roi_prune:
            ane.prune_roi_fusion(model)
        mode = opt.r13_ane_forensics
        if mode != "none":
            model.forensic_branch.extractor = ane.ANESafeForensicBranch(
                size,
                ratio_scale=4.0 if mode == "fp16_moments_r4" else 1.0,
                fp32_moments=mode == "fp32_moments",
            )
    if model.arch == "swinv2_t_fpn" and opt.use_swin_ane(roi):
        ane.rewrite_swin_ane(
            model, size, broadcast_norm=opt.r10_swin_broadcast, split_heads=opt.r10_swin_split_heads
        )
    elif model.arch == "swinv2_t_fpn" and opt.r15_gpu_backbone in ("batched", "sdpa"):
        if roi:
            # Without R9/R10 the separate ROI still needs static native attention.
            from .export import _specialize_swin

            _specialize_swin(model, size)
        else:
            rewrite_swin_gpu(model, size, use_sdpa=opt.r15_gpu_backbone == "sdpa")
            if opt.r11_groupnorm == "none":
                # Core ML expands spatial GroupNorm into rank-five FPN intermediates.
                ane.rewrite_groupnorm_rank4(model.net, "instance_norm")
    if opt.r11_groupnorm != "none":
        ane.rewrite_groupnorm_rank4(model, opt.r11_groupnorm)
    if detector is not None and (opt.r12_yolo_ane or opt.r12_yolo_tanh_silu):
        ane.rewrite_yolo11n_ane(detector, tanh_silu=opt.r12_yolo_tanh_silu)
    return model, detector


class _Statistics(nn.Module):
    def forward(self, features, scores):
        size = features[0].shape[-2:]
        stats = []
        for feature, score in zip(features, scores, strict=True):
            maps = torch.cat((_scale_feature_stats(feature), _scale_class_stats(score)), 1)
            stats.append(_resize(maps, size) if stats else maps)
        return torch.cat(stats, 1)


def _stage_inputs(size, secondary, roi, is_v11):
    inputs = {"rgb": torch.rand(1, 3, size, size)}
    if secondary and not roi and is_v11:
        for name, channels, stride in zip(
            EVIDENCE, (64, 128, 256, 24, 7), (8, 16, 32, 8, 4), strict=True
        ):
            inputs[name] = torch.zeros(1, channels, size // stride, size // stride)
    return inputs


def coarse_grid(model, rgb, grid):
    if isinstance(model.net, ane._CoarseFPN):
        return model.net(rgb)
    return _resize(model.net((rgb - model.mean) / model.std), (grid, grid))


def fuse_full(model, coarse, yolo_p3, yolo_p4, yolo_p5, yolo_stats, forensic_7ch):
    features, aux = model.yolo_branch(V11YoloRaw(yolo_p3, yolo_p4, yolo_p5, yolo_stats))
    forensic, logit = model.forensic_branch(None, raw_forensics=forensic_7ch)
    return model.fusion(coarse, [features, torch.tanh(aux / 4), forensic, torch.tanh(logit / 4)])


class _SecondaryBackbone(nn.Module):
    def __init__(self, model, size=576):
        super().__init__()
        self.net = model.net
        self.grid = size // 4
        self.register_buffer("mean", model.mean)
        self.register_buffer("std", model.std)

    def forward(self, rgb):
        return coarse_grid(self, rgb, self.grid)


class _SecondaryHead(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.yolo_branch = model.yolo_branch
        self.forensic_branch = model.forensic_branch
        self.fusion = model.fusion

    def forward(self, coarse_s4, yolo_p3, yolo_p4, yolo_p5, yolo_stats, forensic_7ch):
        return fuse_full(self, coarse_s4, yolo_p3, yolo_p4, yolo_p5, yolo_stats, forensic_7ch)


def _half_precision(op, opt=ExportOpt()):
    from coremltools.converters.mil.mil.scope import ScopeSource

    modules = op.scopes.get(ScopeSource.TORCHSCRIPT_MODULE_TYPE, ())
    excluded = {"ForensicDiscrepancyBranch"}
    if not opt.r13_ane_stats:
        excluded.add("_Statistics")
    if opt.r13_ane_forensics == "none":
        excluded.add("SafeForensicBranch")
    elif opt.r13_ane_forensics == "fp32_moments":
        excluded.add("_FP32Moments")
    return excluded.isdisjoint(modules)


def _late_mlp(name, weight):
    # Only the stage 3/4 MLPs expand 384 or 768 channels fourfold and project back.
    shape = weight.val.shape
    return (
        len(shape) == 4
        and shape[2:] == (1, 1)
        and sorted(shape[:2]) in ([384, 1536], [768, 3072])
        and bool(weight.child_ops)
        and all(
            op.op_type == "conv" and op.params_name_mapping.get("weight") == name
            for op in weight.child_ops
        )
    )


def _compress(model, compress, mode):
    if mode == "none" and compress == "fp16":
        return model
    from coremltools.optimize import coreml as optimize

    if mode.startswith("lut"):
        grouped = (
            dict(granularity="per_grouped_channel", group_size=32, channel_axis=0, cluster_dim=1)
            if mode.endswith("_g32")
            else {}
        )
        config = optimize.OpPalettizerConfig(
            mode="kmeans", nbits=6 if mode == "lut6_g32" else 8, **grouped
        )
        apply = optimize.palettize_weights
    else:
        config = optimize.OpLinearQuantizerConfig(
            mode="linear_symmetric" if mode in ("w8_sym_late", "w8_sym_all") else "linear",
            dtype="int8",
            granularity="per_channel",
        )
        apply = optimize.linear_quantize_weights
    if mode == "none":
        return apply(model, config=optimize.OptimizationConfig(global_config=config))
    weights = optimize.get_weights_metadata(model, weight_threshold=384 * 1536 - 1)
    selected = {name: config for name, w in weights.items() if _late_mlp(name, w)}
    if not selected:
        return model
    return apply(model, config=optimize.OptimizationConfig(op_name_configs=selected))


class _ResizedInputWrapper(nn.Module):
    def __init__(self, module, size):
        super().__init__()
        self.module = module
        self.size = (size, size)

    def forward(self, rgb, *shared):
        resized = F.interpolate(rgb, size=self.size, mode="bilinear", align_corners=False)
        return self.module(resized * (1.0 / 255.0), *shared)


def convert(module, inputs, outputs, compress, opt):
    import coremltools as ct

    model = getattr(module, "model", None)
    mode = opt.r17_compress
    if mode in _CONVNEXT_ONLY and not getattr(model, "arch", "").startswith("convnext"):
        mode = "none"
    resize = (
        opt.r14_in_graph_resize
        and not getattr(module, "roi", False)
        and getattr(module, "size", 576) == 576
        and "rgb" in inputs
        and inputs["rgb"].shape == (1, 3, 576, 576)
    )
    if resize:
        module = _ResizedInputWrapper(module, 576)
        inputs["rgb"] = torch.rand(1, 3, 640, 640)
    traced = torch.jit.trace(module.eval(), tuple(inputs.values()), check_trace=False)
    if getattr(model, "use_forensics", False):
        # The legacy v6 extractor uses an integer zero for a float clamp.
        graph = (traced.module if resize else traced).model.forensics.graph
        for clamp in graph.findAllNodes("aten::clamp_min"):
            with graph.insert_point_guard(clamp):
                clamp.replaceInput(1, graph.insertConstant(float(clamp.inputsAt(1).toIValue())))
    rgb_dtype = np.float16 if opt.r14_rgb_fp16 else np.float32
    converted = ct.convert(
        traced,
        inputs=[
            ct.TensorType(
                name=name, shape=value.shape, dtype=rgb_dtype if name == "rgb" else np.float16
            )
            for name, value in inputs.items()
        ],
        outputs=[ct.TensorType(name=name, dtype=np.float16) for name in outputs],
        minimum_deployment_target=ct.target.macOS15,
        compute_precision=ct.transform.FP16ComputePrecision(
            op_selector=partial(_half_precision, opt=opt)
        ),
        skip_model_load=True,
    )
    return _compress(converted, compress, mode)
