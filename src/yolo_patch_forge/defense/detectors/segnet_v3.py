"""V3 patch segmentation, spatial scoring and shared logit-space inference."""

from __future__ import annotations

import contextlib
from collections.abc import Iterable, Iterator, Sequence
from pathlib import Path
from typing import Literal, Self, cast, get_args

import torch
import torch.nn.functional as F
from pydantic import BaseModel, Field, PositiveFloat, model_validator
from torch import Tensor, nn
from torchvision import models
from torchvision.models._utils import IntermediateLayerGetter

from yolo_patch_forge.defense.detectors.segnet import _MEAN, _STD, PatchSegNet, load_segnet
from yolo_patch_forge.defense.detectors.v3_recon_ae import ReconAEExtractor
from yolo_patch_forge.defense.detectors.v3_roi_refine import RoiRefineConfig, refine_logits_roi
from yolo_patch_forge.defense.detectors.v3_scoring import (
    ScoreRule,
    _fuse_logits,
    apply_cascade_fade,
    fuse_peaks,  # noqa: F401
    score_logits,
)
from yolo_patch_forge.defense.detectors.v3_signals import (
    ForensicDiscrepancyBranch,
    GatedProjection,
    YoloAnomalyExtractor,
    differentiable_image_logit,  # noqa: F401
    pool_peaks,  # noqa: F401
    share_yolo_extractors,
)
from yolo_patch_forge.defense.detectors.v4_dinov2 import DinoV2FPN
from yolo_patch_forge.defense.detectors.v6_haiku import (
    ResNet18TinyFPN,
    Turbo512Net,
    fold_bn_eval,
)

V3SegArch = Literal[
    "lraspp_mnv3",
    "convnext_tiny_fpn",
    "convnext_small_fpn",
    "effnetv2_s_fpn",
    "swinv2_t_fpn",
    "dinov2_s_fpn",
    "resnet18_tinyfpn",
    "turbo_512",
]
_BUILDERS = {
    "convnext_tiny_fpn": models.convnext_tiny,
    "convnext_small_fpn": models.convnext_small,
    "effnetv2_s_fpn": models.efficientnet_v2_s,
    "swinv2_t_fpn": models.swin_v2_t,
}


def _resize(x: Tensor, size: Sequence[int]) -> Tensor:
    return F.interpolate(x, size=list(size), mode="bilinear", align_corners=False)


def _block(inputs: int, channels: int, stride: int = 1) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(inputs, channels, 3, stride, 1, bias=False),
        nn.GroupNorm(8, channels),
        nn.GELU(),
    )


class _FPN(nn.Module):
    def __init__(self, arch: V3SegArch, pretrained: bool) -> None:
        super().__init__()
        features = _BUILDERS[arch](weights="DEFAULT" if pretrained else None).features
        self.swin = arch == "swinv2_t_fpn"
        taps, channels = (1, 3, 5, 7), (96, 192, 384, 768)

        if arch == "effnetv2_s_fpn":
            taps, channels = (2, 3, 5, 6), (48, 64, 160, 256)

        self.backbone = IntermediateLayerGetter(features, {str(i): str(i) for i in taps})
        width = 128 if arch == "convnext_small_fpn" else 96
        self.lateral = nn.ModuleList(nn.Conv2d(c, width, 1) for c in reversed(channels))
        self.smooth = nn.ModuleList(_block(width, width) for _ in taps)
        self.project = nn.Conv2d(4 * width, 32, 1)
        self.rgb = nn.Sequential(_block(3, 16, 2), _block(16, 16))
        self.head = nn.Conv2d(48, 1, 1)

    def forward(self, x: Tensor) -> Tensor:
        stages = list(self.backbone(x).values())
        pyramid = []
        top = None

        for stage, lateral, smooth in zip(reversed(stages), self.lateral, self.smooth, strict=True):
            feature = lateral(stage.permute(0, 3, 1, 2) if self.swin else stage)
            top = feature if top is None else feature + _resize(top, feature.shape[-2:])
            pyramid.append(smooth(top))

        size = pyramid[-1].shape[-2:]
        fused = self.project(torch.cat([_resize(p, size) for p in pyramid], dim=1))
        rgb = self.rgb(x)

        return self.head(torch.cat([_resize(fused, rgb.shape[-2:]), rgb], dim=1))


class _Highpass(nn.Module):
    filters: Tensor

    def __init__(self) -> None:
        super().__init__()
        sobel = torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]])
        laplace = torch.tensor([[0.0, 1.0, 0.0], [1.0, -4.0, 1.0], [0.0, 1.0, 0.0]])
        self.register_buffer("filters", torch.stack([sobel, sobel.T, laplace])[:, None])
        projection = nn.Conv2d(16, 1, 1, bias=False)
        nn.init.zeros_(projection.weight)
        self.stem = nn.Sequential(_block(3, 16), projection)

    def forward(self, x: Tensor) -> Tensor:
        edges = F.conv2d(x.mean(1, keepdim=True), self.filters, stride=2, padding=1)

        return self.stem(edges)


class PatchSegNetV3(nn.Module):
    """RGB in [0, 1] to full-resolution patch logits."""

    mean: Tensor
    std: Tensor

    def __init__(
        self,
        arch: V3SegArch = "convnext_tiny_fpn",
        pretrained_backbone: bool = True,
        use_highpass: bool = False,
        *,
        use_forensics: bool = False,
        use_yolo_anomaly: bool = False,
        use_recon_ae: bool = False,
        recon_ae_checkpoint: Path | None = None,
        aux_dropout_prob: float = 0.45,
        forensics_dropout_prob: float = 0.0,
    ) -> None:
        super().__init__()
        self.arch = arch
        self.use_highpass = use_highpass
        self.use_forensics = use_forensics
        self.use_yolo_anomaly = use_yolo_anomaly
        self.use_recon_ae = use_recon_ae
        self.recon_ae_checkpoint = recon_ae_checkpoint
        if not 0 <= aux_dropout_prob <= 1:
            raise ValueError("choose aux_dropout_prob between 0 and 1")
        if not 0 <= forensics_dropout_prob <= 1:
            raise ValueError("choose forensics_dropout_prob between 0 and 1")

        self.aux_dropout_prob = aux_dropout_prob
        self.forensics_dropout_prob = forensics_dropout_prob

        if arch == "lraspp_mnv3":
            self.net = PatchSegNet(arch, pretrained_backbone).net
        elif arch == "dinov2_s_fpn":
            self.net = DinoV2FPN(pretrained_backbone)
        elif arch == "resnet18_tinyfpn":
            self.net = ResNet18TinyFPN(pretrained_backbone)
        elif arch == "turbo_512":
            self.net = Turbo512Net()
        else:
            self.net = _FPN(arch, pretrained_backbone)

        self.register_buffer("mean", torch.tensor(_MEAN).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor(_STD).view(1, 3, 1, 1), persistent=False)
        self.highpass = _Highpass() if use_highpass else None

        self.forensics = ForensicDiscrepancyBranch() if use_forensics else None
        self.forensic_proj = (
            GatedProjection(ForensicDiscrepancyBranch.channels) if use_forensics else None
        )
        self.yolo_proj = (
            GatedProjection(YoloAnomalyExtractor.channels) if use_yolo_anomaly else None
        )
        self.yolo_extractor: YoloAnomalyExtractor | None = None
        self.recon_proj = GatedProjection(ReconAEExtractor.channels) if use_recon_ae else None
        self.recon_extractor: ReconAEExtractor | None = None

    def backbone_parameters(self) -> Iterator[nn.Parameter]:
        return self.net.get_submodule("backbone").parameters()

    def decoder_parameters(self) -> Iterator[nn.Parameter]:
        backbone = set(self.backbone_parameters())

        return (p for p in self.parameters() if p not in backbone)

    def forward(self, images: Tensor, *, skip_yolo: bool = False) -> Tensor:
        h, w = images.shape[-2:]
        x = (images - self.mean) / self.std

        if self.arch == "swinv2_t_fpn":
            x = F.pad(x, (0, -w % 32, 0, -h % 32))
        logits = self.net(x)["out"] if self.arch == "lraspp_mnv3" else self.net(x)
        if self.highpass is not None:
            residual = self.highpass(x)
            if residual.shape != logits.shape:
                residual = _resize(residual, logits.shape[-2:])
            logits = logits + residual
        if self.arch != "lraspp_mnv3":
            logits = _resize(logits, x.shape[-2:])[..., :h, :w]
        if self.forensics is not None and self.forensic_proj is not None:
            features = self._drop_aux(self.forensics(images), self.forensics_dropout_prob)
            logits = logits + _resize(self.forensic_proj(features), (h, w))
        if self.yolo_proj is not None and not skip_yolo:
            logits = logits + _resize(self.yolo_proj(self._anomalies(images)), (h, w))
        if self.recon_proj is not None:
            if self.recon_extractor is None:
                if self.recon_ae_checkpoint is None:
                    raise ValueError("supply recon_ae_checkpoint for the reconstruction branch")
                self.recon_extractor = ReconAEExtractor(self.recon_ae_checkpoint)
            features = self._drop_aux(self.recon_extractor(images), self.aux_dropout_prob)
            logits = logits + _resize(self.recon_proj(features), (h, w))
        return logits

    def _anomalies(self, images: Tensor) -> Tensor:
        extractor = self.yolo_extractor or YoloAnomalyExtractor()
        self.yolo_extractor = extractor

        return self._drop_aux(extractor(images), self.aux_dropout_prob)

    def _drop_aux(self, features: Tensor, prob: float) -> Tensor:
        if self.training and prob:
            keep = torch.rand((len(features), 1, 1, 1), device=features.device)
            features = features * (keep >= prob)

        return features


def save_v3_checkpoint(
    path: Path, model: PatchSegNetV3, extra_meta: dict[str, object] | None = None
) -> None:
    torch.save(
        {
            **(extra_meta or {}),
            "arch": model.arch,
            "use_highpass": model.use_highpass,
            "use_forensics": model.use_forensics,
            "use_yolo_anomaly": model.use_yolo_anomaly,
            "use_recon_ae": model.use_recon_ae,
            "state_dict": model.state_dict(),
        },
        path,
    )


def _build_v3_payload(payload: dict, device: str) -> nn.Module:
    if payload.get("v11"):
        from yolo_patch_forge.defense.detectors.segnet_v11 import build_v11_from_payload

        return build_v11_from_payload(payload, device)
    model = PatchSegNetV3(
        payload.get("arch", "lraspp_mnv3"),
        pretrained_backbone=False,
        use_highpass=payload.get("use_highpass", False),
        use_forensics=payload.get("use_forensics", False),
        use_yolo_anomaly=payload.get("use_yolo_anomaly", False),
        use_recon_ae=payload.get("use_recon_ae", False),
    )
    if payload.get("folded_bn"):
        model = cast(PatchSegNetV3, fold_bn_eval(model))
    model.load_state_dict(payload.get("state_dict", payload))
    return model.to(device).eval()


def load_v3_checkpoint(path: Path, device: str) -> PatchSegNetV3 | PatchSegNet:
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if not payload.get("v11") and payload.get("arch", "lraspp_mnv3") not in get_args(V3SegArch):
        return load_segnet(path, device)
    return cast(PatchSegNetV3, _build_v3_payload(payload, device))


def load_v3_models(paths: Sequence[Path], device: str) -> list[nn.Module]:
    """Load one or more checkpoints, unpacking single-file cascade bundles automatically."""
    loaded: list[nn.Module] = []
    for path in paths:
        payload = torch.load(path, map_location="cpu", weights_only=True)
        if payload.get("bundle") == "cascade" and isinstance(payload.get("models"), list):
            loaded.extend(_build_v3_payload(item, device) for item in payload["models"])
        elif not payload.get("v11") and payload.get("arch", "lraspp_mnv3") not in get_args(
            V3SegArch
        ):
            loaded.append(load_segnet(path, device))
        else:
            loaded.append(_build_v3_payload(payload, device))
    return loaded


class V3InferenceConfig(BaseModel, extra="forbid", allow_inf_nan=False):
    checkpoints: tuple[Path, ...] = ()
    use_recon_ae: bool = False
    recon_ae_checkpoint: Path | None = None
    weights: tuple[float, ...] | None = None
    scales: tuple[PositiveFloat, ...] = Field(default=(1.0,), min_length=1)
    hflip: bool = False
    roi_refine: RoiRefineConfig | None = None
    score_rule: ScoreRule = ScoreRule()
    fusion_mode: Literal["logit", "prob", "soft_or"] = "logit"
    scale_fusion: Literal["mean", "max"] = "mean"
    cascade_gray_zone: tuple[float | None, float | None] | None = None
    cascade_fade_width: float = Field(default=0.0, ge=0.0)
    input_size: int | None = Field(default=None, ge=32)
    mps_fp16: bool = True
    compile_models: bool = False
    collapse_fpn: bool = False

    @model_validator(mode="after")
    def check_weights(self) -> Self:
        zone = self.cascade_gray_zone
        if zone is not None:
            lo, hi = zone
            if lo is None and hi is None:
                raise ValueError("cascade_gray_zone needs at least one bound")
            if lo is not None and hi is not None and lo >= hi:
                raise ValueError("cascade_gray_zone needs lo < hi")
            if len(self.checkpoints) > 2:  # one path may be a 2-model cascade bundle
                raise ValueError("cascade_gray_zone takes two checkpoints or one bundle")
        if self.weights is None:
            return self
        if not self.weights or min(self.weights) < 0 or sum(self.weights) <= 0:
            raise ValueError("ensemble weights must be nonnegative with a positive sum")
        if len(self.checkpoints) > 1 and len(self.weights) != len(self.checkpoints):
            raise ValueError("supply one weight per checkpoint")

        return self


class V3DetectorEngine:
    """Average aligned logits across transforms, then across models."""

    def __init__(
        self,
        config: V3InferenceConfig,
        device: str = "cuda",
        *,
        models: Sequence[nn.Module] | None = None,
    ) -> None:
        self.config = config
        self.device = torch.device(device)
        self.reset_cascade_stats()
        if models is None:
            models = load_v3_models(config.checkpoints, device)
        if config.collapse_fpn:  # lazy: v7_fpn_collapse imports this module
            from yolo_patch_forge.defense.detectors.v7_fpn_collapse import collapse_fpn_eval

            models = [collapse_fpn_eval(m) for m in models]

        weights = config.weights or (1.0,) * len(models)
        if not models or len(weights) != len(models):
            raise ValueError("supply at least one model and a matching number of weights")
        if config.cascade_gray_zone is not None and len(models) != 2:
            raise ValueError("cascade_gray_zone requires exactly two models")

        branches = [m for m in models if isinstance(m, PatchSegNetV3) and m.use_recon_ae]
        if config.use_recon_ae and not branches:
            raise ValueError("use_recon_ae requires a segmenter trained with the AE branch")

        for branch in branches:
            if config.recon_ae_checkpoint is not None:
                if branch.recon_ae_checkpoint != config.recon_ae_checkpoint:
                    branch.recon_extractor = None

                branch.recon_ae_checkpoint = config.recon_ae_checkpoint

            if branch.recon_ae_checkpoint is None and branch.recon_extractor is None:
                raise ValueError("supply recon_ae_checkpoint for the reconstruction branch")

        self.weights = tuple(w / sum(weights) for w in weights)
        cuda = self.device.type == "cuda"
        self.memory_format = torch.channels_last if cuda else torch.contiguous_format
        self.models = []
        for m in models:
            m = m.to(self.device)
            if cuda:
                m = nn.utils.convert_conv2d_weight_memory_format(m, torch.channels_last)
            if self.config.compile_models and cuda:
                m = torch.compile(m, mode="reduce-overhead")
            self.models.append(m.eval())
        share_yolo_extractors(self.models)
        from yolo_patch_forge.defense.detectors.v11_yolo_features import share_v11_yolo_extractors

        share_v11_yolo_extractors(self.models)

    def _autocast(self) -> contextlib.AbstractContextManager:
        if self.device.type == "cuda":
            return torch.autocast("cuda", dtype=torch.bfloat16)
        if self.device.type == "mps" and self.config.mps_fp16:
            return torch.autocast("mps", dtype=torch.float16)
        return contextlib.nullcontext()

    @torch.inference_mode()
    def model_logits(self, model: nn.Module, images: Tensor) -> Tensor:
        images = images.to(self.device, memory_format=self.memory_format)
        h, w = images.shape[-2:]
        total = images.new_zeros((len(images), 1, h, w), dtype=torch.float32)
        best: Tensor | None = None
        flips = (False, True) if self.config.hflip else (False,)
        target = self.config.input_size

        for scale in self.config.scales:
            size = (max(1, round(h * scale)), max(1, round(w * scale)))
            batch = images if size == (h, w) else _resize(images, size)
            resized = target is not None and batch.shape[-2:] != (target, target)
            feed = _resize(batch, (target, target)) if resized else batch

            for flip in flips:
                with self._autocast():
                    output = model(feed.flip(-1) if flip else feed).float()

                if resized:
                    output = _resize(output, batch.shape[-2:])
                if flip:
                    output = output.flip(-1)

                aligned = output if size == (h, w) else _resize(output, (h, w))
                if self.config.scale_fusion == "max":
                    best = aligned if best is None else torch.maximum(best, aligned)
                else:
                    total.add_(aligned)

        coarse = (
            best
            if self.config.scale_fusion == "max" and best is not None
            else total / (len(flips) * len(self.config.scales))
        )
        if self.config.roi_refine is None:
            return coarse

        return refine_logits_roi(self, images, coarse, self.config.roi_refine, model=model)

    @torch.inference_mode()
    def zoom_logits(
        self, crops: Tensor, model: nn.Module | None = None, *, skip_yolo: bool = False
    ) -> Tensor:
        crops = crops.contiguous(memory_format=self.memory_format)
        with self._autocast():
            if model is not None:
                if skip_yolo and (
                    isinstance(model, PatchSegNetV3) or hasattr(model, "use_v11_yolo")
                ):
                    return model(crops, skip_yolo=True).float()
                return model(crops).float()
            if not skip_yolo:
                return self.combine_logits(m(crops).float() for m in self.models)
            outputs = [
                m(crops, skip_yolo=True).float()
                if (isinstance(m, PatchSegNetV3) or hasattr(m, "use_v11_yolo"))
                else m(crops).float()
                for m in self.models
            ]
            return self.combine_logits(outputs)

    def reset_cascade_stats(self) -> None:
        self.cascade_total_frames = 0
        self.cascade_secondary_calls = 0

    @torch.inference_mode()
    def combine_logits(self, maps: Iterable[Tensor]) -> Tensor:
        outputs = list(maps)
        if len(outputs) == 1:
            return outputs[0]

        return _fuse_logits(outputs, self.weights, self.config.fusion_mode)

    @torch.inference_mode()
    def _predict_logits(self, images: Tensor) -> Tensor:
        zone = self.config.cascade_gray_zone
        if zone is None or len(self.models) != 2:
            return self.combine_logits(self.model_logits(m, images) for m in self.models)

        logits0 = self.model_logits(self.models[0], images)
        scores0 = score_logits(logits0, self.config.score_rule)
        lo, hi = zone
        mask = torch.ones_like(scores0, dtype=torch.bool)
        if lo is not None:
            mask = mask & (scores0 >= lo)
        if hi is not None:
            mask = mask & (scores0 < hi)
        self.cascade_total_frames += int(images.shape[0])
        self.cascade_secondary_calls += int(mask.sum().item())
        if not mask.any():
            return logits0
        logits1 = self.model_logits(self.models[1], images[mask.to(images.device)])
        fused = self.combine_logits((logits0[mask], logits1))
        out = logits0.clone()
        out[mask] = apply_cascade_fade(
            logits0[mask], fused, scores0[mask], hi, self.config.cascade_fade_width
        )
        return out

    @torch.inference_mode()
    def __call__(self, images: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        logits = self._predict_logits(images)

        return logits.sigmoid(), logits, score_logits(logits, self.config.score_rule)
