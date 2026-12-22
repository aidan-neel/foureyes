"""Shared frozen YOLO11n P3/P4/P5 neck feature + local anomaly stat extractor for Defense v11.

Key upgrades over v3's `YoloAnomalyExtractor`:
- Keeps all three neck feature maps (P3: 64ch@s8, P4: 128ch@s16, P5: 256ch@s32).
- Computes 8 locally-normalized, scale-consistent stats per scale (24ch total) in pure FP32 with
  safe floors (1e-4), removing v3's destructive frame-global `var_mean` over letterbox bars.
- Caches extraction across cascade models sharing the same input tensor so YOLO11n runs once.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import Tensor, nn

YOLO_WEIGHTS = Path("weights/yolo11n.pt")
_LOG_80 = math.log(80.0)


def _local_mean(x: Tensor, width: int) -> Tensor:
    return F.avg_pool2d(x, width, stride=1, padding=width // 2, count_include_pad=False)


class _V11YoloNeckAndClsHead(nn.Module):
    """Returns all 3 neck features (P3/P4/P5) and all 3 raw class-logit maps (no box decode)."""

    def __init__(self, head: nn.Module) -> None:
        super().__init__()
        self.f = head.f
        self.i = head.i
        if not isinstance(head.cv3, nn.ModuleList) or len(head.cv3) != 3:
            raise ValueError("expected YOLO11n Detect head with 3 classification scales")
        self.classifiers = head.cv3

    def forward(self, features: list[Tensor]) -> tuple[list[Tensor], list[Tensor]]:
        scores = [layer(x) for layer, x in zip(self.classifiers, features, strict=True)]
        return list(features), scores


def _load_v11_yolo_detector(path: Path) -> nn.Module:
    if not path.is_file():
        raise FileNotFoundError(f"YOLO11n weights not found at {path}")
    from ultralytics import YOLO
    from ultralytics.nn.tasks import DetectionModel

    detector = YOLO(str(path)).model
    if not isinstance(detector, DetectionModel) or not isinstance(detector.model, nn.Sequential):
        raise ValueError(f"expected YOLO11n DetectionModel at {path}")
    detector.fuse(verbose=False)
    detector.model[-1] = _V11YoloNeckAndClsHead(detector.model[-1])
    return detector


def _scale_feature_stats(feat: Tensor) -> Tensor:
    """3 locally-normalized, FP32-safe feature stats per scale (no global frame z-score)."""
    f = feat.float()
    abs_f = f.abs()
    norm = torch.sqrt((f * f).sum(dim=1, keepdim=True) + 1e-4)
    log_norm = torch.log1p(norm)
    local_contrast = (_local_mean(log_norm, 3) - _local_mean(log_norm, 11)).clamp(-4.0, 4.0)
    peak_ratio = abs_f.amax(dim=1, keepdim=True) / (abs_f.mean(dim=1, keepdim=True) + 1e-4)
    peakedness = torch.log1p(peak_ratio).clamp(0.0, 6.0)
    return torch.cat([log_norm.clamp(0.0, 8.0), local_contrast, peakedness], dim=1)


def _scale_class_stats(logits: Tensor) -> Tensor:
    """5 locally-normalized, FP32-safe class-head stats per scale."""
    lg = logits.float()
    probs = lg.sigmoid()
    top2 = probs.topk(2, dim=1).values
    max_p = top2[:, 0:1]
    margin = (top2[:, 0:1] - top2[:, 1:2]).clamp(0.0, 1.0)
    total = probs.sum(dim=1, keepdim=True).clamp_min(1e-4)
    dist = probs / total
    entropy = -(dist * dist.clamp_min(1e-6).log()).sum(dim=1, keepdim=True) / _LOG_80
    # Smooth density around p=0.10 (logit ~ -2.2), normalized to ~[0, 3]
    soft_hits = torch.sigmoid((lg + 2.2) * 2.0).sum(dim=1, keepdim=True)
    soft_density = torch.log1p(_local_mean(soft_hits, 3)).clamp(0.0, 4.0)
    local_conf_contrast = (_local_mean(max_p, 3) - _local_mean(max_p, 11)).clamp(-1.0, 1.0)
    return torch.cat(
        [max_p, margin, entropy.clamp(0.0, 1.5), soft_density, local_conf_contrast], dim=1
    )


@dataclass(frozen=True)
class V11YoloRaw:
    """Detached frozen YOLO11n outputs aligned to the input image's unpadded stride-8 grid."""

    p3: Tensor  # (B, 64, H/8, W/8)
    p4: Tensor  # (B, 128, H/16, W/16)
    p5: Tensor  # (B, 256, H/32, W/32)
    stats: Tensor  # (B, 24, H/8, W/8)


class V11YoloExtractor:
    """Frozen external YOLO11n feature + stat extractor shared across cascade models."""

    p3_channels = 64
    p4_channels = 128
    p5_channels = 256
    stat_channels = 24

    def __init__(
        self, weights_path: Path = YOLO_WEIGHTS, *, detector: nn.Module | None = None
    ) -> None:
        net = detector if detector is not None else _load_v11_yolo_detector(weights_path)
        self.weights_path = Path(weights_path)
        self.detector = net.eval().requires_grad_(False)
        self.device: torch.device | None = None
        self._last_in: Tensor | None = None
        self._last_out: V11YoloRaw | None = None

    def clear_cache(self) -> None:
        self._last_in = None
        self._last_out = None

    @torch.no_grad()
    def __call__(self, images: Tensor) -> V11YoloRaw:
        can_cache = not torch.is_grad_enabled()
        if (
            can_cache
            and self._last_in is not None
            and self._last_out is not None
            and self._last_in.shape == images.shape
            and self._last_in.device == images.device
            and self._last_in.dtype == images.dtype
            and bool(torch.equal(self._last_in, images))
        ):
            return self._last_out

        if self.device != images.device:
            self.detector = self.detector.to(images.device)
            if images.is_cuda:
                nn.utils.convert_conv2d_weight_memory_format(self.detector, torch.channels_last)
            self.device = images.device

        h, w = images.shape[-2:]
        inp = images.float() if images.dtype != torch.float32 else images
        if h % 32 or w % 32:
            inp = F.pad(inp, (0, -w % 32, 0, -h % 32), mode="replicate")

        features, scores = self.detector(inp)
        p3, p4, p5 = features[0], features[1], features[2]
        h8, w8 = (h + 7) // 8, (w + 7) // 8
        with torch.autocast(images.device.type, enabled=False):
            stat_maps = []
            for f, s in zip((p3, p4, p5), scores, strict=True):
                combined = torch.cat([_scale_feature_stats(f), _scale_class_stats(s)], dim=1)
                if combined.shape[-2:] != (h8, w8):
                    combined = F.interpolate(
                        combined, size=(h8, w8), mode="bilinear", align_corners=False
                    )
                stat_maps.append(combined)
            stats = torch.cat(stat_maps, dim=1)
            # Light per-channel standardization via bounded tanh scaling (no global spatial z-score)
            p3_c = p3.float()[..., :h8, :w8]
            p4_c = p4.float()[..., : (h + 15) // 16, : (w + 15) // 16]
            p5_c = p5.float()[..., : (h + 31) // 32, : (w + 31) // 32]

        out = V11YoloRaw(p3=p3_c, p4=p4_c, p5=p5_c, stats=stats)
        if can_cache:
            self._last_in = images.detach().clone()
            self._last_out = out
        return out


def share_v11_yolo_extractors(models: Sequence[object]) -> None:
    """Share one frozen V11YoloExtractor across cascade models (zero duplicate YOLO pass)."""
    owners = [
        m for m in models if getattr(m, "use_v11_yolo", False) and hasattr(m, "v11_yolo_extractor")
    ]
    if len(owners) < 2:
        return
    shared: dict[Path, V11YoloExtractor] = {}
    for model in owners:
        current = model.v11_yolo_extractor  # type: ignore[attr-defined]
        path = current.weights_path if current is not None else YOLO_WEIGHTS
        if path not in shared:
            shared[path] = current if current is not None else V11YoloExtractor(path)
        model.v11_yolo_extractor = shared[path]  # type: ignore[attr-defined]
