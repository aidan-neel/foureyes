"""Image-local auxiliary evidence for v3 segmentation."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import Tensor, nn

YOLO_WEIGHTS = Path("weights/yolo11n.pt")


def _mean(x: Tensor, width: int) -> Tensor:
    return F.avg_pool2d(x, width, stride=1, padding=width // 2, count_include_pad=False)


def _standardize(x: Tensor, mean: Tensor, square_mean: Tensor, floor: float) -> Tensor:
    variance = (square_mean - mean.square()).clamp_min(0)

    return ((x - mean) * torch.rsqrt(variance + floor**2)).clamp(-3, 3)


def pool_peaks(logits: Tensor, sizes: Sequence[int]) -> Tensor:
    peaks = []

    for size in sizes:
        width = min(size, *logits.shape[-2:])
        rows = F.avg_pool2d(logits, (1, width), stride=1)
        pooled = F.avg_pool2d(rows, (width, 1), stride=1)
        peaks.append(pooled.flatten(1).amax(1))

    return torch.stack(peaks, dim=1)


def differentiable_image_logit(logits: Tensor, sizes: Sequence[int] = (8, 16)) -> Tensor:
    return pool_peaks(logits.float(), sizes).amax(1)


class ForensicDiscrepancyBranch(nn.Module):
    channels = 7
    filters: Tensor
    coarse: Tensor

    def __init__(self) -> None:
        super().__init__()
        srm = (
            torch.tensor(
                [
                    [-1, 2, -2, 2, -1],
                    [2, -6, 8, -6, 2],
                    [-2, 8, -12, 8, -2],
                    [2, -6, 8, -6, 2],
                    [-1, 2, -2, 2, -1],
                ]
            )
            / 12
        )
        cross = torch.tensor([[-1, 2, -1], [2, -4, 2], [-1, 2, -1]]) / 4
        horizontal = torch.tensor([[0, 0, 0], [1, -2, 1], [0, 0, 0]]) / 2
        laplace = torch.tensor([[0, 1, 0], [1, -4, 1], [0, 1, 0]]) / 4
        sobel = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]]) / 4
        small = torch.stack([cross, horizontal, laplace, sobel, sobel.T])[:, None]
        filters = torch.cat([srm[None, None], F.pad(small, (1, 1, 1, 1))])

        self.register_buffer("filters", filters, persistent=False)
        self.register_buffer("coarse", small[-2:].clone(), persistent=False)

    def forward(self, images: Tensor) -> Tensor:
        with torch.autocast(images.device.type, enabled=False):
            return self._statistics(images.float())

    def _statistics(self, images: Tensor) -> Tensor:
        h, w = images.shape[-2:]
        if h % 4 or w % 4:
            images = F.pad(images, (0, -w % 4, 0, -h % 4), mode="replicate")

        red, green, blue = images.chunk(3, dim=1)
        chroma = torch.cat([red - green, (red + green) * 0.5 - blue], dim=1)
        moments = F.avg_pool2d(torch.cat([chroma, chroma.square()], dim=1), 2)
        gray = images.mean(1, keepdim=True)
        low = F.avg_pool2d(gray, 2)
        fine = F.conv2d(F.pad(gray, (2,) * 4, mode="replicate"), self.filters, stride=2)
        coarse = F.conv2d(F.pad(low, (1,) * 4, mode="replicate"), self.coarse)
        gradients = torch.cat([fine[:, 4:], coarse], dim=1)
        energy = gradients.unflatten(1, (2, 2)).square().sum(2)
        magnitude = (energy + 1e-8).sqrt()
        signals = torch.cat([fine[:, :4].square(), magnitude, energy[:, 1:], moments], dim=1)

        local = F.avg_pool2d(signals, 4, stride=2, padding=1, count_include_pad=False)
        residual, high, edges, low, mean, squares = local.split([3, 1, 2, 1, 2, 2], dim=1)
        variance = (squares - mean.square()).sum(1, keepdim=True).clamp_min(0)
        ratio = high / (low + 1e-4)
        stats = torch.cat([residual, edges, variance, ratio], dim=1)

        # Eleven overlapping 8px windows at stride four span 48px.
        neighborhood = _mean(torch.cat([stats, stats.square()], dim=1), 11)
        center, second = neighborhood.chunk(2, dim=1)

        return _standardize(stats, center, second, 1e-4)


class _ClassHead(nn.Module):
    """Skip box regression and decoding while retaining the detector's feature routing."""

    def __init__(self, head: nn.Module) -> None:
        super().__init__()
        self.f = head.f
        self.i = head.i
        if not isinstance(head.cv3, nn.ModuleList) or len(head.cv3) != 3:
            raise ValueError("use YOLO11n weights with three class prediction scales")

        self.classifiers = head.cv3

    def forward(self, features: list[Tensor]) -> tuple[list[Tensor], list[Tensor]]:
        scores = [layer(x) for layer, x in zip(self.classifiers, features, strict=True)]

        return features[:2], scores


def _load_detector(path: Path) -> nn.Module:
    if not path.is_file():
        raise FileNotFoundError(f"place local YOLO11n weights at {path} to enable anomaly maps")

    from ultralytics import YOLO
    from ultralytics.nn.tasks import DetectionModel

    detector = YOLO(str(path)).model
    if not isinstance(detector, DetectionModel) or not isinstance(detector.model, nn.Sequential):
        raise ValueError(f"use a YOLO11n detection checkpoint at {path}")

    detector.fuse(verbose=False)
    detector.model[-1] = _ClassHead(detector.model[-1])

    return detector


def _feature_maps(feature: Tensor) -> Tensor:
    magnitude = feature.float().abs()
    norm = torch.linalg.vector_norm(magnitude, dim=1, keepdim=True)
    contrast = _mean(norm, 3) - _mean(norm, 9)
    peakedness = magnitude.amax(1, keepdim=True) / magnitude.mean(1, keepdim=True).clamp_min(1e-6)

    return torch.cat([norm, contrast, peakedness], dim=1)


def _class_maps(logits: Tensor) -> Tensor:
    probabilities = logits.float().sigmoid()
    first, second = probabilities.topk(2, dim=1).values.chunk(2, dim=1)
    distribution = probabilities / probabilities.sum(1, keepdim=True).clamp_min(1e-12)
    entropy = -(distribution * distribution.clamp_min(1e-12).log()).sum(1, keepdim=True)
    density = _mean((probabilities > 0.10).float().sum(1, keepdim=True), 3)

    return torch.cat([first, first - second, entropy, density], dim=1)


@dataclass
class _Replay:
    graph: torch.cuda.CUDAGraph
    images: Tensor
    output: Tensor


class YoloAnomalyExtractor:
    """Frozen external detector, deliberately outside the trainable module tree."""

    channels = 18

    def __init__(
        self, weights_path: Path = YOLO_WEIGHTS, *, detector: nn.Module | None = None
    ) -> None:
        net = detector if detector is not None else _load_detector(weights_path)
        self.weights_path = weights_path
        self.detector = net.eval().requires_grad_(False)
        self.device: torch.device | None = None
        self._graphs: dict[torch.Size, _Replay] = {}

    @torch.no_grad()
    def __call__(self, images: Tensor) -> Tensor:
        if self.device != images.device:
            self.detector = self.detector.to(images.device)
            if images.is_cuda:
                nn.utils.convert_conv2d_weight_memory_format(self.detector, torch.channels_last)
            self.device = images.device
            self._graphs.clear()

        replay = (
            images.is_cuda
            and torch.is_inference_mode_enabled()
            and torch.is_autocast_enabled("cuda")
            and torch.get_autocast_dtype("cuda") == torch.bfloat16
            and images.dtype == torch.float32
            and not torch.cuda.is_current_stream_capturing()
        )
        if not replay:
            return self._extract(images)

        # Bound graph memory when input sizes vary during TTA.
        state = self._graphs.get(images.shape)
        if state is None:
            if len(self._graphs) >= 4:
                return self._extract(images)

            state = self._capture(images)
            self._graphs[images.shape] = state

        state.images.copy_(images)
        state.graph.replay()

        return state.output.clone()

    def _capture(self, images: Tensor) -> _Replay:
        stream = torch.cuda.Stream(device=images.device)
        stream.wait_stream(torch.cuda.current_stream(images.device))
        graph = torch.cuda.CUDAGraph()

        with (
            torch.cuda.stream(stream),
            torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False),
        ):
            batch = images.clone()
            for _ in range(3):
                self._extract(batch)

            with torch.cuda.graph(graph, stream=stream):
                output = self._extract(batch)

        torch.cuda.current_stream(images.device).wait_stream(stream)

        return _Replay(graph, batch, output)

    def _extract(self, images: Tensor) -> Tensor:
        h, w = images.shape[-2:]
        if h % 32 or w % 32:
            images = F.pad(images, (0, -w % 32, 0, -h % 32), mode="replicate")

        features, scores = self.detector(images)
        maps = [_feature_maps(x) for x in features] + [_class_maps(x) for x in scores]
        size = features[0].shape[-2:]
        aligned = torch.cat(
            [F.interpolate(x, size=size, mode="bilinear", align_corners=False) for x in maps],
            dim=1,
        )
        aligned = aligned[..., : (h + 7) // 8, : (w + 7) // 8]
        variance, mean = torch.var_mean(aligned, dim=(-2, -1), correction=0, keepdim=True)

        return ((aligned - mean) * torch.rsqrt(variance + 1e-10)).clamp(-3, 3)


def share_yolo_extractors(models: Sequence[object]) -> None:
    """Share one frozen YOLO extractor across models using the same weights path."""
    owners = [
        model
        for model in models
        if getattr(model, "use_yolo_anomaly", False) and hasattr(model, "yolo_extractor")
    ]
    if len(owners) < 2:
        return

    shared: dict[Path, YoloAnomalyExtractor] = {}
    for model in owners:
        current = model.yolo_extractor  # type: ignore[attr-defined]
        path = current.weights_path if current is not None else YOLO_WEIGHTS
        if path not in shared:
            shared[path] = current if current is not None else YoloAnomalyExtractor(path)
        model.yolo_extractor = shared[path]  # type: ignore[attr-defined]


class GatedProjection(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.gamma = nn.Parameter(torch.zeros(()))
        self.proj = nn.Sequential(
            nn.Conv2d(channels, 16, 3, padding=1, bias=False),
            nn.GELU(),
            nn.Conv2d(16, 1, 1, bias=False),
        )

    def forward(self, features: Tensor) -> Tensor:
        return self.gamma * self.proj(features)
