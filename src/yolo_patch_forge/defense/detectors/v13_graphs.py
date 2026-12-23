"""Static-shape CUDA Graph runners for YOLO11n, SafeForensics, and PatchSegNetV11."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor, nn

from yolo_patch_forge.defense.detectors.v11_yolo_features import V11YoloExtractor, V11YoloRaw


@dataclass
class _YoloGraphSlot:
    graph: torch.cuda.CUDAGraph
    static_in: Tensor
    out: V11YoloRaw


@dataclass
class _ForensicGraphSlot:
    graph: torch.cuda.CUDAGraph
    static_in: Tensor
    out: Tensor


@dataclass
class _SegGraphSlot:
    graph: torch.cuda.CUDAGraph
    static_img: Tensor
    static_p3: Tensor | None
    static_p4: Tensor | None
    static_p5: Tensor | None
    static_stats: Tensor | None
    static_for: Tensor | None
    out: Tensor


def _capture(fn, device: torch.device):
    stream = torch.cuda.Stream(device=device)
    stream.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.stream(stream), torch.inference_mode():
        for _ in range(3):
            fn()
    torch.cuda.current_stream(device).wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph), torch.inference_mode():
        out = fn()
    return graph, out


class CudaGraphBank:
    """Caches static-shape CUDA graphs for B=1 inference without cross-scale buffer aliasing."""

    def __init__(self, device: torch.device, max_slots_per_kind: int = 4) -> None:
        self.device = device
        self.max_slots = max_slots_per_kind
        self._yolo: dict[tuple[int, int, int, int, torch.dtype], _YoloGraphSlot] = {}
        self._forensic: dict[tuple[int, int, int, int, torch.dtype], _ForensicGraphSlot] = {}
        self._seg: dict[tuple[int, int, int, int, torch.dtype, bool, bool], _SegGraphSlot] = {}
        self._roi: dict[tuple[int, int, int, int, torch.dtype, bool], _ForensicGraphSlot] = {}

    def run_yolo(self, extractor: V11YoloExtractor, feed: Tensor) -> V11YoloRaw:
        if feed.shape[0] != 1 or not feed.is_cuda or torch.is_grad_enabled():
            return extractor(feed, use_cache=False)
        key = (id(extractor), feed.shape[0], feed.shape[2], feed.shape[3], feed.dtype)
        slot = self._yolo.get(key)
        if slot is None:
            if len(self._yolo) >= self.max_slots:
                return extractor(feed, use_cache=False)
            # Warm once outside capture so lazy .to(device) finishes before graph capture
            extractor(feed, use_cache=False)
            static_in = feed.detach().clone()
            graph, out = _capture(lambda: extractor(static_in, use_cache=False), self.device)
            slot = _YoloGraphSlot(graph=graph, static_in=static_in, out=out)
            self._yolo[key] = slot
        slot.static_in.copy_(feed)
        slot.graph.replay()
        return slot.out

    def run_forensic(self, extractor: nn.Module, feed: Tensor) -> Tensor:
        if feed.shape[0] != 1 or not feed.is_cuda or torch.is_grad_enabled():
            return extractor(feed)
        key = (id(extractor), feed.shape[0], feed.shape[2], feed.shape[3], feed.dtype)
        slot = self._forensic.get(key)
        if slot is None:
            if len(self._forensic) >= self.max_slots:
                return extractor(feed)
            extractor(feed)
            static_in = feed.detach().clone()
            graph, out = _capture(lambda: extractor(static_in), self.device)
            slot = _ForensicGraphSlot(graph=graph, static_in=static_in, out=out)
            self._forensic[key] = slot
        slot.static_in.copy_(feed)
        slot.graph.replay()
        return slot.out

    def run_seg(
        self,
        model: nn.Module,
        model_feed: Tensor,
        *,
        yolo_raw: V11YoloRaw | None,
        forensic_raw: Tensor | None,
    ) -> Tensor:
        if model_feed.shape[0] != 1 or not model_feed.is_cuda or torch.is_grad_enabled():
            if yolo_raw is not None or forensic_raw is not None:
                return model(model_feed, yolo_raw=yolo_raw, forensic_raw=forensic_raw).float()
            return model(model_feed).float()

        key = (
            id(model),
            model_feed.shape[0],
            model_feed.shape[2],
            model_feed.shape[3],
            model_feed.dtype,
            yolo_raw is not None,
            forensic_raw is not None,
        )
        slot = self._seg.get(key)
        if slot is None:
            if len(self._seg) >= self.max_slots * 2:
                if yolo_raw is not None or forensic_raw is not None:
                    return model(model_feed, yolo_raw=yolo_raw, forensic_raw=forensic_raw).float()
                return model(model_feed).float()

            # Eager warm so lazy SwinV2 shift-mask caches populate BEFORE capture
            if yolo_raw is not None or forensic_raw is not None:
                model(model_feed, yolo_raw=yolo_raw, forensic_raw=forensic_raw)
            else:
                model(model_feed)

            s_img = model_feed.detach().clone()
            s_p3 = yolo_raw.p3.detach().clone() if yolo_raw is not None else None
            s_p4 = yolo_raw.p4.detach().clone() if yolo_raw is not None else None
            s_p5 = yolo_raw.p5.detach().clone() if yolo_raw is not None else None
            s_st = yolo_raw.stats.detach().clone() if yolo_raw is not None else None
            s_for = forensic_raw.detach().clone() if forensic_raw is not None else None
            s_yraw = (
                V11YoloRaw(p3=s_p3, p4=s_p4, p5=s_p5, stats=s_st)
                if s_p3 is not None and s_p4 is not None and s_p5 is not None and s_st is not None
                else None
            )

            def _call() -> Tensor:
                if s_yraw is not None or s_for is not None:
                    return model(s_img, yolo_raw=s_yraw, forensic_raw=s_for).float()
                return model(s_img).float()

            graph, out = _capture(_call, self.device)
            slot = _SegGraphSlot(
                graph=graph,
                static_img=s_img,
                static_p3=s_p3,
                static_p4=s_p4,
                static_p5=s_p5,
                static_stats=s_st,
                static_for=s_for,
                out=out,
            )
            self._seg[key] = slot

        slot.static_img.copy_(model_feed)
        if yolo_raw is not None and slot.static_p3 is not None:
            assert (
                slot.static_p4 is not None
                and slot.static_p5 is not None
                and slot.static_stats is not None
            )
            slot.static_p3.copy_(yolo_raw.p3)
            slot.static_p4.copy_(yolo_raw.p4)
            slot.static_p5.copy_(yolo_raw.p5)
            slot.static_stats.copy_(yolo_raw.stats)
        if forensic_raw is not None and slot.static_for is not None:
            slot.static_for.copy_(forensic_raw)
        slot.graph.replay()
        return slot.out.clone()

    def run_roi(self, model: nn.Module, crops: Tensor, *, skip_yolo: bool = True) -> Tensor:
        use_skip = skip_yolo and (hasattr(model, "use_v11_yolo") or hasattr(model, "yolo_proj"))
        if crops.shape[0] > 2 or not crops.is_cuda or torch.is_grad_enabled():
            return (model(crops, skip_yolo=True) if use_skip else model(crops)).float()
        key = (id(model), crops.shape[0], crops.shape[2], crops.shape[3], crops.dtype, use_skip)
        slot = self._roi.get(key)
        if slot is None:
            if len(self._roi) >= self.max_slots * 2:
                return (model(crops, skip_yolo=True) if use_skip else model(crops)).float()
            # Warm outside capture (populates lazy SwinV2 shift-mask caches)
            _ = model(crops, skip_yolo=True) if use_skip else model(crops)
            static_in = crops.detach().clone()

            def _run() -> Tensor:
                out_t = model(static_in, skip_yolo=True) if use_skip else model(static_in)
                return out_t.float()

            graph, out = _capture(_run, self.device)
            slot = _ForensicGraphSlot(graph=graph, static_in=static_in, out=out)
            self._roi[key] = slot
        slot.static_in.copy_(crops)
        slot.graph.replay()
        return slot.out.clone()
