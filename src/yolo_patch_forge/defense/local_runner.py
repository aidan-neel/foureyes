"""Standalone local inference engine, pure-NumPy mitigation, and benchmarking for Foureyes."""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn

from yolo_patch_forge.defense.detectors.segnet_v3 import (
    PatchSegNetV3,
    V3DetectorEngine,
    V3InferenceConfig,
    load_v3_checkpoint,
    load_v3_models,
)
from yolo_patch_forge.defense.detectors.v3_roi_refine import RoiRefineConfig
from yolo_patch_forge.defense.detectors.v3_scoring import ScoreRule, score_logits
from yolo_patch_forge.defense.detectors.v6_haiku import FusedHaikuGuard, fold_bn_eval
from yolo_patch_forge.defense.local_catalog import (  # noqa: F401
    DEFAULT_CACHE_DIR,
    DEFAULT_FORGE_URL,
    MODEL_ALIASES,
    MODEL_SPECS,
    CheckpointAsset,
    LocalModelSpec,
    resolve_checkpoints,
    resolve_model_spec,
)
from yolo_patch_forge.defense.v3_letterbox import MODEL_INPUT, PAD_GRAY, Rect, letterbox_rgb
from yolo_patch_forge.defense.v6_temporal import TemporalPatchTracker
from yolo_patch_forge.defense.v10_stabilizer import V10Stabilizer

LocalFill = Literal["gray", "svd80"]
LocalGate = Literal["recall", "strict"]


def pick_device(requested: str = "auto") -> str:
    req = requested.strip().lower()
    if req != "auto":
        return req
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def sync_device(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


@dataclass
class FramePrediction:
    prob_canvas: np.ndarray
    score: float
    model_ms: float
    flagged: bool
    raw_flagged: bool
    track_state: str
    masked_pixels: int
    total_pixels: int
    alert_confirmed: bool = False
    stabilizer_ms: float = 0.0


class _HaikuFastGraph:
    """Folded FP16 Haiku runner with CUDA Graph capture on CUDA and pure FP16 on MPS."""

    def __init__(
        self, model: PatchSegNetV3, device: torch.device, *, input_size: int, use_cuda_graph: bool
    ) -> None:
        self.device = device
        self.input_size = input_size
        self.use_fp16 = device.type in {"cuda", "mps"}
        folded = fold_bn_eval(model)
        assert isinstance(folded, PatchSegNetV3)
        self.model: nn.Module = folded.to(device).eval()
        if self.use_fp16:
            self.model = self.model.half()
        self.memory_format = (
            torch.channels_last if device.type == "cuda" else torch.contiguous_format
        )
        if device.type == "cuda":
            self.model = nn.utils.convert_conv2d_weight_memory_format(
                self.model, torch.channels_last
            )
        self.score_rule = ScoreRule(kind="pool12")
        self._graph: torch.cuda.CUDAGraph | None = None
        self._static_in: Tensor | None = None
        self._static_probs: Tensor | None = None
        self._static_score: Tensor | None = None
        if use_cuda_graph and device.type == "cuda":
            self._capture_cuda_graph()

    def _forward_core(self, tensor_512: Tensor) -> tuple[Tensor, Tensor]:
        logits = self.model(tensor_512)
        logits_640 = F.interpolate(
            logits.float(), size=(MODEL_INPUT, MODEL_INPUT), mode="bilinear", align_corners=False
        )
        score = score_logits(logits_640, self.score_rule)[0]
        return logits_640.sigmoid(), score

    def _capture_cuda_graph(self) -> None:
        dtype = torch.float16 if self.use_fp16 else torch.float32
        static_in = torch.zeros(
            (1, 3, self.input_size, self.input_size), device=self.device, dtype=dtype
        ).contiguous(memory_format=self.memory_format)
        stream = torch.cuda.Stream(device=self.device)
        stream.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(stream), torch.inference_mode():
            for _ in range(3):
                self._forward_core(static_in)
        torch.cuda.current_stream(self.device).wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph), torch.inference_mode():
            probs, score = self._forward_core(static_in)
        self._graph = graph
        self._static_in = static_in
        self._static_probs = probs
        self._static_score = score

    @torch.inference_mode()
    def forward_512(self, tensor_512: Tensor) -> tuple[Tensor, Tensor]:
        if self._graph is not None and self._static_in is not None:
            self._static_in.copy_(tensor_512)
            self._graph.replay()
            assert self._static_probs is not None and self._static_score is not None
            return self._static_probs, self._static_score
        return self._forward_core(tensor_512)


class LocalPatchDetector:
    """Zero-server local detector engine optimized for Apple Silicon MPS and NVIDIA CUDA."""

    def __init__(
        self,
        spec: LocalModelSpec,
        checkpoints: tuple[Path, ...],
        *,
        device: str = "auto",
        compile_models: bool = False,
        cuda_graph: bool = True,
        disable_roi: bool = False,
        fp32: bool = False,
    ) -> None:
        self.spec = spec
        self.checkpoints = checkpoints
        self.device = torch.device(pick_device(device))
        self.backend_label = self.device.type.upper()
        self._haiku: _HaikuFastGraph | None = None
        self._engine: V3DetectorEngine | None = None

        if spec.is_haiku and not fp32:
            model = load_v3_checkpoint(checkpoints[0], str(self.device))
            assert isinstance(model, PatchSegNetV3)
            use_graph = cuda_graph and self.device.type == "cuda"
            self._haiku = _HaikuFastGraph(
                model,
                self.device,
                input_size=spec.input_size or 512,
                use_cuda_graph=use_graph,
            )
            if use_graph:
                self.backend_label = "CUDA Graph FP16"
            elif self.device.type == "mps":
                self.backend_label = "MPS FP16"
            elif self.device.type == "cuda":
                self.backend_label = "CUDA FP16"
            return

        roi_cfg = (
            RoiRefineConfig(
                trigger_prob=0.06,
                max_rois=2,
                crop_size=160,
                roi_input_size=320,
                blend_alpha=spec.roi_alpha,
                window_kind="flat_top",
                skip_yolo_on_roi=True,
                skip_above_logit=4.0,
            )
            if spec.use_roi and not disable_roi
            else None
        )
        loaded_models = load_v3_models(checkpoints, str(self.device))
        cfg = V3InferenceConfig(
            checkpoints=(),
            weights=spec.weights or (1.0 / len(loaded_models),) * len(loaded_models),
            scales=spec.scales,
            hflip=False,
            roi_refine=roi_cfg,
            score_rule=ScoreRule(kind="pool12"),
            fusion_mode=spec.fusion_mode,
            scale_fusion=spec.scale_fusion,
            cascade_gray_zone=spec.cascade_gray_zone,
            cascade_fade_width=spec.cascade_fade_width,
            input_size=spec.input_size,
            mps_fp16=not fp32,
            compile_models=compile_models and self.device.type == "cuda",
            collapse_fpn=spec.collapse_fpn,
        )
        self._engine = V3DetectorEngine(cfg, str(self.device), models=loaded_models)
        if self.device.type == "cuda":
            self.backend_label = "CUDA Compile BF16" if compile_models else "CUDA BF16"
        elif self.device.type == "mps":
            self.backend_label = "MPS FP32" if fp32 else "MPS FP16"

    def threshold(self, gate: LocalGate) -> float:
        return self.spec.thr_at_5 if gate == "recall" else self.spec.thr_at_1

    def _prepare_haiku_input(self, canvas_640: np.ndarray) -> Tensor:
        assert self._haiku is not None
        size = self._haiku.input_size
        resized = (
            cv2.resize(canvas_640, (size, size), interpolation=cv2.INTER_AREA)
            if canvas_640.shape[:2] != (size, size)
            else canvas_640
        )
        tensor = torch.from_numpy(resized).permute(2, 0, 1).unsqueeze(0)
        dtype = torch.float16 if self._haiku.use_fp16 else torch.float32
        tensor = tensor.to(self.device, dtype=dtype, non_blocking=self.device.type == "cuda")
        tensor.div_(255.0)
        return tensor.contiguous(memory_format=self._haiku.memory_format)

    @torch.inference_mode()
    def warmup(self, iters: int = 2) -> None:
        if iters <= 0:
            return
        if self._haiku is not None:
            size = self._haiku.input_size
            dtype = torch.float16 if self._haiku.use_fp16 else torch.float32
            sample = torch.zeros((1, 3, size, size), device=self.device, dtype=dtype).contiguous(
                memory_format=self._haiku.memory_format
            )
            for _ in range(iters):
                self._haiku.forward_512(sample)
        else:
            assert self._engine is not None
            sample = torch.zeros((1, 3, MODEL_INPUT, MODEL_INPUT), device=self.device)
            for _ in range(iters):
                self._engine(sample)
        sync_device(self.device)

    @torch.inference_mode()
    def predict_canvas(self, canvas_640: np.ndarray) -> tuple[np.ndarray, float, float]:
        t0 = time.perf_counter()
        if self._haiku is not None:
            inp = self._prepare_haiku_input(canvas_640)
            probs, score_t = self._haiku.forward_512(inp)
            sync_device(self.device)
            model_ms = (time.perf_counter() - t0) * 1000.0
            prob = probs[0, 0].to("cpu", torch.float32).numpy()
            return prob, float(score_t.item()), model_ms

        assert self._engine is not None
        tensor = torch.from_numpy(canvas_640).permute(2, 0, 1).float().div(255.0).unsqueeze(0)
        probs, _, scores = self._engine(tensor)
        sync_device(self.device)
        model_ms = (time.perf_counter() - t0) * 1000.0
        prob = probs[0, 0].detach().to("cpu", torch.float32).numpy()
        if prob.shape != (MODEL_INPUT, MODEL_INPUT):
            prob = cv2.resize(prob, (MODEL_INPUT, MODEL_INPUT))
        return prob, float(scores.reshape(-1)[0].item()), model_ms

    @torch.inference_mode()
    def benchmark(self, *, warmup: int = 20, iters: int = 100) -> dict[str, float | str]:
        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.device)
        if self._haiku is not None:
            size = self._haiku.input_size
            dtype = torch.float16 if self._haiku.use_fp16 else torch.float32
            sample = torch.rand((1, 3, size, size), device=self.device, dtype=dtype).contiguous(
                memory_format=self._haiku.memory_format
            )
            for _ in range(warmup):
                self._haiku.forward_512(sample)
            sync_device(self.device)
            times_ms: list[float] = []
            for _ in range(iters):
                t0 = time.perf_counter()
                self._haiku.forward_512(sample)
                sync_device(self.device)
                times_ms.append((time.perf_counter() - t0) * 1000.0)
        else:
            assert self._engine is not None
            sample = torch.rand((1, 3, MODEL_INPUT, MODEL_INPUT), device=self.device)
            for _ in range(warmup):
                self._engine(sample)
            sync_device(self.device)
            times_ms = []
            for _ in range(iters):
                t0 = time.perf_counter()
                self._engine(sample)
                sync_device(self.device)
                times_ms.append((time.perf_counter() - t0) * 1000.0)

        arr = np.asarray(times_ms, dtype=np.float64)
        p50 = float(np.percentile(arr, 50))
        p95 = float(np.percentile(arr, 95))
        peak_mb = (
            float(torch.cuda.max_memory_allocated(self.device) / (1024**2))
            if self.device.type == "cuda"
            else 0.0
        )
        return {
            "model": self.spec.name,
            "label": self.spec.label,
            "backend": self.backend_label,
            "p50_ms": round(p50, 3),
            "p95_ms": round(p95, 3),
            "mean_ms": round(float(arr.mean()), 3),
            "fps": round(1000.0 / max(p50, 1e-6), 1),
            "peak_vram_mb": round(peak_mb, 1),
        }


def dilate_mask(mask: np.ndarray, radius: int) -> np.ndarray:
    if radius <= 0 or not mask.any():
        return mask.copy()
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))
    return cv2.dilate(mask.astype(np.uint8), kernel).astype(bool)


def apply_fill(rgb: np.ndarray, mask: np.ndarray, method: LocalFill) -> np.ndarray:
    if not mask.any():
        return rgb.copy()
    filled = rgb.copy()
    if method == "gray":
        filled[mask] = PAD_GRAY
        return filled
    rows, cols = np.nonzero(mask)
    y1, y2 = int(rows.min()), int(rows.max()) + 1
    x1, x2 = int(cols.min()), int(cols.max()) + 1
    crop = rgb[y1:y2, x1:x2].astype(np.float32)
    rank = max(1, int(round(min(crop.shape[0], crop.shape[1]) * 0.20)))
    recon = np.empty_like(crop)
    for ch in range(3):
        u, s, vt = np.linalg.svd(crop[:, :, ch], full_matrices=False)
        recon[:, :, ch] = (u[:, :rank] * s[:rank]) @ vt[:rank, :]
    sub = mask[y1:y2, x1:x2]
    filled[y1:y2, x1:x2][sub] = np.clip(np.rint(recon), 0, 255).astype(np.uint8)[sub]
    return filled


def run_frame_pipeline(
    detector: LocalPatchDetector,
    rgb: np.ndarray,
    *,
    gate: LocalGate = "recall",
    fill_method: LocalFill = "gray",
    dilation_px: int = 12,
    tracker: V10Stabilizer | TemporalPatchTracker | None = None,
    context_key: str | None = None,
    source_seq: int | None = None,
    capture_ms: float | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, FramePrediction, Rect]:
    canvas, rect = letterbox_rgb(rgb, MODEL_INPUT, PAD_GRAY)
    left, top, new_w, new_h = rect
    prev_sec = getattr(detector._engine, "cascade_secondary_calls", None)
    prob_canvas, score, model_ms = detector.predict_canvas(canvas)
    cur_sec = getattr(detector._engine, "cascade_secondary_calls", None)
    used_secondary = bool(cur_sec > prev_sec) if isinstance(prev_sec, int) else None
    display = canvas[top : top + new_h, left : left + new_w]
    prob = heat_prob = prob_canvas[top : top + new_h, left : left + new_w]
    spec, cutoff = detector.spec, detector.spec.flagged_pixel_threshold
    flagged = raw_flagged = alert_confirmed = bool(score >= detector.threshold(gate))
    track_state, stabilizer_ms, extra_px, base_mask = "off", 0.0, 0, prob >= cutoff

    if isinstance(tracker, V10Stabilizer):
        result = tracker.update(
            prob,
            score,
            thr_5=spec.thr_at_5,
            thr_1=spec.thr_at_1,
            gate=gate,
            pixel_threshold=cutoff,
            source_seq=source_seq,
            capture_ms=capture_ms,
            context_key=context_key or f"{spec.name}:{gate}",
            frame_rgb=display,
            cascade_used_secondary=used_secondary,
        )
        flagged, alert_confirmed = result.flagged, result.alert_confirmed
        track_state, stabilizer_ms = result.track_state, float(result.stabilizer_ms)
        base_mask, heat_prob = result.mask, result.heatmap_prob
    elif tracker is not None:
        legacy = tracker.update(
            prob,
            score,
            thr_1=spec.thr_at_1,
            thr_5=detector.threshold(gate),
            pixel_threshold=cutoff,
            context_key=context_key or "local",
        )
        flagged = alert_confirmed = legacy.flagged
        track_state, heat_prob = legacy.track_state, legacy.prob_map
        base_mask, extra_px = heat_prob >= cutoff, legacy.extra_dilation_px

    mask = dilate_mask(base_mask, dilation_px + extra_px) if flagged else np.zeros_like(base_mask)
    mitigated = apply_fill(display, mask, fill_method) if flagged else display.copy()
    heat_u8 = np.clip(heat_prob * 255.0, 0, 255).astype(np.uint8)
    heat_rgb = cv2.cvtColor(cv2.applyColorMap(heat_u8, cv2.COLORMAP_INFERNO), cv2.COLOR_BGR2RGB)
    heatmap = cv2.addWeighted(display, 0.45, heat_rgb, 0.55, 0)
    pred = FramePrediction(
        prob_canvas=prob_canvas,
        score=score,
        model_ms=model_ms,
        flagged=flagged,
        raw_flagged=raw_flagged,
        track_state=track_state,
        masked_pixels=int(mask.sum()),
        total_pixels=int(mask.size),
        alert_confirmed=alert_confirmed,
        stabilizer_ms=stabilizer_ms,
    )
    return display, heatmap, mitigated, pred, rect


def save_cascade_bundle(
    out_path: Path, ckpt_paths: tuple[Path, Path], *, version: str, label: str
) -> Path:
    """Pack a 2-model Fable cascade (p1 + p2) into a single .pt bundle file."""
    payloads = [torch.load(p, map_location="cpu", weights_only=True) for p in ckpt_paths]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {"bundle": "cascade", "version": version, "label": label, "models": payloads}, out_path
    )
    return out_path


def bench_coreml_haiku(
    spec: LocalModelSpec,
    ckpt: Path,
    *,
    cache_dir: Path = DEFAULT_CACHE_DIR,
    warmup: int = 20,
    iters: int = 100,
) -> dict[str, float | str]:
    """Export folded Haiku to FP16 CoreML (.mlpackage) and benchmark on Apple Neural Engine."""
    try:
        import coremltools as ct
    except ImportError as exc:
        raise RuntimeError(
            "coremltools is not installed. Run on macOS with:\n"
            "  uv run --script --with coremltools scripts/foureyes_local.py "
            f"--model {spec.name} --bench --coreml"
        ) from exc

    if not spec.is_haiku:
        raise RuntimeError("--coreml FP16 ANE export is supported for Haiku (v6_haiku / v5_haiku).")
    size = spec.input_size or 512
    pkg_path = cache_dir / f"{spec.label}_fp16.mlpackage"
    if not pkg_path.exists():
        print(f"[foureyes] converting {spec.label} -> CoreML FP16 ANE ({pkg_path}) ...")
        model = load_v3_checkpoint(ckpt, "cpu")
        assert isinstance(model, PatchSegNetV3)
        guard = FusedHaikuGuard(fold_bn_eval(model).eval()).eval()
        sample = torch.rand(1, 3, size, size)
        traced = torch.jit.trace(guard, sample)
        mlmodel = ct.convert(
            traced,
            inputs=[ct.TensorType(name="images", shape=sample.shape)],
            compute_precision=ct.precision.FLOAT16,
            compute_units=ct.ComputeUnit.ALL,
        )
        mlmodel.save(str(pkg_path))
    else:
        mlmodel = ct.models.MLModel(str(pkg_path), compute_units=ct.ComputeUnit.ALL)

    feed = {"images": np.random.rand(1, 3, size, size).astype(np.float32)}
    for _ in range(warmup):
        mlmodel.predict(feed)
    times_ms: list[float] = []
    for _ in range(iters):
        t0 = time.perf_counter()
        mlmodel.predict(feed)
        times_ms.append((time.perf_counter() - t0) * 1000.0)
    arr = np.asarray(times_ms, dtype=np.float64)
    p50 = float(np.percentile(arr, 50))
    return {
        "model": spec.name,
        "label": spec.label,
        "backend": "CoreML FP16 (ANE/ALL)",
        "p50_ms": round(p50, 3),
        "p95_ms": round(float(np.percentile(arr, 95)), 3),
        "mean_ms": round(float(arr.mean()), 3),
        "fps": round(1000.0 / max(p50, 1e-6), 1),
        "peak_vram_mb": 0.0,
    }
