"""Per-frame scale/evidence cache and fast-path helpers for Defense v13 inference."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from yolo_patch_forge.defense.detectors.v11_yolo_features import V11YoloRaw

if TYPE_CHECKING:
    from yolo_patch_forge.defense.detectors.segnet_v3 import V3DetectorEngine


def _resize(x: Tensor, size: tuple[int, int]) -> Tensor:
    return F.interpolate(x, size=list(size), mode="bilinear", align_corners=False)


@dataclass
class FrameScaleCache:
    """Scoped to a single `_predict_logits` call: zero GPU syncs, zero tensor clones."""

    feeds: dict[tuple[float, bool], tuple[Tensor, tuple[int, int], bool]] = field(
        default_factory=dict
    )
    yolo_raws: dict[tuple[float, bool], V11YoloRaw] = field(default_factory=dict)
    forensic_raws: dict[tuple[float, bool], Tensor] = field(default_factory=dict)

    def get_feed(
        self,
        images: Tensor,
        scale: float,
        flip: bool,
        target: int | None,
    ) -> tuple[Tensor, tuple[int, int], bool]:
        key = (scale, flip)
        cached = self.feeds.get(key)
        if cached is not None:
            return cached
        h, w = images.shape[-2:]
        size = (max(1, round(h * scale)), max(1, round(w * scale)))
        batch = images if size == (h, w) else _resize(images, size)
        resized = target is not None and batch.shape[-2:] != (target, target)
        feed = _resize(batch, (target, target)) if resized else batch
        if flip:
            feed = feed.flip(-1)
        entry = (feed, size, resized)
        self.feeds[key] = entry
        return entry

    def slice_batch(self, mask: Tensor) -> FrameScaleCache:
        """Return a sub-batch view of already-computed scale feeds and evidence."""
        sub = FrameScaleCache()
        for key, (feed, size, resized) in self.feeds.items():
            sub.feeds[key] = (feed[mask.to(feed.device)], size, resized)
        for key, raw in self.yolo_raws.items():
            sub.yolo_raws[key] = raw.select(mask)
        for key, raw_f in self.forensic_raws.items():
            sub.forensic_raws[key] = raw_f[mask.to(raw_f.device)]
        return sub


def run_model_on_scale(
    engine: V3DetectorEngine,
    model: nn.Module,
    images: Tensor,
    scale: float,
    flip: bool,
    cache: FrameScaleCache | None,
) -> tuple[Tensor, tuple[int, int], bool]:
    """Run one model at one (scale, flip), sharing YOLO/Forensics across cascade models."""
    target = engine.config.input_size
    gbank = getattr(engine, "graph_bank", None)
    if cache is not None:
        feed, size, resized = cache.get_feed(images, scale, flip, target)
        key = (scale, flip)
        yolo_raw = cache.yolo_raws.get(key)
        has_yolo = getattr(model, "use_v11_yolo", False) and hasattr(model, "_get_yolo")
        if yolo_raw is None and has_yolo:
            if gbank is not None:
                if model.v11_yolo_extractor is None:
                    model._get_yolo(feed, use_cache=False)
                yolo_raw = gbank.run_yolo(model.v11_yolo_extractor, feed)
            else:
                yolo_raw = model._get_yolo(feed, use_cache=False)
            cache.yolo_raws[key] = yolo_raw
        forensic_raw = cache.forensic_raws.get(key)
        f_branch = getattr(model, "forensic_branch", None)
        if forensic_raw is None and f_branch is not None and hasattr(f_branch, "extractor"):
            if gbank is not None:
                forensic_raw = gbank.run_forensic(f_branch.extractor, feed)
            else:
                forensic_raw = f_branch.extractor(feed)
            cache.forensic_raws[key] = forensic_raw
    else:
        h, w = images.shape[-2:]
        size = (max(1, round(h * scale)), max(1, round(w * scale)))
        batch = images if size == (h, w) else _resize(images, size)
        resized = target is not None and batch.shape[-2:] != (target, target)
        feed = _resize(batch, (target, target)) if resized else batch
        if flip:
            feed = feed.flip(-1)
        yolo_raw = None
        has_yolo = getattr(model, "use_v11_yolo", False) and hasattr(model, "_get_yolo")
        if gbank is not None and has_yolo:
            if model.v11_yolo_extractor is None:
                model._get_yolo(feed, use_cache=False)
            yolo_raw = gbank.run_yolo(model.v11_yolo_extractor, feed)
        forensic_raw = None
        f_branch = getattr(model, "forensic_branch", None)
        if gbank is not None and f_branch is not None and hasattr(f_branch, "extractor"):
            forensic_raw = gbank.run_forensic(f_branch.extractor, feed)

    model_feed = feed.half() if (engine.use_native_fp16 and feed.dtype != torch.float16) else feed
    if engine.device.type == "cuda" and model_feed.ndim == 4:
        model_feed = model_feed.contiguous(memory_format=engine.memory_format)
    with engine._autocast():
        if gbank is not None:
            output = gbank.run_seg(model, model_feed, yolo_raw=yolo_raw, forensic_raw=forensic_raw)
        elif yolo_raw is not None or forensic_raw is not None:
            output = model(model_feed, yolo_raw=yolo_raw, forensic_raw=forensic_raw).float()
        else:
            output = model(model_feed).float()
    return output, size, resized


def predict_logits_fast(engine: V3DetectorEngine, images: Tensor) -> Tensor:
    """Cascade prediction with frame-scoped multi-scale cache and zero-copy B=1 path."""
    from yolo_patch_forge.defense.detectors.v3_scoring import apply_cascade_fade, score_logits

    fcache = FrameScaleCache()
    zone = engine.config.cascade_gray_zone
    if zone is None or len(engine.models) != 2:
        return engine.combine_logits(
            engine.model_logits(m, images, frame_cache=fcache) for m in engine.models
        )

    logits0 = engine.model_logits(engine.models[0], images, frame_cache=fcache)
    scores0 = score_logits(logits0, engine.config.score_rule)
    lo, hi = zone
    b = int(images.shape[0])
    engine.cascade_total_frames += b

    if b == 1:
        s0 = float(scores0.reshape(-1)[0].item())
        run_sec = (lo is None or s0 >= lo) and (hi is None or s0 < hi)
        if not run_sec:
            return logits0
        engine.cascade_secondary_calls += 1
        logits1 = engine.model_logits(engine.models[1], images, frame_cache=fcache)
        fused = engine.combine_logits((logits0, logits1))
        return apply_cascade_fade(logits0, fused, scores0, hi, engine.config.cascade_fade_width)

    mask = torch.ones_like(scores0, dtype=torch.bool)
    if lo is not None:
        mask = mask & (scores0 >= lo)
    if hi is not None:
        mask = mask & (scores0 < hi)
    n_sec = int(mask.sum().item())
    engine.cascade_secondary_calls += n_sec
    if n_sec == 0:
        return logits0
    if n_sec == b:
        logits1 = engine.model_logits(engine.models[1], images, frame_cache=fcache)
        fused = engine.combine_logits((logits0, logits1))
        return apply_cascade_fade(logits0, fused, scores0, hi, engine.config.cascade_fade_width)
    sub_cache = fcache.slice_batch(mask)
    logits1 = engine.model_logits(
        engine.models[1], images[mask.to(images.device)], frame_cache=sub_cache
    )
    fused = engine.combine_logits((logits0[mask], logits1))
    out = logits0.clone()
    out[mask] = apply_cascade_fade(
        logits0[mask], fused, scores0[mask], hi, engine.config.cascade_fade_width
    )
    return out


def cast_payload_fp16(payload: dict) -> dict:
    """Cast floating-point state_dict tensors to FP16 while preserving int64/bool buffers."""
    out = dict(payload)
    if isinstance(out.get("models"), list):
        out["models"] = [cast_payload_fp16(m) if isinstance(m, dict) else m for m in out["models"]]
    for key in ("state_dict", "model_state", "model"):
        sd = out.get(key)
        if isinstance(sd, dict):
            out[key] = {
                k: (v.half() if isinstance(v, Tensor) and v.is_floating_point() else v)
                for k, v in sd.items()
            }
    out["weight_dtype"] = "float16"
    return out


def save_cascade_bundle(
    out_path: Path,
    ckpt_paths: tuple[Path, Path],
    *,
    version: str,
    label: str,
    fp16_weights: bool = False,
) -> Path:
    """Pack a 2-model Fable cascade (p1 + p2) into a single .pt bundle file."""
    payloads = [torch.load(p, map_location="cpu", weights_only=True) for p in ckpt_paths]
    if fp16_weights:
        payloads = [cast_payload_fp16(p) for p in payloads]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    meta: dict[str, object] = {
        "bundle": "cascade",
        "version": version,
        "label": label,
        "models": payloads,
    }
    if fp16_weights:
        meta["weight_dtype"] = "float16"
    torch.save(meta, out_path)
    return out_path
