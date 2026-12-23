"""Branch-level X-Ray decomposition for Defense v12/v13 (RGB + YOLO11n + SafeForensics)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn

from yolo_patch_forge.defense.detectors.segnet_v3 import V3DetectorEngine
from yolo_patch_forge.defense.detectors.segnet_v11 import PatchSegNetV11
from yolo_patch_forge.defense.detectors.v3_roi_refine import refine_logits_roi
from yolo_patch_forge.defense.detectors.v3_scoring import apply_cascade_fade, score_logits
from yolo_patch_forge.defense.detectors.v13_fast import FrameScaleCache


@dataclass(frozen=True)
class XRaySummary:
    """Compact per-branch telemetry on the same logit/probability scale as the main detector."""

    supported: bool
    fused_score: float
    rgb_score: float
    yolo_score: float | None
    forensic_score: float | None
    rgb_peak: float
    yolo_peak: float | None
    forensic_peak: float | None
    rgb_share: float
    yolo_share: float
    forensic_share: float
    fusion_boost: float
    dominant_branch: str
    cascade_used_secondary: bool | None = None


@dataclass
class XRayResult:
    """Fused prediction (identical to standard inference) plus per-branch probability maps."""

    probs: np.ndarray
    score: float
    rgb_prob: np.ndarray
    yolo_prob: np.ndarray | None
    forensic_prob: np.ndarray | None
    fusion_delta: np.ndarray | None
    summary: XRaySummary


def _resize(x: Tensor, size: tuple[int, int]) -> Tensor:
    return F.interpolate(x, size=list(size), mode="bilinear", align_corners=False)


def _model_aux_single_scale(
    engine: V3DetectorEngine,
    model: nn.Module,
    images: Tensor,
    scale: float,
    flip: bool,
    cache: FrameScaleCache,
) -> tuple[Tensor, Tensor, Tensor | None, Tensor | None]:
    h, w = images.shape[-2:]
    feed, size, resized = cache.get_feed(images, scale, flip, engine.config.input_size)
    key = (scale, flip)

    yolo_raw = cache.yolo_raws.get(key)
    if yolo_raw is None and isinstance(model, PatchSegNetV11) and model.use_v11_yolo:
        yolo_raw = model._get_yolo(feed, use_cache=False)
        cache.yolo_raws[key] = yolo_raw

    forensic_raw = cache.forensic_raws.get(key)
    if (
        forensic_raw is None
        and isinstance(model, PatchSegNetV11)
        and model.forensic_branch is not None
    ):
        forensic_raw = model.forensic_branch.extractor(feed)
        cache.forensic_raws[key] = forensic_raw

    model_feed = feed.half() if (engine.use_native_fp16 and feed.dtype != torch.float16) else feed
    if engine.device.type == "cuda" and model_feed.ndim == 4:
        model_feed = model_feed.contiguous(memory_format=engine.memory_format)

    with engine._autocast():
        if isinstance(model, PatchSegNetV11):
            aux = model.forward_with_aux(
                model_feed,
                yolo_raw=yolo_raw,
                forensic_raw=forensic_raw,
                return_aux=True,
            )
            fused = aux.logits.float()
            rgb = aux.rgb_logits.float()
            yolo = aux.yolo_logits.float() if aux.yolo_logits is not None else None
            forensic = aux.forensic_logits.float() if aux.forensic_logits is not None else None
        else:
            fused = model(model_feed).float()
            rgb, yolo, forensic = fused, None, None

    def _restore(t: Tensor | None) -> Tensor | None:
        if t is None:
            return None
        if flip:
            t = t.flip(-1)
        if resized:
            t = _resize(t, size)
        if t.shape[-2:] != (h, w):
            t = _resize(t, (h, w))
        return t

    out_fused = _restore(fused)
    out_rgb = _restore(rgb)
    assert out_fused is not None and out_rgb is not None
    return out_fused, out_rgb, _restore(yolo), _restore(forensic)


def _model_aux_logits(
    engine: V3DetectorEngine,
    model: nn.Module,
    images: Tensor,
    cache: FrameScaleCache,
) -> tuple[Tensor, Tensor, Tensor | None, Tensor | None]:
    flips = (False, True) if engine.config.hflip else (False,)
    fused_list, rgb_list, yolo_list, for_list = [], [], [], []
    for scale in engine.config.scales:
        for flip in flips:
            f_t, r_t, y_t, e_t = _model_aux_single_scale(engine, model, images, scale, flip, cache)
            fused_list.append(f_t)
            rgb_list.append(r_t)
            if y_t is not None:
                yolo_list.append(y_t)
            if e_t is not None:
                for_list.append(e_t)

    def _agg(items: list[Tensor]) -> Tensor | None:
        if not items:
            return None
        if len(items) == 1:
            return items[0]
        stacked = torch.stack(items, dim=0)
        return stacked.amax(dim=0) if engine.config.scale_fusion == "max" else stacked.mean(dim=0)

    out_f = _agg(fused_list)
    out_r = _agg(rgb_list)
    assert out_f is not None and out_r is not None
    return out_f, out_r, _agg(yolo_list), _agg(for_list)


def _blend_opt(
    engine: V3DetectorEngine,
    a: Tensor | None,
    b: Tensor | None,
    score0: Tensor,
    hi: float | None,
) -> Tensor | None:
    if a is None:
        return b
    if b is None:
        return a
    fused = engine.combine_logits((a, b))
    return apply_cascade_fade(a, fused, score0, hi, engine.config.cascade_fade_width)


def _summarize_branches(
    fused_logits: Tensor,
    rgb_logits: Tensor,
    yolo_logits: Tensor | None,
    forensic_logits: Tensor | None,
    *,
    supported: bool,
    score_rule,
    used_secondary: bool | None,
) -> tuple[XRaySummary, np.ndarray | None]:
    fused_s = float(score_logits(fused_logits, score_rule).reshape(-1)[0].item())
    rgb_s = float(score_logits(rgb_logits, score_rule).reshape(-1)[0].item())
    yolo_s = (
        float(score_logits(yolo_logits, score_rule).reshape(-1)[0].item())
        if yolo_logits is not None
        else None
    )
    for_s = (
        float(score_logits(forensic_logits, score_rule).reshape(-1)[0].item())
        if forensic_logits is not None
        else None
    )

    rgb_p = rgb_logits.sigmoid()
    rgb_peak = float(rgb_p.amax().item())
    yolo_peak = float(yolo_logits.sigmoid().amax().item()) if yolo_logits is not None else None
    for_peak = (
        float(forensic_logits.sigmoid().amax().item()) if forensic_logits is not None else None
    )

    delta_np: np.ndarray | None = None
    fusion_boost = 0.0
    if supported:
        delta = fused_logits - rgb_logits
        # Focus boost readout on the top fused region so background noise doesn't skew it.
        hot = fused_logits >= (fused_logits.amax() - 3.0)
        boost_vals = delta[hot] if bool(hot.any().item()) else delta
        fusion_boost = round(float(boost_vals.clamp_min(0.0).amax().item()), 3)
        delta_np = delta[0, 0].detach().to("cpu", torch.float32).numpy()

    # Compute interpretable positive evidence share inside the active fused region.
    fused_peak = float(fused_logits.sigmoid().amax().item())
    hot_mask = fused_logits >= (fused_logits.amax() - 2.5)
    if not supported:
        active = fused_s >= -1.5 and fused_peak >= 0.15
        r_sh, y_sh, f_sh = (1.0, 0.0, 0.0) if active else (0.0, 0.0, 0.0)
        dominant = "rgb" if active else "none"
    elif fused_s < -1.5 or fused_peak < 0.15:
        r_sh, y_sh, f_sh = 0.0, 0.0, 0.0
        dominant = "none"
    else:

        def _hot_excess(t: Tensor | None, floor: float) -> float:
            if t is None:
                return 0.0
            p = t.sigmoid()
            region = p[hot_mask] if bool(hot_mask.any().item()) else p
            val = float(region.mean().item()) * 0.5 + float(region.amax().item()) * 0.5
            return max(0.0, (val - floor) / max(1.0 - floor, 1e-4))

        r_e = _hot_excess(rgb_logits, 0.10)
        y_e = _hot_excess(yolo_logits, 0.30)
        f_e = _hot_excess(forensic_logits, 0.25)
        total = r_e + y_e + f_e
        if total < 1e-4:
            r_sh, y_sh, f_sh = 0.0, 0.0, 0.0
            dominant = "none"
        else:
            r_sh, y_sh, f_sh = r_e / total, y_e / total, f_e / total
            shares = [("rgb", r_sh), ("yolo", y_sh), ("forensics", f_sh)]
            shares.sort(key=lambda item: -item[1])
            active_cnt = sum(1 for e in (r_e, y_e, f_e) if e >= 0.18)
            dominant = "consensus" if active_cnt == 3 and shares[2][1] >= 0.15 else shares[0][0]

    summary = XRaySummary(
        supported=supported,
        fused_score=round(fused_s, 4),
        rgb_score=round(rgb_s, 4),
        yolo_score=round(yolo_s, 4) if yolo_s is not None else None,
        forensic_score=round(for_s, 4) if for_s is not None else None,
        rgb_peak=round(rgb_peak, 4),
        yolo_peak=round(yolo_peak, 4) if yolo_peak is not None else None,
        forensic_peak=round(for_peak, 4) if for_peak is not None else None,
        rgb_share=round(r_sh, 4),
        yolo_share=round(y_sh, 4),
        forensic_share=round(f_sh, 4),
        fusion_boost=fusion_boost,
        dominant_branch=dominant,
        cascade_used_secondary=used_secondary,
    )
    return summary, delta_np


@torch.inference_mode()
def predict_xray(engine: V3DetectorEngine, canvas: np.ndarray) -> XRayResult:
    """Run one `@640` canvas through `engine` and decompose RGB, YOLO11n, and Forensics maps."""
    images = (
        torch.from_numpy(canvas)
        .to(engine.device, non_blocking=engine.device.type == "cuda")
        .permute(2, 0, 1)
        .unsqueeze(0)
        .float()
        .mul_(1.0 / 255.0)
    )
    fcache = FrameScaleCache()
    zone = engine.config.cascade_gray_zone
    used_secondary: bool | None = None

    if zone is not None and len(engine.models) == 2:
        f0, r0, y0, e0 = _model_aux_logits(engine, engine.models[0], images, fcache)
        s0_t = score_logits(f0, engine.config.score_rule)
        s0 = float(s0_t.reshape(-1)[0].item())
        lo, hi = zone
        run_sec = (lo is None or s0 >= lo) and (hi is None or s0 < hi)
        engine.cascade_total_frames += 1
        used_secondary = bool(run_sec)
        if run_sec:
            engine.cascade_secondary_calls += 1
            f1, r1, y1, e1 = _model_aux_logits(engine, engine.models[1], images, fcache)
            fused = apply_cascade_fade(
                f0, engine.combine_logits((f0, f1)), s0_t, hi, engine.config.cascade_fade_width
            )
            rgb = _blend_opt(engine, r0, r1, s0_t, hi)
            yolo = _blend_opt(engine, y0, y1, s0_t, hi)
            forensic = _blend_opt(engine, e0, e1, s0_t, hi)
        else:
            fused, rgb, yolo, forensic = f0, r0, y0, e0
    else:
        outs = [_model_aux_logits(engine, m, images, fcache) for m in engine.models]
        fused = engine.combine_logits(o[0] for o in outs)
        rgb = engine.combine_logits(o[1] for o in outs)
        ys = [o[2] for o in outs if o[2] is not None]
        es = [o[3] for o in outs if o[3] is not None]
        yolo = engine.combine_logits(ys) if ys else None
        forensic = engine.combine_logits(es) if es else None

    assert rgb is not None
    if engine.config.roi_refine is not None:
        fused = refine_logits_roi(engine, images, fused, engine.config.roi_refine)

    supported = any(isinstance(m, PatchSegNetV11) for m in engine.models) and (
        yolo is not None or forensic is not None
    )
    summary, delta_np = _summarize_branches(
        fused,
        rgb,
        yolo,
        forensic,
        supported=supported,
        score_rule=engine.config.score_rule,
        used_secondary=used_secondary,
    )

    def _to_prob_np(t: Tensor | None) -> np.ndarray | None:
        if t is None:
            return None
        return t.sigmoid()[0, 0].detach().to("cpu", torch.float32).numpy()

    probs_np = _to_prob_np(fused)
    rgb_np = _to_prob_np(rgb)
    assert probs_np is not None and rgb_np is not None
    return XRayResult(
        probs=probs_np,
        score=summary.fused_score,
        rgb_prob=rgb_np,
        yolo_prob=_to_prob_np(yolo),
        forensic_prob=_to_prob_np(forensic),
        fusion_delta=delta_np,
        summary=summary,
    )


def fallback_xray_result(prob: np.ndarray, score: float) -> XRayResult:
    """Single-branch pure-RGB fallback when running Haiku or legacy models without v11 aux heads."""
    peak = float(np.clip(prob, 0.0, 1.0).max()) if prob.size else 0.0
    active = score >= -1.5 and peak >= 0.15
    summary = XRaySummary(
        supported=False,
        fused_score=round(score, 4),
        rgb_score=round(score, 4),
        yolo_score=None,
        forensic_score=None,
        rgb_peak=round(peak, 4),
        yolo_peak=None,
        forensic_peak=None,
        rgb_share=1.0 if active else 0.0,
        yolo_share=0.0,
        forensic_share=0.0,
        fusion_boost=0.0,
        dominant_branch="rgb" if active else "none",
    )
    return XRayResult(
        probs=prob,
        score=score,
        rgb_prob=prob,
        yolo_prob=None,
        forensic_prob=None,
        fusion_delta=None,
        summary=summary,
    )
