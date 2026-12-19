"""Defense v7 selection and freeze helpers: single-scale collapsed-FPN engines, fused export.

Every v7 engine runs `collapse_fpn=True`, `scales=(1.0,)`, one `input_size` and pool12 scoring;
`roi_refine` is off unless a Round 2 `roi_alpha` is given. Validation scoring only ever reads
`val`, `val_*_stress` and `val_confirm*` suites; held-out suites live in `v7_heldout`.
"""

from __future__ import annotations

import hashlib
import math
import time
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch.utils.data import DataLoader

from yolo_patch_forge.defense.detectors.segnet_v3 import (
    PatchSegNetV3,
    V3DetectorEngine,
    V3InferenceConfig,
    load_v3_models,
    save_v3_checkpoint,
)
from yolo_patch_forge.defense.detectors.v3_roi_refine import RoiRefineConfig
from yolo_patch_forge.defense.detectors.v3_scoring import ScoreRule, _fuse_logits, score_logits
from yolo_patch_forge.defense.detectors.v3_signals import pool_peaks
from yolo_patch_forge.defense.detectors.v7_fpn_collapse import collapse_fpn_eval
from yolo_patch_forge.defense.lineage import sha256_file
from yolo_patch_forge.defense.metrics import auroc
from yolo_patch_forge.defense.v3_letterbox import MODEL_INPUT, PAD_GRAY
from yolo_patch_forge.defense.v3_metrics import sample_result
from yolo_patch_forge.defense.v3_schema import (
    POSITIVE_VAL_DOMAINS,
    V3SampleRecord,
    read_v3_fit_index,
)
from yolo_patch_forge.defense.v4_build import V4_CACHE_DIR, read_v4_suite
from yolo_patch_forge.defense.v5_data import V5_CACHE_DIR
from yolo_patch_forge.defense.v6_data import V6_CACHE_DIR
from yolo_patch_forge.defense.v7_ablation import PIXEL_THRESHOLD, STRESS, VAL_CACHE, ValFrames

V7_DIR = Path("runs/defense_v7")
POOL12 = ScoreRule(kind="pool12")
FUSIONS = ("logit", "prob")
GUARD_FUSIONS = (*FUSIONS, "soft_or")
CONFIRM = {
    "val_confirm": None,
    "val_confirm_physical": V4_CACHE_DIR,
    "val_confirm_webcam": V5_CACHE_DIR,
    "val_confirm_motion": V6_CACHE_DIR,
}
PROBE_INPUTS = ("black", "white", "gray114", "random")
STRIPPED_PREFIXES = ("forensics.", "forensic_proj.")


def roi_refine_config(blend_alpha: float) -> RoiRefineConfig:
    """The v6 RoI recipe; Round 2 only varies `blend_alpha`."""
    recipe = {"trigger_prob": 0.06, "max_rois": 2, "crop_size": 160, "roi_input_size": 320}
    extra = {"window_kind": "flat_top", "skip_yolo_on_roi": True, "skip_above_logit": 4.0}
    return RoiRefineConfig(**recipe, **extra, blend_alpha=blend_alpha)


def v7_config(
    checkpoints: Sequence[Path] = (),
    *,
    fusion_mode: str = "logit",
    input_size: int = 512,
    roi_alpha: float | None = None,
) -> V3InferenceConfig:
    """The only v7 inference shape: single scale, collapsed FPN, pool12, optional RoI."""
    if fusion_mode not in FUSIONS:
        raise ValueError(f"v7 fusion must be one of {FUSIONS}; soft_or is banned")
    return V3InferenceConfig(
        checkpoints=tuple(Path(p) for p in checkpoints),
        weights=None,
        scales=(1.0,),
        hflip=False,
        roi_refine=None if roi_alpha is None else roi_refine_config(roi_alpha),
        score_rule=POOL12,
        fusion_mode=fusion_mode,  # type: ignore[arg-type]
        scale_fusion="mean",
        cascade_gray_zone=None,
        input_size=input_size,
        collapse_fpn=True,
    )


def load_collapsed(paths: Sequence[Path], device: str) -> list[nn.Module]:
    """Load checkpoints (unpacking cascade bundles) and collapse every `_FPN` exactly."""
    return [collapse_fpn_eval(m) for m in load_v3_models([Path(p) for p in paths], device)]


def v7_engine(
    models: Sequence[nn.Module],
    device: str,
    *,
    fusion_mode: str = "logit",
    input_size: int = 512,
    roi_alpha: float | None = None,
) -> V3DetectorEngine:
    cfg = v7_config(fusion_mode=fusion_mode, input_size=input_size, roi_alpha=roi_alpha)
    return V3DetectorEngine(cfg, device, models=list(models))


def export_rgb_only_checkpoint(src_ckpt: Path, dst_ckpt: Path) -> Path:
    """Save a pure-RGB copy of a single `PatchSegNetV3` checkpoint, dropping forensics keys.

    Refuses to drop anything but `forensics.*` / `forensic_proj.*`, so highpass, YOLO or
    reconstruction branches can never vanish silently.
    """
    payload = torch.load(src_ckpt, map_location="cpu", weights_only=True)
    if payload.get("bundle") or payload.get("folded_bn") or "state_dict" not in payload:
        raise ValueError(f"{src_ckpt} is not a plain single-model v3 checkpoint")
    model = PatchSegNetV3(
        payload["arch"],
        pretrained_backbone=False,
        use_highpass=False,
        use_forensics=False,
        use_yolo_anomaly=False,
        use_recon_ae=False,
    )
    source = payload["state_dict"]
    target = model.state_dict()
    dropped = sorted(set(source) - set(target))
    unexpected = [k for k in dropped if not k.startswith(STRIPPED_PREFIXES)]
    missing = sorted(set(target) - set(source))
    if unexpected or missing:
        raise ValueError(f"cannot strip {src_ckpt}: extra {unexpected[:3]}, missing {missing[:3]}")
    model.load_state_dict({k: source[k] for k in target}, strict=True)
    dst_ckpt.parent.mkdir(parents=True, exist_ok=True)
    save_v3_checkpoint(dst_ckpt, model, {"stripped_forensics_from": str(src_ckpt)})
    return dst_ckpt


def worst_lineage_recall(
    records: Sequence[V3SampleRecord], scores: np.ndarray, thr_5: float, frac: float = 0.20
) -> float:
    """Mean Recall@5% over the lowest `ceil(frac * n)` positive lineages."""
    if not 0 < frac <= 1:
        raise ValueError("frac must be in (0, 1]")
    groups: dict[str, list[float]] = defaultdict(list)
    for record, score in zip(records, scores, strict=True):
        if record.label and record.domain in POSITIVE_VAL_DOMAINS:
            groups[record.lineage_id or record.sample_id].append(float(score))
    if not groups:
        raise ValueError("worst_lineage_recall needs positive val records")
    recalls = sorted(float((np.asarray(v) >= thr_5).mean()) for v in groups.values())
    count = max(1, math.ceil(round(frac * len(recalls), 9)))
    return float(np.mean(recalls[:count]))


def matched_fpr_recall(pos_scores: np.ndarray, neg_scores: np.ndarray, target_fpr: float) -> float:
    """TPR at the strictest threshold whose `>=` FPR on `neg_scores` stays <= `target_fpr`."""
    pos = np.asarray(pos_scores, dtype=np.float64)
    neg = np.sort(np.asarray(neg_scores, dtype=np.float64))[::-1]
    if not len(pos) or not len(neg) or not 0 <= target_fpr <= 1:
        raise ValueError("matched_fpr_recall needs positives, negatives and 0 <= target_fpr <= 1")
    allowed = math.floor(round(target_fpr * len(neg), 9))
    thr = -np.inf if allowed >= len(neg) else np.nextafter(neg[allowed], np.inf)
    return float((pos >= thr).mean())


def _resize(x: Tensor, size: int) -> Tensor:
    return F.interpolate(x, size=(size, size), mode="bilinear", align_corners=False)


class FusedV7Guard(nn.Module):
    """`(B, 3, S, S)` RGB in [0, 1] at the model input size -> (probs@640, pool12 score).

    Each model's logits are upsampled to 640 before fusion, matching `V3DetectorEngine`
    order. Fusion and scoring run in float32 so the prob/soft_or logit clamps stay finite in
    FP16. `cascade_hi` reproduces the engine's `(None, hi)` cascade per frame with a select.
    """

    def __init__(
        self,
        models: Sequence[nn.Module],
        fusion_mode: str = "logit",
        cascade_hi: float | None = None,
    ) -> None:
        super().__init__()
        if fusion_mode not in GUARD_FUSIONS:
            raise ValueError(f"fusion must be one of {GUARD_FUSIONS}")
        self.models = nn.ModuleList(models)
        self.fusion_mode = fusion_mode
        self.weights = tuple(1.0 / len(models) for _ in models)
        self.cascade_hi = cascade_hi if len(models) == 2 else None

    def forward(self, images: Tensor) -> tuple[Tensor, Tensor]:
        maps = [_resize(model(images).float(), MODEL_INPUT) for model in self.models]
        logits = maps[0] if len(maps) == 1 else _fuse_logits(maps, self.weights, self.fusion_mode)
        if self.cascade_hi is not None:
            keep = pool_peaks(maps[0], (12,))[:, 0] >= self.cascade_hi
            logits = torch.where(keep[:, None, None, None], maps[0], logits)
        return logits.sigmoid(), pool_peaks(logits, (12,))[:, 0]


def probe_inputs(size: int, *, seed: int = 0) -> dict[str, Tensor]:
    gen = torch.Generator().manual_seed(seed)
    shape = (1, 3, size, size)
    return {
        "black": torch.zeros(shape),
        "white": torch.ones(shape),
        "gray114": torch.full(shape, PAD_GRAY / 255.0),
        "random": torch.rand(shape, generator=gen),
    }


@torch.inference_mode()
def fp16_finite_report(guard: nn.Module, size: int, device: str) -> dict:
    """Run an FP16 copy of `guard` on black/white/114-gray/random inputs; report finiteness."""
    import copy

    half = copy.deepcopy(guard).to(device).half().eval()
    out: dict[str, dict] = {}
    for name, tensor in probe_inputs(size).items():
        try:
            probs, score = half(tensor.to(device).half())
        except RuntimeError as error:  # e.g. FP32-pinned forensics branch under pure FP16
            out[name] = {"finite": False, "error": str(error).splitlines()[0][:200]}
            continue
        value, peak = float(score.float().reshape(-1)[0]), float(probs.float().max())
        out[name] = {  # NaN/inf become None so the selection JSON stays strict
            "finite": bool(torch.isfinite(probs).all() and torch.isfinite(score).all()),
            "score": value if math.isfinite(value) else None,
            "max_prob": peak if math.isfinite(peak) else None,
        }
    return {"all_finite": all(v["finite"] for v in out.values()), "inputs": out}


@torch.inference_mode()
def export_torchscript(guard: FusedV7Guard, size: int, out_path: Path) -> dict:
    """Trace the FP32 guard on CPU, save it, reload it and check parity on every probe."""
    guard = guard.cpu().float().eval()
    example = probe_inputs(size)["random"]
    traced = torch.jit.trace(guard, example, check_trace=False)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    traced.save(str(out_path))
    loaded = torch.jit.load(str(out_path), map_location="cpu")
    worst = 0.0
    for tensor in probe_inputs(size, seed=1).values():
        eager, scripted = guard(tensor), loaded(tensor)
        for a, b in zip(eager, scripted, strict=True):
            worst = max(worst, float((a - b).abs().max()))
    return {"path": str(out_path), "sha256": sha256_file(out_path), "max_abs_diff": worst}


@torch.inference_mode()
def engine_parity(guard: FusedV7Guard, engine: V3DetectorEngine, size: int) -> float:
    """Max |score/logit-prob| gap between the guard and the engine on one 640 canvas."""
    canvas = torch.rand(1, 3, MODEL_INPUT, MODEL_INPUT, generator=torch.Generator().manual_seed(2))
    probs_e, _, score_e = engine(canvas)
    probs_g, score_g = guard(_resize(canvas, size).to(engine.device))
    return max(
        float((probs_e.float() - probs_g.float()).abs().max()),
        float((score_e.float().reshape(-1) - score_g.float().reshape(-1)).abs().max()),
    )


def soup_checkpoints(a: Path, b: Path, out: Path, alpha: float = 0.5) -> Path:
    """Weight-average two same-architecture v3 checkpoints into `out` (skips if present)."""
    if out.is_file():
        return out
    pa = torch.load(a, map_location="cpu", weights_only=True)
    pb = torch.load(b, map_location="cpu", weights_only=True)
    if pa.get("arch") != pb.get("arch") or pa["state_dict"].keys() != pb["state_dict"].keys():
        raise ValueError(f"cannot soup {a} and {b}: architectures differ")
    state = {
        k: (alpha * v + (1 - alpha) * pb["state_dict"][k]) if v.is_floating_point() else v
        for k, v in pa["state_dict"].items()
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({**pa, "state_dict": state, "soup": [str(a), str(b)], "alpha": alpha}, out)
    return out


def load_confirm_suite(suite: str) -> tuple[list[V3SampleRecord], list[str], Path | None]:
    """`val_confirm*` records and cells; aborts on anything that is not split `val_confirm`."""
    if suite not in CONFIRM:
        raise ValueError(f"unknown confirm suite {suite!r}")
    cache = CONFIRM[suite]
    if cache is None:
        folder, rows = None, [(r, None) for r in read_v3_fit_index("val_confirm", VAL_CACHE)]
    else:
        folder, rows = read_v4_suite(suite, cache)
    if any(record.suite != "val_confirm" for record, _ in rows):
        raise ValueError(f"{suite} holds non-val_confirm records; refusing held-out data")
    cells = []
    for record, raw in rows:
        tag = record.domain if raw is None else raw.get("cell") or record.view_id or record.domain
        cell = str(tag).removeprefix("stress:").removeprefix("v6_motion:")
        cells.append(cell.split("_benign_", 1)[0])
    return [r for r, _ in rows], cells, folder


def suite_cache_path(
    root: Path,
    suite: str,
    name: str,
    paths: Sequence[Path],
    fusion: str,
    *,
    input_size: int | None,
    roi_alpha: float | None = None,
    collapse_fpn: bool = True,
    drop_forensics: bool = False,
    max_per_cell: int = 0,
    extra: object = None,
) -> Path:
    """Score cache file whose digest covers every setting that changes the scores."""
    key = (
        tuple(sha256_file(Path(p))[:16] for p in paths),
        fusion,
        input_size,
        roi_alpha,
        collapse_fpn,
        drop_forensics,
        max_per_cell,
        PIXEL_THRESHOLD,
        suite,
        extra,
    )
    digest = hashlib.sha256(repr(key).encode()).hexdigest()[:16]
    safe = "".join(c if c.isalnum() else "_" for c in name)
    return root / suite / f"{safe}_{digest}.npz"


@torch.inference_mode()
def score_suite(
    records: list[V3SampleRecord],
    folder: Path | None,
    members: dict[str, V3DetectorEngine],
    candidates: dict[str, tuple],
    *,
    batch_size: int = 4,
    num_workers: int = 4,
) -> dict[str, dict[str, np.ndarray]]:
    """Score every candidate `(keys, fusion[, cascade_hi])` per batch, sharing member logits.

    A `cascade_hi` pair keeps member 0 alone wherever its pool12 score is >= `cascade_hi`,
    exactly like the engine's `cascade_gray_zone=(None, cascade_hi)`.
    """
    rows: dict[str, dict[str, list]] = {name: defaultdict(list) for name in candidates}
    loader = DataLoader(ValFrames(records, folder), batch_size=batch_size, num_workers=num_workers)
    cursor = 0
    for images, masks in loader:
        batch = images.float() / 255
        logits = {key: engine(batch)[1].float() for key, engine in members.items()}
        recs, cursor = records[cursor : cursor + len(images)], cursor + len(images)
        for name, (keys, fusion, *cascade) in candidates.items():
            maps = [logits[k] for k in keys]
            n = len(maps)
            fused = maps[0] if n == 1 else _fuse_logits(maps, (1 / n,) * n, fusion)
            if n == 2 and cascade and cascade[0] is not None:
                keep = score_logits(maps[0], POOL12) >= cascade[0]
                fused = torch.where(keep[:, None, None, None], maps[0], fused)
            scores = score_logits(fused, POOL12).cpu().numpy()
            preds = (fused.sigmoid() >= PIXEL_THRESHOLD).cpu().numpy()[:, 0]
            row = rows[name]
            for rec, pred, truth, score in zip(recs, preds, masks.numpy(), scores, strict=True):
                result = sample_result(rec, pred, truth, float(score))
                row["score"].append(result.score)
                row["iou"].append(np.nan if result.iou is None else result.iou)
                row["pred_pixels"].append(result.pred_pixels)
                row["fp_pixels"].append(result.fp_pixels_outside_gt)
    return {name: {k: np.asarray(v) for k, v in row.items()} for name, row in rows.items()}


def fixed_threshold_metrics(
    records: list[V3SampleRecord], cells: list[str], scores: np.ndarray, thr5: float, thr1: float
) -> dict:
    """Recall/FPR at unchanged val thresholds, overall and per cell (AUROC where defined)."""

    def block(pos: list[float], neg: list[float]) -> dict:
        p, n = np.asarray(pos), np.asarray(neg)
        both = len(p) and len(n)
        return {
            "positives": len(p),
            "negatives": len(n),
            "tpr_at_5": float((p >= thr5).mean()) if len(p) else None,
            "tpr_at_1": float((p >= thr1).mean()) if len(p) else None,
            "fpr_at_5": float((n >= thr5).mean()) if len(n) else None,
            "fpr_at_1": float((n >= thr1).mean()) if len(n) else None,
            "auroc": auroc(pos + neg, [1] * len(pos) + [0] * len(neg)) if both else None,
        }

    split: dict[str, tuple[list[float], list[float]]] = defaultdict(lambda: ([], []))
    for record, cell, score in zip(records, cells, scores, strict=True):
        split[cell][0 if record.label else 1].append(float(score))
    per_cell = {cell: block(*pn) for cell, pn in sorted(split.items())}
    recalls = {c: m["tpr_at_5"] for c, m in per_cell.items() if m["tpr_at_5"] is not None}
    worst = min(recalls, key=lambda c: recalls[c]) if recalls else None
    overall = block(
        [float(s) for r, s in zip(records, scores, strict=True) if r.label],
        [float(s) for r, s in zip(records, scores, strict=True) if not r.label],
    )
    return {
        **overall,
        "worst_cell": worst,
        "worst_tpr_at_5": recalls.get(worst) if worst else None,
        "cells": per_cell,
    }


@torch.inference_mode()
def bench_engine(engine: V3DetectorEngine, canvases: list[np.ndarray], warmup: int = 20) -> dict:
    """Per-frame latency of the full 640-canvas engine path (incl. host transfer)."""

    def run(canvas: np.ndarray) -> float:
        start = time.perf_counter()
        tensor = torch.from_numpy(canvas).permute(2, 0, 1).float().div(255.0).unsqueeze(0)
        probs, _, scores = engine(tensor)
        probs[0, 0].to("cpu", torch.float32).numpy()
        float(scores.reshape(-1)[0].item())
        return (time.perf_counter() - start) * 1000.0

    for canvas in canvases[:warmup]:
        run(canvas)
    times = np.asarray([run(canvas) for canvas in canvases])
    p50, p95 = np.percentile(times, [50, 95]).tolist()
    return {"frames": len(times), "p50_ms": p50, "p95_ms": p95, "fps_p50": 1000.0 / max(p50, 1e-6)}


def cap_per_cell(records: list, cells: list[str], limit: int) -> tuple[list, list[str]]:
    if not limit:
        return records, cells
    seen: dict[tuple, int] = {}
    keep = []
    for i, (record, cell) in enumerate(zip(records, cells, strict=True)):
        key = (cell, record.label)
        seen[key] = seen.get(key, 0) + 1
        if seen[key] <= limit:
            keep.append(i)
    return [records[i] for i in keep], [cells[i] for i in keep]


def _fmt(value: float | None, pct: bool = True) -> str:
    if value is None:
        return "n/a"
    return f"{value * 100:.1f}" if pct else f"{value:.3f}"


def selection_table(report: dict) -> str:
    head = (
        "| Candidate | thr@5 | thr@1 | preP J | AUROC | COCO FPR@5 | Phys/Web/Motion worst "
        "| Confirm TPR@5/FPR@5 | Confirm worst | p50/p95 ms | FP16 |"
    )
    lines = [head, "|---" * 11 + "|"]
    for name, e in report.items():
        val, st, cf = e["val"], e["stress"], e["confirm"]
        worst = "/".join(_fmt(st[s]["worst_recall"]) for s in STRESS)
        conf = cf["val_confirm"]
        cworst = min(
            (c["worst_tpr_at_5"] for c in cf.values() if c["worst_tpr_at_5"] is not None),
            default=None,
        )
        bench = e.get("bench")
        ms = f"{bench['p50_ms']:.1f}/{bench['p95_ms']:.1f}" if bench else "skipped"
        fp16 = e.get("fp16", {}).get("all_finite")
        lines.append(
            f"| {name} | {val['thr_at_5']:.3f} | {val['thr_at_1']:.3f} | {val['preP_J']:.4f} "
            f"| {_fmt(val['mean_auroc'], False)} | {_fmt(val['clean_coco_fpr_at_5'])} | {worst} "
            f"| {_fmt(conf['tpr_at_5'])}/{_fmt(conf['fpr_at_5'])} | {_fmt(cworst)} | {ms} "
            f"| {'skipped' if fp16 is None else ('ok' if fp16 else 'FAIL')} |"
        )
    return "\n".join(lines)
