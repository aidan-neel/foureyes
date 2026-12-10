"""Split-locked COCO benchmark for photorealistic cloth-drape patches."""

from __future__ import annotations

import gc
import json
import time
from collections import defaultdict
from pathlib import Path
from typing import Literal

import torch

from yolo_patch_forge.attacks.losses import compute_nps_loss, compute_tv_loss
from yolo_patch_forge.attacks.patch_io import load_patch_tensor
from yolo_patch_forge.config import PrinterConfig
from yolo_patch_forge.models.yolo_adapter import DifferentiableYOLO
from yolo_patch_forge.photoreal import frozen as _frozen
from yolo_patch_forge.photoreal.coco_photos import (
    PhotoSplitManifest,
    prepare_fni_photo,
    prepare_fpi_photo,
)
from yolo_patch_forge.photoreal.compositor import composite_fni_batch, composite_fpi_batch
from yolo_patch_forge.photoreal.config import AttackObjective, CompositeConfig, PhotorealBenchConfig
from yolo_patch_forge.photoreal.drape_render import BakedDrape
from yolo_patch_forge.photoreal.objectives import (
    _matched_person_conf,
    _on_cloth_person_conf,
    _predict_frames,
    _target_count,
    compute_ink_coverage,
    epson_paper_white_ref,
)
from yolo_patch_forge.sim3d.epson_matte import compute_epson_gamut_loss
from yolo_patch_forge.sim3d.isp import apply_printer_model

_EVAL_BATCH_SIZE = 4
BoxXYXY = tuple[float, float, float, float]
BenchmarkSplit = Literal["val", "test"]
Frames = list[torch.Tensor]
Boxes = list[BoxXYXY]
_EvalData = tuple[list[int], Frames, Frames, Frames, Boxes, Boxes, Frames | None, Boxes | None]

FrozenCandidate = _frozen.FrozenCandidate
create_real_person_baseline_crop = _frozen.create_real_person_baseline_crop
freeze_candidate = _frozen.freeze_candidate
guard_and_mark_frozen_test = _frozen.guard_and_mark_frozen_test
mark_frozen_test_scored = _frozen.mark_frozen_test_scored
sha256_file = _frozen.sha256_file


def _clear_cuda(device: str) -> None:
    gc.collect()
    if device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.empty_cache()


def _comp_cfg(cfg: PhotorealBenchConfig) -> CompositeConfig:
    return cfg.composite.model_copy(
        update={
            "deterministic": True,
            "jpeg_prob": 0.0,
            "fpi_physical_side_cm": cfg.fpi_physical_side_cm,
            "fni_mode": cfg.composite.fni_mode,
        }
    )


def _prepare_fni_eval_data(
    manifest: PhotoSplitManifest,
    drapes: list[BakedDrape],
    coco_dir: Path,
    patch: torch.Tensor,
    control: torch.Tensor,
    printer: PrinterConfig,
    cfg: PhotorealBenchConfig,
    split: BenchmarkSplit,
) -> _EvalData:
    records = list(manifest.fni_val if split == "val" else manifest.fni_test)
    if not records or not drapes:
        raise ValueError(f"FNI {split} photos and torso drapes must be non-empty")
    clean: list[torch.Tensor] = []
    patched: list[torch.Tensor] = []
    benign: list[torch.Tensor] = []
    gt_boxes: list[BoxXYXY] = []
    comp = _comp_cfg(cfg)
    for start in range(0, len(records), _EVAL_BATCH_SIZE):
        batch = records[start : start + _EVAL_BATCH_SIZE]
        photos = [
            prepare_fni_photo(rec, coco_dir, cfg.img_size, remove_shirt_logo=comp.remove_shirt_logo)
            for rec in batch
        ]
        batch_drapes = [drapes[(start + i) % len(drapes)] for i in range(len(photos))]
        clean.extend(photo.image_srgb for photo in photos)
        gt_boxes.extend(photo.gt_person_box for photo in photos)
        with torch.no_grad():
            patched_frames, _ = composite_fni_batch(patch, photos, batch_drapes, printer, comp)
            control_frames, _ = composite_fni_batch(control, photos, batch_drapes, printer, comp)
        patched.extend(patched_frames.detach().cpu().unbind(0))
        benign.extend(control_frames.detach().cpu().unbind(0))
    return [r.image_id for r in records], clean, patched, benign, gt_boxes, [], None, None


def _prepare_fpi_eval_data(
    manifest: PhotoSplitManifest,
    drapes: list[BakedDrape],
    coco_dir: Path,
    patch: torch.Tensor,
    control: torch.Tensor,
    person: torch.Tensor | None,
    printer: PrinterConfig,
    cfg: PhotorealBenchConfig,
    split: BenchmarkSplit,
) -> _EvalData:
    records = list(manifest.fpi_val if split == "val" else manifest.fpi_test)
    if not records or not drapes:
        raise ValueError(f"FPI {split} photos and cloth drapes must be non-empty")
    frames: dict[str, list[torch.Tensor]] = defaultdict(list)
    boxes: dict[str, list[BoxXYXY]] = defaultdict(list)
    comp = _comp_cfg(cfg)
    for start in range(0, len(records), _EVAL_BATCH_SIZE):
        batch = records[start : start + _EVAL_BATCH_SIZE]
        photos = [prepare_fpi_photo(rec, coco_dir, cfg.img_size) for rec in batch]
        batch_drapes = [drapes[(start + i) % len(drapes)] for i in range(len(photos))]
        frames["clean"].extend(photo.image_srgb for photo in photos)
        arms = [("patched", patch), ("control", control)]
        if person is not None:
            arms.append(("person", person))
        with torch.no_grad():
            for name, tensor in arms:
                arm_frames, _, arm_boxes = composite_fpi_batch(
                    tensor, photos, batch_drapes, printer, comp
                )
                frames[name].extend(arm_frames.detach().cpu().unbind(0))
                boxes[name].extend(arm_boxes)
    return (
        [r.image_id for r in records],
        frames["clean"],
        frames["patched"],
        frames["control"],
        boxes["patched"],
        boxes["control"],
        frames["person"] if person is not None else None,
        boxes["person"] if person is not None else None,
    )


def _fni_metrics(
    detector: DifferentiableYOLO,
    data: _EvalData,
    cfg: PhotorealBenchConfig,
    device: str,
    threshold: float,
    suffix: str = "",
) -> dict[str, float | int]:
    _, clean, patched, control, gt_boxes, _, _, _ = data
    dets = [
        _predict_frames(detector, frames, cfg, device, threshold)
        for frames in (clean, control, patched)
    ]
    rows = [
        tuple(_matched_person_conf(d, gt, cfg) for d in det)
        for det, gt in zip(zip(*dets, strict=True), gt_boxes, strict=True)
    ]
    cols = list(zip(*rows, strict=True))
    hits = [sum(v > 0.0 for v in col) for col in cols]
    recalls = [hit / len(rows) for hit in hits]
    denom = max(hits[0], 1)
    asr = sum(r[0] > 0.0 and r[2] <= 0.0 for r in rows) / denom
    control_asr = sum(r[0] > 0.0 and r[1] <= 0.0 for r in rows) / denom
    metrics: dict[str, float | int] = {
        f"clean_recall{suffix}": round(recalls[0], 4),
        f"control_recall{suffix}": round(recalls[1], 4),
        f"patched_recall{suffix}": round(recalls[2], 4),
        f"recall_drop{suffix}": round(recalls[0] - recalls[2], 4),
        f"control_recall_drop{suffix}": round(recalls[0] - recalls[1], 4),
        f"asr_on_clean_hits{suffix}": round(asr, 4),
        f"control_asr_on_clean_hits{suffix}": round(control_asr, 4),
    }
    if suffix:
        return metrics
    means = [sum(col) / max(hit, 1) for col, hit in zip(cols, hits, strict=True)]
    return metrics | {
        "mean_clean_matched_conf": round(means[0], 4),
        "mean_control_matched_conf": round(means[1], 4),
        "mean_patched_matched_conf": round(means[2], 4),
        "mean_conf_drop": round(means[0] - means[2], 4),
    }


def _eval_fpi_model(
    detector: DifferentiableYOLO, data: _EvalData, cfg: PhotorealBenchConfig, device: str
) -> dict[str, float | int]:
    image_ids, clean, patched, control, p_boxes, c_boxes, person, person_boxes = data
    count = len(image_ids)
    arms: dict[str, tuple[Frames, Boxes]] = {
        "patched": (patched, p_boxes),
        "control": (control, c_boxes),
    }
    if person is not None and person_boxes is not None:
        arms["person_baseline"] = (person, person_boxes)
    stats: dict[str, tuple[float, float, float]] = {}
    for name, (frames, boxes) in arms.items():
        det = _predict_frames(detector, frames, cfg, device, cfg.conf_threshold)
        confs = [_on_cloth_person_conf(det[i], boxes[i], cfg) for i in range(count)]
        counts = [_target_count(det[i], cfg) for i in range(count)]
        stats[name] = (
            sum(c > 0.0 for c in confs) / count,
            sum(confs) / count,
            sum(counts) / count,
        )
    clean_dets = _predict_frames(detector, clean, cfg, device, cfg.conf_threshold)
    clean_mean = sum(_target_count(d, cfg) for d in clean_dets) / count
    person_stats = stats.get("person_baseline", (0.0, 0.0, 0.0))
    return {
        "hallucination_rate": round(stats["patched"][0], 4),
        "person_baseline_hallucination_rate": round(person_stats[0], 4),
        "control_hallucination_rate": round(stats["control"][0], 4),
        "mean_patched_on_cloth_conf": round(stats["patched"][1], 4),
        "mean_person_baseline_on_cloth_conf": round(person_stats[1], 4),
        "mean_control_on_cloth_conf": round(stats["control"][1], 4),
        "mean_person_boxes_patched": round(stats["patched"][2], 4),
        "mean_person_boxes_person_baseline": round(person_stats[2], 4),
        "mean_person_boxes_control": round(stats["control"][2], 4),
        "mean_person_boxes_clean": round(clean_mean, 4),
    }


def run_photoreal_benchmark(
    patch_path: Path,
    manifest: PhotoSplitManifest,
    drapes: list[BakedDrape],
    coco_dir: Path,
    cfg: PhotorealBenchConfig,
    *,
    split: BenchmarkSplit = "val",
    person_baseline_path: Path | None = None,
    weights_dir: Path = Path("weights"),
    device: str = "cuda",
    save_json: Path | None = None,
) -> dict[str, object]:
    manifest.verify_disjoint()
    if person_baseline_path is not None and cfg.objective != "fpi":
        raise ValueError("person_baseline_path is only supported for FPI benchmarks")
    started = time.perf_counter()
    side_cm = cfg.fpi_physical_side_cm if cfg.objective == "fpi" else 34.0
    printer = PrinterConfig(
        profile="epson_enhanced_matte", physical_width_cm=side_cm, physical_height_cm=side_cm
    )
    patch = load_patch_tensor(patch_path, device=device).float()
    paper_white = epson_paper_white_ref(printer, patch.device)
    printed = apply_printer_model(patch, printer, None, deterministic=True)
    ink_cmyk, ink_luma = compute_ink_coverage(printed, paper_white)
    control = torch.full((1, 3, 256, 256), 0.5, device=device)
    person = (
        load_patch_tensor(person_baseline_path, 256, device).float()
        if person_baseline_path is not None
        else None
    )
    data = (
        _prepare_fni_eval_data(manifest, drapes, coco_dir, patch, control, printer, cfg, split)
        if cfg.objective == "fni"
        else _prepare_fpi_eval_data(
            manifest, drapes, coco_dir, patch, control, person, printer, cfg, split
        )
    )
    _clear_cuda(device)

    per_model: dict[str, dict[str, float | int]] = {}
    for model_name in cfg.eval_models:
        detector = DifferentiableYOLO(model_name, weights_dir=weights_dir, device=device)
        if cfg.objective == "fni":
            metrics = _fni_metrics(detector, data, cfg, device, cfg.conf_threshold)
            metrics.update(
                _fni_metrics(detector, data, cfg, device, cfg.fni_secondary_conf_threshold, "_050")
            )
            per_model[model_name] = metrics
        else:
            per_model[model_name] = _eval_fpi_model(detector, data, cfg, device)
        del detector
        _clear_cuda(device)

    report: dict[str, object] = {
        "patch": str(patch_path),
        "objective": cfg.objective,
        "split": split,
        "printer_profile": printer.profile,
        "physical_side_cm": side_cm,
        "conf_threshold": cfg.conf_threshold,
        "image_count": len(data[0]),
        "image_ids": data[0],
        "person_baseline": str(person_baseline_path) if person_baseline_path else None,
        "elapsed_s": round(time.perf_counter() - started, 1),
        "tv_loss": round(float(compute_tv_loss(patch).item()), 4),
        "nps_loss": round(float(compute_nps_loss(patch).item()), 4),
        "epson_gamut_loss": round(float(compute_epson_gamut_loss(patch).item()), 4),
        "ink_coverage_cmyk": round(float(ink_cmyk.item()), 4),
        "ink_coverage_luma": round(float(ink_luma.item()), 4),
        "per_model": per_model,
    }
    if save_json is not None:
        save_json.parent.mkdir(parents=True, exist_ok=True)
        save_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def _fpi_sweep_arms(metrics: object) -> dict[str, dict[str, object]]:
    if not isinstance(metrics, dict):
        raise TypeError("per-model metrics must be a mapping")
    names = {
        "adversarial_patch": "patched",
        "real_person_baseline": "person_baseline",
        "gray_control": "control",
    }
    out: dict[str, dict[str, object]] = {}
    for arm, prefix in names.items():
        rate = "hallucination_rate" if prefix == "patched" else f"{prefix}_hallucination_rate"
        out[arm] = {
            "hallucination_rate": metrics[rate],
            "mean_person_boxes": metrics[f"mean_person_boxes_{prefix}"],
            "mean_on_cloth_conf": metrics[f"mean_{prefix}_on_cloth_conf"],
        }
    return out


def run_fpi_size_sweep(
    patch_path: Path,
    manifest: PhotoSplitManifest,
    drapes: list[BakedDrape],
    coco_dir: Path,
    cfg: PhotorealBenchConfig,
    *,
    person_baseline_path: Path | None = None,
    sizes_cm: tuple[float, ...] = (20.0, 30.0, 45.0, 61.0),
    split: BenchmarkSplit = "val",
    weights_dir: Path = Path("weights"),
    device: str = "cuda",
    save_json: Path | None = None,
) -> dict[str, object]:
    if split != "val":
        raise ValueError("FPI size sweep is only allowed on the val split")
    if cfg.objective != "fpi":
        raise ValueError("FPI size sweep requires objective='fpi'")

    results: dict[str, object] = {}
    for size_cm in sizes_cm:
        size_cfg = cfg.model_copy(
            update={
                "fpi_physical_side_cm": size_cm,
                "composite": cfg.composite.model_copy(update={"fpi_physical_side_cm": size_cm}),
            }
        )
        report = run_photoreal_benchmark(
            patch_path,
            manifest,
            drapes,
            coco_dir,
            size_cfg,
            split="val",
            person_baseline_path=person_baseline_path,
            weights_dir=weights_dir,
            device=device,
        )
        per_model = report["per_model"]
        if not isinstance(per_model, dict):
            raise TypeError("benchmark report is missing per-model metrics")
        results[f"{size_cm:g}"] = {
            "per_model": {
                str(model): _fpi_sweep_arms(metrics) for model, metrics in per_model.items()
            }
        }

    sweep: dict[str, object] = {
        "objective": "fpi",
        "split": "val",
        "sizes_cm": list(sizes_cm),
        "results": results,
    }
    if save_json is not None:
        save_json.parent.mkdir(parents=True, exist_ok=True)
        save_json.write_text(json.dumps(sweep, indent=2), encoding="utf-8")
    return sweep


def compositor_variants(side_cm: float) -> dict[str, CompositeConfig]:
    v1 = CompositeConfig(
        deterministic=True,
        match_blur=False,
        match_noise=False,
        jpeg_prob=0.0,
        fni_shading_contrast=1.0,
        fpi_render_hardware=False,
        fpi_use_depth_occlusion=False,
        color_spill_strength=0.08,
        fpi_physical_side_cm=side_cm,
    )
    v2 = CompositeConfig(deterministic=True, fpi_physical_side_cm=side_cm)
    return {"v1_compositor": v1, "v2_realistic": v2}


def fni_v4_vs_v5_variants(side_cm: float) -> dict[str, CompositeConfig]:
    base = CompositeConfig(deterministic=True, jpeg_prob=0.0, fpi_physical_side_cm=side_cm)
    return {
        "fni_v4": base.model_copy(update={"fni_mode": "v4"}),
        "fni_v5": base.model_copy(update={"fni_mode": "v5"}),
    }


def _attack_summary(per_model: object, objective: AttackObjective) -> dict[str, object]:
    if not isinstance(per_model, dict):
        raise TypeError("benchmark report is missing per-model metrics")
    out: dict[str, object] = {}
    for model, metrics in per_model.items():
        if not isinstance(metrics, dict):
            raise TypeError("per-model metrics must be a mapping")
        if objective == "fni":
            out[str(model)] = {
                "recall@0.25": metrics["patched_recall"],
                "recall@0.50": metrics["patched_recall_050"],
                "mean_conf": metrics["mean_patched_matched_conf"],
                "mean_conf_drop": metrics["mean_conf_drop"],
                "control_conf": metrics["mean_control_matched_conf"],
            }
        else:
            out[str(model)] = {
                "hallucination_rate": metrics["hallucination_rate"],
                "mean_on_cloth_conf": metrics["mean_patched_on_cloth_conf"],
                "mean_person_boxes": metrics["mean_person_boxes_patched"],
            }
    return out


# fmt: off
def compare_v1_vs_v2_on_val(
    patch_path: Path, manifest: PhotoSplitManifest, drapes: list[BakedDrape], coco_dir: Path,
    cfg: PhotorealBenchConfig, *, split: BenchmarkSplit = "val",
    weights_dir: Path = Path("weights"), device: str = "cuda", save_json: Path | None = None
) -> dict[str, object]:
    if split != "val":
        raise ValueError("v1-vs-v2 compositor comparison is only allowed on the val split")
    arms: dict[str, object] = {}
    for name, comp in compositor_variants(cfg.fpi_physical_side_cm).items():
        report = run_photoreal_benchmark(
            patch_path, manifest, drapes, coco_dir, cfg.model_copy(update={"composite": comp}),
            split="val", weights_dir=weights_dir, device=device)
        arms[name] = _attack_summary(report["per_model"], cfg.objective)

    comparison: dict[str, object] = {
        "objective": cfg.objective, "split": "val", "patch": str(patch_path), "arms": arms}
    if save_json is not None:
        save_json.parent.mkdir(parents=True, exist_ok=True)
        save_json.write_text(json.dumps(comparison, indent=2), encoding="utf-8")
    return comparison


# fmt: on
# fmt: off
def compare_v4_vs_v5_on_val(
    v4_patch_path: Path, v5_patch_path: Path, manifest: PhotoSplitManifest,
    drapes: list[BakedDrape], coco_dir: Path, weights_dir: Path, cfg: PhotorealBenchConfig,
    *, split: BenchmarkSplit = "val", device: str = "cuda", save_json: Path | None = None
) -> dict[str, object]:
    if split != "val":
        raise ValueError("v4-vs-v5 comparison is only allowed on the val split")
    if cfg.objective != "fni":
        raise ValueError("v4-vs-v5 comparison requires objective='fni'")

    specs = (
        ("v4_patch_on_v4_comp", v4_patch_path, "v4"), ("v5_patch_on_v4_comp", v5_patch_path, "v4"),
        ("v5_patch_on_v5_comp", v5_patch_path, "v5"), ("v4_patch_on_v5_comp", v4_patch_path, "v5"))
    arms: dict[str, object] = {}
    for name, patch, mode in specs:
        comp = cfg.composite.model_copy(
            update={"deterministic": True, "jpeg_prob": 0.0, "fni_mode": mode})
        report = run_photoreal_benchmark(
            patch, manifest, drapes, coco_dir, cfg.model_copy(update={"composite": comp}),
            split="val", weights_dir=weights_dir, device=device)
        arms[name] = _attack_summary(report["per_model"], cfg.objective)

    comparison: dict[str, object] = {
        "objective": "fni", "split": "val", "v4_patch": str(v4_patch_path),
        "v5_patch": str(v5_patch_path), "arms": arms}
    if save_json is not None:
        save_json.parent.mkdir(parents=True, exist_ok=True)
        save_json.write_text(json.dumps(comparison, indent=2), encoding="utf-8")
    return comparison
# fmt: on
