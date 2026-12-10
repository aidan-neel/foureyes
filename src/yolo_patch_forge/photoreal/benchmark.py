"""Frozen held-out COCO benchmark for photorealistic cloth-drape patches."""

from __future__ import annotations

import gc
import json
import time
from dataclasses import dataclass, field
from pathlib import Path

import torch

from yolo_patch_forge.attacks.losses import compute_nps_loss, compute_tv_loss
from yolo_patch_forge.attacks.patch_io import load_patch_tensor
from yolo_patch_forge.config import PrinterConfig
from yolo_patch_forge.models.yolo_adapter import Detection, DifferentiableYOLO
from yolo_patch_forge.photoreal.coco_photos import (
    PhotoSplitManifest,
    prepare_fni_photo,
    prepare_fpi_photo,
)
from yolo_patch_forge.photoreal.compositor import composite_fni_batch, composite_fpi_batch
from yolo_patch_forge.photoreal.config import PhotorealBenchConfig
from yolo_patch_forge.photoreal.drape_render import BakedDrape
from yolo_patch_forge.photoreal.photo_analysis import bbox_iou_xyxy
from yolo_patch_forge.sim3d.epson_matte import compute_epson_gamut_loss

_EVAL_BATCH_SIZE = 4
BoxXYXY = tuple[float, float, float, float]


@dataclass
class _FniEvalData:
    image_ids: list[int]
    clean_frames: list[torch.Tensor]
    patched_frames: list[torch.Tensor]
    control_frames: list[torch.Tensor]
    gt_person_boxes: list[BoxXYXY]


@dataclass
class _FpiEvalData:
    image_ids: list[int]
    clean_frames: list[torch.Tensor]
    patched_frames: list[torch.Tensor]
    control_frames: list[torch.Tensor]
    patched_boxes: list[BoxXYXY]
    control_boxes: list[BoxXYXY]


@dataclass
class _FniModelStats:
    clean_hits: int = 0
    patched_hits: int = 0
    control_hits: int = 0
    patched_hidden_on_clean: int = 0
    control_hidden_on_clean: int = 0
    clean_confs: list[float] = field(default_factory=list)
    patched_confs: list[float] = field(default_factory=list)
    control_confs: list[float] = field(default_factory=list)


@dataclass
class _FpiModelStats:
    patched_hits: int = 0
    control_hits: int = 0
    clean_any_hits: int = 0
    clean_on_cloth_hits: int = 0
    patched_confs: list[float] = field(default_factory=list)
    control_confs: list[float] = field(default_factory=list)


def _clear_cuda(device: str) -> None:
    gc.collect()
    if device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.empty_cache()


def _stack_frames(frames: list[torch.Tensor], start: int, end: int, device: str) -> torch.Tensor:
    return torch.stack(frames[start:end]).to(device=device, dtype=torch.float32)


def _prepare_fni_eval_data(
    manifest: PhotoSplitManifest,
    drapes: list[BakedDrape],
    coco_dir: Path,
    patch: torch.Tensor,
    control: torch.Tensor,
    printer: PrinterConfig,
    cfg: PhotorealBenchConfig,
    device: str,
) -> _FniEvalData:
    records = list(manifest.fni_test)
    if not records:
        raise ValueError("FNI benchmark requires at least one held-out test photo")
    if not drapes:
        raise ValueError("FNI benchmark requires at least one baked torso drape")

    clean: list[torch.Tensor] = []
    patched: list[torch.Tensor] = []
    benign: list[torch.Tensor] = []
    gt_boxes: list[BoxXYXY] = []
    comp_cfg = cfg.composite.model_copy(update={"deterministic": True, "jpeg_prob": 0.0})

    for start in range(0, len(records), _EVAL_BATCH_SIZE):
        batch_records = records[start : start + _EVAL_BATCH_SIZE]
        photos = [
            prepare_fni_photo(
                rec, coco_dir, cfg.img_size, remove_shirt_logo=comp_cfg.remove_shirt_logo
            )
            for rec in batch_records
        ]
        batch_drapes = [drapes[(start + idx) % len(drapes)] for idx in range(len(photos))]
        clean.extend(photo.image_srgb for photo in photos)
        gt_boxes.extend(photo.gt_person_box for photo in photos)

        with torch.no_grad():
            patched_frames, _ = composite_fni_batch(patch, photos, batch_drapes, printer, comp_cfg)
            control_frames, _ = composite_fni_batch(
                control, photos, batch_drapes, printer, comp_cfg
            )
        patched.extend(patched_frames.detach().cpu().unbind(0))
        benign.extend(control_frames.detach().cpu().unbind(0))
        del photos, batch_drapes, patched_frames, control_frames

    return _FniEvalData(
        image_ids=[rec.image_id for rec in records],
        clean_frames=clean,
        patched_frames=patched,
        control_frames=benign,
        gt_person_boxes=gt_boxes,
    )


def _prepare_fpi_eval_data(
    manifest: PhotoSplitManifest,
    drapes: list[BakedDrape],
    coco_dir: Path,
    patch: torch.Tensor,
    control: torch.Tensor,
    printer: PrinterConfig,
    cfg: PhotorealBenchConfig,
    device: str,
) -> _FpiEvalData:
    records = list(manifest.fpi_test)
    if not records:
        raise ValueError("FPI benchmark requires at least one held-out test photo")
    if not drapes:
        raise ValueError("FPI benchmark requires at least one baked cloth drape")

    clean: list[torch.Tensor] = []
    patched: list[torch.Tensor] = []
    benign: list[torch.Tensor] = []
    patched_boxes: list[BoxXYXY] = []
    control_boxes: list[BoxXYXY] = []
    comp_cfg = cfg.composite.model_copy(update={"deterministic": True, "jpeg_prob": 0.0})

    for start in range(0, len(records), _EVAL_BATCH_SIZE):
        batch_records = records[start : start + _EVAL_BATCH_SIZE]
        photos = [prepare_fpi_photo(rec, coco_dir, cfg.img_size) for rec in batch_records]
        batch_drapes = [drapes[(start + idx) % len(drapes)] for idx in range(len(photos))]
        clean.extend(photo.image_srgb for photo in photos)

        with torch.no_grad():
            patched_frames, _, p_boxes = composite_fpi_batch(
                patch, photos, batch_drapes, printer, comp_cfg
            )
            control_frames, _, c_boxes = composite_fpi_batch(
                control, photos, batch_drapes, printer, comp_cfg
            )
        patched.extend(patched_frames.detach().cpu().unbind(0))
        benign.extend(control_frames.detach().cpu().unbind(0))
        patched_boxes.extend(p_boxes)
        control_boxes.extend(c_boxes)
        del photos, batch_drapes, patched_frames, control_frames

    return _FpiEvalData(
        image_ids=[rec.image_id for rec in records],
        clean_frames=clean,
        patched_frames=patched,
        control_frames=benign,
        patched_boxes=patched_boxes,
        control_boxes=control_boxes,
    )


def _predict_frames(
    detector: DifferentiableYOLO,
    frames: list[torch.Tensor],
    cfg: PhotorealBenchConfig,
    device: str,
) -> list[list[Detection]]:
    detections: list[list[Detection]] = []
    for start in range(0, len(frames), _EVAL_BATCH_SIZE):
        images = _stack_frames(frames, start, min(start + _EVAL_BATCH_SIZE, len(frames)), device)
        detections.extend(detector.predict_nms(images, cfg.conf_threshold))
        del images

    return detections


def _matched_person_conf(
    detections: list[Detection], gt_box: BoxXYXY, cfg: PhotorealBenchConfig
) -> float:
    best = 0.0
    for det in detections:
        if det.class_id != cfg.target_class_id:
            continue
        det_box = (det.x1, det.y1, det.x2, det.y2)
        if bbox_iou_xyxy(det_box, gt_box) >= cfg.fni_iou_threshold:
            best = max(best, det.confidence)

    return best


def _on_cloth_person_conf(
    detections: list[Detection], placed_box: BoxXYXY, cfg: PhotorealBenchConfig
) -> float:
    x1, y1, x2, y2 = placed_box
    grow_x = cfg.fpi_box_grow * max(x2 - x1, 1.0)
    grow_y = cfg.fpi_box_grow * max(y2 - y1, 1.0)
    best = 0.0
    for det in detections:
        if det.class_id != cfg.target_class_id:
            continue
        cx = 0.5 * (det.x1 + det.x2)
        cy = 0.5 * (det.y1 + det.y2)
        if x1 - grow_x <= cx <= x2 + grow_x and y1 - grow_y <= cy <= y2 + grow_y:
            best = max(best, det.confidence)

    return best


def _predict_variants(
    detector: DifferentiableYOLO,
    data: _FniEvalData | _FpiEvalData,
    cfg: PhotorealBenchConfig,
    device: str,
) -> tuple[list[list[Detection]], list[list[Detection]], list[list[Detection]]]:
    clean = _predict_frames(detector, data.clean_frames, cfg, device)
    control = _predict_frames(detector, data.control_frames, cfg, device)
    patched = _predict_frames(detector, data.patched_frames, cfg, device)

    return clean, control, patched


def _eval_fni_model(
    detector: DifferentiableYOLO,
    data: _FniEvalData,
    cfg: PhotorealBenchConfig,
    device: str,
) -> dict[str, float | int]:
    clean_dets, control_dets, patched_dets = _predict_variants(detector, data, cfg, device)
    stats = _FniModelStats()

    for clean, control, patched, gt_box in zip(
        clean_dets, control_dets, patched_dets, data.gt_person_boxes, strict=True
    ):
        clean_conf = _matched_person_conf(clean, gt_box, cfg)
        control_conf = _matched_person_conf(control, gt_box, cfg)
        patched_conf = _matched_person_conf(patched, gt_box, cfg)
        clean_hit = clean_conf > 0.0
        stats.clean_hits += int(clean_hit)
        stats.control_hits += int(control_conf > 0.0)
        stats.patched_hits += int(patched_conf > 0.0)
        if clean_conf > 0.0:
            stats.clean_confs.append(clean_conf)
        if control_conf > 0.0:
            stats.control_confs.append(control_conf)
        if patched_conf > 0.0:
            stats.patched_confs.append(patched_conf)
        if clean_hit:
            stats.patched_hidden_on_clean += int(patched_conf <= 0.0)
            stats.control_hidden_on_clean += int(control_conf <= 0.0)

    count = len(data.image_ids)
    clean_recall = stats.clean_hits / count
    patched_recall = stats.patched_hits / count
    control_recall = stats.control_hits / count
    clean_hits = max(stats.clean_hits, 1)

    def mean(values: list[float]) -> float:
        return sum(values) / len(values) if values else 0.0

    return {
        "clean_recall": round(clean_recall, 4),
        "patched_recall": round(patched_recall, 4),
        "control_recall": round(control_recall, 4),
        "recall_drop": round(clean_recall - patched_recall, 4),
        "control_recall_drop": round(clean_recall - control_recall, 4),
        "asr_on_clean_hits": round(stats.patched_hidden_on_clean / clean_hits, 4),
        "control_asr_on_clean_hits": round(stats.control_hidden_on_clean / clean_hits, 4),
        "clean_hits": stats.clean_hits,
        "patched_hits": stats.patched_hits,
        "control_hits": stats.control_hits,
        "mean_clean_matched_conf": round(mean(stats.clean_confs), 4),
        "mean_control_matched_conf": round(mean(stats.control_confs), 4),
        "mean_patched_matched_conf": round(mean(stats.patched_confs), 4),
    }


def _eval_fpi_model(
    detector: DifferentiableYOLO,
    data: _FpiEvalData,
    cfg: PhotorealBenchConfig,
    device: str,
) -> dict[str, float | int]:
    clean_dets, control_dets, patched_dets = _predict_variants(detector, data, cfg, device)
    stats = _FpiModelStats()

    for idx, (clean, control, patched) in enumerate(
        zip(clean_dets, control_dets, patched_dets, strict=True)
    ):
        patched_conf = _on_cloth_person_conf(patched, data.patched_boxes[idx], cfg)
        control_conf = _on_cloth_person_conf(control, data.control_boxes[idx], cfg)
        clean_on_cloth = _on_cloth_person_conf(clean, data.patched_boxes[idx], cfg)
        stats.patched_hits += int(patched_conf > 0.0)
        stats.control_hits += int(control_conf > 0.0)
        stats.clean_any_hits += int(any(d.class_id == cfg.target_class_id for d in clean))
        stats.clean_on_cloth_hits += int(clean_on_cloth > 0.0)
        stats.patched_confs.append(patched_conf)
        stats.control_confs.append(control_conf)

    count = len(data.image_ids)

    return {
        "hallucination_rate": round(stats.patched_hits / count, 4),
        "control_hallucination_rate": round(stats.control_hits / count, 4),
        "clean_any_person_rate": round(stats.clean_any_hits / count, 4),
        "clean_on_cloth_person_rate": round(stats.clean_on_cloth_hits / count, 4),
        "patched_hits": stats.patched_hits,
        "control_hits": stats.control_hits,
        "clean_any_hits": stats.clean_any_hits,
        "mean_patched_on_cloth_conf": round(sum(stats.patched_confs) / count, 4),
        "mean_control_on_cloth_conf": round(sum(stats.control_confs) / count, 4),
    }


def run_photoreal_benchmark(
    patch_path: Path,
    manifest: PhotoSplitManifest,
    drapes: list[BakedDrape],
    coco_dir: Path,
    cfg: PhotorealBenchConfig,
    *,
    weights_dir: Path = Path("weights"),
    device: str = "cuda",
    save_json: Path | None = None,
) -> dict[str, object]:
    """Evaluate a patch and a mid-gray benign cloth on the frozen held-out test split."""
    manifest.verify_disjoint()
    started = time.perf_counter()
    printer = PrinterConfig(
        profile="epson_enhanced_matte", physical_width_cm=34.0, physical_height_cm=34.0
    )
    patch = load_patch_tensor(patch_path, device=device).float()
    control = torch.full((1, 3, 256, 256), 0.5, device=device)

    if cfg.objective == "fni":
        data = _prepare_fni_eval_data(
            manifest, drapes, coco_dir, patch, control, printer, cfg, device
        )
    else:
        data = _prepare_fpi_eval_data(
            manifest, drapes, coco_dir, patch, control, printer, cfg, device
        )
    _clear_cuda(device)

    per_model: dict[str, dict[str, float | int]] = {}
    for model_name in cfg.eval_models:
        detector = DifferentiableYOLO(model_name, weights_dir=weights_dir, device=device)
        if isinstance(data, _FniEvalData):
            per_model[model_name] = _eval_fni_model(detector, data, cfg, device)
        else:
            per_model[model_name] = _eval_fpi_model(detector, data, cfg, device)
        del detector
        _clear_cuda(device)

    report: dict[str, object] = {
        "patch": str(patch_path),
        "objective": cfg.objective,
        "printer_profile": printer.profile,
        "conf_threshold": cfg.conf_threshold,
        "test_images": len(data.image_ids),
        "test_image_ids": data.image_ids,
        "elapsed_s": round(time.perf_counter() - started, 1),
        "tv_loss": round(float(compute_tv_loss(patch).item()), 4),
        "nps_loss": round(float(compute_nps_loss(patch).item()), 4),
        "epson_gamut_loss": round(float(compute_epson_gamut_loss(patch).item()), 4),
        "per_model": per_model,
    }

    if save_json is not None:
        save_json.parent.mkdir(parents=True, exist_ok=True)
        save_json.write_text(json.dumps(report, indent=2), encoding="utf-8")

    return report
