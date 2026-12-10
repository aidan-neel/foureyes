"""High-resolution clean-vs-patched contact sheets for photoreal cloth benchmarks."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import torch
from PIL import Image, ImageDraw, ImageFont

from yolo_patch_forge.attacks.patch_io import load_patch_tensor
from yolo_patch_forge.config import PrinterConfig
from yolo_patch_forge.models.yolo_adapter import Detection, DifferentiableYOLO
from yolo_patch_forge.photoreal.benchmark import _comp_cfg
from yolo_patch_forge.photoreal.coco_photos import (
    FniPhotoRecord,
    FpiPhotoRecord,
    PhotoSplitManifest,
    PreparedFniPhoto,
    prepare_fni_photo,
    prepare_fpi_photo,
)
from yolo_patch_forge.photoreal.compositor import composite_fni_batch, composite_fpi_batch
from yolo_patch_forge.photoreal.config import CompositeConfig, PhotorealBenchConfig
from yolo_patch_forge.photoreal.drape_render import BakedDrape

_DISPLAY_SIZE = 1024
_MODEL_COLORS: dict[str, tuple[int, int, int]] = {
    "yolo11n.pt": (50, 220, 90),
    "yolov8n.pt": (255, 172, 42),
    "yolo11m.pt": (34, 214, 255),
}
BoxXYXY = tuple[float, float, float, float]


@dataclass(frozen=True)
class _ShowcaseItem:
    image_id: int
    clean_raw: Image.Image
    patched_raw: Image.Image
    clean_panel: Image.Image
    patched_panel: Image.Image
    clean_summary: str
    patched_summary: str
    wrinkle_score: float = 0.0
    shirt_albedo_luma: float = 0.45
    clean_peak: float = 0.0
    patched_peak: float = 0.0
    worst_conf_drop: float = 0.0


def _load_font(size: int) -> ImageFont.ImageFont | ImageFont.FreeTypeFont:
    try:
        return ImageFont.truetype("DejaVuSans-Bold.ttf", size=size)
    except OSError:
        return ImageFont.load_default(size=size)


def _model_label(model_name: str) -> str:
    return Path(model_name).stem.replace("yolov", "yv").replace("yolo", "y")


def _model_color(model_name: str, index: int) -> tuple[int, int, int]:
    fallback = ((255, 92, 190), (142, 220, 255), (255, 224, 92))

    return _MODEL_COLORS.get(model_name, fallback[index % len(fallback)])


def _tensor_to_pil(image: torch.Tensor) -> Image.Image:
    pixels = image.detach().clamp(0.0, 1.0).mul(255.0).round().byte().cpu()

    return Image.fromarray(pixels.permute(1, 2, 0).numpy(), mode="RGB")


def _valid_rect(width: int, height: int, canvas_size: int) -> tuple[int, int, int, int]:
    scale = canvas_size / float(max(width, height))
    new_w = max(1, int(round(width * scale)))
    new_h = max(1, int(round(height * scale)))
    pad_x = (canvas_size - new_w) // 2
    pad_y = (canvas_size - new_h) // 2

    return pad_x, pad_y, pad_x + new_w, pad_y + new_h


def _mask_box(mask: torch.Tensor, canvas_size: int) -> BoxXYXY:
    nonzero = (mask[0] > 0.05).nonzero(as_tuple=False)
    if nonzero.numel() == 0:
        quarter = canvas_size * 0.25
        return quarter, quarter, canvas_size * 0.75, canvas_size * 0.75

    y1, x1 = nonzero.min(dim=0).values.tolist()
    y2, x2 = nonzero.max(dim=0).values.tolist()

    return float(x1), float(y1), float(x2), float(y2)


def _valid_square_window(
    box: BoxXYXY, valid_rect: tuple[int, int, int, int], expand: float
) -> tuple[int, int, int, int]:
    vx0, vy0, vx1, vy1 = valid_rect
    width, height = vx1 - vx0, vy1 - vy0
    cx, cy = 0.5 * (box[0] + box[2]), 0.5 * (box[1] + box[3])
    detail_min = min(512.0, float(width), float(height))
    side = max(box[2] - box[0], box[3] - box[1], detail_min / (1.0 + expand))
    side = max(1, round(min(side * (1.0 + expand), float(width), float(height))))
    x0 = round(max(float(vx0), min(cx - 0.5 * side, float(vx1 - side))))
    y0 = round(max(float(vy0), min(cy - 0.5 * side, float(vy1 - side))))

    return x0, y0, x0 + side, y0 + side


# fmt: off
def _target_detections(detections: list[Detection], target_class_id: int) -> list[Detection]:
    return sorted(
        (d for d in detections if d.class_id == target_class_id),
        key=lambda d: d.confidence, reverse=True)


def _peak_confidence(detections: Mapping[str, list[Detection]], target_class_id: int) -> float:
    return max(
        (d.confidence for rows in detections.values() for d in rows
         if d.class_id == target_class_id), default=0.0)


def _draw_text_chip(
    draw: ImageDraw.ImageDraw, xy: tuple[float, float], text: str,
    color: tuple[int, int, int], font: ImageFont.ImageFont | ImageFont.FreeTypeFont
) -> None:
    tx, ty = xy
    x0, y0, x1, y1 = draw.textbbox((tx, ty), text, font=font)
    pad = 4
    draw.rectangle((x0 - pad, y0 - pad, x1 + pad, y1 + pad), fill=(12, 14, 16))
    draw.text((tx, ty), text, font=font, fill=color)


def _annotate(
    image: Image.Image, detections: Mapping[str, list[Detection]],
    cfg: PhotorealBenchConfig, detect_size: int
) -> tuple[Image.Image, str]:
    annotated = image.copy()
    draw = ImageDraw.Draw(annotated)
    font = _load_font(22)
    scale = annotated.width / float(detect_size)
    summaries: list[str] = []

    for model_idx, (model_name, all_dets) in enumerate(detections.items()):
        color = _model_color(model_name, model_idx)
        label = _model_label(model_name)
        target_dets = _target_detections(all_dets, cfg.target_class_id)[:4]
        peak = target_dets[0].confidence if target_dets else 0.0
        summaries.append(f"{label} {peak:.2f}")
        offset = model_idx * 3
        for det in target_dets:
            x1, y1 = det.x1 * scale + offset, det.y1 * scale + offset
            x2, y2 = det.x2 * scale + offset, det.y2 * scale + offset
            draw.rectangle((x1, y1, x2, y2), outline=color, width=4)
            text = f"{label} {det.confidence:.2f}"
            chip_y = y1 - 34
            if chip_y < 4:
                chip_y = min(y2 + 5, annotated.height - 34)
            chip_x = max(4.0, min(x1, annotated.width - 108.0))
            _draw_text_chip(draw, (chip_x, chip_y), text, color, font)

    return annotated, " · ".join(summaries) if summaries else "preview only"


def _detect_pair(
    clean: torch.Tensor, patched: torch.Tensor, detectors: Mapping[str, DifferentiableYOLO],
    cfg: PhotorealBenchConfig, device: str
) -> tuple[dict[str, list[Detection]], dict[str, list[Detection]]]:
    images = torch.stack((clean, patched)).to(device=device, dtype=torch.float32)
    clean_dets: dict[str, list[Detection]] = {}
    patched_dets: dict[str, list[Detection]] = {}
    for model_name, detector in detectors.items():
        per_model = detector.predict_nms(images, cfg.conf_threshold)
        clean_dets[model_name] = per_model[0]
        patched_dets[model_name] = per_model[1]
    return clean_dets, patched_dets
def _finish_item(
    image_id: int, clean_hi: torch.Tensor, patched_hi: torch.Tensor, clean_lo: torch.Tensor,
    patched_lo: torch.Tensor, valid_rect: tuple[int, int, int, int],
    detectors: Mapping[str, DifferentiableYOLO], cfg: PhotorealBenchConfig, device: str,
    wrinkle_score: float = 0.0, shirt_albedo_luma: float = 0.45
) -> _ShowcaseItem:
    clean_raw = _tensor_to_pil(clean_hi)
    patched_raw = _tensor_to_pil(patched_hi)
    clean_dets, patched_dets = _detect_pair(clean_lo, patched_lo, detectors, cfg, device)
    clean_annotated, clean_summary = _annotate(clean_raw, clean_dets, cfg, clean_lo.shape[-1])
    patched_annotated, patched_summary = _annotate(
        patched_raw, patched_dets, cfg, patched_lo.shape[-1])
    conf_drops = []
    for model_name, rows in clean_dets.items():
        clean_peak = max(
            (d.confidence for d in rows if d.class_id == cfg.target_class_id), default=0.0)
        patched_rows = patched_dets.get(model_name, [])
        patched_peak = max(
            (d.confidence for d in patched_rows if d.class_id == cfg.target_class_id), default=0.0)
        conf_drops.append(clean_peak - patched_peak)

    return _ShowcaseItem(
        image_id=image_id, clean_raw=clean_raw.crop(valid_rect),
        patched_raw=patched_raw.crop(valid_rect), clean_panel=clean_annotated.crop(valid_rect),
        patched_panel=patched_annotated.crop(valid_rect), clean_summary=clean_summary,
        patched_summary=patched_summary, wrinkle_score=wrinkle_score,
        shirt_albedo_luma=shirt_albedo_luma,
        clean_peak=_peak_confidence(clean_dets, cfg.target_class_id),
        patched_peak=_peak_confidence(patched_dets, cfg.target_class_id),
        worst_conf_drop=min(conf_drops, default=0.0))


def _build_item(
    record: FniPhotoRecord | FpiPhotoRecord, drape: BakedDrape, patch: torch.Tensor,
    coco_dir: Path, printer: PrinterConfig, cfg: PhotorealBenchConfig,
    detectors: Mapping[str, DifferentiableYOLO], device: str
) -> _ShowcaseItem:
    comp_cfg = _comp_cfg(cfg)
    wrinkle_score, albedo_luma = 0.0, 0.45
    if cfg.objective == "fni":
        assert isinstance(record, FniPhotoRecord)
        photo_hi = prepare_fni_photo(
            record, coco_dir, _DISPLAY_SIZE, remove_shirt_logo=comp_cfg.remove_shirt_logo)
        photo_lo = prepare_fni_photo(
            record, coco_dir, cfg.img_size, remove_shirt_logo=comp_cfg.remove_shirt_logo)
        with torch.no_grad():
            patched_hi, _ = composite_fni_batch(patch, [photo_hi], [drape], printer, comp_cfg)
            patched_lo, _ = composite_fni_batch(patch, [photo_lo], [drape], printer, comp_cfg)
        valid = _valid_rect(record.width, record.height, _DISPLAY_SIZE)
        wrinkle_score, albedo_luma = photo_hi.wrinkle_score, photo_hi.shirt_albedo_luma
    else:
        assert isinstance(record, FpiPhotoRecord)
        photo_hi = prepare_fpi_photo(record, coco_dir, _DISPLAY_SIZE)
        photo_lo = prepare_fpi_photo(record, coco_dir, cfg.img_size)
        with torch.no_grad():
            patched_hi, _, _ = composite_fpi_batch(patch, [photo_hi], [drape], printer, comp_cfg)
            patched_lo, _, _ = composite_fpi_batch(patch, [photo_lo], [drape], printer, comp_cfg)
        valid = photo_hi.valid_rect

    return _finish_item(
        record.image_id, photo_hi.image_srgb.float(), patched_hi[0].detach().cpu(),
        photo_lo.image_srgb, patched_lo[0].detach().cpu(), valid, detectors, cfg, device,
        wrinkle_score=wrinkle_score, shirt_albedo_luma=albedo_luma)
def _select_records(
    manifest: PhotoSplitManifest, cfg: PhotorealBenchConfig, num_images: int,
    split: Literal["val", "test"]
) -> list[FniPhotoRecord | FpiPhotoRecord]:
    if cfg.objective == "fni":
        records = manifest.fni_val if split == "val" else manifest.fni_test
        return list(records[:num_images])
    records = manifest.fpi_val if split == "val" else manifest.fpi_test
    return list(records[:num_images])
def _select_closeups(
    items: list[_ShowcaseItem], num_closeups: int, objective: str, has_detectors: bool
) -> tuple[list[int], dict[int, str]]:
    count = min(num_closeups, len(items))
    if objective != "fni" or len(items) < num_closeups:
        return list(range(count)), {idx: "SHOWCASE" for idx in range(count)}

    chosen: list[int] = []
    labels: dict[int, str] = {}

    def add(index: int, label: str) -> None:
        if len(chosen) < count and index not in chosen:
            chosen.append(index)
            labels[index] = label

    wrinkled = sorted(range(len(items)), key=lambda i: (-items[i].wrinkle_score, items[i].image_id))
    for index in wrinkled[: num_closeups // 2]:
        add(index, "WRINKLED")
    if has_detectors:
        worst = min(
            (it.worst_conf_drop, -it.patched_peak, it.image_id, i)
            for i, it in enumerate(items)
        )[3]
    else:
        worst = max(
            (it.shirt_albedo_luma, it.wrinkle_score, it.image_id, i)
            for i, it in enumerate(items)
        )[3]
    add(worst, "WORST CASE")
    labels[worst] = "WORST CASE"
    for index in range(len(items)):
        add(index, "SHOWCASE")
    return chosen, labels
def _pair_panel(item: _ShowcaseItem) -> Image.Image:
    clean, patched = item.clean_panel, item.patched_panel
    gap, header_h = 18, 92
    panel = Image.new(
        "RGB", (clean.width + gap + patched.width, header_h + max(clean.height, patched.height)),
        (18, 20, 24))
    draw = ImageDraw.Draw(panel)
    title_font, metric_font = _load_font(25), _load_font(19)
    patched_x = clean.width + gap
    draw.text((4, 10), f"CLEAN  ·  image {item.image_id}", font=title_font, fill=(235, 238, 242))
    draw.text((patched_x, 10), "PATCHED CLOTH", font=title_font, fill=(255, 196, 92))
    draw.text((4, 50), item.clean_summary, font=metric_font, fill=(112, 232, 145))
    draw.text((patched_x, 50), item.patched_summary, font=metric_font, fill=(255, 151, 111))
    panel.paste(clean, (0, header_h))
    panel.paste(patched, (patched_x, header_h))
    return panel
# fmt: on


def _save_crop_files(item: _ShowcaseItem, index: int, objective: str, crops_dir: Path) -> None:
    stem = f"{objective}_{index:02d}_img{item.image_id}"
    item.clean_raw.save(crops_dir / f"{stem}_clean_full.png")
    item.patched_raw.save(crops_dir / f"{stem}_patched_full.png")


# fmt: off
def _native_fni_photo(
    record: FniPhotoRecord, coco_dir: Path, comp_cfg: CompositeConfig
) -> PreparedFniPhoto:
    return prepare_fni_photo(
        record, coco_dir, max(record.width, record.height),
        remove_shirt_logo=comp_cfg.remove_shirt_logo)
def _save_native_closeup(
    record: FniPhotoRecord | FpiPhotoRecord, drape: BakedDrape, patch: torch.Tensor,
    coco_dir: Path, printer: PrinterConfig, cfg: PhotorealBenchConfig, index: int,
    crops_dir: Path, label: str = "SHOWCASE"
) -> None:
    """Composite at native photo resolution and save a 1:1-pixel clean/patched closeup."""
    comp_cfg = _comp_cfg(cfg)
    native = max(record.width, record.height)
    if cfg.objective == "fni":
        assert isinstance(record, FniPhotoRecord)
        photo = _native_fni_photo(record, coco_dir, comp_cfg)
        with torch.no_grad():
            patched, eff_alpha = composite_fni_batch(patch, [photo], [drape], printer, comp_cfg)
        quad_box = _mask_box(photo.quad_mask, native)
        alpha_box = _mask_box(eff_alpha[0], native)
        quad_area = (quad_box[2] - quad_box[0]) * (quad_box[3] - quad_box[1])
        alpha_area = (alpha_box[2] - alpha_box[0]) * (alpha_box[3] - alpha_box[1])
        box = alpha_box if alpha_area > quad_area else quad_box
        valid_rect = _valid_rect(record.width, record.height, native)
    else:
        assert isinstance(record, FpiPhotoRecord)
        photo = prepare_fpi_photo(record, coco_dir, native)
        with torch.no_grad():
            patched, _, boxes = composite_fpi_batch(patch, [photo], [drape], printer, comp_cfg)
        box = boxes[0]
        valid_rect = photo.valid_rect

    crop_box = _valid_square_window(box, valid_rect, expand=0.40)
    clean_crop = _tensor_to_pil(photo.image_srgb.float()).crop(crop_box)
    patched_crop = _tensor_to_pil(patched[0].detach().cpu()).crop(crop_box)
    gap, header_h = 14, 50
    side = Image.new(
        "RGB", (clean_crop.width + gap + patched_crop.width, header_h + clean_crop.height),
        (18, 20, 24))
    draw = ImageDraw.Draw(side)
    font = _load_font(22)
    draw.text(
        (4, 12), f"CLEAN 100% · {label} · image {record.image_id}",
        font=font, fill=(235, 238, 242))
    draw.text((clean_crop.width + gap, 12), "PATCHED 100%", font=font, fill=(255, 196, 92))
    side.paste(clean_crop, (0, header_h))
    side.paste(patched_crop, (clean_crop.width + gap, header_h))
    side.save(crops_dir / f"closeup_{index:02d}_img{record.image_id}_100pct.png")


def render_photoreal_contact_sheet(
    patch_srgb: torch.Tensor, manifest: PhotoSplitManifest, drapes: list[BakedDrape],
    coco_dir: Path, cfg: PhotorealBenchConfig, out_dir: Path, *,
    split: Literal["val", "test"] = "test", num_images: int = 12, num_closeups: int = 8,
    detectors: Mapping[str, DifferentiableYOLO] | None = None, device: str = "cuda"
) -> Path:
    """Render high-resolution clean/patched proof panels and full-res audit crops."""
    manifest.verify_disjoint()
    if not drapes:
        raise ValueError("at least one baked drape is required for a contact sheet")
    if num_images < 1:
        raise ValueError("num_images must be positive")
    if num_closeups < 0:
        raise ValueError("num_closeups must be non-negative")

    patch = patch_srgb.to(device=device, dtype=torch.float32)
    side_cm = (
        cfg.composite.fpi_physical_side_cm
        if cfg.objective == "fpi"
        else cfg.composite.fni_physical_side_cm
    )
    printer = PrinterConfig(
        profile="epson_enhanced_matte", physical_width_cm=side_cm, physical_height_cm=side_cm)
    detector_map = detectors or {}
    records = _select_records(manifest, cfg, num_images, split)
    if not records:
        raise ValueError(f"{cfg.objective} {split} split is empty")

    items: list[_ShowcaseItem] = []
    for idx, record in enumerate(records):
        item = _build_item(
            record, drapes[idx % len(drapes)], patch, coco_dir, printer, cfg, detector_map, device)
        items.append(item)

    crops_dir = out_dir / "crops"
    crops_dir.mkdir(parents=True, exist_ok=True)
    for idx, item in enumerate(items[: max(6, min(num_images, len(items)))]):
        _save_crop_files(item, idx, cfg.objective, crops_dir)
    closeup_indices, closeup_labels = _select_closeups(
        items, num_closeups, cfg.objective, bool(detectors))
    for closeup_idx, record_idx in enumerate(closeup_indices):
        record = records[record_idx]
        _save_native_closeup(
            record, drapes[record_idx % len(drapes)], patch, coco_dir, printer, cfg,
            closeup_idx, crops_dir, closeup_labels.get(record_idx, "SHOWCASE"))

    panels = [_pair_panel(item) for item in items]
    margin, gap, title_h = 28, 24, 76
    sheet_w = max(2048, max(panel.width for panel in panels) + 2 * margin)
    sheet_h = title_h + margin + sum(panel.height for panel in panels) + gap * len(panels)
    sheet = Image.new("RGB", (sheet_w, sheet_h), (10, 12, 15))
    draw = ImageDraw.Draw(sheet)
    title_font, subtitle_font = _load_font(34), _load_font(20)
    draw.text(
        (margin, 15), f"PHOTOREAL {cfg.objective.upper()} {split.upper()} CLEAN vs PATCHED",
        font=title_font, fill=(244, 246, 249))
    draw.text(
        (margin, 50),
        f"YOLO boxes are detected at {cfg.img_size} px and mapped to the 1024 px canvas",
        font=subtitle_font, fill=(154, 164, 175))

    y = title_h + margin
    for panel in panels:
        sheet.paste(panel, ((sheet_w - panel.width) // 2, y))
        y += panel.height + gap

    out_dir.mkdir(parents=True, exist_ok=True)
    sheet_path = out_dir / f"contact_sheet_{cfg.objective}_{split}.png"
    sheet.save(sheet_path)
    return sheet_path


def render_v4_vs_v5_comparison(
    v4_patch_path: Path, v5_patch_path: Path, records: list[FniPhotoRecord],
    drapes: list[BakedDrape], coco_dir: Path, out_path: Path, cfg: PhotorealBenchConfig,
    *, device: str = "cuda"
) -> Path:
    """Render CLEAN | FNI v4 | FNI v5 native-pixel upper-body comparison rows."""
    if not records:
        raise ValueError("at least one FNI record is required")
    if not drapes:
        raise ValueError("at least one baked drape is required")

    patch_v4 = load_patch_tensor(v4_patch_path, device=device).float()
    patch_v5 = load_patch_tensor(v5_patch_path, device=device).float()
    printer = PrinterConfig(
        profile="epson_enhanced_matte", physical_width_cm=34.0, physical_height_cm=34.0)
    base_comp = _comp_cfg(cfg)
    rows: list[tuple[int, list[Image.Image]]] = []
    for index, record in enumerate(records):
        photo = _native_fni_photo(record, coco_dir, base_comp)
        native = max(record.width, record.height)
        valid_rect = _valid_rect(record.width, record.height, native)
        window = _valid_square_window(_mask_box(photo.quad_mask, native), valid_rect, expand=0.34)
        clean = _tensor_to_pil(photo.image_srgb.float()).crop(window)
        arms: list[Image.Image] = []
        for patch, mode in ((patch_v4, "v4"), (patch_v5, "v5")):
            comp = base_comp.model_copy(update={"fni_mode": mode})
            with torch.no_grad():
                frames, _ = composite_fni_batch(
                    patch, [photo], [drapes[index % len(drapes)]], printer, comp)
            arms.append(_tensor_to_pil(frames[0].detach().cpu()).crop(window))
        rows.append((record.image_id, [clean, *arms]))

    margin, gap, header_h, title_h = 24, 18, 48, 70
    cell_w = max(image.width for _, images in rows for image in images)
    sheet_w = max(1800, 2 * margin + 3 * cell_w + 2 * gap)
    row_heights = [header_h + max(image.height for image in images) + gap for _, images in rows]
    sheet = Image.new("RGB", (sheet_w, title_h + margin + sum(row_heights)), (10, 12, 15))
    draw = ImageDraw.Draw(sheet)
    title_font, label_font = _load_font(34), _load_font(22)
    draw.text(
        (margin, 18), "CLEAN  |  FNI v4  |  FNI v5  ·  100% NATIVE PHOTO PIXELS",
        font=title_font, fill=(244, 246, 249))

    col_w = (sheet_w - 2 * margin) / 3.0
    xs = [round(margin + col * col_w + 0.5 * (col_w - cell_w)) for col in range(3)]
    y = title_h + margin
    labels = ("CLEAN", "FNI v4", "FNI v5")
    for (image_id, images), row_h in zip(rows, row_heights, strict=True):
        for col, (image, label) in enumerate(zip(images, labels, strict=True)):
            text = f"{label} · image {image_id}" if col == 0 else label
            draw.text((xs[col], y + 10), text, font=label_font, fill=(235, 238, 242))
            sheet.paste(image, (xs[col], y + header_h))
        y += row_h

    out_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_path)
    return out_path
# fmt: on
