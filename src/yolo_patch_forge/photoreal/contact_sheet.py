"""High-resolution clean-vs-patched contact sheets for photoreal cloth benchmarks."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import torch
from PIL import Image, ImageDraw, ImageFont

from yolo_patch_forge.config import PrinterConfig
from yolo_patch_forge.models.yolo_adapter import Detection, DifferentiableYOLO
from yolo_patch_forge.photoreal.benchmark import _comp_cfg
from yolo_patch_forge.photoreal.coco_photos import (
    FniPhotoRecord,
    FpiPhotoRecord,
    PhotoSplitManifest,
    prepare_fni_photo,
    prepare_fpi_photo,
)
from yolo_patch_forge.photoreal.compositor import composite_fni_batch, composite_fpi_batch
from yolo_patch_forge.photoreal.config import PhotorealBenchConfig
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


def _expanded_square(box: BoxXYXY, width: int, height: int, expand: float) -> BoxXYXY:
    cx = 0.5 * (box[0] + box[2])
    cy = 0.5 * (box[1] + box[3])
    detail_min = min(512.0, float(width), float(height))
    side = max(box[2] - box[0], box[3] - box[1], detail_min / (1.0 + expand))
    side *= 1.0 + expand
    side = min(side, float(width), float(height))
    x1 = max(0.0, min(cx - 0.5 * side, width - side))
    y1 = max(0.0, min(cy - 0.5 * side, height - side))

    return x1, y1, x1 + side, y1 + side


def _target_detections(detections: list[Detection], target_class_id: int) -> list[Detection]:
    return sorted(
        (d for d in detections if d.class_id == target_class_id),
        key=lambda d: d.confidence,
        reverse=True,
    )


def _draw_text_chip(
    draw: ImageDraw.ImageDraw,
    xy: tuple[float, float],
    text: str,
    color: tuple[int, int, int],
    font: ImageFont.ImageFont | ImageFont.FreeTypeFont,
) -> None:
    tx, ty = xy
    x0, y0, x1, y1 = draw.textbbox((tx, ty), text, font=font)
    pad = 4
    draw.rectangle((x0 - pad, y0 - pad, x1 + pad, y1 + pad), fill=(12, 14, 16))
    draw.text((tx, ty), text, font=font, fill=color)


def _annotate(
    image: Image.Image,
    detections: Mapping[str, list[Detection]],
    cfg: PhotorealBenchConfig,
    detect_size: int,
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
            x1 = det.x1 * scale + offset
            y1 = det.y1 * scale + offset
            x2 = det.x2 * scale + offset
            y2 = det.y2 * scale + offset
            draw.rectangle((x1, y1, x2, y2), outline=color, width=4)
            text = f"{label} {det.confidence:.2f}"
            chip_y = y1 - 34
            if chip_y < 4:
                chip_y = min(y2 + 5, annotated.height - 34)
            chip_x = max(4.0, min(x1, annotated.width - 108.0))
            _draw_text_chip(draw, (chip_x, chip_y), text, color, font)

    return annotated, " · ".join(summaries) if summaries else "preview only"


def _detect_pair(
    clean: torch.Tensor,
    patched: torch.Tensor,
    detectors: Mapping[str, DifferentiableYOLO],
    cfg: PhotorealBenchConfig,
    device: str,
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
    image_id: int,
    clean_hi: torch.Tensor,
    patched_hi: torch.Tensor,
    clean_lo: torch.Tensor,
    patched_lo: torch.Tensor,
    valid_rect: tuple[int, int, int, int],
    detectors: Mapping[str, DifferentiableYOLO],
    cfg: PhotorealBenchConfig,
    device: str,
) -> _ShowcaseItem:
    clean_raw = _tensor_to_pil(clean_hi)
    patched_raw = _tensor_to_pil(patched_hi)
    clean_dets, patched_dets = _detect_pair(clean_lo, patched_lo, detectors, cfg, device)
    clean_annotated, clean_summary = _annotate(clean_raw, clean_dets, cfg, clean_lo.shape[-1])
    patched_annotated, patched_summary = _annotate(
        patched_raw, patched_dets, cfg, patched_lo.shape[-1]
    )

    return _ShowcaseItem(
        image_id=image_id,
        clean_raw=clean_raw.crop(valid_rect),
        patched_raw=patched_raw.crop(valid_rect),
        clean_panel=clean_annotated.crop(valid_rect),
        patched_panel=patched_annotated.crop(valid_rect),
        clean_summary=clean_summary,
        patched_summary=patched_summary,
    )


def _build_fni_item(
    record: FniPhotoRecord,
    drape: BakedDrape,
    patch: torch.Tensor,
    coco_dir: Path,
    printer: PrinterConfig,
    cfg: PhotorealBenchConfig,
    detectors: Mapping[str, DifferentiableYOLO],
    device: str,
) -> _ShowcaseItem:
    comp_cfg = _comp_cfg(cfg)
    photo_hi = prepare_fni_photo(
        record, coco_dir, _DISPLAY_SIZE, remove_shirt_logo=comp_cfg.remove_shirt_logo
    )
    photo_lo = prepare_fni_photo(
        record, coco_dir, cfg.img_size, remove_shirt_logo=comp_cfg.remove_shirt_logo
    )
    with torch.no_grad():
        patched_hi, _ = composite_fni_batch(patch, [photo_hi], [drape], printer, comp_cfg)
        patched_lo, _ = composite_fni_batch(patch, [photo_lo], [drape], printer, comp_cfg)

    return _finish_item(
        record.image_id,
        photo_hi.image_srgb.float(),
        patched_hi[0].detach().cpu(),
        photo_lo.image_srgb,
        patched_lo[0].detach().cpu(),
        _valid_rect(record.width, record.height, _DISPLAY_SIZE),
        detectors,
        cfg,
        device,
    )


def _build_fpi_item(
    record: FpiPhotoRecord,
    drape: BakedDrape,
    patch: torch.Tensor,
    coco_dir: Path,
    printer: PrinterConfig,
    cfg: PhotorealBenchConfig,
    detectors: Mapping[str, DifferentiableYOLO],
    device: str,
) -> _ShowcaseItem:
    comp_cfg = _comp_cfg(cfg)
    photo_hi = prepare_fpi_photo(record, coco_dir, _DISPLAY_SIZE)
    photo_lo = prepare_fpi_photo(record, coco_dir, cfg.img_size)
    with torch.no_grad():
        patched_hi, _, _ = composite_fpi_batch(patch, [photo_hi], [drape], printer, comp_cfg)
        patched_lo, _, _ = composite_fpi_batch(patch, [photo_lo], [drape], printer, comp_cfg)

    return _finish_item(
        record.image_id,
        photo_hi.image_srgb.float(),
        patched_hi[0].detach().cpu(),
        photo_lo.image_srgb,
        patched_lo[0].detach().cpu(),
        photo_hi.valid_rect,
        detectors,
        cfg,
        device,
    )


def _select_records(
    manifest: PhotoSplitManifest,
    cfg: PhotorealBenchConfig,
    num_images: int,
    split: Literal["val", "test"],
) -> list[FniPhotoRecord | FpiPhotoRecord]:
    if cfg.objective == "fni":
        records = manifest.fni_val if split == "val" else manifest.fni_test
        return list(records[:num_images])

    records = manifest.fpi_val if split == "val" else manifest.fpi_test
    return list(records[:num_images])


def _pair_panel(item: _ShowcaseItem) -> Image.Image:
    clean = item.clean_panel
    patched = item.patched_panel
    gap = 18
    header_h = 92
    panel_h = header_h + max(clean.height, patched.height)
    panel_w = clean.width + gap + patched.width
    panel = Image.new("RGB", (panel_w, panel_h), (18, 20, 24))
    draw = ImageDraw.Draw(panel)
    title_font = _load_font(25)
    metric_font = _load_font(19)
    patched_x = clean.width + gap

    draw.text((4, 10), f"CLEAN  ·  image {item.image_id}", font=title_font, fill=(235, 238, 242))
    draw.text((patched_x, 10), "PATCHED CLOTH", font=title_font, fill=(255, 196, 92))
    draw.text((4, 50), item.clean_summary, font=metric_font, fill=(112, 232, 145))
    draw.text((patched_x, 50), item.patched_summary, font=metric_font, fill=(255, 151, 111))
    panel.paste(clean, (0, header_h))
    panel.paste(patched, (patched_x, header_h))

    return panel


def _save_crop_files(item: _ShowcaseItem, index: int, objective: str, crops_dir: Path) -> None:
    stem = f"{objective}_{index:02d}_img{item.image_id}"
    item.clean_raw.save(crops_dir / f"{stem}_clean_full.png")
    item.patched_raw.save(crops_dir / f"{stem}_patched_full.png")


def _save_native_closeup(
    record: FniPhotoRecord | FpiPhotoRecord,
    drape: BakedDrape,
    patch: torch.Tensor,
    coco_dir: Path,
    printer: PrinterConfig,
    cfg: PhotorealBenchConfig,
    index: int,
    crops_dir: Path,
) -> None:
    """Composite at native photo resolution and save a 1:1-pixel clean/patched closeup."""
    comp_cfg = _comp_cfg(cfg)
    native = max(record.width, record.height)
    if cfg.objective == "fni":
        assert isinstance(record, FniPhotoRecord)
        photo = prepare_fni_photo(
            record, coco_dir, native, remove_shirt_logo=comp_cfg.remove_shirt_logo
        )
        with torch.no_grad():
            patched, _ = composite_fni_batch(patch, [photo], [drape], printer, comp_cfg)
        box = _mask_box(photo.quad_mask, native)
    else:
        assert isinstance(record, FpiPhotoRecord)
        photo = prepare_fpi_photo(record, coco_dir, native)
        with torch.no_grad():
            patched, _, boxes = composite_fpi_batch(patch, [photo], [drape], printer, comp_cfg)
        box = boxes[0]

    width, height = photo.image_srgb.shape[-1], photo.image_srgb.shape[-2]
    window = _expanded_square(box, width, height, expand=0.40)
    crop_box = (round(window[0]), round(window[1]), round(window[2]), round(window[3]))
    clean_crop = _tensor_to_pil(photo.image_srgb.float()).crop(crop_box)
    patched_crop = _tensor_to_pil(patched[0].detach().cpu()).crop(crop_box)

    gap = 14
    header_h = 50
    side = Image.new(
        "RGB",
        (clean_crop.width + gap + patched_crop.width, header_h + clean_crop.height),
        (18, 20, 24),
    )
    draw = ImageDraw.Draw(side)
    font = _load_font(22)
    draw.text((4, 12), f"CLEAN 100% · image {record.image_id}", font=font, fill=(235, 238, 242))
    draw.text((clean_crop.width + gap, 12), "PATCHED 100%", font=font, fill=(255, 196, 92))
    side.paste(clean_crop, (0, header_h))
    side.paste(patched_crop, (clean_crop.width + gap, header_h))
    side.save(crops_dir / f"closeup_{index:02d}_img{record.image_id}_100pct.png")


def render_photoreal_contact_sheet(
    patch_srgb: torch.Tensor,
    manifest: PhotoSplitManifest,
    drapes: list[BakedDrape],
    coco_dir: Path,
    cfg: PhotorealBenchConfig,
    out_dir: Path,
    *,
    split: Literal["val", "test"] = "test",
    num_images: int = 12,
    detectors: Mapping[str, DifferentiableYOLO] | None = None,
    device: str = "cuda",
) -> Path:
    """Render high-resolution clean/patched proof panels and full-res audit crops."""
    manifest.verify_disjoint()
    if not drapes:
        raise ValueError("at least one baked drape is required for a contact sheet")
    if num_images < 1:
        raise ValueError("num_images must be positive")

    patch = patch_srgb.to(device=device, dtype=torch.float32)
    side_cm = cfg.composite.fpi_physical_side_cm if cfg.objective == "fpi" else 34.0
    printer = PrinterConfig(
        profile="epson_enhanced_matte", physical_width_cm=side_cm, physical_height_cm=side_cm
    )
    detector_map = detectors or {}
    records = _select_records(manifest, cfg, num_images, split)
    if not records:
        raise ValueError(f"{cfg.objective} {split} split is empty")

    items: list[_ShowcaseItem] = []
    for idx, record in enumerate(records):
        drape = drapes[idx % len(drapes)]
        if cfg.objective == "fni":
            assert isinstance(record, FniPhotoRecord)
            item = _build_fni_item(
                record, drape, patch, coco_dir, printer, cfg, detector_map, device
            )
        else:
            assert isinstance(record, FpiPhotoRecord)
            item = _build_fpi_item(
                record, drape, patch, coco_dir, printer, cfg, detector_map, device
            )
        items.append(item)

    crops_dir = out_dir / "crops"
    crops_dir.mkdir(parents=True, exist_ok=True)
    for idx, item in enumerate(items[: max(6, min(num_images, len(items)))]):
        _save_crop_files(item, idx, cfg.objective, crops_dir)
    for idx, record in enumerate(records[:6]):
        _save_native_closeup(
            record, drapes[idx % len(drapes)], patch, coco_dir, printer, cfg, idx, crops_dir
        )

    panels = [_pair_panel(item) for item in items]
    margin = 28
    gap = 24
    title_h = 76
    sheet_w = max(2048, max(panel.width for panel in panels) + 2 * margin)
    sheet_h = title_h + margin + sum(panel.height for panel in panels) + gap * len(panels)
    sheet = Image.new("RGB", (sheet_w, sheet_h), (10, 12, 15))
    draw = ImageDraw.Draw(sheet)
    title_font = _load_font(34)
    subtitle_font = _load_font(20)
    draw.text(
        (margin, 15),
        f"PHOTOREAL {cfg.objective.upper()} {split.upper()} CLEAN vs PATCHED",
        font=title_font,
        fill=(244, 246, 249),
    )
    draw.text(
        (margin, 50),
        f"YOLO boxes are detected at {cfg.img_size} px and mapped to the 1024 px canvas",
        font=subtitle_font,
        fill=(154, 164, 175),
    )

    y = title_h + margin
    for panel in panels:
        sheet.paste(panel, ((sheet_w - panel.width) // 2, y))
        y += panel.height + gap

    out_dir.mkdir(parents=True, exist_ok=True)
    sheet_path = out_dir / f"contact_sheet_{cfg.objective}_{split}.png"
    sheet.save(sheet_path)

    return sheet_path
