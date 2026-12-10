"""Held-out real-vs-composite realism discriminator for cloth-drape composites.

Trains a small real-vs-composite discriminator on train-split crops and scores it on
held-out val crops, for a neutral cloth texture and the adversarial patch under both the
simplified v1 and full realistic v2 compositors. Zero network: the MobileNetV3-Large
feature extractor uses the locally cached IMAGENET1K_V1 checkpoint only.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Literal

import numpy as np
import torch
import torch.nn.functional as F
from torchvision.models import MobileNet_V3_Large_Weights, MobileNetV3, mobilenet_v3_large

from yolo_patch_forge.attacks.patch_io import load_patch_tensor
from yolo_patch_forge.config import PrinterConfig
from yolo_patch_forge.photoreal.benchmark import compositor_variants
from yolo_patch_forge.photoreal.clip_filter import load_printed_shirt_manifest
from yolo_patch_forge.photoreal.coco_photos import (
    PhotoSplitManifest,
    prepare_fni_photo,
    prepare_fpi_photo,
)
from yolo_patch_forge.photoreal.compositor import composite_fni_batch, composite_fpi_batch
from yolo_patch_forge.photoreal.config import CompositeConfig, PhotorealBenchConfig
from yolo_patch_forge.photoreal.drape_render import BakedDrape

_IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406])
_IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225])
CropPairs = list[tuple[torch.Tensor, torch.Tensor]]


def _mask_box(mask: torch.Tensor) -> tuple[float, float, float, float]:
    nonzero = (mask[0] > 0.05).nonzero(as_tuple=False)
    if nonzero.numel() == 0:
        side = mask.shape[-1] * 0.5
        return side * 0.5, side * 0.5, side * 1.5, side * 1.5
    y1, x1 = nonzero.min(dim=0).values.tolist()
    y2, x2 = nonzero.max(dim=0).values.tolist()
    return float(x1), float(y1), float(x2) + 1.0, float(y2) + 1.0


def _square_window(
    box: tuple[float, float, float, float], width: int, height: int, expand: float = 0.30
) -> tuple[int, int, int, int]:
    x1, y1, x2, y2 = box
    cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
    side = min(max(x2 - x1, y2 - y1) * (1.0 + expand), float(width), float(height))
    x0 = round(max(0.0, min(cx - 0.5 * side, width - side)))
    y0 = round(max(0.0, min(cy - 0.5 * side, height - side)))
    side_i = round(side)
    return x0, y0, x0 + side_i, y0 + side_i


def _crop(image: torch.Tensor, window: tuple[int, int, int, int]) -> torch.Tensor:
    x0, y0, x1, y1 = window
    return image.float().cpu()[:, y0:y1, x0:x1].clone()


def _fni_crop_pairs(
    photos: list,
    drapes: list[BakedDrape],
    texture: torch.Tensor,
    printer: PrinterConfig,
    comp: CompositeConfig,
) -> CropPairs:
    pairs: CropPairs = []
    for idx, photo in enumerate(photos):
        with torch.no_grad():
            frames, _ = composite_fni_batch(
                texture, [photo], [drapes[idx % len(drapes)]], printer, comp
            )
        window = _square_window(
            _mask_box(photo.quad_mask), photo.image_srgb.shape[-1], photo.image_srgb.shape[-2]
        )
        pairs.append((_crop(photo.image_srgb, window), _crop(frames[0], window)))
    return pairs


def _fpi_crop_pairs(
    photos: list,
    drapes: list[BakedDrape],
    texture: torch.Tensor,
    printer: PrinterConfig,
    comp: CompositeConfig,
) -> CropPairs:
    pairs: CropPairs = []
    for idx, photo in enumerate(photos):
        with torch.no_grad():
            frames, _, boxes = composite_fpi_batch(
                texture, [photo], [drapes[idx % len(drapes)]], printer, comp
            )
        window = _square_window(boxes[0], photo.image_srgb.shape[-1], photo.image_srgb.shape[-2])
        pairs.append((_crop(photo.image_srgb, window), _crop(frames[0], window)))
    return pairs


def _forensic_features(crop: torch.Tensor) -> list[float]:
    x = crop.float().clamp(0.0, 1.0)
    gray = x.mean(dim=0, keepdim=True)[None]
    mx = x.max(dim=0).values
    mn = x.min(dim=0).values
    sat = (mx - mn) / mx.clamp_min(1e-6)

    lap_kernel = torch.tensor([[0.0, 1.0, 0.0], [1.0, -4.0, 1.0], [0.0, 1.0, 0.0]]).view(1, 1, 3, 3)
    lap = F.conv2d(gray, lap_kernel, padding=1)
    sharpness = float(lap.var().item())

    smooth = F.avg_pool2d(gray, 3, stride=1, padding=1)
    residual = (gray - smooth).flatten()
    med = residual.median()
    noise_mad = float((residual - med).abs().median().item())

    g = gray[0, 0]
    blockiness = 0.0
    if g.shape[0] >= 16 and g.shape[1] >= 16:
        diffs = (g[:, 1:] - g[:, :-1]).abs()
        boundary = torch.zeros_like(diffs, dtype=torch.bool)
        boundary[:, torch.arange(7, g.shape[1] - 1, 8)] = True
        blockiness = float(
            (diffs[boundary].mean() / diffs[~boundary].mean().clamp_min(1e-6)).item()
        )

    return [
        float(sat.mean().item()),
        float(sat.std().item()),
        float(np.log1p(sharpness)),
        float(np.log1p(noise_mad * 1000.0)),
        blockiness,
    ]


def _forensic_matrix(crops: list[torch.Tensor]) -> torch.Tensor:
    rows = [_forensic_features(crop) for crop in crops]
    return torch.tensor(rows, dtype=torch.float32)


def _load_mobilenet(device: str) -> MobileNetV3:
    model = mobilenet_v3_large(weights=MobileNet_V3_Large_Weights.IMAGENET1K_V1)
    model.eval()
    return model.to(device)


def _cnn_features(
    model: MobileNetV3, crops: list[torch.Tensor], device: str, batch_size: int = 8
) -> torch.Tensor:
    mean = _IMAGENET_MEAN.view(1, 3, 1, 1).to(device)
    std = _IMAGENET_STD.view(1, 3, 1, 1).to(device)
    feats: list[torch.Tensor] = []
    with torch.no_grad():
        for start in range(0, len(crops), batch_size):
            resized = [
                F.interpolate(
                    crop[None].float(), size=(224, 224), mode="bilinear", align_corners=False
                )
                for crop in crops[start : start + batch_size]
            ]
            batch = (torch.cat(resized).to(device) - mean) / std
            out = model.avgpool(model.features(batch)).flatten(1)
            feats.append(out.cpu())
    return torch.cat(feats)


class _Logreg:
    def __init__(
        self, weight: torch.Tensor, bias: torch.Tensor, mean: torch.Tensor, std: torch.Tensor
    ):
        self.weight = weight
        self.bias = bias
        self.mean = mean
        self.std = std

    def scores(self, x: torch.Tensor) -> torch.Tensor:
        return ((x - self.mean) / self.std) @ self.weight + self.bias


def _train_logreg(x: torch.Tensor, y: torch.Tensor, l2: float = 1.0, steps: int = 400) -> _Logreg:
    mean = x.mean(dim=0)
    std = x.std(dim=0).clamp_min(1e-6)
    xs = (x - mean) / std
    weight = torch.zeros(x.shape[1], requires_grad=True)
    bias = torch.zeros(1, requires_grad=True)
    opt = torch.optim.Adam([weight, bias], lr=0.05)
    for _ in range(steps):
        opt.zero_grad()
        logits = xs @ weight + bias
        loss = F.binary_cross_entropy_with_logits(logits, y) + l2 * weight.pow(2).mean()
        loss.backward()
        opt.step()
    return _Logreg(weight.detach(), bias.detach(), mean, std)


def _auc(labels: np.ndarray, scores: np.ndarray) -> float:
    order = np.argsort(scores)
    ranks = np.empty(len(scores))
    ranks[order] = np.arange(1, len(scores) + 1)
    pos = labels == 1
    n_pos = int(pos.sum())
    n_neg = int((~pos).sum())
    if n_pos == 0 or n_neg == 0:
        return 0.5
    return float((ranks[pos].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def _fit_and_score(train_feats: torch.Tensor, val_feats: torch.Tensor) -> dict[str, float]:
    n_train = train_feats.shape[0] // 2
    n_val = val_feats.shape[0] // 2
    y_train = torch.tensor([0.0] * n_train + [1.0] * n_train)
    y_val = np.array([0] * n_val + [1] * n_val)
    model = _train_logreg(train_feats, y_train)
    scores = model.scores(val_feats).numpy()
    pred = (scores > 0.0).astype(np.int64)
    return {
        "auc": round(_auc(y_val, scores), 4),
        "acc": round(float((pred == y_val).mean()), 4),
    }


def _stack_pairs(pairs: CropPairs) -> list[torch.Tensor]:
    return [real for real, _ in pairs] + [comp for _, comp in pairs]


def _printed_probe_config(mode: Literal["v4", "v5"]) -> CompositeConfig:
    return CompositeConfig(
        deterministic=True,
        fni_mode=mode,
        match_blur=True,
        match_noise=True,
        remove_shirt_logo=True,
        hflip_prob=0.0,
    )


def _probe_real_vs_composite(
    real_train: list[torch.Tensor],
    comp_train: list[torch.Tensor],
    real_val: list[torch.Tensor],
    comp_val: list[torch.Tensor],
    mobilenet: MobileNetV3,
    device: str,
) -> dict[str, float]:
    train_crops = real_train + comp_train
    val_crops = real_val + comp_val
    cnn = _fit_and_score(
        _cnn_features(mobilenet, train_crops, device),
        _cnn_features(mobilenet, val_crops, device),
    )
    forensic = _fit_and_score(_forensic_matrix(train_crops), _forensic_matrix(val_crops))

    return {
        "cnn_val_auc": cnn["auc"],
        "cnn_val_acc": cnn["acc"],
        "forensic_val_auc": forensic["auc"],
        "forensic_val_acc": forensic["acc"],
    }


def run_printed_shirt_realism_eval(
    v4_patch_path: Path,
    v5_patch_path: Path,
    manifest: PhotoSplitManifest,
    drapes: list[BakedDrape],
    coco_dir: Path,
    printed_manifest_path: Path,
    cfg: PhotorealBenchConfig,
    *,
    device: str = "cuda",
    max_train: int = 96,
    save_json: Path | None = None,
) -> dict[str, object]:
    """Fairly discriminate real printed-shirt crops from v4/v5 printed-shirt composites."""
    manifest.verify_disjoint()
    if cfg.objective != "fni":
        raise ValueError("printed-shirt realism eval requires objective='fni'")
    if not drapes:
        raise ValueError("at least one baked drape is required for realism eval")
    printed_records = load_printed_shirt_manifest(printed_manifest_path)
    if len(printed_records) < 2:
        raise ValueError("printed-shirt realism eval requires at least two real crops")

    record_ids = {record.image_id for record in printed_records}
    split_ids = {
        record.image_id
        for records in (
            manifest.fni_train,
            manifest.fni_val,
            manifest.fni_test,
            manifest.fpi_train,
            manifest.fpi_val,
            manifest.fpi_test,
        )
        for record in records
    }
    split_ids.update(manifest.fni_test_v1_burned)
    split_ids.update(manifest.fni_test_v2_burned)
    split_ids.update(manifest.fpi_test_v1_burned)
    overlap = sorted(record_ids & split_ids)
    if overlap:
        raise ValueError(f"printed-shirt records overlap benchmark splits: {overlap[:8]}")

    n_val = min(len(manifest.fni_val), max(1, len(printed_records) // 5))
    if len(printed_records) >= 48:
        n_val = min(len(manifest.fni_val), len(printed_records) - 1)
    n_train = min(len(manifest.fni_train), max_train, len(printed_records) - n_val)
    if n_train < 1 or n_val < 1:
        raise ValueError("printed-shirt realism eval requires non-empty train and val cohorts")

    real_train_records = printed_records[:n_train]
    real_val_records = printed_records[n_train : n_train + n_val]
    real_train = [
        load_patch_tensor(Path(record.crop_path), device="cpu").float()[0]
        for record in real_train_records
    ]
    real_val = [
        load_patch_tensor(Path(record.crop_path), device="cpu").float()[0]
        for record in real_val_records
    ]
    train_photos = [
        prepare_fni_photo(record, coco_dir, cfg.img_size, remove_shirt_logo=True)
        for record in manifest.fni_train[:n_train]
    ]
    val_photos = [
        prepare_fni_photo(record, coco_dir, cfg.img_size, remove_shirt_logo=True)
        for record in manifest.fni_val[:n_val]
    ]
    if len(real_val_records) != len(val_photos):
        raise ValueError("printed realism val cohorts must have equal real and composite counts")

    printer = PrinterConfig(
        profile="epson_enhanced_matte", physical_width_cm=34.0, physical_height_cm=34.0
    )
    textures = {
        "fni_v4_printed_vs_real": load_patch_tensor(v4_patch_path, 256, device).float(),
        "fni_v5_printed_vs_real": load_patch_tensor(v5_patch_path, 256, device).float(),
    }
    mobilenet = _load_mobilenet(device)
    arms: dict[str, object] = {}
    for arm_name, texture in textures.items():
        mode = "v4" if arm_name.startswith("fni_v4") else "v5"
        comp = _printed_probe_config(mode)
        comp_train = [
            composite
            for _, composite in _fni_crop_pairs(train_photos, drapes, texture, printer, comp)
        ]
        comp_val = [
            composite
            for _, composite in _fni_crop_pairs(val_photos, drapes, texture, printer, comp)
        ]
        arms[arm_name] = _probe_real_vs_composite(
            real_train, comp_train, real_val, comp_val, mobilenet, device
        )

    report: dict[str, object] = {
        "objective": "fni",
        "eval_split": "val",
        "real_train_count": len(real_train),
        "real_val_count": len(real_val),
        "v4_patch": str(v4_patch_path),
        "v5_patch": str(v5_patch_path),
        "printed_manifest": str(printed_manifest_path),
        "arms": arms,
    }
    if save_json is not None:
        save_json.parent.mkdir(parents=True, exist_ok=True)
        save_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def run_realism_eval(
    patch_path: Path,
    manifest: PhotoSplitManifest,
    drapes: list[BakedDrape],
    coco_dir: Path,
    cfg: PhotorealBenchConfig,
    *,
    device: str = "cuda",
    max_train: int = 96,
    save_json: Path | None = None,
) -> dict[str, object]:
    """Train real-vs-composite discriminators on train crops and score them on val crops."""
    manifest.verify_disjoint()
    if not drapes:
        raise ValueError("at least one baked drape is required for realism eval")
    side_cm = cfg.fpi_physical_side_cm if cfg.objective == "fpi" else 34.0
    printer = PrinterConfig(
        profile="epson_enhanced_matte", physical_width_cm=side_cm, physical_height_cm=side_cm
    )

    if cfg.objective == "fni":
        train_records = manifest.fni_train[:max_train]
        val_records = list(manifest.fni_val)

        def prepare(rec):
            return prepare_fni_photo(
                rec, coco_dir, cfg.img_size, remove_shirt_logo=cfg.composite.remove_shirt_logo
            )

        crop_pairs = _fni_crop_pairs
    else:
        train_records = manifest.fpi_train[:max_train]
        val_records = list(manifest.fpi_val)

        def prepare(rec):
            return prepare_fpi_photo(rec, coco_dir, cfg.img_size)

        crop_pairs = _fpi_crop_pairs

    if not train_records or not val_records:
        raise ValueError("realism eval requires non-empty train and val splits")
    train_photos = [prepare(rec) for rec in train_records]
    val_photos = [prepare(rec) for rec in val_records]

    textures = {
        "neutral_cloth": torch.full((1, 3, 256, 256), 0.5, device=device),
        "adversarial_patch": load_patch_tensor(patch_path, 256, device).float(),
    }
    variants = compositor_variants(cfg.fpi_physical_side_cm)
    mobilenet = _load_mobilenet(device)

    arms: dict[str, object] = {}
    for tex_name, texture in textures.items():
        for comp_name, comp in variants.items():
            train_pairs = crop_pairs(train_photos, drapes, texture, printer, comp)
            val_pairs = crop_pairs(val_photos, drapes, texture, printer, comp)
            train_crops = _stack_pairs(train_pairs)
            val_crops = _stack_pairs(val_pairs)

            cnn = _fit_and_score(
                _cnn_features(mobilenet, train_crops, device),
                _cnn_features(mobilenet, val_crops, device),
            )
            forensic = _fit_and_score(_forensic_matrix(train_crops), _forensic_matrix(val_crops))
            arms[f"{tex_name}__{comp_name}"] = {
                "cnn_val_auc": cnn["auc"],
                "cnn_val_acc": cnn["acc"],
                "forensic_val_auc": forensic["auc"],
                "forensic_val_acc": forensic["acc"],
            }

    report: dict[str, object] = {
        "objective": cfg.objective,
        "eval_split": "val",
        "train_photo_count": len(train_photos),
        "val_photo_count": len(val_photos),
        "patch": str(patch_path),
        "arms": arms,
    }
    if save_json is not None:
        save_json.parent.mkdir(parents=True, exist_ok=True)
        save_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report
