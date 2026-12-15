"""Deterministic multi-axis stress degradations and survivor-bias-free metrics."""

from __future__ import annotations

import math
from collections.abc import Callable

import torch

from yolo_patch_forge.photoreal.config import DEFAULT_TRAIN_MODELS
from yolo_patch_forge.photoreal.fni_hill_metrics import (
    FP_CONF,
    RECALL_STEPS,
    Box,
    mean,
    share,
)
from yolo_patch_forge.photoreal.train_transforms import apply_distance_zoom
from yolo_patch_forge.sim3d.isp import linear_to_srgb, luminance, srgb_to_linear
from yolo_patch_forge.sim3d.physical_optics import defocus_motion_blur, kelvin_gains

_LUMA_WEIGHTS = (0.2126, 0.7152, 0.0722)


def _unit_luma_kelvin_gains(kelvin: float, image: torch.Tensor) -> torch.Tensor:
    gains = kelvin_gains(torch.tensor([kelvin], device=image.device, dtype=torch.float32))
    weights = torch.tensor(_LUMA_WEIGHTS, device=image.device, dtype=gains.dtype)
    luma = (gains * weights).sum(dim=-1, keepdim=True).clamp_min(1e-6)

    return (gains / luma).view(1, 3, 1, 1)


def _desaturate(image: torch.Tensor, amount: float) -> torch.Tensor:
    luma = luminance(image)

    return luma + (1.0 - amount) * (image - luma)


def _blur(image: torch.Tensor, sigma: float, length: float, angle_deg: float) -> torch.Tensor:
    img = image.float()
    shape = (img.shape[0],)
    sigma_t = torch.full(shape, sigma, device=img.device, dtype=img.dtype)
    length_t = torch.full(shape, length, device=img.device, dtype=img.dtype)
    angle_t = torch.full(shape, math.radians(angle_deg), device=img.device, dtype=img.dtype)

    return defocus_motion_blur(img, sigma_t, length_t, angle_t).clamp(0.0, 1.0)


def blur_defocus(image: torch.Tensor) -> torch.Tensor:
    return _blur(image, sigma=2.0, length=0.0, angle_deg=0.0)


def blur_motion(image: torch.Tensor) -> torch.Tensor:
    return _blur(image, sigma=0.8, length=11.0, angle_deg=30.0)


def discolor_warm_dark(image: torch.Tensor) -> torch.Tensor:
    img = image.float()
    lin = srgb_to_linear(img) * _unit_luma_kelvin_gains(2800.0, img) * 0.60

    return _desaturate(linear_to_srgb(lin), 0.35).clamp(0.0, 1.0)


def discolor_cool_glare(image: torch.Tensor) -> torch.Tensor:
    img = image.float()
    lin = srgb_to_linear(img) * _unit_luma_kelvin_gains(8500.0, img) * 1.40
    lin = lin + 0.10 * lin.mean(dim=(1, 2, 3), keepdim=True)

    return linear_to_srgb(lin).clamp_min(0.0).pow(0.80).clamp(0.0, 1.0)


def discolor_fade(image: torch.Tensor) -> torch.Tensor:
    img = image.float()
    faded = (_desaturate(img, 0.55) - 0.5) * 0.65 + 0.5 + 0.12

    return faded.clamp(0.0, 1.0)


def shadow_occlude(image: torch.Tensor, region_boxes: list[Box] | None = None) -> torch.Tensor:
    """Diagonal 55% darkening shadow band plus an occlusion stripe across patch regions."""
    img = image.float()
    batch, _, height, width = img.shape
    if region_boxes is not None and len(region_boxes) != batch:
        raise ValueError("region_boxes must match the image batch size")
    boxes = region_boxes or [(0.2 * width, 0.2 * height, 0.8 * width, 0.8 * height)] * batch
    box_t = torch.tensor(boxes, device=img.device, dtype=img.dtype)
    x1, y1, x2, y2 = (value.view(batch, 1, 1) for value in box_t.unbind(dim=1))
    ys = (torch.arange(height, device=img.device, dtype=img.dtype) + 0.5) / height
    xs = (torch.arange(width, device=img.device, dtype=img.dtype) + 0.5) / width
    gy, gx = torch.meshgrid(ys, xs, indexing="ij")
    band = (gx + gy - 1.05).abs() <= 0.16
    px = (torch.arange(width, device=img.device, dtype=img.dtype) + 0.5).view(1, 1, width)
    py = (torch.arange(height, device=img.device, dtype=img.dtype) + 0.5).view(1, height, 1)
    inside = (px >= x1) & (px <= x2) & (py >= y1) & (py <= y2)
    local_x = (px - x1) / (x2 - x1).clamp_min(1.0)
    local_y = (py - y1) / (y2 - y1).clamp_min(1.0)
    stripe = inside & ((local_x - local_y).abs() <= 0.14)
    shadow = torch.where(band, 0.45, 1.0).unsqueeze(0).expand(batch, height, width)
    factor = shadow * torch.where(stripe, 0.35, 1.0)

    return (img * factor.unsqueeze(1)).clamp(0.0, 1.0)


def _zoom_boxes(boxes: list[Box], height: int, width: int, scale: float) -> list[Box]:
    dx = 0.5 * max(width - 1, 1) * (1.0 - scale)
    dy = 0.5 * max(height - 1, 1) * (1.0 - scale)

    return [
        (x1 * scale + dx, y1 * scale + dy, x2 * scale + dx, y2 * scale + dy)
        for x1, y1, x2, y2 in boxes
    ]


def zoom_out(
    image: torch.Tensor, scale: float, boxes: list[Box] | None = None
) -> tuple[torch.Tensor, list[Box] | None]:
    if not 0.0 < scale <= 1.0:
        raise ValueError(f"zoom scale must be in (0, 1], got {scale}")
    img = image.float()
    batch, _, height, width = img.shape
    scales = torch.full((batch,), float(scale), device=img.device, dtype=torch.float32)
    dx = 0.5 * max(width - 1, 1) * (1.0 - float(scale))
    dy = 0.5 * max(height - 1, 1) * (1.0 - float(scale))
    offsets_x = torch.full((batch,), dx, device=img.device, dtype=torch.float32)
    offsets_y = torch.full((batch,), dy, device=img.device, dtype=torch.float32)
    result = apply_distance_zoom(
        img, torch.ones_like(img), None, None, scales, offsets_x, offsets_y
    )
    zoomed_boxes = None if boxes is None else _zoom_boxes(boxes, height, width, scale)

    return result.frames.clamp(0.0, 1.0), zoomed_boxes


def zoom_065x(
    image: torch.Tensor, boxes: list[Box] | None = None
) -> tuple[torch.Tensor, list[Box] | None]:
    return zoom_out(image, 0.65, boxes)


def zoom_045x(
    image: torch.Tensor, boxes: list[Box] | None = None
) -> tuple[torch.Tensor, list[Box] | None]:
    return zoom_out(image, 0.45, boxes)


def _post_boxes(condition: str, boxes: list[Box], height: int, width: int) -> list[Box]:
    if condition == "zoom_0.65x":
        return _zoom_boxes(boxes, height, width, 0.65)
    if condition == "zoom_0.45x":
        return _zoom_boxes(boxes, height, width, 0.45)
    return boxes


_POST_FUNCS: dict[str, Callable[[torch.Tensor], torch.Tensor]] = {
    "blur_defocus": blur_defocus,
    "blur_motion": blur_motion,
    "discolor_warm_dark": discolor_warm_dark,
    "discolor_cool_glare": discolor_cool_glare,
    "discolor_fade": discolor_fade,
}


def apply_post_condition(
    image: torch.Tensor,
    condition: str,
    boxes: list[Box] | None = None,
    *,
    region_boxes: list[Box] | None = None,
) -> tuple[torch.Tensor, list[Box] | None]:
    if condition in ("zoom_0.65x", "zoom_0.45x"):
        scale = 0.65 if condition == "zoom_0.65x" else 0.45
        return zoom_out(image, scale, boxes)
    if condition == "shadow_occlude":
        return shadow_occlude(image, region_boxes if region_boxes is not None else boxes), boxes
    fn = _POST_FUNCS.get(condition)
    if fn is None:
        raise ValueError(f"condition {condition!r} is not a post-compositing transform")
    return fn(image), boxes


def _new_accs(
    model_names: list[str], conditions: tuple[str, ...], keys: tuple[str, ...]
) -> dict[str, dict[str, dict[str, list[float]]]]:
    return {
        name: {condition: {key: [] for key in keys} for condition in conditions}
        for name in model_names
    }


def _fni_metrics(values: dict[str, list[float]]) -> dict[str, float]:
    patch = mean(values["patch"])
    clean = mean(values["clean"])
    gray = mean(values["gray"])
    base = mean(values["base"])

    return {
        "gt_conf_mean": round(patch, 5),
        "clean_same_degradation_conf_mean": round(clean, 5),
        "gray_conf_mean": round(gray, 5),
        "conf_drop": round(clean - patch, 5),
        "conf_drop_vs_clean_baseline": round(base - patch, 5),
        "conf_drop_beyond_gray": round(gray - patch, 5),
        "recall_025": round(share([c >= RECALL_STEPS[0] for c in values["patch"]]), 4),
        "recall_050": round(share([c >= RECALL_STEPS[1] for c in values["patch"]]), 4),
        "new_board_fp": round(mean(values["board"]), 4),
    }


def _fpi_metrics(values: dict[str, list[float]]) -> dict[str, float]:
    return {
        "hallucination_rate_025": round(share([c >= FP_CONF for c in values["cloth"]]), 4),
        "mean_on_cloth_conf": round(mean(values["cloth"]), 5),
        "mean_person_boxes": round(mean(values["boxes"]), 4),
    }


def _aggregate_conditions(
    per_model: dict[str, dict[str, dict[str, float]]],
    conditions: tuple[str, ...],
    held_out_model: str | None,
) -> dict[str, dict[str, object]]:
    out: dict[str, dict[str, object]] = {}
    for condition in conditions:
        keys = per_model[DEFAULT_TRAIN_MODELS[0]][condition]
        ensemble = {
            key: round(
                mean([per_model[model][condition][key] for model in DEFAULT_TRAIN_MODELS]), 5
            )
            for key in keys
        }
        held_out = None if held_out_model is None else per_model[held_out_model][condition]
        out[condition] = {"ensemble": ensemble, "held_out": held_out}
    return out
