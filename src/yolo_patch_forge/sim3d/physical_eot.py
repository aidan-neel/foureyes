"""Batched, differentiable 3D physical print-to-camera Expectation-over-Transformation.

One forward call prints the patch (with per-sample ink drift), mounts it on a paper sheet with
a white border, bends the sheet in 3D, shades it with an Oren-Nayar matte BRDF under a mixed
key and fill light rig with glare and cast shadow bands, projects it through a pinhole camera,
adds edge occluders, and runs the camera optics and ISP. Every stage is batched on the GPU.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from yolo_patch_forge.config import (
    CameraCalibrationProfile,
    PatchMode,
    Phys3DEoTConfig,
    PrinterConfig,
)
from yolo_patch_forge.data.datasets import Box
from yolo_patch_forge.sim3d.epson_matte import PAPER_WHITE_LINEAR
from yolo_patch_forge.sim3d.isp import apply_printer_model, srgb_to_linear
from yolo_patch_forge.sim3d.physical_optics import (
    BatchSampler,
    Lighting,
    apply_camera,
    dot,
    mask_boxes,
    normalize,
    oren_nayar,
    sample_camera_params,
    sample_lighting,
)

SHEET_GRID = 48
TARGET_PATCH_FRAC = (0.28, 0.44)
_SHADOW_TINT = (0.93, 0.98, 1.07)
_SKIN_SRGB = ((0.95, 0.78, 0.67), (0.86, 0.64, 0.51), (0.68, 0.47, 0.35), (0.42, 0.28, 0.20))
_CLIP_LINEAR = (0.018, 0.018, 0.022)
_EPS = 1e-6


@dataclass(frozen=True)
class _Sheet:
    """Per-sample sheet extents, pose, and pixel footprint in patch-side units."""

    bounds: torch.Tensor
    rotation: torch.Tensor
    translation: torch.Tensor
    focal: torch.Tensor
    unit_per_px: torch.Tensor


def _v(t: torch.Tensor) -> torch.Tensor:
    return t.view(-1, 1, 1, 1)


def _rgb(t: torch.Tensor) -> torch.Tensor:
    return t.view(-1, 3, 1, 1)


def _rotation(yaw: torch.Tensor, pitch: torch.Tensor, roll: torch.Tensor) -> torch.Tensor:
    zero, one = torch.zeros_like(yaw), torch.ones_like(yaw)
    cy, sy, cp, sp, cr, sr = yaw.cos(), yaw.sin(), pitch.cos(), pitch.sin(), roll.cos(), roll.sin()
    ry = torch.stack([cy, zero, sy, zero, one, zero, -sy, zero, cy], 1).view(-1, 3, 3)
    rx = torch.stack([one, zero, zero, zero, cp, -sp, zero, sp, cp], 1).view(-1, 3, 3)
    rz = torch.stack([cr, -sr, zero, sr, cr, zero, zero, zero, one], 1).view(-1, 3, 3)

    return ry @ rx @ rz


def _scaled(sampler: BatchSampler, batch: int, span: tuple[float, float], k: float) -> torch.Tensor:
    return sampler.uniform((batch,), span[0] * k, span[1] * k)


def _sample_sheet(
    cfg: Phys3DEoTConfig,
    mode: PatchMode,
    target_boxes: list[Box] | None,
    image_shape: tuple[int, int, int],
    difficulty: float,
    sampler: BatchSampler,
) -> _Sheet:
    batch, height, width = image_shape
    shape = (batch,)

    has_border = sampler.chance((batch, 1), cfg.paper_border_prob)
    borders = sampler.uniform((batch, 4), *cfg.paper_border_frac_range) * has_border
    bounds = torch.stack(
        [-0.5 - borders[:, 0], 0.5 + borders[:, 1], -0.5 - borders[:, 2], 0.5 + borders[:, 3]], 1
    )

    rad = math.pi / 180.0
    rotation = _rotation(
        _scaled(sampler, batch, cfg.yaw_deg_range, difficulty * rad),
        _scaled(sampler, batch, cfg.pitch_deg_range, difficulty * rad),
        _scaled(sampler, batch, cfg.roll_deg_range, difficulty * rad),
    )
    fov = sampler.uniform(shape, *cfg.fov_deg_range) * rad
    focal = 0.5 * width / (0.5 * fov).tan()

    if mode == "fpi" or target_boxes is None:
        side, cx, cy = _free_placement(cfg, batch, (height, width), sampler)
    else:
        side, cx, cy = _box_placement(target_boxes, sampler)

    depth = focal / side
    translation = torch.stack(
        [(cx - 0.5 * width) * depth / focal, (cy - 0.5 * height) * depth / focal, depth], 1
    )

    return _Sheet(bounds, rotation, translation, focal, 1.0 / side)


def _free_placement(
    cfg: Phys3DEoTConfig, batch: int, image_hw: tuple[int, int], sampler: BatchSampler
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    height, width = image_hw
    side = sampler.uniform((batch,), *cfg.scale_range) * min(height, width)
    margin_x = (0.6 * side).clamp(max=0.5 * width)
    margin_y = (0.6 * side).clamp(max=0.5 * height)
    cx = margin_x + sampler.uniform((batch,), 0.0, 1.0) * (width - 2.0 * margin_x)
    cy = margin_y + sampler.uniform((batch,), 0.0, 1.0) * (height - 2.0 * margin_y)

    cutoff = sampler.chance((batch,), cfg.partial_cutoff_prob).bool()
    edge = sampler.integers((batch,), 3)
    inset = (0.5 - sampler.uniform((batch,), 0.05, 0.20)) * side
    cx = torch.where(cutoff & (edge == 0), inset, cx)
    cx = torch.where(cutoff & (edge == 1), width - inset, cx)
    cy = torch.where(cutoff & (edge == 2), height - inset, cy)

    return side, cx, cy


def _box_placement(
    target_boxes: list[Box], sampler: BatchSampler
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    boxes = torch.tensor(target_boxes, device=sampler.device, dtype=torch.float32)
    batch = boxes.shape[0]
    box_w = (boxes[:, 2] - boxes[:, 0]).clamp_min(1.0)
    box_h = (boxes[:, 3] - boxes[:, 1]).clamp_min(1.0)

    side = (box_w * box_h).sqrt() * sampler.uniform((batch,), *TARGET_PATCH_FRAC)
    cx = 0.5 * (boxes[:, 0] + boxes[:, 2]) + sampler.uniform((batch,), -0.1, 0.1) * box_w
    cy = 0.5 * (boxes[:, 1] + boxes[:, 3]) + sampler.uniform((batch,), -0.1, 0.1) * box_h

    return side, cx, cy


def _height_field(
    xs: torch.Tensor, ys: torch.Tensor, cfg: Phys3DEoTConfig, k: float, sampler: BatchSampler
) -> torch.Tensor:
    """Bow, diagonal fold, corner curl, and cloth waves summed into a sheet height map."""
    batch = xs.shape[0]
    low, high = cfg.bend_amplitude_range

    def amplitude(prob: float) -> torch.Tensor:
        sign = sampler.chance((batch,), 0.5) * 2.0 - 1.0
        on = sampler.chance((batch,), prob)

        return _v(sampler.uniform((batch,), low * k, high * k) * sign * on)

    def axis(angle: torch.Tensor) -> torch.Tensor:
        return xs * _v(angle.cos()) + ys * _v(angle.sin())

    def angle() -> torch.Tensor:
        return sampler.uniform((batch,), 0.0, math.pi)

    bow = amplitude(0.7) * (1.0 - axis(angle()).square())
    fold_line = axis(angle()) - _v(sampler.uniform((batch,), -0.3, 0.3))
    fold = amplitude(0.45) * (fold_line.square() + 1e-3).sqrt()

    corner_x = _v(sampler.chance((batch,), 0.5) - 0.5) * xs.amax(dim=(1, 2, 3), keepdim=True) * 2
    corner_y = _v(sampler.chance((batch,), 0.5) - 0.5) * ys.amax(dim=(1, 2, 3), keepdim=True) * 2
    radius = _v(sampler.uniform((batch,), 0.25, 0.55))
    reach = (1.0 - ((xs - corner_x).square() + (ys - corner_y).square()).sqrt() / radius).relu()
    curl = amplitude(0.4) * 2.0 * reach.square()

    freq = _v(sampler.uniform((batch,), 1.0, 3.5))
    phase = _v(sampler.uniform((batch,), 0.0, 2.0 * math.pi))
    waves = 0.4 * amplitude(0.5) * torch.sin(2.0 * math.pi * freq * axis(angle()) + phase)

    return bow + fold + curl + waves


def _shade_sheet(
    sheet: _Sheet, light: Lighting, cfg: Phys3DEoTConfig, k: float, sampler: BatchSampler
) -> torch.Tensor:
    """Coarse ``(B, 7, S, S)`` field: height, diffuse irradiance RGB, and specular RGB."""
    batch = sheet.bounds.shape[0]
    steps = torch.linspace(0.0, 1.0, SHEET_GRID, device=sampler.device).view(1, 1, 1, -1)
    x0, x1, y0, y1 = (_v(b) for b in sheet.bounds.unbind(1))
    xs = (x0 + (x1 - x0) * steps).expand(-1, -1, SHEET_GRID, -1)
    ys = (y0 + (y1 - y0) * steps.transpose(2, 3)).expand(-1, -1, -1, SHEET_GRID)
    height = _height_field(xs, ys, cfg, k, sampler)

    grad_y, grad_x = torch.gradient(height, dim=(2, 3))
    step_x = (x1 - x0) / (SHEET_GRID - 1)
    step_y = (y1 - y0) / (SHEET_GRID - 1)
    normal = normalize(torch.cat([grad_x / step_x, grad_y / step_y, -torch.ones_like(height)], 1))

    rot_t = sheet.rotation.transpose(1, 2)
    camera = -(rot_t @ sheet.translation.unsqueeze(2)).view(batch, 3, 1, 1)
    view = normalize(camera - torch.cat([xs, ys, height], 1))
    key = (rot_t @ light.key_dir.unsqueeze(2)).view(batch, 3, 1, 1)
    fill = (rot_t @ light.fill_dir.unsqueeze(2)).view(batch, 3, 1, 1)

    on, angle, center, width, soft, depth = (_v(t) for t in light.shadow.unbind(1))
    band = xs * angle.cos() + ys * angle.sin() - center
    inside = on * torch.sigmoid((0.5 * width - band.abs()) / soft)
    key_vis = 1.0 - depth * inside

    key_term = oren_nayar(normal, key, view, light.roughness) * key_vis
    diffuse = _rgb(light.key_rgb) * key_term + _rgb(light.ambient_rgb)
    diffuse = diffuse + _rgb(light.fill_rgb) * oren_nayar(normal, fill, view, light.roughness)
    tint = torch.tensor(_SHADOW_TINT, device=sampler.device).view(1, 3, 1, 1)
    diffuse = diffuse * (1.0 + inside * (tint - 1.0))

    half = normalize(key + view)
    lobe = dot(normal, half).clamp(0.0, 1.0) ** _v(light.shininess)
    cos_key = dot(normal, key).clamp(0.0, 1.0)
    specular = _rgb(light.key_rgb) * _v(light.glare) * lobe * cos_key * key_vis

    return torch.cat([height, diffuse, specular], 1)


def _plane_coords(sheet: _Sheet, image_shape: tuple[int, int, int]) -> torch.Tensor:
    """Sheet-plane ``(X, Y)`` hit by each pixel ray, ``(B, 2, H, W)``; far away when behind."""
    batch, height, width = image_shape
    device = sheet.focal.device
    intrinsics = torch.zeros(batch, 3, 3, device=device)
    intrinsics[:, 0, 0] = sheet.focal
    intrinsics[:, 1, 1] = sheet.focal
    intrinsics[:, 0, 2] = 0.5 * width
    intrinsics[:, 1, 2] = 0.5 * height
    intrinsics[:, 2, 2] = 1.0
    extrinsic = torch.cat([sheet.rotation[:, :, :2], sheet.translation.unsqueeze(2)], 2)
    inverse = torch.linalg.inv(intrinsics @ extrinsic)

    ys, xs = torch.meshgrid(
        torch.arange(height, device=device) + 0.5,
        torch.arange(width, device=device) + 0.5,
        indexing="ij",
    )
    pixels = torch.stack([xs, ys, torch.ones_like(xs)]).view(3, -1)
    plane = (inverse @ pixels).view(batch, 3, height, width)
    w = plane[:, 2:]
    in_front = w > _EPS

    return torch.where(in_front, plane[:, :2] / torch.where(in_front, w, 1.0), 1e3)


def _box_alpha(dist: torch.Tensor, unit_per_px: torch.Tensor) -> torch.Tensor:
    return (dist / _v(unit_per_px) + 0.5).clamp(0.0, 1.0)


def _occluder(
    xs: torch.Tensor, ys: torch.Tensor, sheet: _Sheet, cfg: Phys3DEoTConfig, sampler: BatchSampler
) -> tuple[torch.Tensor, torch.Tensor]:
    """Finger or clip superellipse straddling one inner patch edge: ``(mask, linear_color)``."""
    batch = xs.shape[0]
    shape = (batch,)
    edge = sampler.integers(shape, 4)
    normals = torch.tensor([[-1.0, 0.0], [1.0, 0.0], [0.0, -1.0], [0.0, 1.0]], device=xs.device)
    nx, ny = (_v(t) for t in normals[edge].unbind(1))

    reach = _v(0.5 + sampler.uniform(shape, -0.02, 0.12))
    along = _v(sampler.uniform(shape, -0.45, 0.45))
    du = (xs - nx * reach + ny * along) * nx + (ys - ny * reach - nx * along) * ny
    dv = (xs - nx * reach + ny * along) * -ny + (ys - ny * reach - nx * along) * nx

    is_clip = sampler.chance(shape, 0.3)
    power = _v(2.0 + 4.0 * is_clip)
    semi_u = _v(sampler.uniform(shape, 0.08, 0.20))
    semi_v = _v(sampler.uniform(shape, 0.035, 0.08))
    metric = ((du / semi_u).abs() ** power + (dv / semi_v).abs() ** power) ** (1.0 / power)
    on = _v(sampler.chance(shape, cfg.occlusion_prob))
    mask = on * _box_alpha((1.0 - metric) * semi_v, sheet.unit_per_px)

    skins = srgb_to_linear(torch.tensor(_SKIN_SRGB, device=xs.device))
    skin = skins[sampler.integers(shape, len(_SKIN_SRGB))]
    clip = torch.tensor(_CLIP_LINEAR, device=xs.device).expand(batch, 3)
    color = torch.where(is_clip.bool().unsqueeze(1), clip, skin).view(batch, 3, 1, 1)

    return mask, color


def _render_sheet(
    printed: torch.Tensor,
    sheet: _Sheet,
    field: torch.Tensor,
    cfg: Phys3DEoTConfig,
    sampler: BatchSampler,
    image_shape: tuple[int, int, int],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Warp, shade, and occlude the sheet: ``(radiance, coverage, inner_mask)``."""
    plane = _plane_coords(sheet, image_shape)
    x0, x1, y0, y1 = (_v(b) for b in sheet.bounds.unbind(1))
    field_grid = (
        torch.cat([(plane[:, :1] - x0) / (x1 - x0), (plane[:, 1:] - y0) / (y1 - y0)], 1).clamp(
            -1.0, 2.0
        )
        * 2.0
        - 1.0
    )
    shading = F.grid_sample(
        field, field_grid.permute(0, 2, 3, 1), padding_mode="border", align_corners=True
    )
    height, diffuse, specular = shading.split([1, 3, 3], dim=1)

    rotation, translation = sheet.rotation, sheet.translation
    plane_dist = _v((rotation[:, :, 2] * translation).sum(1))
    offset_x = _v((rotation[:, :, 0] * translation).sum(1))
    offset_y = _v((rotation[:, :, 1] * translation).sum(1))
    parallax = height / plane_dist
    xs = plane[:, :1] + parallax * (plane[:, :1] + offset_x)
    ys = plane[:, 1:] + parallax * (plane[:, 1:] + offset_y)

    texture_grid = torch.cat([xs, ys], 1).clamp(-2.0, 2.0) * 2.0
    texture = F.grid_sample(
        printed, texture_grid.permute(0, 2, 3, 1), padding_mode="border", align_corners=False
    )

    edge_dist = torch.minimum(torch.minimum(xs - x0, x1 - xs), torch.minimum(ys - y0, y1 - ys))
    alpha = _box_alpha(edge_dist, sheet.unit_per_px)
    inner = _box_alpha(0.5 - torch.maximum(xs.abs(), ys.abs()), sheet.unit_per_px) * alpha
    paper = torch.tensor(PAPER_WHITE_LINEAR, device=printed.device).view(1, 3, 1, 1)
    albedo = paper + inner * (texture - paper)

    occluded, occluder_rgb = _occluder(xs, ys, sheet, cfg, sampler)
    sheet_cover = alpha * (1.0 - occluded)
    radiance = (albedo * diffuse + specular) * sheet_cover + occluder_rgb * diffuse * occluded

    return radiance, sheet_cover + occluded, inner


class Physical3DEoT:
    """Batched GPU physical print-to-camera EoT for one patch over a batch of backgrounds."""

    def __init__(
        self,
        cfg: Phys3DEoTConfig,
        printer_cfg: PrinterConfig,
        calibration: CameraCalibrationProfile | None = None,
    ) -> None:
        self.cfg = cfg
        self.printer_cfg = printer_cfg
        self.calibration = calibration

    def forward(
        self,
        patch_srgb: torch.Tensor,
        backgrounds_srgb: torch.Tensor,
        target_boxes: list[Box] | None = None,
        mode: PatchMode = "fpi",
        progress: float = 1.0,
        generator: torch.Generator | None = None,
    ) -> tuple[torch.Tensor, list[Box], torch.Tensor]:
        """Render ``(1, 3, P, P)`` onto ``(B, 3, H, W)``: ``(srgb, patch_boxes, inner_masks)``.

        ``progress`` in [0, 1] raises the curriculum difficulty of angles, bends, blur, shadows,
        and distortion. FNI and misclassify modes place the patch inside ``target_boxes``.
        """
        batch, _, height, width = backgrounds_srgb.shape
        if mode != "fpi" and (target_boxes is None or len(target_boxes) != batch):
            raise ValueError(
                f"mode {mode!r} needs one target box per background ({batch}); "
                f"got {None if target_boxes is None else len(target_boxes)}"
            )

        image_shape = (batch, height, width)
        difficulty = 0.35 + 0.65 * min(max(progress, 0.0), 1.0)
        sampler = BatchSampler(backgrounds_srgb.device, generator)

        expanded = patch_srgb.expand(batch, -1, -1, -1)
        printed = apply_printer_model(expanded, self.printer_cfg, sampler.generator)
        sheet = _sample_sheet(self.cfg, mode, target_boxes, image_shape, difficulty, sampler)
        lighting = sample_lighting(self.cfg, batch, difficulty, sampler)
        field = _shade_sheet(sheet, lighting, self.cfg, difficulty, sampler)
        radiance, cover, inner = _render_sheet(
            printed, sheet, field, self.cfg, sampler, image_shape
        )

        background = srgb_to_linear(backgrounds_srgb.clamp(0.0, 1.0))
        scene = background * (1.0 - cover) + radiance
        camera = sample_camera_params(self.cfg, self.calibration, batch, difficulty, sampler)
        output, inner_mask = apply_camera(scene, inner, camera, sampler)

        return output, mask_boxes(inner_mask), inner_mask

    __call__ = forward
