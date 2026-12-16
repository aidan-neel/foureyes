"""Coarse-to-fine optimization aids: patch init, a multi-scale logit pyramid, and EoT curriculum."""

from __future__ import annotations

from typing import Literal

import torch
import torch.nn.functional as F
from torch import nn

from yolo_patch_forge.attacks.losses import PRINTABLE_RGB_30, Box
from yolo_patch_forge.config import InitMode, Sim3DConfig, SurfaceType
from yolo_patch_forge.eval.conditions import apparent_scale, shrink_scene

PatchParamStyle = Literal["raw", "pyramid", "ms_pixel"]
TRAIN_RANGE = (0.02, 0.98)
PYRAMID_COARSE_SIZES = (16, 32, 64, 128)
PYRAMID_COARSE_SIZES_WITH_8PX = (8, *PYRAMID_COARSE_SIZES)

_INIT_RANGE = (0.05, 0.95)
_SPECTRAL_OCTAVES = ((4, 1.0), (8, 0.7), (16, 0.45), (32, 0.25))
_COLOR_BLOCK_CELLS = 8
_COARSE_WEIGHT_BY_SIZE = {4: 1.35, 8: 1.2, 16: 1.0, 32: 0.8, 64: 0.6, 128: 0.45}
_FINE_WEIGHT = 0.3
_LOGIT_EPS = 1e-4
_CURRICULUM_RAMP_FRAC = 0.45


def patch_coarse_sizes(include_8px: bool, include_4px: bool = False) -> tuple[int, ...] | None:
    """Pyramid octave sizes for a run: the default four, or those plus 8x8 and 4x4 octaves.

    The 8x8 octave carries ultra-low-frequency structure that survives downsampling to the
    16-32 px a poster occupies at far distances; 4x4 adds even coarser structure and implies
    8x8. `None` keeps `PatchParameterization`'s default.
    """
    if include_4px:
        return (4, 8, *PYRAMID_COARSE_SIZES)

    return PYRAMID_COARSE_SIZES_WITH_8PX if include_8px else None


def init_patch(
    resolution: int, init_mode: InitMode, seed: int, device: torch.device
) -> torch.Tensor:
    """Seeded `(1, 3, resolution, resolution)` starting patch in `[0.05, 0.95]`."""
    generator = torch.Generator().manual_seed(seed)
    low, high = _INIT_RANGE
    size = (resolution, resolution)

    match init_mode:
        case "gray":
            patch = torch.full((1, 3, *size), 0.5)
        case "uniform":
            patch = low + (high - low) * torch.rand((1, 3, *size), generator=generator)
        case "color_blocks":
            cells = (_COLOR_BLOCK_CELLS, _COLOR_BLOCK_CELLS)
            picks = torch.randint(len(PRINTABLE_RGB_30), cells, generator=generator)
            blocks = torch.tensor(PRINTABLE_RGB_30)[picks].permute(2, 0, 1).unsqueeze(0)
            patch = F.interpolate(blocks, size=size, mode="nearest")
        case "spectral_noise":
            noise = torch.zeros((1, 3, *size))
            for cells, weight in _SPECTRAL_OCTAVES:
                octave = torch.randn((1, 3, cells, cells), generator=generator)
                noise += weight * F.interpolate(
                    octave, size=size, mode="bicubic", align_corners=False
                )
            floor = noise.amin(dim=(2, 3), keepdim=True)
            span = noise.amax(dim=(2, 3), keepdim=True) - floor
            patch = low + (high - low) * (noise - floor) / span.clamp_min(1e-6)

    return patch.clamp(low, high).to(device)


def _upsample(level: torch.Tensor, resolution: int) -> torch.Tensor:
    if level.shape[-1] == resolution:
        return level

    return F.interpolate(level, size=(resolution, resolution), mode="bicubic", align_corners=False)


def _to_logit(patch: torch.Tensor) -> torch.Tensor:
    low, high = TRAIN_RANGE
    unit = ((patch - low) / (high - low)).clamp(_LOGIT_EPS, 1.0 - _LOGIT_EPS)

    return torch.logit(unit)


class PatchParameterization(nn.Module):
    """Learnable patch that renders to a `(1, 3, R, R)` tensor in `[0.02, 0.98]`.

    `raw` optimizes pixels directly. `pyramid` optimizes logits at sizes 16, 32, 64, 128 and R,
    summed with octave weights after bicubic upsampling, so coarse structure moves faster than
    pixel noise. `ms_pixel` keeps that octave ladder in pixel space instead: the sum is clamped
    rather than passed through a sigmoid, so `d(render) / d(level)` is one everywhere inside the
    trainable range, where a pyramid logit sitting at `p = 0.96` passes only `0.038` of it.
    `coarse_sizes` narrows or extends the octave ladder (for example `(8, 16, 32, 64, 128)` for
    far-distance runs); `None` keeps the default. Every style is initialized so `render()`
    reproduces `init` exactly.
    """

    def __init__(
        self,
        init: torch.Tensor,
        param_style: PatchParamStyle = "raw",
        coarse_sizes: tuple[int, ...] | None = None,
    ) -> None:
        super().__init__()
        self.param_style: PatchParamStyle = param_style
        self.resolution = init.shape[-1]
        self.raw: nn.Parameter | None = None
        self.levels = nn.ParameterList()
        self.weights: tuple[float, ...] = ()

        if param_style == "raw":
            self.raw = nn.Parameter(init.detach().clone().clamp(*TRAIN_RANGE))
            return

        candidates = PYRAMID_COARSE_SIZES if coarse_sizes is None else coarse_sizes
        coarse = sorted({size for size in candidates if size < self.resolution})
        self.weights = (
            *[_COARSE_WEIGHT_BY_SIZE.get(size, _FINE_WEIGHT) for size in coarse],
            _FINE_WEIGHT,
        )
        target = (
            init.detach().clamp(*TRAIN_RANGE)
            if param_style == "ms_pixel"
            else _to_logit(init.detach())
        )
        self._decompose(target, coarse)

    def _decompose(self, target: torch.Tensor, coarse: list[int]) -> None:
        """Split `target` into weighted octaves whose bicubic sum reproduces it."""
        residual = target
        for size, weight in zip(coarse, self.weights, strict=False):
            level = F.interpolate(residual, size=(size, size), mode="area") / weight
            residual = residual - weight * _upsample(level, self.resolution)
            self.levels.append(nn.Parameter(level))
        self.levels.append(nn.Parameter(residual / self.weights[-1]))

    @property
    def level_sizes(self) -> tuple[int, ...]:
        """Side length of each learnable tensor, coarse to fine."""
        if self.raw is not None:
            return (self.resolution,)

        return tuple(level.shape[-1] for level in self.levels)

    def _sum_levels(self) -> torch.Tensor:
        return sum(
            (
                weight * _upsample(level, self.resolution)
                for weight, level in zip(self.weights, self.levels, strict=True)
            ),
            start=torch.zeros_like(self.levels[-1]),
        )

    def render(self) -> torch.Tensor:
        """Current patch as `(1, 3, R, R)` in `[0.02, 0.98]`, differentiable in the parameters."""
        if self.raw is not None:
            return self.raw

        total = self._sum_levels()
        low, high = TRAIN_RANGE
        if self.param_style != "ms_pixel":
            return low + (high - low) * torch.sigmoid(total)
        clamped = total.clamp(low, high)

        return total + (clamped - total).detach()

    @torch.no_grad()
    def clamp_if_raw(self) -> None:
        """Project the parameters back into the trainable range.

        `raw` clamps its pixels. `ms_pixel` folds the clamp residual into the finest octave, which
        sits at full resolution, so the rendered sum returns inside `[0.02, 0.98]` after every step
        and never drifts past it; the render's straight-through clamp supplies gradient one even for
        a pixel that rounding left a few ulp outside, where a plain clamp would freeze it for good.
        The logit pyramid is bounded by design and needs nothing.
        """
        if self.raw is not None:
            self.raw.clamp_(*TRAIN_RANGE)
            return
        if self.param_style != "ms_pixel":
            return

        total = self._sum_levels()
        residual = total.clamp(*TRAIN_RANGE) - total
        if residual.abs().max().item() > 0.0:
            self.levels[-1].add_(residual / self.weights[-1])


def curriculum_progress(step: int, steps: int) -> float:
    """Ramp from 0 at step 1 to 1 at 45% of the run, then hold at 1."""
    return min(1.0, (step - 1) / max(1, int(steps * _CURRICULUM_RAMP_FRAC)))


def _scaled(pair: tuple[float, float], factor: float) -> tuple[float, float]:
    return pair[0] * factor, pair[1] * factor


def curriculum_sim3d(sim: Sim3DConfig, progress: float) -> Sim3DConfig:
    """Copy of `sim` with viewpoint, fold, shadow, and camera degradations eased by `progress`."""
    view = 0.35 + 0.65 * progress
    fold = 0.30 + 0.70 * progress
    optics = 0.25 + 0.75 * progress
    camera = sim.camera.model_copy(
        update={
            "azimuth_deg_range": _scaled(sim.camera.azimuth_deg_range, view),
            "elevation_deg_range": _scaled(sim.camera.elevation_deg_range, view),
            "roll_deg_range": _scaled(sim.camera.roll_deg_range, view),
        }
    )
    material = sim.material.model_copy(
        update={"fold_amplitude_m": sim.material.fold_amplitude_m * fold}
    )
    lighting = sim.lighting.model_copy(
        update={"occluder_shadow_prob": sim.lighting.occluder_shadow_prob * progress}
    )
    isp = sim.isp.model_copy(
        update={
            "defocus_sigma_range": _scaled(sim.isp.defocus_sigma_range, optics),
            "motion_blur_prob": sim.isp.motion_blur_prob * optics,
            "jpeg_prob": sim.isp.jpeg_prob * optics,
        }
    )

    return sim.model_copy(
        update={"camera": camera, "material": material, "lighting": lighting, "isp": isp}
    )


_ALL_SURFACES: tuple[SurfaceType, ...] = ("rigid_board", "cloth_fold", "curved_panel")


def sample_mixed_surface(primary: SurfaceType, draw: float, alt_index: int) -> SurfaceType:
    """Keep the preset's primary surface 60% of the time and mix in the other two 40%."""
    if draw < 0.60:
        return primary

    others = [surface for surface in _ALL_SURFACES if surface != primary]

    return others[alt_index % len(others)]


def maybe_hflip_scene(
    background: torch.Tensor,
    targets: list[Box],
    img_size: int,
    do_flip: bool,
) -> tuple[torch.Tensor, list[Box]]:
    """Horizontally mirror a scene and its pixel boxes to double FNI training diversity."""
    if not do_flip:
        return background, targets

    flipped = torch.flip(background, dims=(3,))
    boxes = [(img_size - x2, y1, img_size - x1, y2) for x1, y1, x2, y2 in targets]

    return flipped, boxes


def apply_training_distance(
    background: torch.Tensor,
    targets: list[Box],
    distance_m: float,
    is_fpi: bool,
    scale_range: tuple[float, float],
) -> tuple[torch.Tensor, list[Box], tuple[float, float]]:
    """Scale scene (FNI) or patch scale range (FPI) to match 3D camera distance."""
    scale = apparent_scale(distance_m)
    if is_fpi:
        low, high = (min(side * scale, 1.0) for side in scale_range)
        return background, targets, (low, high)

    if not targets or scale >= 1.0:
        return background, targets, scale_range

    shrunk, new_target = shrink_scene(background, targets[0], scale)

    return shrunk, [new_target], scale_range
