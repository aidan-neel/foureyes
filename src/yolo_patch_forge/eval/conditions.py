"""Pure scheduling of benchmark conditions and the distance model for photographed scenes."""

from __future__ import annotations

import math
from collections.abc import Sequence
from itertools import cycle, islice
from typing import NamedTuple

import numpy as np
import torch
import torch.nn.functional as F

from yolo_patch_forge.config import EvalConfig, Sim3DConfig, WorldSceneType
from yolo_patch_forge.data.datasets import Box
from yolo_patch_forge.sim3d.mitsuba_world import SceneSample, sample_scene_params

LIGHTING_REGIMES = ("sunny_direct", "oblique_shadow", "indoor_warm", "overcast_cool")

_SUN_FIELDS = ("sun_irradiance", "ambient_radiance", "color_temp_kelvin", "sun_elevation_deg")
# Values for _SUN_FIELDS, then the sun's azimuth offset from the camera.
_LIGHTING: dict[str, tuple[float, float, float, float, float]] = {
    "sunny_direct": (3.8, 0.45, 5600.0, 52.0, 20.0),
    "oblique_shadow": (3.2, 0.35, 5000.0, 28.0, 55.0),
    "indoor_warm": (0.9, 0.55, 3400.0, 68.0, 30.0),
    "overcast_cool": (0.45, 0.95, 6800.0, 60.0, 25.0),
}
_FULL_WORLDS: tuple[WorldSceneType, ...] = ("outdoor_street", "indoor_office", "courtyard")
_REFERENCE_DISTANCE_M = 2.5
_APPARENT_SCALE_RANGE = (0.5, 1.3)
_PAD_VALUE = 114 / 255


class Condition(NamedTuple):
    """One scheduled render: lighting regime, 3D scene sample, and camera-noise seed."""

    index: int
    lighting: str
    sample: SceneSample
    pixel_seed: int


def distance_bucket(distance_m: float) -> str:
    """``near`` below 2 m, ``mid`` below 6 m, otherwise ``far``."""
    if distance_m < 2.0:
        return "near"

    return "mid" if distance_m < 6.0 else "far"


def _balanced[T](values: Sequence[T], count: int, rng: np.random.Generator) -> list[T]:
    repeated = list(islice(cycle(values), count))

    return [repeated[int(i)] for i in rng.permutation(count)]


def plan_conditions(
    eval_cfg: EvalConfig, sim_cfg: Sim3DConfig, count: int, full_world: bool
) -> list[Condition]:
    """Patch-independent schedule of lighting, surface, pose, and noise seeds."""
    rng = np.random.default_rng([eval_cfg.seed, int(full_world)])
    distances = _balanced(eval_cfg.distances_m, count, rng)
    azimuths = _balanced(eval_cfg.azimuths_deg, count, rng)
    elevations = _balanced(eval_cfg.elevations_deg, count, rng)
    surfaces = list(islice(cycle(eval_cfg.surface_types), count))
    if full_world:
        surfaces = _balanced(eval_cfg.surface_types, count, rng)

    conditions: list[Condition] = []
    for index in range(count):
        lighting = LIGHTING_REGIMES[index % len(LIGHTING_REGIMES)]
        world = _FULL_WORLDS[index % len(_FULL_WORLDS)] if full_world else "composite_world"
        *sun_values, sun_offset = _LIGHTING[lighting]
        # The sun crosses to the other side of the view axis so it still lights the patch face.
        side = -1.0 if azimuths[index] > 0 else 1.0
        update = {
            "distance_m": distances[index],
            "azimuth_deg": azimuths[index],
            "elevation_deg": elevations[index],
            "sun_azimuth_deg": azimuths[index] + side * sun_offset,
            "indoor": lighting == "indoor_warm",
            "has_occluder_shadow": lighting == "oblique_shadow",
        } | dict(zip(_SUN_FIELDS, sun_values, strict=True))
        sample = sample_scene_params(sim_cfg, rng, world, surfaces[index]).model_copy(update=update)
        conditions.append(Condition(index, lighting, sample, int(rng.integers(0, 2**31 - 1))))

    return conditions


def apparent_scale(distance_m: float) -> float:
    """Square-root compressed size falloff, so far views stay large enough to be detectable."""
    scale = math.sqrt(_REFERENCE_DISTANCE_M / max(distance_m, 0.1))

    return float(np.clip(scale, *_APPARENT_SCALE_RANGE))


def shrink_scene(image: torch.Tensor, box: Box, scale: float) -> tuple[torch.Tensor, Box]:
    """Move the whole photographed scene farther away by shrinking it onto a gray border."""
    size = image.shape[-1]
    inner = round(size * min(scale, 1.0))
    if inner >= size:
        return image, box

    pad = (size - inner) // 2
    resized = F.interpolate(
        image, size=(inner, inner), mode="bilinear", align_corners=False, antialias=True
    )
    border = (pad, size - inner - pad, pad, size - inner - pad)
    x1, y1, x2, y2 = (value * inner / size + pad for value in box)

    return F.pad(resized, border, value=_PAD_VALUE), (x1, y1, x2, y2)
