"""Dust II callout coordinates, sightlines, and character identifiers."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from yolo_patch_forge.config import Dust2CharacterType, Dust2WorldSceneType, WorldSceneType

DEFAULT_ASSETS_DIR = Path("assets/dust2")
CS2_ASSETS_DIR = Path("assets/cs2")

DUST2_WORLD_SCENES: tuple[Dust2WorldSceneType, ...] = (
    "dust2_a_site",
    "dust2_a_long",
    "dust2_catwalk",
    "dust2_ramp",
    "dust2_goose",
)

DUST2_CHARACTERS: tuple[Dust2CharacterType, ...] = (
    "t_phoenix",
    "ct_sas",
    "t_number_k",
    "t_enforcer",
)


@dataclass(frozen=True)
class Dust2Callout:
    """Verified unobstructed Dust II agent stand point and sightline orientation."""

    scene_id: Dust2WorldSceneType
    label: str
    position: tuple[float, float, float]
    facing_yaw_deg: float
    default_distance_m: float
    default_elevation_deg: float
    sun_direction: tuple[float, float, float]


DUST2_CALLOUTS: dict[Dust2WorldSceneType, Dust2Callout] = {
    "dust2_a_site": Dust2Callout(
        "dust2_a_site", "Dust II · A-Site", (0.0, 0.0, 0.5), 0.0, 3.6, 5.0, (-0.48, -0.68, -0.55)
    ),
    "dust2_a_long": Dust2Callout(
        "dust2_a_long",
        "Dust II · A-Long",
        (-34.0, 0.0, -9.5),
        -90.0,
        3.8,
        5.0,
        (-0.40, -0.74, -0.52),
    ),
    "dust2_catwalk": Dust2Callout(
        "dust2_catwalk",
        "Dust II · Catwalk",
        (-10.5, 2.5, 8.5),
        90.0,
        3.7,
        4.0,
        (-0.46, -0.72, -0.50),
    ),
    "dust2_ramp": Dust2Callout(
        "dust2_ramp", "Dust II · A-Ramp", (12.5, 0.0, 13.6), 0.0, 3.8, 5.0, (-0.44, -0.70, -0.54)
    ),
    "dust2_goose": Dust2Callout(
        "dust2_goose", "Dust II · Goose", (11.5, 0.0, -8.5), -45.0, 3.8, 5.0, (-0.48, -0.70, -0.52)
    ),
}


def is_dust2_world(world_scene: WorldSceneType | str) -> bool:
    """Return True when `world_scene` names one of the Dust II callout scenes."""
    return world_scene in DUST2_CALLOUTS
