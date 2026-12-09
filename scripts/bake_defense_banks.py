"""Bake the defense's own Dust II G-buffer banks on cameras no attack or test suite uses.

Train views use three callouts; val and the fresh test use the other two, each with its own
viewpoints. None of these viewpoints appear in the attack banks or the frozen benchmarks.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from yolo_patch_forge.config import Dust2CharacterType, Dust2WorldSceneType
from yolo_patch_forge.sim3d.dust2_gbuffer import bake_dust2_gbuffer_bank
from yolo_patch_forge.sim3d.dust2_poster import FROZEN_POSTER_MOUNTS, TRAIN_POSTER_MOUNTS
from yolo_patch_forge.sim3d.dust2_poster_gbuffer import bake_poster_gbuffer_bank

Viewpoint = tuple[float, float, float, float, float]

BANK_ROOT = Path("runs/defense_v2/banks")
AGENTS: tuple[Dust2CharacterType, ...] = ("t_phoenix", "ct_sas", "t_number_k", "t_enforcer")
TRAIN_CALLOUTS: tuple[Dust2WorldSceneType, ...] = ("dust2_a_site", "dust2_a_long", "dust2_catwalk")
HELDOUT_CALLOUTS: tuple[Dust2WorldSceneType, ...] = ("dust2_ramp", "dust2_goose")
TRAIN_VIEWPOINTS: tuple[Viewpoint, ...] = (
    (2.7, 18.0, 4.0, 2.4, 5600.0),
    (3.0, -30.0, 7.0, 2.6, 4900.0),
    (3.4, 2.0, 9.0, 2.2, 5800.0),
    (3.7, -16.0, 3.0, 2.9, 5000.0),
    (4.0, 30.0, 6.0, 2.5, 6000.0),
    (4.5, -8.0, 8.0, 2.3, 4800.0),
    (4.9, 20.0, 2.0, 2.7, 5500.0),
    (5.3, -26.0, 6.0, 2.6, 5200.0),
    (5.7, 4.0, 5.0, 2.4, 5700.0),
    (6.0, -14.0, 8.0, 2.8, 5100.0),
    (6.6, 26.0, 4.0, 2.5, 5400.0),
    (7.0, -2.0, 7.0, 2.3, 5300.0),
)
VAL_VIEWPOINTS: tuple[Viewpoint, ...] = (
    (3.2, 8.0, 5.0, 2.5, 5400.0),
    (4.2, -24.0, 7.0, 2.6, 5200.0),
    (5.0, 16.0, 4.0, 2.4, 5600.0),
    (6.3, -10.0, 6.0, 2.7, 5000.0),
)
TEST_VIEWPOINTS: tuple[Viewpoint, ...] = (
    (2.9, -6.0, 6.0, 2.6, 5300.0),
    (3.8, 12.0, 4.0, 2.4, 5500.0),
    (4.8, -20.0, 8.0, 2.5, 5100.0),
    (6.0, 24.0, 5.0, 2.7, 5600.0),
)
SPLITS = {
    "train": (TRAIN_CALLOUTS, TRAIN_VIEWPOINTS, TRAIN_POSTER_MOUNTS, 11001),
    "val": (HELDOUT_CALLOUTS, VAL_VIEWPOINTS, TRAIN_POSTER_MOUNTS, 12001),
    "test": (HELDOUT_CALLOUTS, TEST_VIEWPOINTS, FROZEN_POSTER_MOUNTS, 13001),
}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--splits", nargs="+", default=list(SPLITS), choices=list(SPLITS))
    parser.add_argument("--kinds", nargs="+", default=["fni", "poster"], choices=["fni", "poster"])
    parser.add_argument("--spp", type=int, default=16)
    args = parser.parse_args()

    for split in args.splits:
        callouts, viewpoints, mounts, seed = SPLITS[split]
        if "fni" in args.kinds:
            views = bake_dust2_gbuffer_bank(
                BANK_ROOT / f"fni_{split}",
                agents=AGENTS,
                callouts=callouts,
                viewpoints=viewpoints,
                spp=args.spp,
                base_seed=seed,
            )
            print(f"fni_{split}: {len(views)} views", flush=True)

        if "poster" in args.kinds:
            views = bake_poster_gbuffer_bank(
                BANK_ROOT / f"poster_{split}",
                mounts=mounts,
                callouts=callouts,
                viewpoints=viewpoints,
                spp=args.spp,
                base_seed=seed + 500,
            )
            print(f"poster_{split}: {len(views)} views", flush=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
