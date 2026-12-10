"""Bake pre-rendered 1024px >=512spp OptiX-denoised cloth drapes for FNI and FPI."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from yolo_patch_forge.photoreal.config import DrapeRenderConfig
from yolo_patch_forge.photoreal.drape_render import bake_drape_bank


def main() -> int:
    parser = argparse.ArgumentParser(description="Bake 1024px Mitsuba OptiX cloth drape G-buffers")
    parser.add_argument("--out-dir", type=Path, default=Path("runs/photoreal/drapes"))
    parser.add_argument("--resolution", type=int, default=1024)
    parser.add_argument("--spp", type=int, default=512)
    parser.add_argument("--ao-spp", type=int, default=512)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    cfg = DrapeRenderConfig(
        output_dir=args.out_dir,
        resolution=args.resolution,
        spp=args.spp,
        ao_spp=args.ao_spp,
    )
    paths = bake_drape_bank(cfg, overwrite=args.overwrite)
    print(f"Baked {len(paths)} drapes into {cfg.output_dir}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
