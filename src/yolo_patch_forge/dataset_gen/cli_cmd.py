"""CLI subcommand registration and runner for building the generalizable patch dataset."""

from __future__ import annotations

import argparse
from pathlib import Path

from yolo_patch_forge.config import ForgeSettings
from yolo_patch_forge.data.calibration import calibrate_from_recorded_sessions
from yolo_patch_forge.dataset_gen import PatchDatasetBuilder, default_diverse_recipes


def register_dataset_subcommand(
    subparsers: argparse._SubParsersAction[argparse.ArgumentParser],
) -> None:
    """Register the `dataset` subcommand on the main CLI parser."""
    cmd = subparsers.add_parser(
        "dataset",
        help="generate a diverse multi-family adversarial patch + 3D rendered mask dataset",
    )
    cmd.add_argument("--output-dir", type=Path, default=Path("datasets/patch_forge_v1"))
    cmd.add_argument("--steps-fpi", type=int, default=180)
    cmd.add_argument("--steps-fni", type=int, default=260)
    cmd.add_argument("--scenes-per-patch", type=int, default=6)
    cmd.add_argument("--render-spp", type=int, default=8)
    cmd.add_argument("--batch-size", type=int, default=6)
    cmd.add_argument("--eval-samples", type=int, default=16)
    cmd.add_argument("--seed", type=int, default=100)
    cmd.set_defaults(handler=run_dataset_command)


def run_dataset_command(args: argparse.Namespace, settings: ForgeSettings) -> None:
    """Build or resume the diverse adversarial patch dataset."""
    calibration = None
    if settings.recorded_dir.is_dir():
        try:
            calibration = calibrate_from_recorded_sessions(settings.recorded_dir)
        except FileNotFoundError:
            calibration = None

    recipes = default_diverse_recipes(
        steps_fpi=args.steps_fpi,
        steps_fni=args.steps_fni,
        seed_base=args.seed,
    )
    builder = PatchDatasetBuilder(settings, args.output_dir, calibration=calibration)
    manifest = builder.build(
        recipes=recipes,
        scenes_per_patch=args.scenes_per_patch,
        render_spp=args.render_spp,
        batch_size=args.batch_size,
        eval_samples=args.eval_samples,
    )
    total_scenes = sum(manifest.scene_counts.values())
    print(
        f"Dataset ready at {args.output_dir}: {manifest.patch_count} adversarial patches, "
        f"{manifest.benign_texture_count} benign textures, {total_scenes} 3D rendered scenes "
        f"(split_disjoint_verified={manifest.split_disjoint_verified})"
    )
