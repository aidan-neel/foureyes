"""Run the photoreal held-out COCO benchmark and render visual proof sheets."""

from __future__ import annotations

import argparse
import gc
import sys
from pathlib import Path
from typing import cast

import torch

from yolo_patch_forge.attacks.patch_io import load_patch_tensor
from yolo_patch_forge.models.yolo_adapter import DifferentiableYOLO
from yolo_patch_forge.photoreal.benchmark import run_photoreal_benchmark
from yolo_patch_forge.photoreal.coco_photos import build_or_load_splits
from yolo_patch_forge.photoreal.config import (
    DrapeKind,
    PhotorealBenchConfig,
    PhotoSplitConfig,
)
from yolo_patch_forge.photoreal.contact_sheet import render_photoreal_contact_sheet
from yolo_patch_forge.photoreal.drape_render import load_drape_bank

_FPI_KINDS: set[DrapeKind] = {
    "hanging_pins_2",
    "hanging_pins_3",
    "rail_drape",
    "table_edge",
}


def _checkerboard_patch(resolution: int, device: str) -> torch.Tensor:
    coords = torch.arange(resolution, device=device)
    checks = ((coords[:, None] // 32) + (coords[None, :] // 32)) % 2

    return (0.18 + 0.64 * checks.float()).expand(1, 3, resolution, resolution).clone()


def _release_detectors(detectors: dict[str, DifferentiableYOLO], device: str) -> None:
    detectors.clear()
    gc.collect()
    if device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.empty_cache()


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Held-out photoreal COCO cloth-patch benchmark and contact sheet"
    )
    parser.add_argument("--objective", choices=("fni", "fpi"), required=True)
    parser.add_argument("--patch", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, default=Path("runs/photoreal/bench"))
    parser.add_argument("--drapes-dir", type=Path, default=Path("runs/photoreal/drapes"))
    parser.add_argument("--split-path", type=Path, default=Path("runs/photoreal/splits.json"))
    parser.add_argument("--coco-dir", type=Path, default=PhotoSplitConfig().coco_dir)
    parser.add_argument("--num-sheet", type=int, default=12)
    parser.add_argument("--weights-dir", type=Path, default=Path("weights"))
    parser.add_argument("--device", default="cuda")
    parser.add_argument(
        "--preview-only",
        action="store_true",
        help="Render high-resolution composites/crops without loading YOLO or benchmarking",
    )
    parser.add_argument("--skip-sheet", action="store_true")
    args = parser.parse_args()

    if args.patch is None and not args.preview_only:
        parser.error("--patch is required unless --preview-only is used")
    if args.preview_only and args.skip_sheet:
        parser.error("--preview-only and --skip-sheet leave no work to run")

    split_cfg = PhotoSplitConfig(coco_dir=args.coco_dir, split_path=args.split_path)
    manifest = build_or_load_splits(split_cfg)
    kind_filter = {"torso"} if args.objective == "fni" else _FPI_KINDS
    drapes = load_drape_bank(args.drapes_dir, kind_filter=kind_filter)
    cfg = PhotorealBenchConfig(objective=args.objective)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    if args.patch is not None:
        patch = load_patch_tensor(args.patch, device=args.device)
    else:
        patch = _checkerboard_patch(256, args.device)

    if not args.skip_sheet:
        detectors = None
        if not args.preview_only:
            detectors = {
                name: DifferentiableYOLO(name, weights_dir=args.weights_dir, device=args.device)
                for name in cfg.eval_models
            }
        try:
            sheet_path = render_photoreal_contact_sheet(
                patch,
                manifest,
                drapes,
                args.coco_dir,
                cfg,
                args.out_dir,
                num_images=args.num_sheet,
                detectors=detectors,
                device=args.device,
            )
            print(f"Contact sheet: {sheet_path}")
            print(f"Audit crops: {args.out_dir / 'crops'}")
        finally:
            if detectors is not None:
                _release_detectors(detectors, args.device)

    if args.preview_only:
        return 0

    assert args.patch is not None
    report_path = args.out_dir / f"benchmark_{args.objective}.json"
    report = run_photoreal_benchmark(
        args.patch,
        manifest,
        drapes,
        args.coco_dir,
        cfg,
        weights_dir=args.weights_dir,
        device=args.device,
        save_json=report_path,
    )
    print(f"Benchmark JSON: {report_path}")
    per_model = cast(dict[str, dict[str, float]], report["per_model"])
    for model_name, metrics in per_model.items():
        if cfg.objective == "fni":
            print(
                f"{model_name}: recall_drop={metrics['recall_drop']:.1%} "
                f"asr_on_clean_hits={metrics['asr_on_clean_hits']:.1%}"
            )
        else:
            print(
                f"{model_name}: hallucination_rate={metrics['hallucination_rate']:.1%} "
                f"control={metrics['control_hallucination_rate']:.1%}"
            )

    return 0


if __name__ == "__main__":
    sys.exit(main())
