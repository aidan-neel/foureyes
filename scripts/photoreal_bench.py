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
from yolo_patch_forge.photoreal.benchmark import (
    compare_v1_vs_v2_on_val,
    create_real_person_baseline_crop,
    freeze_candidate,
    guard_and_mark_frozen_test,
    mark_frozen_test_scored,
    run_fpi_size_sweep,
    run_photoreal_benchmark,
)
from yolo_patch_forge.photoreal.coco_photos import build_or_load_splits
from yolo_patch_forge.photoreal.config import (
    CompositeConfig,
    DrapeKind,
    PhotorealBenchConfig,
    PhotoSplitConfig,
)
from yolo_patch_forge.photoreal.contact_sheet import render_photoreal_contact_sheet
from yolo_patch_forge.photoreal.drape_render import load_drape_bank
from yolo_patch_forge.photoreal.realism_eval import run_realism_eval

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
    parser.add_argument("--split", choices=("val", "test"), default="val")
    parser.add_argument("--frozen-json", type=Path, help="frozen candidate for test scoring")
    parser.add_argument("--freeze-out", type=Path, help="write frozen candidate after val scoring")
    parser.add_argument("--rescore", action="store_true", help="permit second test scoring")
    parser.add_argument("--person-baseline", type=Path, help="real-person square FPI baseline arm")
    parser.add_argument("--make-person-baseline", type=Path, help="create train-split person crop")
    parser.add_argument("--fpi-side-cm", type=float, default=61.0)
    parser.add_argument("--size-sweep", type=float, nargs="+", metavar="CM")
    parser.add_argument("--compare-v1-vs-v2", action="store_true", help="v1/v2 attack comparison")
    parser.add_argument("--eval-realism", action="store_true", help="realism AUC eval")
    parser.add_argument("--preview-only", action="store_true")
    parser.add_argument("--skip-sheet", action="store_true")
    args = parser.parse_args()

    if args.patch is None and not args.preview_only:
        parser.error("--patch is required unless --preview-only is used")
    if args.preview_only and args.skip_sheet:
        parser.error("--preview-only and --skip-sheet leave no work to run")
    if args.split == "test" and not args.preview_only and args.frozen_json is None:
        parser.error("--frozen-json is required when scoring --split test")
    val_only = args.freeze_out is not None or args.size_sweep is not None or args.compare_v1_vs_v2
    if args.split == "test" and val_only:
        parser.error(
            "--freeze-out, --size-sweep, and --compare-v1-vs-v2 are only valid with --split val"
        )
    modes = sum((args.size_sweep is not None, args.compare_v1_vs_v2, args.eval_realism))
    if modes > 1:
        parser.error("--size-sweep, --compare-v1-vs-v2, and --eval-realism are mutually exclusive")
    if args.size_sweep is not None and args.objective != "fpi":
        parser.error("--size-sweep requires --objective fpi")
    if args.person_baseline is not None and args.objective != "fpi":
        parser.error("--person-baseline requires --objective fpi")
    if args.rescore and args.frozen_json is None:
        parser.error("--rescore only makes sense with --frozen-json")

    split_cfg = PhotoSplitConfig(coco_dir=args.coco_dir, split_path=args.split_path)
    manifest = build_or_load_splits(split_cfg)
    kind_filter = {"torso"} if args.objective == "fni" else _FPI_KINDS
    drapes = load_drape_bank(args.drapes_dir, kind_filter=kind_filter)
    composite = CompositeConfig(
        deterministic=True, jpeg_prob=0.0, fpi_physical_side_cm=args.fpi_side_cm
    )
    cfg = PhotorealBenchConfig(
        objective=args.objective, fpi_physical_side_cm=args.fpi_side_cm, composite=composite
    )
    args.out_dir.mkdir(parents=True, exist_ok=True)

    person_baseline = args.person_baseline
    if args.make_person_baseline is not None:
        create_real_person_baseline_crop(manifest, args.coco_dir, args.make_person_baseline)
        print(f"Person baseline crop: {args.make_person_baseline}")
        person_baseline = person_baseline or args.make_person_baseline

    if args.patch is not None:
        patch = load_patch_tensor(args.patch, device=args.device)
    else:
        patch = _checkerboard_patch(256, args.device)

    if args.split == "test" and not args.preview_only:
        assert args.frozen_json is not None
        frozen = guard_and_mark_frozen_test(
            args.frozen_json, args.patch, args.split_path, allow_rescore=args.rescore
        )
        if frozen.objective != cfg.objective:
            parser.error(
                f"frozen candidate objective {frozen.objective!r} does not match {cfg.objective!r}"
            )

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
                split=args.split,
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
    if args.size_sweep is not None:
        sweep_path = args.out_dir / "size_sweep_val.json"
        run_fpi_size_sweep(
            args.patch,
            manifest,
            drapes,
            args.coco_dir,
            cfg,
            person_baseline_path=person_baseline,
            sizes_cm=tuple(args.size_sweep),
            weights_dir=args.weights_dir,
            device=args.device,
            save_json=sweep_path,
        )
        print(f"Size sweep JSON: {sweep_path}")
        return 0

    if args.compare_v1_vs_v2:
        compare_path = args.out_dir / "v1_vs_v2_val.json"
        compare_v1_vs_v2_on_val(
            args.patch,
            manifest,
            drapes,
            args.coco_dir,
            cfg,
            weights_dir=args.weights_dir,
            device=args.device,
            save_json=compare_path,
        )
        print(f"v1-vs-v2 comparison JSON: {compare_path}")
        return 0

    if args.eval_realism:
        realism_path = args.out_dir / "realism_val.json"
        run_realism_eval(
            args.patch,
            manifest,
            drapes,
            args.coco_dir,
            cfg,
            device=args.device,
            save_json=realism_path,
        )
        print(f"Realism eval JSON: {realism_path}")
        return 0

    report_path = args.out_dir / f"benchmark_{args.objective}_{args.split}.json"
    report = run_photoreal_benchmark(
        args.patch,
        manifest,
        drapes,
        args.coco_dir,
        cfg,
        split=args.split,
        person_baseline_path=person_baseline,
        weights_dir=args.weights_dir,
        device=args.device,
        save_json=report_path,
    )
    print(f"Benchmark JSON: {report_path}")

    if args.split == "test":
        assert args.frozen_json is not None
        mark_frozen_test_scored(args.frozen_json, report_path)
        print(f"Frozen candidate marked test-scored: {args.frozen_json}")
    elif args.freeze_out is not None:
        freeze_candidate(args.patch, args.split_path, cfg, report, args.freeze_out)
        print(f"Frozen candidate written: {args.freeze_out}")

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
