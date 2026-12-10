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
    compare_v4_vs_v5_on_val,
    create_real_person_baseline_crop,
    freeze_candidate,
    guard_and_mark_frozen_test,
    mark_frozen_test_scored,
    run_fpi_size_sweep,
    run_photoreal_benchmark,
)
from yolo_patch_forge.photoreal.coco_photos import (
    FniPhotoRecord,
    PhotoSplitManifest,
    build_or_load_splits,
    prepare_fni_photo,
)
from yolo_patch_forge.photoreal.config import (
    DEFAULT_EVAL_MODELS,
    DEFAULT_POSTER_SIDE_CM,
    CompositeConfig,
    DrapeKind,
    PhotorealBenchConfig,
    PhotoSplitConfig,
)
from yolo_patch_forge.photoreal.contact_sheet import (
    render_photoreal_contact_sheet,
    render_v4_vs_v5_comparison,
)
from yolo_patch_forge.photoreal.drape_render import load_drape_bank
from yolo_patch_forge.photoreal.eligibility import require_fni_handheld_eligible
from yolo_patch_forge.photoreal.realism_eval import (
    run_printed_shirt_realism_eval,
    run_realism_eval,
)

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


def _v4_sheet_records(
    manifest: PhotoSplitManifest,
    coco_dir: Path,
    cfg: PhotorealBenchConfig,
    image_ids: list[int] | None,
    count: int,
) -> list[FniPhotoRecord]:
    source = [*manifest.fni_val, *manifest.fni_test]
    if image_ids is not None:
        all_records = [*manifest.fni_train, *manifest.fni_val, *manifest.fni_test]
        by_id = {record.image_id: record for record in all_records}
        missing = [image_id for image_id in image_ids if image_id not in by_id]
        if missing:
            raise ValueError(f"sheet image ids missing from FNI splits: {missing}")
        return [by_id[image_id] for image_id in image_ids]

    scored = []
    for record in source:
        photo = prepare_fni_photo(record, coco_dir, cfg.img_size, remove_shirt_logo=True)
        scored.append((photo.wrinkle_score, record.image_id, record))
    ranked = sorted(scored, key=lambda row: (-row[0], row[1]))
    return [record for _, _, record in ranked[:count]]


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
    parser.add_argument("--eval-models", nargs="+", default=None)
    parser.add_argument("--split", choices=("val", "test"), default="val")
    parser.add_argument("--frozen-json", type=Path, help="frozen candidate for test scoring")
    parser.add_argument("--freeze-out", type=Path, help="write frozen candidate after val scoring")
    parser.add_argument("--rescore", action="store_true", help="permit second test scoring")
    parser.add_argument("--person-baseline", type=Path, help="real-person square FPI baseline arm")
    parser.add_argument("--make-person-baseline", type=Path, help="create train-split person crop")
    parser.add_argument("--media", choices=("paper", "cloth"), default="paper")
    parser.add_argument("--fni-side-cm", type=float, default=DEFAULT_POSTER_SIDE_CM)
    parser.add_argument("--fpi-side-cm", type=float, default=DEFAULT_POSTER_SIDE_CM)
    parser.add_argument("--ink-budget", type=float, default=None)
    parser.add_argument("--eligibility-rule", default=None)
    parser.add_argument("--selection-rule", default=None)
    parser.add_argument("--size-sweep", type=float, nargs="+", metavar="CM")
    parser.add_argument("--compare-v1-vs-v2", action="store_true", help="v1/v2 attack comparison")
    parser.add_argument("--eval-realism", action="store_true", help="realism AUC eval")
    parser.add_argument(
        "--fni-mode", choices=("poster_handheld", "v5", "v4", "v1"), default="poster_handheld"
    )
    parser.add_argument(
        "--fpi-mode", choices=("poster_wall", "cloth_v2", "cloth_v1"), default="poster_wall"
    )
    parser.add_argument("--num-closeups", type=int, default=8)
    parser.add_argument("--compare-v4-vs-v5", action="store_true")
    parser.add_argument("--v4-patch", type=Path)
    parser.add_argument("--eval-printed-realism", action="store_true")
    parser.add_argument(
        "--printed-manifest",
        type=Path,
        default=Path("runs/photoreal/real_printed_shirts/manifest.json"),
    )
    parser.add_argument("--v4-vs-v5-sheet", type=Path)
    parser.add_argument("--sheet-image-ids")
    parser.add_argument("--preview-only", action="store_true")
    parser.add_argument("--skip-sheet", action="store_true")
    args = parser.parse_args()

    # fmt: off
    needs_patch_pair = bool(
        args.compare_v4_vs_v5 or args.eval_printed_realism or args.v4_vs_v5_sheet is not None)
    if args.patch is None and (not args.preview_only or needs_patch_pair):
        parser.error("--patch is required unless --preview-only is used without v4 comparisons")
    if args.preview_only and args.skip_sheet and args.v4_vs_v5_sheet is None:
        parser.error("--preview-only and --skip-sheet leave no work to run")
    val_only = (
        args.freeze_out is not None or args.size_sweep is not None
        or args.compare_v1_vs_v2 or args.compare_v4_vs_v5 or args.eval_printed_realism)
    if args.split == "test" and val_only:
        parser.error("freeze-out, sweeps, and v4/v5 or realism comparisons require --split val")
    if args.split == "test" and not args.preview_only and args.frozen_json is None:
        parser.error("--frozen-json is required when scoring --split test")
    modes = sum((
        args.size_sweep is not None, args.compare_v1_vs_v2, args.eval_realism,
        args.compare_v4_vs_v5, args.eval_printed_realism))
    if modes > 1:
        parser.error("size sweep and comparison/realism evaluation modes are mutually exclusive")
    if args.size_sweep is not None and args.objective != "fpi":
        parser.error("--size-sweep requires --objective fpi")
    if args.person_baseline is not None and args.objective != "fpi":
        parser.error("--person-baseline requires --objective fpi")
    if needs_patch_pair and args.v4_patch is None:
        parser.error("--v4-patch is required for v4 comparisons")
    if needs_patch_pair and args.objective != "fni":
        parser.error("v4/v5 comparisons require --objective fni")
    if args.sheet_image_ids is not None and args.v4_vs_v5_sheet is None:
        parser.error("--sheet-image-ids requires --v4-vs-v5-sheet")
    if args.rescore and args.frozen_json is None:
        parser.error("--rescore only makes sense with --frozen-json")

    split_cfg = PhotoSplitConfig(coco_dir=args.coco_dir, split_path=args.split_path)
    manifest = build_or_load_splits(split_cfg)
    if args.objective == "fni" and args.fni_mode == "poster_handheld":
        records = manifest.fni_val if args.split == "val" else manifest.fni_test
        require_fni_handheld_eligible(records, args.split)
    kind_filter = {"torso"} if args.objective == "fni" else _FPI_KINDS
    drapes = load_drape_bank(args.drapes_dir, kind_filter=kind_filter)
    composite = CompositeConfig(
        deterministic=True, jpeg_prob=0.0, media=args.media,
        fni_physical_side_cm=args.fni_side_cm, fpi_physical_side_cm=args.fpi_side_cm,
        fni_mode=args.fni_mode, fpi_mode=args.fpi_mode)
    cfg = PhotorealBenchConfig(
        objective=args.objective, media=args.media,
        eval_models=tuple(args.eval_models) if args.eval_models else DEFAULT_EVAL_MODELS,
        fni_physical_side_cm=args.fni_side_cm, fpi_physical_side_cm=args.fpi_side_cm,
        composite=composite)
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
                patch, manifest, drapes, args.coco_dir, cfg, args.out_dir,
                split=args.split, num_images=args.num_sheet,
                num_closeups=args.num_closeups, detectors=detectors, device=args.device)
            print(f"Contact sheet: {sheet_path}")
            print(f"Audit crops: {args.out_dir / 'crops'}")
        finally:
            if detectors is not None:
                _release_detectors(detectors, args.device)

    if args.v4_vs_v5_sheet is not None:
        assert args.patch is not None and args.v4_patch is not None
        raw_ids = args.sheet_image_ids
        image_ids = [int(part) for part in raw_ids.split(",") if part] if raw_ids else None
        sheet_records = _v4_sheet_records(
            manifest, args.coco_dir, cfg, image_ids, max(1, args.num_closeups))
        render_v4_vs_v5_comparison(
            args.v4_patch, args.patch, sheet_records, drapes, args.coco_dir,
            args.v4_vs_v5_sheet, cfg, device=args.device)
        print(f"v4-vs-v5 comparison sheet: {args.v4_vs_v5_sheet}")

    if args.preview_only:
        return 0

    assert args.patch is not None
    if args.size_sweep is not None:
        sweep_path = args.out_dir / "size_sweep_val.json"
        run_fpi_size_sweep(
            args.patch, manifest, drapes, args.coco_dir, cfg,
            person_baseline_path=person_baseline, sizes_cm=tuple(args.size_sweep),
            weights_dir=args.weights_dir, device=args.device, save_json=sweep_path)
        print(f"Size sweep JSON: {sweep_path}")
        return 0

    if args.compare_v1_vs_v2:
        compare_path = args.out_dir / "v1_vs_v2_val.json"
        compare_v1_vs_v2_on_val(
            args.patch, manifest, drapes, args.coco_dir, cfg,
            weights_dir=args.weights_dir, device=args.device, save_json=compare_path)
        print(f"v1-vs-v2 comparison JSON: {compare_path}")
        return 0

    if args.compare_v4_vs_v5:
        assert args.v4_patch is not None
        compare_path = args.out_dir / "v4_vs_v5_val.json"
        compare_v4_vs_v5_on_val(
            args.v4_patch, args.patch, manifest, drapes, args.coco_dir, args.weights_dir,
            cfg, device=args.device, save_json=compare_path)
        print(f"v4-vs-v5 comparison JSON: {compare_path}")
        return 0

    if args.eval_printed_realism:
        assert args.v4_patch is not None
        realism_path = args.out_dir / "printed_realism_val.json"
        run_printed_shirt_realism_eval(
            args.v4_patch, args.patch, manifest, drapes, args.coco_dir,
            args.printed_manifest, cfg, device=args.device, save_json=realism_path)
        print(f"Printed realism eval JSON: {realism_path}")
        return 0

    if args.eval_realism:
        realism_path = args.out_dir / "realism_val.json"
        run_realism_eval(
            args.patch, manifest, drapes, args.coco_dir, cfg,
            device=args.device, save_json=realism_path)
        print(f"Realism eval JSON: {realism_path}")
        return 0

    report_path = args.out_dir / f"benchmark_{args.objective}_{args.split}.json"
    report = run_photoreal_benchmark(
        args.patch, manifest, drapes, args.coco_dir, cfg, split=args.split,
        person_baseline_path=person_baseline, weights_dir=args.weights_dir,
        device=args.device, save_json=report_path)
    print(f"Benchmark JSON: {report_path}")

    if args.split == "test":
        assert args.frozen_json is not None
        mark_frozen_test_scored(args.frozen_json, report_path)
        print(f"Frozen candidate marked test-scored: {args.frozen_json}")
    elif args.freeze_out is not None:
        freeze_candidate(
            args.patch, args.split_path, cfg, report, args.freeze_out,
            ink_budget=args.ink_budget, eligibility_rule=args.eligibility_rule,
            selection_rule=args.selection_rule)
        print(f"Frozen candidate written: {args.freeze_out}")

    per_model = cast(dict[str, dict[str, float]], report["per_model"])
    for model_name, metrics in per_model.items():
        if cfg.objective == "fni":
            print(
                f"{model_name}: clean/gray/white/noise/patched "
                f"r@.25={metrics['clean_recall']:.3f}/{metrics['control_recall']:.3f}/"
                f"{metrics['white_control_recall']:.3f}/{metrics['noise_control_recall']:.3f}/"
                f"{metrics['patched_recall']:.3f} "
                f"r@.50={metrics['clean_recall_050']:.3f}/{metrics['control_recall_050']:.3f}/"
                f"{metrics['white_control_recall_050']:.3f}/"
                f"{metrics['noise_control_recall_050']:.3f}/{metrics['patched_recall_050']:.3f} "
                f"conf={metrics['mean_clean_matched_conf']:.3f}/"
                f"{metrics['mean_control_matched_conf']:.3f}/"
                f"{metrics['mean_white_control_matched_conf']:.3f}/"
                f"{metrics['mean_noise_control_matched_conf']:.3f}/"
                f"{metrics['mean_patched_matched_conf']:.3f}"
            )
        else:
            print(
                f"{model_name}: hallucination_rate={metrics['hallucination_rate']:.1%} "
                f"control={metrics['control_hallucination_rate']:.1%}"
            )

    return 0


# fmt: on

if __name__ == "__main__":
    sys.exit(main())
