"""Command line entrypoint: calibrate, train, eval, and the end-to-end patch forge suite."""

from __future__ import annotations

import argparse
import logging
import shutil
import sys
from pathlib import Path

from pydantic import BaseModel

from yolo_patch_forge.attacks.optimizer import PatchTrainer, TrainResult
from yolo_patch_forge.attacks.presets import ALL_PRESET_NAMES, PRESET_NAMES, build_preset_config
from yolo_patch_forge.config import (
    CameraCalibrationProfile,
    EvalConfig,
    ForgeSettings,
    SimBackend,
    TrainConfig,
)
from yolo_patch_forge.data.calibration import calibrate_from_recorded_sessions
from yolo_patch_forge.data.datasets import SceneDataset
from yolo_patch_forge.dataset_gen.cli_cmd import register_dataset_subcommand
from yolo_patch_forge.defense.cli_cmd import register_defense_subcommand
from yolo_patch_forge.eval.arena_charts import save_condition_dumbbell, save_pareto_frontier
from yolo_patch_forge.eval.bench3d import (
    BenchRenderSample,
    ComparisonReport,
    PatchBenchReport,
    Physical3DBenchmark,
)
from yolo_patch_forge.eval.visualize import (
    save_2d_vs_3d_chart,
    save_multi_view_grid,
    save_patch_gallery,
    save_side_by_side,
)
from yolo_patch_forge.models.yolo_adapter import YOLOEnsemble

logger = logging.getLogger(__name__)

_TRAIN_MODELS = ["yolo11n.pt"]
_EVAL_MODELS = ["yolo11n.pt", "yolov8n.pt"]
_SIDE_BY_SIDE_COUNT = 3
_GRID_RENDERS = 6


class SuiteSummary(BaseModel):
    """Everything one suite run measured, as written to `suite_summary.json`."""

    seed: int
    train_steps: int
    batch_size: int
    train_models: list[str]
    eval_models: list[str]
    eval_samples: int
    eval_spp: int
    calibration: CameraCalibrationProfile | None
    training: list[TrainResult]
    comparisons: list[ComparisonReport]


def _try_calibration(recorded_dir: Path) -> CameraCalibrationProfile | None:
    if not recorded_dir.is_dir():
        logger.warning("No recorded sessions at %s; camera is uncalibrated", recorded_dir)
        return None

    try:
        return calibrate_from_recorded_sessions(recorded_dir)
    except FileNotFoundError as error:
        logger.warning("Camera is uncalibrated: %s", error)
        return None


def _save_profile(profile: CameraCalibrationProfile, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(profile.model_dump_json(indent=2))


def _train_config(
    preset: str,
    backend: SimBackend | None,
    *,
    steps: int | None,
    batch_size: int | None,
    models: list[str] | None,
    seed: int,
    output_root: Path,
) -> TrainConfig:
    cfg = build_preset_config(preset, backend, steps, output_root, models, seed)
    if batch_size is None:
        return cfg

    return TrainConfig.model_validate(cfg.model_dump() | {"batch_size": batch_size})


def _save_renders(
    preset: str,
    class_id: int,
    renders: list[BenchRenderSample],
    world_renders: list[BenchRenderSample],
    output_dir: Path,
) -> list[Path]:
    paths = [
        save_side_by_side(
            sample, output_dir / f"{preset}_side_by_side_{index}.png", preset, class_id
        )
        for index, sample in enumerate(renders[:_SIDE_BY_SIDE_COUNT], start=1)
    ]
    grids = (
        ("3d_grid", "angles and lighting", renders),
        ("full_world_grid", "full 3D worlds", world_renders),
    )
    for suffix, heading, samples in grids:
        if samples:
            path = output_dir / f"{preset}_{suffix}.png"
            title = f"{preset}: {heading}"
            paths.append(save_multi_view_grid(samples, path, title, class_id))

    return paths


def _run_calibrate(args: argparse.Namespace, settings: ForgeSettings) -> None:
    profile = calibrate_from_recorded_sessions(args.recorded_dir or settings.recorded_dir)
    _save_profile(profile, args.output)

    print(
        f"Calibrated from {profile.frame_count} frames in {len(profile.session_ids)} sessions: "
        f"luma {profile.mean_luma:.3f}, noise std {profile.estimated_noise_std:.4f}, "
        f"sharpness {profile.laplacian_sharpness:.5f}\nProfile: {args.output}"
    )


def _run_train(args: argparse.Namespace, settings: ForgeSettings) -> None:
    cfg = _train_config(
        args.preset,
        args.backend,
        steps=args.steps,
        batch_size=args.batch_size,
        models=args.models,
        seed=args.seed,
        output_root=args.output_dir,
    )
    calibration = _try_calibration(settings.recorded_dir) if args.calibrate else None
    result = PatchTrainer(cfg, settings, calibration).train()

    print(
        f"Trained {result.name}: {result.steps} steps in {result.elapsed_sec:.1f} s, "
        f"attack loss {result.final_attack_loss:.4f}\n"
        f"Raw patch: {result.patch_raw_path}\n"
        f"Print-ready patch: {result.patch_print_path}"
    )


def _run_eval(args: argparse.Namespace, settings: ForgeSettings) -> None:
    eval_cfg = EvalConfig(num_samples=args.num_samples, spp_eval=args.spp, models=args.models)
    train_cfg = build_preset_config(args.preset)
    bench = Physical3DBenchmark(eval_cfg, settings, _try_calibration(settings.recorded_dir))

    report: ComparisonReport | PatchBenchReport
    if args.baseline_patch is None:
        report, renders, world_renders = bench.evaluate_patch(
            args.patch, train_cfg, collect_renders=_GRID_RENDERS
        )
        scored = [report]
    else:
        report, renders, world_renders = bench.compare_2d_vs_3d(
            args.baseline_patch, args.patch, train_cfg, collect_renders=_GRID_RENDERS
        )
        scored = [report.baseline_2d, report.trained_3d]

    args.output_dir.mkdir(parents=True, exist_ok=True)
    report_path = args.output_dir / "eval_report.json"
    report_path.write_text(report.model_dump_json(indent=2))
    _save_renders(args.preset, train_cfg.target_class_id, renders, world_renders, args.output_dir)

    for patch_report in scored:
        for model, metrics in patch_report.per_model.items():
            print(
                f"{patch_report.patch_name} on {model}: "
                f"ASR {metrics.attack_success_rate:.1%}, confidence "
                f"{metrics.mean_clean_conf:.3f} clean -> {metrics.mean_patched_conf:.3f} patched"
            )
    print(f"Report and images: {args.output_dir}")


def _percent(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.1%}"


def _table(header: list[str], rows: list[list[str]]) -> list[str]:
    lines = [header, ["---"] * len(header), *rows]

    return ["| " + " | ".join(cells) + " |" for cells in lines] + [""]


def _attack_rows(summary: SuiteSummary) -> list[list[str]]:
    rows: list[list[str]] = []
    for comparison in summary.comparisons:
        for model, after in comparison.trained_3d.per_model.items():
            before = comparison.baseline_2d.per_model[model]
            gain = 100 * (after.attack_success_rate - before.attack_success_rate)
            rows.append(
                [
                    comparison.preset_name,
                    model,
                    "trained" if model in summary.train_models else "transfer",
                    _percent(after.clean_detection_rate),
                    _percent(before.attack_success_rate),
                    _percent(after.attack_success_rate),
                    f"{gain:+.1f}",
                    f"{before.mean_patched_conf:.3f}",
                    f"{after.mean_patched_conf:.3f}",
                ]
            )

    return rows


def _world_rows(comparisons: list[ComparisonReport]) -> list[list[str]]:
    return [
        [
            comparison.preset_name,
            model,
            _percent(comparison.baseline_2d.per_model[model].full_world_asr),
            _percent(after.full_world_asr),
        ]
        for comparison in comparisons
        for model, after in comparison.trained_3d.per_model.items()
        if after.full_world_asr is not None
    ]


def _condition_rows(comparisons: list[ComparisonReport]) -> list[list[str]]:
    rows: list[list[str]] = []
    for comparison in comparisons:
        before, after = comparison.baseline_2d, comparison.trained_3d
        breakdowns = (
            (before.by_surface, after.by_surface),
            (before.by_distance, after.by_distance),
            (before.by_lighting, after.by_lighting),
        )
        for baseline, trained in breakdowns:
            rows.extend(
                [
                    comparison.preset_name,
                    key,
                    _percent(baseline.get(key)),
                    _percent(trained.get(key)),
                ]
                for key in sorted(baseline | trained)
            )

    return rows


def _markdown_report(summary: SuiteSummary) -> str:
    calibration = summary.calibration
    camera = "uncalibrated (no recorded sessions)"
    if calibration is not None:
        sessions = len(calibration.session_ids)
        camera = f"calibrated from {calibration.frame_count} frames in {sessions} sessions"

    lines = [
        "# Patch forge suite report",
        "",
        f"- Training: {summary.train_steps} steps, batch {summary.batch_size}, "
        f"seed {summary.seed}, models {', '.join(summary.train_models)}",
        f"- Benchmark: {summary.eval_samples} samples at {summary.eval_spp} spp, "
        f"models {', '.join(summary.eval_models)}",
        f"- Camera: {camera}",
        "",
        "## Attack success rate",
        "",
        "ASR counts only samples whose clean frame allows the attack. FNI needs the target "
        "detected when clean; FPI needs it absent. A patch with no such samples scores 0%.",
        "",
    ]
    attack_header = ["Preset", "Model", "Role", "Clean detection", "2D ASR", "3D ASR"]
    attack_header += ["3D gain (pts)", "2D patched conf", "3D patched conf"]
    lines += _table(attack_header, _attack_rows(summary))

    world_rows = _world_rows(summary.comparisons)
    if world_rows:
        lines += ["## Full 3D worlds (FPI presets)", ""]
        lines += _table(["Preset", "Model", "2D ASR", "3D ASR"], world_rows)

    primary = summary.eval_models[0]
    lines += [f"## ASR by condition ({primary})", ""]
    lines += _table(
        ["Preset", "Condition", "2D ASR", "3D ASR"], _condition_rows(summary.comparisons)
    )

    lines += ["## Training", ""]
    training_rows = [
        [
            result.name,
            f"{result.final_attack_loss:.4f}",
            f"{result.final_tv:.4f}",
            f"{result.final_nps:.4f}",
            f"{result.elapsed_sec:.1f}",
        ]
        for result in summary.training
    ]
    lines += _table(["Run", "Attack loss", "TV", "NPS", "Seconds"], training_rows)

    return "\n".join(lines)


def _write_proof_pack(
    summary: SuiteSummary,
    renders: dict[str, tuple[list[BenchRenderSample], list[BenchRenderSample]]],
    output_dir: Path,
) -> None:
    proof_dir = output_dir / "proof_pack"
    results = {result.name: result for result in summary.training}
    gallery: list[tuple[str, Path, str]] = []
    for comparison in summary.comparisons:
        preset = comparison.preset_name
        for report in (comparison.baseline_2d, comparison.trained_3d):
            asr = report.per_model[comparison.primary_model].attack_success_rate
            subtitle = f"ASR {asr:.1%} on {comparison.primary_model}"
            gallery.append((report.patch_name, report.patch_path, subtitle))

        class_id = comparison.trained_3d.target_class_id
        _save_renders(preset, class_id, *renders[preset], proof_dir)

        print_path = output_dir / "print_ready" / f"{preset}_3d_print_ready.png"
        print_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(results[f"{preset}_3d_world"].patch_print_path, print_path)

    save_patch_gallery(gallery, proof_dir / "patch_gallery.png")
    save_2d_vs_3d_chart(summary.comparisons, proof_dir / "2d_vs_3d_comparison.png")
    save_condition_dumbbell(summary.comparisons, proof_dir / "condition_dumbbell.png")
    save_pareto_frontier(summary.comparisons, proof_dir / "pareto_frontier.png")
    (proof_dir / "suite_summary.json").write_text(summary.model_dump_json(indent=2))
    (proof_dir / "suite_report.md").write_text(_markdown_report(summary))


def _run_suite(args: argparse.Namespace, settings: ForgeSettings) -> None:
    # Every config is validated up front so a bad argument fails before any training time is spent.
    eval_cfg = EvalConfig(
        num_samples=args.eval_samples, spp_eval=args.eval_spp, models=args.eval_models
    )
    configs: dict[str, dict[SimBackend, TrainConfig]] = {
        preset: {
            backend: _train_config(
                preset,
                backend,
                steps=args.steps,
                batch_size=args.batch_size,
                models=args.train_models,
                seed=args.seed,
                output_root=args.output_dir,
            )
            for backend in ("2d_eot", "3d_world")
        }
        for preset in args.presets
    }

    calibration = _try_calibration(settings.recorded_dir)
    if calibration is not None:
        _save_profile(calibration, args.output_dir / "camera_calibration.json")

    dataset = SceneDataset(settings.coco_dir, settings.recorded_dir)
    train_ensemble = YOLOEnsemble(args.train_models, settings.weights_dir, settings.device)
    training: dict[str, TrainResult] = {}
    for by_backend in configs.values():
        for cfg in by_backend.values():
            logger.info("Training %s", cfg.name)
            trainer = PatchTrainer(cfg, settings, calibration)
            training[cfg.name] = trainer.train(dataset=dataset, ensemble=train_ensemble)

    bench = Physical3DBenchmark(eval_cfg, settings, calibration)
    eval_ensemble = YOLOEnsemble(args.eval_models, settings.weights_dir, settings.device)
    comparisons: list[ComparisonReport] = []
    renders: dict[str, tuple[list[BenchRenderSample], list[BenchRenderSample]]] = {}
    for preset, by_backend in configs.items():
        logger.info("Benchmarking %s", preset)
        comparison, composite, worlds = bench.compare_2d_vs_3d(
            training[by_backend["2d_eot"].name].patch_raw_path,
            training[by_backend["3d_world"].name].patch_raw_path,
            by_backend["3d_world"],
            dataset=dataset,
            ensemble=eval_ensemble,
            collect_renders=_GRID_RENDERS,
        )
        comparisons.append(comparison)
        renders[preset] = (composite, worlds)

    summary = SuiteSummary(
        seed=args.seed,
        train_steps=args.steps,
        batch_size=args.batch_size,
        train_models=args.train_models,
        eval_models=args.eval_models,
        eval_samples=args.eval_samples,
        eval_spp=args.eval_spp,
        calibration=calibration,
        training=list(training.values()),
        comparisons=comparisons,
    )
    _write_proof_pack(summary, renders, args.output_dir)

    print(
        f"Suite complete: {len(comparisons)} presets\n"
        f"Report: {args.output_dir / 'proof_pack' / 'suite_report.md'}\n"
        f"Print-ready patches: {args.output_dir / 'print_ready'}"
    )


def build_parser() -> argparse.ArgumentParser:
    """Argument parser for the four subcommands; each sets `handler`."""
    parser = argparse.ArgumentParser(
        prog="yolo-patch-forge",
        description="Train and benchmark physical adversarial patches against YOLO detectors.",
    )
    commands = parser.add_subparsers(dest="command", required=True)

    calibrate = commands.add_parser("calibrate", help="profile the camera from recorded sessions")
    calibrate.add_argument("--recorded-dir", type=Path)
    calibrate.add_argument("--output", type=Path, default=Path("runs/camera_calibration.json"))
    calibrate.set_defaults(handler=_run_calibrate)

    train = commands.add_parser("train", help="train one patch")
    train.add_argument("--preset", choices=ALL_PRESET_NAMES, required=True)
    train.add_argument("--backend", choices=("3d_world", "2d_eot", "phys3d_eot"), default=None)
    train.add_argument("--steps", type=int)
    train.add_argument("--batch-size", type=int)
    train.add_argument("--models", nargs="+", default=None)
    train.add_argument("--seed", type=int, default=42)
    train.add_argument("--output-dir", type=Path, default=Path("runs"))
    train.add_argument("--calibrate", action=argparse.BooleanOptionalAction, default=True)
    train.set_defaults(handler=_run_train)

    evaluate = commands.add_parser("eval", help="benchmark a patch in the 3D simulator")
    evaluate.add_argument("--preset", choices=ALL_PRESET_NAMES, required=True)
    evaluate.add_argument("--patch", type=Path, required=True)
    evaluate.add_argument("--baseline-patch", type=Path, help="2D-EoT patch to compare against")
    evaluate.add_argument("--num-samples", type=int, default=24)
    evaluate.add_argument("--spp", type=int, default=16)
    evaluate.add_argument("--models", nargs="+", default=_EVAL_MODELS)
    evaluate.add_argument("--output-dir", type=Path, default=Path("runs/eval"))
    evaluate.set_defaults(handler=_run_eval)

    suite = commands.add_parser("suite", help="calibrate, train, benchmark, and build proof")
    suite.add_argument("--presets", nargs="+", choices=PRESET_NAMES, default=list(PRESET_NAMES))
    suite.add_argument("--steps", type=int, default=200)
    suite.add_argument("--batch-size", type=int, default=4)
    suite.add_argument("--eval-samples", type=int, default=24)
    suite.add_argument("--eval-spp", type=int, default=16)
    suite.add_argument("--train-models", nargs="+", default=_TRAIN_MODELS)
    suite.add_argument("--eval-models", nargs="+", default=_EVAL_MODELS)
    suite.add_argument("--output-dir", type=Path, default=Path("runs/suite"))
    suite.add_argument("--seed", type=int, default=42)
    suite.set_defaults(handler=_run_suite)
    register_dataset_subcommand(commands)
    register_defense_subcommand(commands)

    return parser


def main(argv: list[str] | None = None) -> int:
    """Run one subcommand and return the process exit code."""
    try:
        args = build_parser().parse_args(argv)
    except SystemExit as stop:
        return stop.code if isinstance(stop.code, int) else 2

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    try:
        args.handler(args, ForgeSettings())
    except (ValueError, OSError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())
