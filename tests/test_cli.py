import json
import shlex
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from yolo_patch_forge import cli
from yolo_patch_forge.attacks.optimizer import TrainResult
from yolo_patch_forge.attacks.presets import PRESET_NAMES
from yolo_patch_forge.cli import SuiteSummary, build_parser, main
from yolo_patch_forge.config import CameraCalibrationProfile, TrainConfig
from yolo_patch_forge.eval.bench3d import (
    BenchRenderSample,
    ComparisonReport,
    ModelBenchMetrics,
    PatchBenchReport,
)


def _write_session(root: Path, name: str, frames: int) -> None:
    frames_dir = root / name / "frames"
    frames_dir.mkdir(parents=True)
    (root / name / "manifest.json").write_text(json.dumps({"session_id": name}))

    rng = np.random.default_rng(0)
    for index in range(frames):
        pixels = np.clip(rng.normal(120.0, 30.0, (48, 64, 3)), 0, 255).astype(np.uint8)
        Image.fromarray(pixels).save(frames_dir / f"frame_{index:04d}.png")


def test_calibrate_arguments_default_to_the_runs_directory() -> None:
    args = build_parser().parse_args(["calibrate"])

    assert args.recorded_dir is None
    assert args.output == Path("runs/camera_calibration.json")


def test_train_arguments_have_documented_defaults() -> None:
    args = build_parser().parse_args(["train", "--preset", "car_fni"])

    assert (args.preset, args.backend, args.seed) == ("car_fni", None, 42)
    assert (args.steps, args.batch_size, args.models) == (None, None, None)
    assert args.output_dir == Path("runs")
    assert args.calibrate is True

    matte_args = build_parser().parse_args(["train", "--preset", "person_fpi_matte"])
    assert (matte_args.preset, matte_args.backend) == ("person_fpi_matte", None)


def test_train_arguments_accept_overrides() -> None:
    args = build_parser().parse_args(
        shlex.split(
            "train --preset person_fpi --backend 2d_eot --steps 3 --batch-size 2 "
            "--models a.pt b.pt --no-calibrate"
        )
    )

    assert (args.backend, args.steps, args.batch_size) == ("2d_eot", 3, 2)
    assert args.models == ["a.pt", "b.pt"]
    assert args.calibrate is False


def test_eval_arguments_have_documented_defaults() -> None:
    args = build_parser().parse_args(["eval", "--preset", "person_fni", "--patch", "p.png"])

    assert args.patch == Path("p.png")
    assert args.baseline_patch is None
    assert (args.num_samples, args.spp) == (24, 16)
    assert args.models == ["yolo11n.pt", "yolov8n.pt"]
    assert args.output_dir == Path("runs/eval")


def test_suite_arguments_default_to_every_preset() -> None:
    args = build_parser().parse_args(["suite"])

    assert args.presets == list(PRESET_NAMES)
    assert (args.steps, args.batch_size, args.seed) == (200, 4, 42)
    assert (args.eval_samples, args.eval_spp) == (24, 16)
    assert args.train_models == ["yolo11n.pt"]
    assert args.eval_models == ["yolo11n.pt", "yolov8n.pt"]
    assert args.output_dir == Path("runs/suite")


def test_help_exits_cleanly_and_lists_every_subcommand(
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert main(["--help"]) == 0

    output = capsys.readouterr().out
    assert all(command in output for command in ("calibrate", "train", "eval", "suite"))


@pytest.mark.parametrize(
    "argv",
    [
        ["train", "--preset", "bicycle_fni"],
        ["eval", "--preset", "bicycle_fni", "--patch", "p.png"],
        ["suite", "--presets", "person_fni", "bicycle_fni"],
    ],
)
def test_unknown_preset_is_a_usage_error(
    argv: list[str], capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(argv) == 2
    assert "bicycle_fni" in capsys.readouterr().err


def test_calibrate_writes_a_valid_profile(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    recorded = tmp_path / "recorded"
    _write_session(recorded, "session_a", frames=3)
    output = tmp_path / "out" / "profile.json"

    code = main(["calibrate", "--recorded-dir", str(recorded), "--output", str(output)])

    assert code == 0
    profile = CameraCalibrationProfile.model_validate_json(output.read_bytes())
    assert (profile.session_ids, profile.frame_count) == (["session_a"], 3)
    assert str(output) in capsys.readouterr().out


def test_calibrate_without_frames_fails_with_a_fix(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code = main(
        ["calibrate", "--recorded-dir", str(tmp_path), "--output", str(tmp_path / "p.json")]
    )

    assert code == 1
    assert "record a session" in capsys.readouterr().err
    assert not (tmp_path / "p.json").exists()


def _render() -> BenchRenderSample:
    frame = np.full((64, 64, 3), 90, dtype=np.uint8)
    return BenchRenderSample("sunny | 2 m", frame, frame, [], [], (8.0, 8.0, 40.0, 40.0), None)


def _patch_report(path: Path, name: str, cfg: TrainConfig, asr: float) -> PatchBenchReport:
    metrics = {
        model: ModelBenchMetrics(
            model_name=model,
            samples_evaluated=4,
            clean_detection_rate=0.0,
            patched_detection_rate=asr,
            attack_success_rate=asr,
            mean_clean_conf=0.01,
            mean_patched_conf=asr,
            mean_conf_delta=asr - 0.01,
            full_world_asr=asr if cfg.mode == "fpi" else None,
        )
        for model in ("yolo11n.pt", "yolov8n.pt")
    }
    return PatchBenchReport(
        patch_name=name,
        patch_path=path,
        mode=cfg.mode,
        target_class_name=cfg.target_class_name,
        target_class_id=cfg.target_class_id,
        tv_loss=0.1,
        nps_loss=0.1,
        per_model=metrics,
        by_surface={"cloth_fold": asr},
        by_distance={"near": asr},
        by_lighting={"sunny_direct": asr},
    )


class _FakeTrainer:
    runs: list[tuple[TrainConfig, object, dict[str, object]]] = []

    def __init__(self, cfg: TrainConfig, settings: object, calibration: object = None) -> None:
        self.cfg = cfg
        self.calibration = calibration

    def train(self, **resources: object) -> TrainResult:
        self.runs.append((self.cfg, self.calibration, resources))
        out = self.cfg.output_dir
        out.mkdir(parents=True)
        for name in ("patch_raw.png", "patch_print_ready.png"):
            Image.new("RGB", (32, 32), "red").save(out / name)

        return TrainResult(
            name=self.cfg.name,
            mode=self.cfg.mode,
            backend=self.cfg.backend,
            target_class_name=self.cfg.target_class_name,
            patch_raw_path=out / "patch_raw.png",
            patch_print_path=out / "patch_print_ready.png",
            history_path=out / "train_history.json",
            config_path=out / "train_config.json",
            final_loss=0.5,
            final_attack_loss=0.4,
            final_tv=0.1,
            final_nps=0.1,
            steps=self.cfg.steps,
            elapsed_sec=1.0,
        )


class _FakeBench:
    resources: list[tuple[object, object]] = []

    def __init__(self, *args: object) -> None:
        pass

    def evaluate_patch(
        self, patch_path: Path, cfg: TrainConfig, **kwargs: object
    ) -> tuple[PatchBenchReport, list[BenchRenderSample], list[BenchRenderSample]]:
        return _patch_report(patch_path, "solo", cfg, 0.5), [_render()], []

    def compare_2d_vs_3d(
        self, baseline: Path, trained: Path, cfg: TrainConfig, **kwargs: object
    ) -> tuple[ComparisonReport, list[BenchRenderSample], list[BenchRenderSample]]:
        self.resources.append((kwargs.get("dataset"), kwargs.get("ensemble")))
        preset = cfg.name.removesuffix("_3d_world")
        report = ComparisonReport(
            preset_name=preset,
            mode=cfg.mode,
            baseline_2d=_patch_report(baseline, f"{preset}_2d_eot", cfg, 0.25),
            trained_3d=_patch_report(trained, f"{preset}_3d_world", cfg, 0.75),
            primary_model="yolo11n.pt",
            asr_gain_3d_over_2d=0.5,
            conf_delta_gain_3d_over_2d=0.5,
        )
        worlds = [_render()] if cfg.mode == "fpi" else []

        return report, [_render(), _render()], worlds


@pytest.fixture
def faked(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    _write_session(tmp_path / "recorded", "session_a", frames=2)
    monkeypatch.setenv("YPF_RECORDED_DIR", str(tmp_path / "recorded"))
    monkeypatch.setenv("YPF_COCO_DIR", str(tmp_path / "coco"))
    monkeypatch.setattr(cli, "PatchTrainer", _FakeTrainer)
    monkeypatch.setattr(cli, "Physical3DBenchmark", _FakeBench)
    monkeypatch.setattr(cli, "YOLOEnsemble", lambda *args: object())
    monkeypatch.setattr(_FakeTrainer, "runs", [])
    monkeypatch.setattr(_FakeBench, "resources", [])

    return tmp_path


@pytest.mark.parametrize(("flag", "calibrated"), [("--calibrate", True), ("--no-calibrate", False)])
def test_train_applies_overrides_and_optional_calibration(
    faked: Path, flag: str, calibrated: bool, capsys: pytest.CaptureFixture[str]
) -> None:
    argv = f"train --preset car_fni --steps 3 --batch-size 2 {flag} --output-dir {faked}/runs"

    assert main(shlex.split(argv)) == 0

    cfg, calibration, _ = _FakeTrainer.runs[0]
    assert (cfg.name, cfg.steps, cfg.batch_size) == ("car_fni_3d_world", 3, 2)
    assert (calibration is not None) is calibrated
    assert "patch_print_ready.png" in capsys.readouterr().out


def test_train_rejects_an_out_of_range_batch_size_before_training(faked: Path) -> None:
    assert main(shlex.split("train --preset car_fni --batch-size 0")) == 1
    assert _FakeTrainer.runs == []


@pytest.mark.parametrize(
    ("baseline", "report_type"),
    [([], PatchBenchReport), (["--baseline-patch", "b.png"], ComparisonReport)],
)
def test_eval_writes_report_and_images(
    faked: Path, baseline: list[str], report_type: type[PatchBenchReport | ComparisonReport]
) -> None:
    out = faked / "eval"
    argv = ["eval", "--preset", "person_fni", "--patch", "p.png", "--output-dir", str(out)]

    assert main(argv + baseline) == 0

    report_type.model_validate_json((out / "eval_report.json").read_bytes())
    assert (out / "person_fni_side_by_side_1.png").is_file()
    assert (out / "person_fni_3d_grid.png").is_file()


def test_suite_builds_the_proof_pack_and_reuses_loaded_resources(faked: Path) -> None:
    out = faked / "suite"
    argv = f"suite --presets car_fni stop_sign_fpi --steps 2 --output-dir {out}"

    assert main(shlex.split(argv)) == 0

    assert [cfg.name for cfg, _, _ in _FakeTrainer.runs] == [
        "car_fni_2d_eot",
        "car_fni_3d_world",
        "stop_sign_fpi_2d_eot",
        "stop_sign_fpi_3d_world",
    ]
    assert len({id(used["dataset"]) for _, _, used in _FakeTrainer.runs}) == 1
    assert len({id(used["ensemble"]) for _, _, used in _FakeTrainer.runs}) == 1
    assert {id(dataset) for dataset, _ in _FakeBench.resources} == {
        id(_FakeTrainer.runs[0][2]["dataset"])
    }
    assert len({id(ensemble) for _, ensemble in _FakeBench.resources}) == 1

    proof = out / "proof_pack"
    expected = ["patch_gallery.png", "2d_vs_3d_comparison.png", "car_fni_3d_grid.png"]
    expected += ["car_fni_side_by_side_2.png", "stop_sign_fpi_full_world_grid.png"]
    assert all((proof / name).is_file() for name in expected)
    assert not (proof / "car_fni_full_world_grid.png").exists()
    assert (out / "camera_calibration.json").is_file()
    assert (out / "print_ready" / "car_fni_3d_print_ready.png").is_file()
    summary = SuiteSummary.model_validate_json((proof / "suite_summary.json").read_bytes())
    assert len(summary.comparisons) == 2
    report = (proof / "suite_report.md").read_text()
    assert "| car_fni | yolov8n.pt | transfer | 0.0% | 25.0% | 75.0% | +50.0 |" in report
    assert "## Full 3D worlds" in report
