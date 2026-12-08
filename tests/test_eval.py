"""Tests for the 3D physical benchmark and the proof-pack visualizers."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from yolo_patch_forge.config import (
    EvalConfig,
    ForgeSettings,
    PatchMode,
    Sim3DConfig,
    TrainConfig,
)
from yolo_patch_forge.data.datasets import SceneDataset, SceneSampleImage, TrainSplit
from yolo_patch_forge.eval import (
    BenchRenderSample,
    ComparisonReport,
    ModelBenchMetrics,
    PatchBenchReport,
    Physical3DBenchmark,
    distance_bucket,
    draw_detections_rgb,
    matches_region,
    save_2d_vs_3d_chart,
    save_multi_view_grid,
    save_patch_gallery,
    save_side_by_side,
)
from yolo_patch_forge.models.yolo_adapter import Detection, DifferentiableYOLO, YOLOEnsemble
from yolo_patch_forge.sim3d.mitsuba_world import MitsubaWorldSimulator

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
MODELS = ["primary.pt", "transfer.pt"]


def _detection(box: tuple[float, float, float, float], confidence: float = 0.9) -> Detection:
    x1, y1, x2, y2 = box

    return Detection(
        x1=x1, y1=y1, x2=x2, y2=y2, confidence=confidence, class_id=0, class_name="person"
    )


def _blob(mask: torch.Tensor) -> tuple[float, float, float, float] | None:
    if int(mask.sum()) < 12:
        return None

    # Trimmed quantiles keep stray noise pixels from stretching the box.
    rows, cols = (axis.float() for axis in torch.nonzero(mask, as_tuple=True))
    trim = torch.tensor([0.02, 0.98], device=mask.device)
    (x1, x2), (y1, y2) = torch.quantile(cols, trim), torch.quantile(rows, trim)

    return float(x1), float(y1), float(x2) + 1.0, float(y2) + 1.0


class ColorDetector(DifferentiableYOLO):
    """Sees a "person" in blue pixels (FNI) or red pixels (FPI); red also hides the blue one."""

    def __init__(self, model_name: str, mode: PatchMode) -> None:
        self.model_name = model_name
        self.mode = mode

    def predict_nms(
        self, images: torch.Tensor, conf_threshold: float = 0.25, iou_threshold: float = 0.45
    ) -> list[list[Detection]]:
        red, green, blue = images[0]
        red_box = _blob((red > 0.2) & (red > 2.5 * green) & (red > 2.5 * blue))
        if self.mode == "fpi":
            return [[_detection(red_box, 0.8)] if red_box else []]

        blue_box = _blob((blue > 0.3) & (blue > 1.7 * red) & (blue > 1.3 * green))
        if blue_box is None:
            return [[]]

        return [[_detection(blue_box, 0.1 if red_box else 0.9)]]


class ColorEnsemble(YOLOEnsemble):
    def __init__(self, mode: PatchMode) -> None:
        self.models = [ColorDetector(name, mode) for name in MODELS]


class FolderDataset(SceneDataset):
    """Synthetic scenes: a gray photo, with a blue "person" for FNI."""

    def __init__(self, root: Path) -> None:
        super().__init__(root)
        gray = np.full((240, 320, 3), 120, dtype=np.uint8)
        person = gray.copy()
        person[30:220, 90:230] = (30, 60, 220)
        Image.fromarray(gray).save(root / "empty.png")
        Image.fromarray(person).save(root / "person.png")

    def load_fni_samples(
        self,
        target_class_id: int,
        split: TrainSplit,
        min_box_frac: float = 0.08,
        max_samples: int = 200,
    ) -> list[SceneSampleImage]:
        box = (90 / 320, 30 / 240, 230 / 320, 220 / 240)

        return [self._scene("person.png", [box])]

    def load_fpi_backgrounds(
        self,
        exclude_class_id: int,
        split: TrainSplit,
        include_recorded: bool = True,
        max_samples: int = 200,
    ) -> list[SceneSampleImage]:
        return [self._scene("empty.png", [])]

    def _scene(self, name: str, boxes: list[tuple[float, float, float, float]]) -> SceneSampleImage:
        return SceneSampleImage(
            image_path=self.coco_dir / name, image_id=name, target_boxes=boxes, split="val"
        )


def _train_cfg(mode: PatchMode) -> TrainConfig:
    sim3d = Sim3DConfig()
    sim3d.camera.render_size = 64

    return TrainConfig(
        name=f"person_{mode}_3d_world",
        mode=mode,
        patch_resolution=64,
        img_size=320,
        patch_scale_range=(0.4, 0.45),
        sim3d=sim3d,
    )


def _benchmark() -> Physical3DBenchmark:
    eval_cfg = EvalConfig(
        num_samples=4,
        spp_eval=2,
        distances_m=[1.2, 2.5],
        azimuths_deg=[-45.0, 0.0, 45.0],
        elevations_deg=[0.0, 15.0],
        models=MODELS,
    )

    return Physical3DBenchmark(eval_cfg, ForgeSettings(device=DEVICE))


def _patch_png(path: Path, rgb: tuple[int, int, int]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (64, 64), rgb).save(path)

    return path


@pytest.fixture(scope="module")
def simulator() -> MitsubaWorldSimulator:
    return MitsubaWorldSimulator(_train_cfg("fni").sim3d, device=DEVICE)


@pytest.fixture
def dataset(tmp_path: Path) -> FolderDataset:
    return FolderDataset(tmp_path)


def _sample(target_box: tuple[float, float, float, float] | None = None) -> BenchRenderSample:
    image = np.full((128, 128, 3), 90, dtype=np.uint8)

    return BenchRenderSample(
        label="sunny_direct | cloth_fold | 2.5 m | az +20 el +0",
        clean_rgb=image,
        patched_rgb=image.copy(),
        clean_dets=[],
        patched_dets=[_detection((40, 40, 90, 90))],
        patch_box=(40.0, 40.0, 90.0, 90.0),
        target_box=target_box,
    )


def _report(name: str, asr: float) -> PatchBenchReport:
    metrics = {
        model: ModelBenchMetrics(
            model_name=model,
            samples_evaluated=4,
            clean_detection_rate=1.0,
            patched_detection_rate=1.0 - asr,
            attack_success_rate=asr,
            mean_clean_conf=0.8,
            mean_patched_conf=0.3,
            mean_conf_delta=-0.5,
        )
        for model in MODELS
    }

    return PatchBenchReport(
        patch_name=name,
        patch_path=Path(f"{name}.png"),
        mode="fni",
        target_class_name="person",
        target_class_id=0,
        tv_loss=0.1,
        nps_loss=0.2,
        per_model=metrics,
        by_surface={"cloth_fold": asr},
        by_distance={"near": asr},
        by_lighting={"sunny_direct": asr},
    )


def _assert_png(path: Path) -> None:
    assert path.stat().st_size > 0
    with Image.open(path) as image:
        assert image.format == "PNG" and min(image.size) > 100


def test_matches_region_accepts_center_inside_or_enough_overlap() -> None:
    region = (0.0, 0.0, 100.0, 100.0)

    assert matches_region(_detection((40, 40, 60, 60)), region, 0.5)
    assert matches_region(_detection((60, 0, 180, 100)), region, 0.15)
    assert not matches_region(_detection((95, 95, 300, 300)), region, 0.10)


@pytest.mark.parametrize(
    ("distance", "bucket"), [(1.2, "near"), (2.5, "mid"), (5.0, "mid"), (9.0, "far")]
)
def test_distance_bucket_splits_near_mid_far(distance: float, bucket: str) -> None:
    assert distance_bucket(distance) == bucket


@pytest.mark.parametrize(
    ("target_box", "expected"), [(None, (255, 40, 40)), ((30, 30, 100, 100), (0, 230, 64))]
)
def test_draw_detections_colors_patch_hits_red_unless_a_real_target_is_there(
    target_box: tuple[float, float, float, float] | None, expected: tuple[int, int, int]
) -> None:
    sample = _sample(target_box)
    original = sample.patched_rgb.copy()

    drawn = draw_detections_rgb(
        sample.patched_rgb, sample.patched_dets, sample.patch_box, target_box, 0
    )

    assert drawn.shape == original.shape and drawn.dtype == np.uint8
    assert tuple(drawn[65, 89]) == expected
    assert np.array_equal(sample.patched_rgb, original)


def test_save_side_by_side_and_grid_write_png(tmp_path: Path) -> None:
    pair = save_side_by_side(_sample(), tmp_path / "out" / "pair.png", "person FPI", 0)
    grid = save_multi_view_grid([_sample()] * 4, tmp_path / "grid.png", "views", 0, cols=3)

    _assert_png(pair)
    _assert_png(grid)


def test_save_chart_and_gallery_write_png(tmp_path: Path) -> None:
    comparison = ComparisonReport(
        preset_name="person_fni",
        mode="fni",
        baseline_2d=_report("2d", 0.25),
        trained_3d=_report("3d", 0.75),
        primary_model=MODELS[0],
        asr_gain_3d_over_2d=0.5,
        conf_delta_gain_3d_over_2d=0.1,
    )
    patch = _patch_png(tmp_path / "patch.png", (200, 30, 30))

    chart = save_2d_vs_3d_chart([comparison], tmp_path / "chart.png")
    gallery = save_patch_gallery([("Person FNI", patch, "30x30 cm")], tmp_path / "gallery.png")

    _assert_png(chart)
    _assert_png(gallery)


@pytest.mark.parametrize(
    "save",
    [
        lambda path: save_multi_view_grid([], path, "empty"),
        lambda path: save_2d_vs_3d_chart([], path),
        lambda path: save_patch_gallery([], path),
    ],
)
def test_savers_reject_empty_input(save: Callable[[Path], Path], tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="at least one"):
        save(tmp_path / "none.png")


def test_compare_fni_scores_the_suppressing_patch_above_the_inert_one(
    tmp_path: Path, simulator: MitsubaWorldSimulator, dataset: FolderDataset
) -> None:
    inert = _patch_png(tmp_path / "inert" / "patch_raw.png", (128, 128, 128))
    loud = _patch_png(tmp_path / "loud" / "patch_raw.png", (235, 20, 20))

    report, renders, world_renders = _benchmark().compare_2d_vs_3d(
        inert,
        loud,
        _train_cfg("fni"),
        simulator=simulator,
        dataset=dataset,
        ensemble=ColorEnsemble("fni"),
        collect_renders=2,
    )

    assert report.preset_name == "person_fni" and report.primary_model == MODELS[0]
    for model in MODELS:
        before = report.baseline_2d.per_model[model]
        after = report.trained_3d.per_model[model]
        assert before.samples_evaluated == after.samples_evaluated == 4
        assert before.clean_detection_rate == after.clean_detection_rate == 1.0
        assert (before.attack_success_rate, after.attack_success_rate) == (0.0, 1.0)
        assert after.mean_conf_delta == pytest.approx(-0.8)
        assert after.full_world_asr is None
    assert report.asr_gain_3d_over_2d == 1.0
    assert report.conf_delta_gain_3d_over_2d == pytest.approx(0.8)
    assert set(report.trained_3d.by_surface) == {"rigid_board", "cloth_fold", "curved_panel"}
    assert len(report.trained_3d.by_lighting) == 4
    assert set(report.trained_3d.by_distance) == {"near", "mid"}
    assert len(renders) == 2 and not world_renders
    assert renders[0].target_box is not None and renders[0].clean_rgb.shape == (320, 320, 3)


def test_evaluate_fpi_is_reproducible_and_covers_full_worlds(
    tmp_path: Path, simulator: MitsubaWorldSimulator, dataset: FolderDataset
) -> None:
    loud = _patch_png(tmp_path / "loud" / "patch_raw.png", (235, 20, 20))

    def run() -> tuple[PatchBenchReport, list[BenchRenderSample], list[BenchRenderSample]]:
        return _benchmark().evaluate_patch(
            loud,
            _train_cfg("fpi"),
            simulator=simulator,
            dataset=dataset,
            ensemble=ColorEnsemble("fpi"),
        )

    report, renders, world_renders = run()
    again, again_renders, _ = run()

    metrics = report.per_model[MODELS[0]]
    assert report.patch_name == "loud"
    assert metrics.clean_detection_rate == 0.0 and metrics.attack_success_rate == 1.0
    assert metrics.full_world_asr == 1.0
    assert metrics.full_world_mean_conf == pytest.approx(0.8)
    assert len(renders) == len(world_renders) == 4
    assert {r.label.split(" | ")[0] for r in world_renders} == {
        "outdoor_street",
        "indoor_office",
        "courtyard",
    }
    assert again.per_model == report.per_model
    assert [r.label for r in again_renders] == [r.label for r in renders]
    assert np.array_equal(again_renders[0].clean_rgb, renders[0].clean_rgb)
    assert np.array_equal(again_renders[0].patched_rgb[:24], renders[0].clean_rgb[:24])


def test_evaluate_patch_rejects_an_ensemble_missing_eval_models(
    tmp_path: Path, simulator: MitsubaWorldSimulator, dataset: FolderDataset
) -> None:
    patch = _patch_png(tmp_path / "patch.png", (128, 128, 128))
    ensemble = ColorEnsemble("fni")
    ensemble.models = ensemble.models[:1]

    with pytest.raises(ValueError, match="transfer.pt"):
        _benchmark().evaluate_patch(
            patch, _train_cfg("fni"), simulator=simulator, dataset=dataset, ensemble=ensemble
        )
