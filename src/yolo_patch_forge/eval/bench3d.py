"""Seeded, held-out 3D physical benchmark: every patch faces the same scenes and conditions."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from functools import partial
from itertools import cycle, islice
from pathlib import Path
from typing import NamedTuple

import numpy as np
import torch
from pydantic import BaseModel

from yolo_patch_forge.attacks.losses import box_iou_1_to_n, compute_nps_loss, compute_tv_loss
from yolo_patch_forge.attacks.optimizer import load_patch_tensor
from yolo_patch_forge.config import (
    CameraCalibrationProfile,
    EvalConfig,
    ForgeSettings,
    PatchMode,
    TrainConfig,
)
from yolo_patch_forge.data.datasets import (
    Box,
    SceneDataset,
    SceneSampleImage,
    load_image_tensor,
    sample_placement_box,
    transform_norm_boxes,
)
from yolo_patch_forge.eval.conditions import (
    Condition,
    apparent_scale,
    distance_bucket,
    plan_conditions,
    shrink_scene,
)
from yolo_patch_forge.models.yolo_adapter import Detection, DifferentiableYOLO, YOLOEnsemble
from yolo_patch_forge.sim3d.isp import apply_camera_isp, srgb_to_linear
from yolo_patch_forge.sim3d.mitsuba_world import MitsubaWorldSimulator

_MAX_FULL_WORLD = 12
_FNI_MATCH_IOU = 0.15
_FPI_MATCH_IOU = 0.10
# Detect far below the decision threshold so mean confidences are not rounded down to zero.
_CONF_FLOOR = 0.01
_MAX_SCENE_TRIES = 24
_CONTROL_GRAY = 0.5


class ModelBenchMetrics(BaseModel):
    """One detector's results; ASR counts only samples whose clean frame allows an attack."""

    model_name: str
    samples_evaluated: int
    clean_detection_rate: float
    patched_detection_rate: float
    attack_success_rate: float
    mean_clean_conf: float
    mean_patched_conf: float
    mean_conf_delta: float
    full_world_asr: float | None = None
    full_world_mean_conf: float | None = None


class PatchBenchReport(BaseModel):
    """Benchmark results for one patch across all evaluated detectors."""

    patch_name: str
    patch_path: Path
    mode: PatchMode
    target_class_name: str
    target_class_id: int
    tv_loss: float
    nps_loss: float
    per_model: dict[str, ModelBenchMetrics]
    by_surface: dict[str, float]
    by_distance: dict[str, float]
    by_lighting: dict[str, float]


class ComparisonReport(BaseModel):
    """2D-EoT baseline against the 3D-world patch; positive gains favor the 3D patch."""

    preset_name: str
    mode: PatchMode
    baseline_2d: PatchBenchReport
    trained_3d: PatchBenchReport
    primary_model: str
    asr_gain_3d_over_2d: float
    conf_delta_gain_3d_over_2d: float


class BenchRenderSample(NamedTuple):
    """A clean and patched frame pair with the primary model's detections."""

    label: str
    clean_rgb: np.ndarray
    patched_rgb: np.ndarray
    clean_dets: list[Detection]
    patched_dets: list[Detection]
    patch_box: Box
    target_box: Box | None


class _Shot(NamedTuple):
    condition: Condition
    clean: torch.Tensor
    patched: torch.Tensor
    patch_box: Box
    target_box: Box | None


class _Trial(NamedTuple):
    condition: Condition
    clean_conf: dict[str, float]
    patched_conf: dict[str, float]


class _Run(NamedTuple):
    train: TrainConfig
    simulator: MitsubaWorldSimulator
    detectors: list[DifferentiableYOLO]


def matches_region(detection: Detection, region: Box, min_iou: float) -> bool:
    """Whether a detection overlaps ``region`` by ``min_iou`` or is centered inside it."""
    center_x, center_y = (detection.x1 + detection.x2) / 2, (detection.y1 + detection.y2) / 2
    if region[0] <= center_x <= region[2] and region[1] <= center_y <= region[3]:
        return True

    box = torch.tensor([[detection.x1, detection.y1, detection.x2, detection.y2]])

    return box_iou_1_to_n(region, box).item() >= min_iou


def _region_conf(detections: list[Detection], class_id: int, region: Box, min_iou: float) -> float:
    hits = (d for d in detections if d.class_id == class_id)

    return max((d.confidence for d in hits if matches_region(d, region, min_iou)), default=0.0)


def _to_rgb(frame: torch.Tensor) -> np.ndarray:
    pixels = frame[0].detach().clamp(0.0, 1.0).mul(255.0).round().byte()

    return pixels.permute(1, 2, 0).cpu().numpy()


def _outcomes(mode: PatchMode, trials: list[_Trial], model: str, threshold: float) -> list[bool]:
    """Success flags for the trials an attack can change: detected clean (FNI) or not (FPI)."""
    induce = mode == "fpi"
    pairs = [(t.clean_conf[model] >= threshold, t.patched_conf[model] >= threshold) for t in trials]

    return [patched == induce for clean, patched in pairs if clean != induce]


def _rate(flags: list[bool]) -> float:
    return sum(flags) / len(flags) if flags else 0.0


def _asr_by(
    mode: PatchMode,
    trials: list[_Trial],
    model: str,
    threshold: float,
    key: Callable[[Condition], str],
) -> dict[str, float]:
    names = sorted({key(trial.condition) for trial in trials})
    groups = {name: [t for t in trials if key(t.condition) == name] for name in names}
    flags = {name: _outcomes(mode, group, model, threshold) for name, group in groups.items()}

    return {name: _rate(found) for name, found in flags.items() if found}


def _model_metrics(
    mode: PatchMode, model: str, trials: list[_Trial], worlds: list[_Trial], threshold: float
) -> ModelBenchMetrics:
    clean = [trial.clean_conf[model] for trial in trials]
    patched = [trial.patched_conf[model] for trial in trials]
    world_conf = [trial.patched_conf[model] for trial in worlds]

    return ModelBenchMetrics(
        model_name=model,
        samples_evaluated=len(trials),
        clean_detection_rate=_rate([conf >= threshold for conf in clean]),
        patched_detection_rate=_rate([conf >= threshold for conf in patched]),
        attack_success_rate=_rate(_outcomes(mode, trials, model, threshold)),
        mean_clean_conf=float(np.mean(clean)),
        mean_patched_conf=float(np.mean(patched)),
        mean_conf_delta=float(np.mean(patched) - np.mean(clean)),
        full_world_asr=_rate(_outcomes(mode, worlds, model, threshold)) if worlds else None,
        full_world_mean_conf=float(np.mean(world_conf)) if worlds else None,
    )


class Physical3DBenchmark:
    """Scores patches on held-out val scenes rendered through the 3D physical simulator."""

    def __init__(
        self,
        eval_cfg: EvalConfig,
        settings: ForgeSettings,
        calibration: CameraCalibrationProfile | None = None,
    ) -> None:
        self.cfg = eval_cfg
        self.settings = settings
        self.calibration = calibration

    def evaluate_patch(
        self,
        patch_path: Path,
        train_cfg: TrainConfig,
        patch_label: str | None = None,
        simulator: MitsubaWorldSimulator | None = None,
        dataset: SceneDataset | None = None,
        ensemble: YOLOEnsemble | None = None,
        collect_renders: int = 4,
    ) -> tuple[PatchBenchReport, list[BenchRenderSample], list[BenchRenderSample]]:
        """Score one patch; returns the report, composite renders, and full-world renders."""
        simulator, dataset, ensemble = self._resources(train_cfg, simulator, dataset, ensemble)
        run = _Run(train_cfg, simulator, self._detectors(ensemble))
        patch = load_patch_tensor(patch_path, train_cfg.patch_resolution, self.settings.device)

        with torch.no_grad():
            composites = self._composite_shots(run, dataset, patch)
            trials, renders = self._score(run, composites, collect_renders)
            worlds = self._world_shots(run, patch) if train_cfg.mode == "fpi" else iter(())
            world_trials, world_renders = self._score(run, worlds, collect_renders)
            tv_loss, nps_loss = compute_tv_loss(patch).item(), compute_nps_loss(patch).item()

        mode, threshold, primary = train_cfg.mode, self.cfg.conf_threshold, self.cfg.models[0]
        asr_by = partial(_asr_by, mode, trials, primary, threshold)
        report = PatchBenchReport(
            patch_name=patch_label or patch_path.parent.name or patch_path.stem,
            patch_path=patch_path,
            mode=mode,
            target_class_name=train_cfg.target_class_name,
            target_class_id=train_cfg.target_class_id,
            tv_loss=tv_loss,
            nps_loss=nps_loss,
            per_model={
                name: _model_metrics(mode, name, trials, world_trials, threshold)
                for name in self.cfg.models
            },
            by_surface=asr_by(lambda c: c.sample.surface_type),
            by_distance=asr_by(lambda c: distance_bucket(c.sample.distance_m)),
            by_lighting=asr_by(lambda c: c.lighting),
        )

        return report, renders, world_renders

    def compare_2d_vs_3d(
        self,
        baseline_2d_path: Path,
        trained_3d_path: Path,
        train_cfg: TrainConfig,
        simulator: MitsubaWorldSimulator | None = None,
        dataset: SceneDataset | None = None,
        ensemble: YOLOEnsemble | None = None,
        collect_renders: int = 4,
    ) -> tuple[ComparisonReport, list[BenchRenderSample], list[BenchRenderSample]]:
        """Evaluate both patches under identical conditions; renders are of the 3D patch."""
        shared = self._resources(train_cfg, simulator, dataset, ensemble)
        preset = train_cfg.name.removesuffix("_3d_world").removesuffix("_2d_eot")
        baseline, _, _ = self.evaluate_patch(
            baseline_2d_path, train_cfg, f"{preset}_2d_eot", *shared, collect_renders=0
        )
        label = f"{preset}_3d_world"
        trained, renders, world_renders = self.evaluate_patch(
            trained_3d_path, train_cfg, label, *shared, collect_renders=collect_renders
        )

        primary = self.cfg.models[0]
        before, after = baseline.per_model[primary], trained.per_model[primary]
        direction = -1.0 if train_cfg.mode == "fni" else 1.0
        report = ComparisonReport(
            preset_name=preset,
            mode=train_cfg.mode,
            baseline_2d=baseline,
            trained_3d=trained,
            primary_model=primary,
            asr_gain_3d_over_2d=after.attack_success_rate - before.attack_success_rate,
            conf_delta_gain_3d_over_2d=direction * (after.mean_conf_delta - before.mean_conf_delta),
        )

        return report, renders, world_renders

    def _resources(
        self,
        train_cfg: TrainConfig,
        simulator: MitsubaWorldSimulator | None,
        dataset: SceneDataset | None,
        ensemble: YOLOEnsemble | None,
    ) -> tuple[MitsubaWorldSimulator, SceneDataset, YOLOEnsemble]:
        device, weights = self.settings.device, self.settings.weights_dir

        return (
            simulator or MitsubaWorldSimulator(train_cfg.sim3d, device=device),
            dataset or SceneDataset(self.settings.coco_dir, self.settings.recorded_dir),
            ensemble or YOLOEnsemble(self.cfg.models, weights_dir=weights, device=device),
        )

    def _detectors(self, ensemble: YOLOEnsemble) -> list[DifferentiableYOLO]:
        by_name = {model.model_name: model for model in ensemble.models}
        missing = [name for name in self.cfg.models if name not in by_name]
        if missing or not self.cfg.models:
            raise ValueError(f"ensemble lacks eval models {missing}; build it from eval_cfg.models")

        return [by_name[name] for name in self.cfg.models]

    def _clean_frame(self, run: _Run, background: torch.Tensor, seed: int) -> torch.Tensor:
        """The background alone, under exactly the camera noise the patched frame receives."""
        rng = torch.Generator().manual_seed(seed)
        # composite_onto_background draws printer saturation before the ISP; match that draw.
        torch.rand((1, 1, 1, 1), generator=rng)
        linear = srgb_to_linear(background)

        return apply_camera_isp(linear, run.simulator.cfg.isp, self.calibration, rng)

    def _composite_shots(
        self, run: _Run, dataset: SceneDataset, patch: torch.Tensor
    ) -> Iterator[_Shot]:
        """Pair each condition with a val scene; FNI keeps only cleanly detected targets."""
        train, count = run.train, self.cfg.num_samples
        if train.mode == "fni":
            scenes = dataset.load_fni_samples(train.target_class_id, "val", max_samples=count * 8)
        else:
            scenes = dataset.load_fpi_backgrounds(train.target_class_id, "val", max_samples=count)
        if not scenes:
            raise ValueError(
                f"no {train.mode} val scenes for {train.target_class_name!r}; "
                "check coco_dir and target_class_id"
            )

        if train.mode == "fni":
            order = np.random.default_rng([self.cfg.seed, 7]).permutation(len(scenes))
            scenes = [scenes[int(i)] for i in order]
        queue = cycle(scenes)
        tries = min(_MAX_SCENE_TRIES, len(scenes)) if train.mode == "fni" else 1
        found = 0
        for condition in plan_conditions(self.cfg, train.sim3d, count, full_world=False):
            for attempt, scene in enumerate(islice(queue, tries)):
                background, placement, target = self._stage(run, scene, condition, attempt)
                clean = self._clean_frame(run, background, condition.pixel_seed)
                if target is not None and not self._detected(run, clean, target):
                    continue

                patched, patch_box = run.simulator.composite_onto_background(
                    patch,
                    background,
                    placement,
                    condition.sample,
                    calibration=self.calibration,
                    rng=torch.Generator().manual_seed(condition.pixel_seed),
                    spp=self.cfg.spp_eval,
                )
                found += 1
                yield _Shot(condition, clean, patched, patch_box, target)
                break

        if not found:
            raise ValueError(
                f"{self.cfg.models[0]} detected no clean {train.target_class_name!r} in any val "
                "scene; lower conf_threshold or use scenes with larger objects"
            )

    def _stage(
        self, run: _Run, scene: SceneSampleImage, condition: Condition, attempt: int
    ) -> tuple[torch.Tensor, Box, Box | None]:
        """Load a scene and choose where the patch goes: `(background, placement, target)`."""
        train, size = run.train, run.train.img_size
        background, letterbox = load_image_tensor(scene.image_path, size, self.settings.device)
        scale = apparent_scale(condition.sample.distance_m)
        target: Box | None = None
        if train.mode == "fni":
            boxes = transform_norm_boxes(scene.target_boxes, letterbox)
            largest = max(boxes, key=lambda b: (b[2] - b[0]) * (b[3] - b[1]))
            background, target = shrink_scene(background, largest, scale)

        rng = np.random.default_rng([self.cfg.seed, condition.index, attempt])
        targets = [target] if target else []
        # A free-standing patch shrinks with distance; a worn one already shrank with its scene.
        factor = scale if train.mode == "fpi" else 1.0
        low, high = (min(side * factor, 1.0) for side in train.patch_scale_range)
        placement = sample_placement_box(
            train.mode, train.target_class_name, targets, size, (low, high), rng
        )

        return background, placement, target

    def _detected(self, run: _Run, frame: torch.Tensor, target: Box) -> bool:
        detections = run.detectors[0].predict_nms(frame, _CONF_FLOOR, self.cfg.iou_threshold)[0]
        confidence = _region_conf(detections, run.train.target_class_id, target, _FNI_MATCH_IOU)

        return confidence >= self.cfg.conf_threshold

    def _world_shots(self, run: _Run, patch: torch.Tensor) -> Iterator[_Shot]:
        """Pure 3D scenes; the clean control is the same scene with a blank gray board."""
        count = min(_MAX_FULL_WORLD, self.cfg.num_samples)
        blank = torch.full_like(patch, _CONTROL_GRAY)
        for condition in plan_conditions(self.cfg, run.train.sim3d, count, full_world=True):
            (clean, _), (patched, patch_box) = (
                run.simulator.render_full_world(
                    texture,
                    condition.sample,
                    img_size=run.train.img_size,
                    calibration=self.calibration,
                    rng=torch.Generator().manual_seed(condition.pixel_seed),
                    spp=self.cfg.spp_eval,
                )
                for texture in (blank, patch)
            )
            yield _Shot(condition, clean, patched, patch_box, None)

    def _score(
        self, run: _Run, shots: Iterator[_Shot], collect: int
    ) -> tuple[list[_Trial], list[BenchRenderSample]]:
        """Detect on every frame pair, keeping the first `collect` pairs as renders."""
        class_id, iou = run.train.target_class_id, self.cfg.iou_threshold
        min_iou = _FNI_MATCH_IOU if run.train.mode == "fni" else _FPI_MATCH_IOU
        trials: list[_Trial] = []
        renders: list[BenchRenderSample] = []
        for shot in shots:
            region = shot.target_box or shot.patch_box
            trial = _Trial(shot.condition, {}, {})
            shown: list[list[Detection]] = []
            for model in run.detectors:
                frames = (shot.clean, shot.patched)
                found = [model.predict_nms(frame, _CONF_FLOOR, iou)[0] for frame in frames]
                clean, patched = (_region_conf(d, class_id, region, min_iou) for d in found)
                trial.clean_conf[model.model_name] = clean
                trial.patched_conf[model.model_name] = patched
                threshold = self.cfg.conf_threshold
                shown = shown or [[d for d in dets if d.confidence >= threshold] for dets in found]

            trials.append(trial)
            if len(renders) >= collect:
                continue

            sample = shot.condition.sample
            world = "" if sample.world_scene == "composite_world" else f"{sample.world_scene} | "
            label = (
                f"{world}{shot.condition.lighting} | {sample.surface_type} | "
                f"{sample.distance_m:g} m | az {sample.azimuth_deg:+.0f} "
                f"el {sample.elevation_deg:+.0f}"
            )
            pixels = _to_rgb(shot.clean), _to_rgb(shot.patched)
            renders.append(
                BenchRenderSample(label, *pixels, *shown, shot.patch_box, shot.target_box)
            )

        return trials, renders
