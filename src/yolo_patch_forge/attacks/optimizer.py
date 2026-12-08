"""Adversarial patch optimization loop, patch initialization, and print-ready export."""

from __future__ import annotations

import logging
import time
from collections.abc import Callable, Generator
from contextlib import contextmanager
from pathlib import Path
from typing import NamedTuple

import numpy as np
import torch
from pydantic import BaseModel, TypeAdapter

from yolo_patch_forge.attacks.losses import (
    Box,
    compute_fni_loss,
    compute_fpi_loss,
    compute_misclassify_loss,
    compute_nps_loss,
    compute_print_fidelity_loss,
    compute_tv_loss,
    peak_target_confidence,
)
from yolo_patch_forge.attacks.patch_io import (
    load_patch_tensor,
    patch_to_image,
    save_patch_pngs,
)
from yolo_patch_forge.attacks.pyramid import (
    PatchParameterization,
    apply_training_distance,
    curriculum_progress,
    curriculum_sim3d,
    init_patch,
    maybe_hflip_scene,
    sample_mixed_surface,
)
from yolo_patch_forge.config import (
    CameraCalibrationProfile,
    ForgeSettings,
    PatchMode,
    Sim3DConfig,
    SimBackend,
    TrainConfig,
)
from yolo_patch_forge.data.datasets import (
    SceneDataset,
    SceneSampleImage,
    load_image_tensor,
    sample_placement_box,
    transform_norm_boxes,
)
from yolo_patch_forge.models.yolo_adapter import YOLOEnsemble
from yolo_patch_forge.sim3d.eot2d import apply_2d_eot
from yolo_patch_forge.sim3d.mitsuba_world import MitsubaWorldSimulator, sample_scene_params

logger = logging.getLogger(__name__)

_LOG_EVERY = 20


class TrainStepMetrics(BaseModel):
    """Loss terms and target confidence for one optimization step."""

    step: int
    total_loss: float
    attack_loss: float
    tv_loss: float
    nps_loss: float
    print_loss: float
    mean_target_conf: float


class TrainResult(BaseModel):
    """Artifacts and final metrics of one training run."""

    name: str
    mode: PatchMode
    backend: SimBackend
    target_class_name: str
    patch_raw_path: Path
    patch_print_path: Path
    history_path: Path
    config_path: Path
    final_loss: float
    final_attack_loss: float
    final_tv: float
    final_nps: float
    steps: int
    elapsed_sec: float


class _Frame(NamedTuple):
    image: torch.Tensor
    targets: list[Box]
    patch_box: Box


class _Streams(NamedTuple):
    # Scene selection has its own stream so both backends see the same backgrounds and placements.
    data: np.random.Generator
    world: np.random.Generator
    pixels: torch.Generator


__all__ = [
    "PatchTrainer",
    "TrainResult",
    "TrainStepMetrics",
    "init_patch",
    "load_patch_tensor",
    "save_patch_pngs",
]


@contextmanager
def _simulating_with(simulator: MitsubaWorldSimulator, sim_cfg: Sim3DConfig) -> Generator[None]:
    # The simulator reads folds and ISP from its own config while building the forward graph;
    # backward replays the captured mesh and graph, so restoring afterwards is safe.
    previous = simulator.cfg
    simulator.cfg = sim_cfg
    try:
        yield
    finally:
        simulator.cfg = previous


AttackObjective = Callable[[torch.Tensor, torch.Tensor, list[list[Box]], list[Box]], torch.Tensor]
BackwardStep = Callable[[int, torch.Tensor], TrainStepMetrics]


def build_attack_objective(cfg: TrainConfig) -> AttackObjective:
    """The `cfg.mode` loss over a batch of `(boxes, probs, target boxes, patch boxes)`."""
    target = cfg.target_class_id
    weights = cfg.losses
    decoy = cfg.decoy_class_id
    if cfg.mode == "misclassify" and (decoy is None or cfg.decoy_weight <= 0.0):
        raise ValueError(
            "misclassify mode needs decoy_class_id and decoy_weight > 0; set both in the config"
        )

    def objective(
        boxes: torch.Tensor,
        probs: torch.Tensor,
        targets: list[list[Box]],
        patch_boxes: list[Box],
    ) -> torch.Tensor:
        if cfg.mode == "fpi":
            return compute_fpi_loss(boxes, probs, target, patch_boxes, weights.fpi_iou_weight)
        if cfg.mode == "misclassify" and decoy is not None:
            return compute_misclassify_loss(
                boxes,
                probs,
                target,
                decoy,
                targets,
                patch_boxes,
                weights.fni_margin,
                cfg.decoy_weight,
            )

        return compute_fni_loss(
            boxes,
            probs,
            target,
            targets,
            weights.fni_margin,
            decoy_class_id=decoy,
            decoy_weight=cfg.decoy_weight,
            patch_boxes_per_img=patch_boxes,
        )

    return objective


def load_training_scenes(cfg: TrainConfig, dataset: SceneDataset) -> list[SceneSampleImage]:
    """Train-split scenes for `cfg.mode`: backgrounds for FPI, annotated targets otherwise."""
    if cfg.mode == "fpi":
        scenes = dataset.load_fpi_backgrounds(cfg.target_class_id, "train")
    else:
        scenes = dataset.load_fni_samples(cfg.target_class_id, "train")
    if not scenes:
        raise ValueError(
            f"no {cfg.mode} training scenes for class {cfg.target_class_name!r}; "
            "check coco_dir and target_class_id"
        )

    return scenes


def optimize_patch(
    cfg: TrainConfig, device: torch.device, backward_step: BackwardStep, started: float
) -> TrainResult:
    """Run the Adam, cosine, and EMA loop, then write the patch, config, and history.

    `backward_step` leaves the gradient of one step on the patch tensor it receives.
    """
    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    config_path = cfg.output_dir / "train_config.json"
    config_path.write_text(cfg.model_dump_json(indent=2))

    initial = init_patch(cfg.patch_resolution, cfg.init_mode, cfg.seed, device)
    param = PatchParameterization(initial, cfg.param_style).to(device)
    optimizer = torch.optim.Adam(param.parameters(), lr=cfg.lr, betas=(0.5, 0.99))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=cfg.steps, eta_min=cfg.lr_min
    )

    history: list[TrainStepMetrics] = []
    ema_patch: torch.Tensor | None = None
    for step in range(1, cfg.steps + 1):
        optimizer.zero_grad(set_to_none=True)
        # The step backpropagates into one detached leaf, which then feeds the
        # parameterization once, so the pyramid graph is never replayed per sample.
        rendered = param.render()
        patch = rendered.detach().requires_grad_(True)
        metrics = backward_step(step, patch)
        rendered.backward(patch.grad)
        torch.nn.utils.clip_grad_norm_(param.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        scheduler.step()
        param.clamp_if_raw()

        current = param.render().detach()
        if cfg.ema_decay > 0.0 and step > cfg.steps // 8:
            ema_patch = (
                current.clone()
                if ema_patch is None
                else cfg.ema_decay * ema_patch + (1.0 - cfg.ema_decay) * current
            )
        history.append(metrics)
        _report_progress(cfg, metrics, current)

    final_patch = ema_patch if ema_patch is not None else param.render().detach()
    raw_path = cfg.output_dir / "patch_raw.png"
    print_path = cfg.output_dir / "patch_print_ready.png"
    save_patch_pngs(final_patch, raw_path, print_path, cfg.sim3d.printer)

    history_path = cfg.output_dir / "train_history.json"
    history_path.write_bytes(TypeAdapter(list[TrainStepMetrics]).dump_json(history, indent=2))

    final = history[-1]

    return TrainResult(
        name=cfg.name,
        mode=cfg.mode,
        backend=cfg.backend,
        target_class_name=cfg.target_class_name,
        patch_raw_path=raw_path,
        patch_print_path=print_path,
        history_path=history_path,
        config_path=config_path,
        final_loss=final.total_loss,
        final_attack_loss=final.attack_loss,
        final_tv=final.tv_loss,
        final_nps=final.nps_loss,
        steps=cfg.steps,
        elapsed_sec=time.perf_counter() - started,
    )


def _report_progress(cfg: TrainConfig, metrics: TrainStepMetrics, patch: torch.Tensor) -> None:
    if metrics.step % _LOG_EVERY == 0 or metrics.step == cfg.steps:
        logger.info(
            "%s step %d/%d loss=%.4f attack=%.4f conf=%.3f tv=%.4f nps=%.4f",
            cfg.name,
            metrics.step,
            cfg.steps,
            metrics.total_loss,
            metrics.attack_loss,
            metrics.mean_target_conf,
            metrics.tv_loss,
            metrics.nps_loss,
        )
    if metrics.step % cfg.save_every == 0:
        checkpoint = cfg.output_dir / "checkpoints" / f"patch_step_{metrics.step:05d}.png"
        checkpoint.parent.mkdir(parents=True, exist_ok=True)
        patch_to_image(patch).save(checkpoint)


class PatchTrainer:
    """Optimizes one adversarial patch through a 3D world, 2D EoT, or physical EoT model."""

    def __init__(
        self,
        cfg: TrainConfig,
        settings: ForgeSettings,
        calibration: CameraCalibrationProfile | None = None,
    ) -> None:
        self.cfg = cfg
        self.settings = settings
        self.calibration = calibration
        self.device = torch.device(settings.device)
        self._objective = build_attack_objective(cfg)

    def train(
        self,
        simulator: MitsubaWorldSimulator | None = None,
        dataset: SceneDataset | None = None,
        ensemble: YOLOEnsemble | None = None,
    ) -> TrainResult:
        """Run `cfg.steps` optimization steps and write the patch, config, and history."""
        cfg = self.cfg
        started = time.perf_counter()
        if ensemble is None:
            ensemble = YOLOEnsemble(
                cfg.models, weights_dir=self.settings.weights_dir, device=self.settings.device
            )
        dataset = dataset or SceneDataset(self.settings.coco_dir, self.settings.recorded_dir)
        if cfg.backend == "phys3d_eot":
            # physical_trainer builds on this module, so a top-level import would be a cycle.
            from yolo_patch_forge.attacks.physical_trainer import run_physical_3d_training

            return run_physical_3d_training(cfg, self.settings, self.calibration, dataset, ensemble)

        if simulator is None and cfg.backend == "3d_world":
            simulator = MitsubaWorldSimulator(cfg.sim3d, device=self.settings.device)
        scenes = load_training_scenes(cfg, dataset)
        streams = _Streams(
            data=np.random.default_rng(cfg.seed),
            world=np.random.default_rng(cfg.seed + 1),
            pixels=torch.Generator().manual_seed(cfg.seed),
        )

        def backward_step(step: int, patch: torch.Tensor) -> TrainStepMetrics:
            return self._backward_step(step, patch, scenes, streams, simulator, ensemble)

        return optimize_patch(cfg, self.device, backward_step, started)

    def _backward_step(
        self,
        step: int,
        patch: torch.Tensor,
        scenes: list[SceneSampleImage],
        streams: _Streams,
        simulator: MitsubaWorldSimulator | None,
        ensemble: YOLOEnsemble,
    ) -> TrainStepMetrics:
        weights = self.cfg.losses
        batch_size = self.cfg.batch_size
        attack_sum, conf_sum = 0.0, 0.0
        sim_cfg = self.cfg.sim3d
        if self.cfg.curriculum:
            sim_cfg = curriculum_sim3d(sim_cfg, curriculum_progress(step, self.cfg.steps))

        # Mitsuba's backward pass reads the live scene, so each render must be differentiated
        # before the next one changes the camera, mesh, and lights.
        for _ in range(batch_size):
            scene = scenes[int(streams.data.integers(len(scenes)))]
            frame = self._render_frame(patch, scene, streams, simulator, sim_cfg)
            attack, confidence = self._attack_loss(frame, ensemble)
            (weights.attack_weight * attack / batch_size).backward()
            attack_sum += attack.item()
            conf_sum += confidence

        printer = self.cfg.sim3d.printer
        tv = compute_tv_loss(patch)
        nps = compute_nps_loss(patch)
        fidelity = compute_print_fidelity_loss(patch, printer.black_floor, printer.white_ceil)
        regularizer = (
            weights.tv_weight * tv
            + weights.nps_weight * nps
            + weights.print_fidelity_weight * fidelity
        )
        regularizer.backward()
        attack_mean = attack_sum / batch_size

        return TrainStepMetrics(
            step=step,
            total_loss=weights.attack_weight * attack_mean + regularizer.item(),
            attack_loss=attack_mean,
            tv_loss=tv.item(),
            nps_loss=nps.item(),
            print_loss=fidelity.item(),
            mean_target_conf=conf_sum / batch_size,
        )

    def _render_frame(
        self,
        patch: torch.Tensor,
        scene: SceneSampleImage,
        streams: _Streams,
        simulator: MitsubaWorldSimulator | None,
        sim_cfg: Sim3DConfig,
    ) -> _Frame:
        cfg = self.cfg
        background, letterbox = load_image_tensor(scene.image_path, cfg.img_size, self.device)
        targets: list[Box] = []
        if cfg.mode != "fpi":
            candidates = transform_norm_boxes(scene.target_boxes, letterbox)
            targets = [candidates[int(streams.data.integers(len(candidates)))]]
        if cfg.curriculum:
            background, targets = maybe_hflip_scene(
                background, targets, cfg.img_size, bool(streams.world.random() < 0.5)
            )
        scale_range = cfg.patch_scale_range
        if simulator is None or cfg.backend == "2d_eot":
            placement = sample_placement_box(
                "fpi" if cfg.mode == "fpi" else "fni",
                cfg.target_class_name,
                targets,
                cfg.img_size,
                scale_range,
                streams.data,
            )
            image, patch_box = apply_2d_eot(patch, background, placement, rng=streams.pixels)
        else:
            with _simulating_with(simulator, sim_cfg):
                image, patch_box, targets = self._render_3d(
                    patch, background, targets, streams, simulator, sim_cfg
                )

        return _Frame(image, targets, patch_box)

    def _render_3d(
        self,
        patch: torch.Tensor,
        background: torch.Tensor,
        targets: list[Box],
        streams: _Streams,
        simulator: MitsubaWorldSimulator,
        sim_cfg: Sim3DConfig,
    ) -> tuple[torch.Tensor, Box, list[Box]]:
        cfg = self.cfg
        worlds = sim_cfg.world_scene_types
        full_world = (
            cfg.mode == "fpi" and bool(worlds) and streams.world.random() < sim_cfg.full_world_prob
        )
        world = (
            worlds[int(streams.world.integers(len(worlds)))] if full_world else "composite_world"
        )
        surface = sim_cfg.material.surface_type
        if cfg.curriculum:
            surface = sample_mixed_surface(
                surface, float(streams.world.random()), int(streams.world.integers(2))
            )
        sample = sample_scene_params(
            sim_cfg, streams.world, force_world_scene=world, force_surface=surface
        )

        if full_world:
            image, patch_box = simulator.render_full_world(
                patch,
                sample,
                img_size=cfg.img_size,
                calibration=self.calibration,
                rng=streams.pixels,
                spp=sim_cfg.spp_train,
            )
            return image, patch_box, targets

        scale_range = cfg.patch_scale_range
        if cfg.curriculum:
            background, targets, scale_range = apply_training_distance(
                background, targets, sample.distance_m, cfg.mode == "fpi", scale_range
            )
        placement = sample_placement_box(
            "fpi" if cfg.mode == "fpi" else "fni",
            cfg.target_class_name,
            targets,
            cfg.img_size,
            scale_range,
            streams.data,
        )
        image, patch_box = simulator.composite_onto_background(
            patch,
            background,
            placement,
            sample,
            calibration=self.calibration,
            rng=streams.pixels,
            spp=sim_cfg.spp_train,
        )

        return image, patch_box, targets

    def _attack_loss(self, frame: _Frame, ensemble: YOLOEnsemble) -> tuple[torch.Tensor, float]:
        cfg = self.cfg
        losses: list[torch.Tensor] = []
        confidences: list[float] = []
        regions = [frame.patch_box] if cfg.mode == "fpi" else frame.targets
        for boxes, probs in ensemble.forward_all(frame.image):
            losses.append(self._objective(boxes, probs, [frame.targets], [frame.patch_box]))
            confidences.append(
                peak_target_confidence(cfg.mode, boxes, probs, cfg.target_class_id, regions)
            )

        return torch.stack(losses).mean(), sum(confidences) / len(confidences)
