"""Adversarial patch optimization loop, patch initialization, and print-ready export."""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import NamedTuple

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from pydantic import BaseModel, TypeAdapter

from yolo_patch_forge.attacks.losses import (
    PRINTABLE_RGB_30,
    Box,
    compute_fni_loss,
    compute_fpi_loss,
    compute_nps_loss,
    compute_print_fidelity_loss,
    compute_tv_loss,
    peak_target_confidence,
)
from yolo_patch_forge.config import (
    CameraCalibrationProfile,
    ForgeSettings,
    InitMode,
    PatchMode,
    PrinterConfig,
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

_MAX_PRINT_SIDE_PX = 4096
_INIT_RANGE = (0.05, 0.95)
_TRAIN_RANGE = (0.02, 0.98)
_SPECTRAL_OCTAVES = ((4, 1.0), (8, 0.7), (16, 0.45), (32, 0.25))
_COLOR_BLOCK_CELLS = 8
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
    regions: list[Box]


class _Streams(NamedTuple):
    # Scene selection has its own stream so both backends see the same backgrounds and placements.
    data: np.random.Generator
    world: np.random.Generator
    pixels: torch.Generator


def init_patch(
    resolution: int, init_mode: InitMode, seed: int, device: torch.device
) -> torch.Tensor:
    """Seeded `(1, 3, resolution, resolution)` starting patch in `[0.05, 0.95]`."""
    generator = torch.Generator().manual_seed(seed)
    low, high = _INIT_RANGE
    size = (resolution, resolution)

    match init_mode:
        case "gray":
            patch = torch.full((1, 3, *size), 0.5)
        case "uniform":
            patch = low + (high - low) * torch.rand((1, 3, *size), generator=generator)
        case "color_blocks":
            cells = (_COLOR_BLOCK_CELLS, _COLOR_BLOCK_CELLS)
            picks = torch.randint(len(PRINTABLE_RGB_30), cells, generator=generator)
            blocks = torch.tensor(PRINTABLE_RGB_30)[picks].permute(2, 0, 1).unsqueeze(0)
            patch = F.interpolate(blocks, size=size, mode="nearest")
        case "spectral_noise":
            noise = torch.zeros((1, 3, *size))
            for cells, weight in _SPECTRAL_OCTAVES:
                octave = torch.randn((1, 3, cells, cells), generator=generator)
                noise += weight * F.interpolate(
                    octave, size=size, mode="bicubic", align_corners=False
                )
            floor = noise.amin(dim=(2, 3), keepdim=True)
            span = noise.amax(dim=(2, 3), keepdim=True) - floor
            patch = low + (high - low) * (noise - floor) / span.clamp_min(1e-6)

    return patch.clamp(low, high).to(device)


def _to_image(patch_srgb: torch.Tensor) -> Image.Image:
    pixels = patch_srgb[0].detach().clamp(0.0, 1.0).mul(255.0).round().byte()

    return Image.fromarray(pixels.permute(1, 2, 0).cpu().numpy())


def save_patch_pngs(
    patch_srgb: torch.Tensor,
    raw_path: Path,
    print_path: Path,
    printer_cfg: PrinterConfig,
) -> None:
    """Save the native patch and a PNG that prints at the configured physical size.

    When the print would exceed 4096 px on a side, both the pixels and the embedded DPI are
    scaled down together so the physical size does not change.
    """
    image = _to_image(patch_srgb)
    raw_path.parent.mkdir(parents=True, exist_ok=True)
    image.save(raw_path)

    width = round(printer_cfg.physical_width_cm / 2.54 * printer_cfg.print_dpi)
    height = round(printer_cfg.physical_height_cm / 2.54 * printer_cfg.print_dpi)
    scale = min(1.0, _MAX_PRINT_SIDE_PX / max(width, height))
    dpi = printer_cfg.print_dpi * scale

    print_path.parent.mkdir(parents=True, exist_ok=True)
    printed = image.resize((round(width * scale), round(height * scale)), Image.Resampling.LANCZOS)
    printed.save(print_path, dpi=(dpi, dpi))


def load_patch_tensor(
    path: Path,
    resolution: int | None = None,
    device: str | torch.device = "cpu",
) -> torch.Tensor:
    """Load a PNG as a `(1, 3, H, W)` float32 tensor in `[0, 1]`."""
    with Image.open(path) as source:
        image = source.convert("RGB")
    if resolution is not None:
        image = image.resize((resolution, resolution), Image.Resampling.LANCZOS)

    pixels = torch.from_numpy(np.array(image, dtype=np.float32) / 255.0)

    return pixels.permute(2, 0, 1).unsqueeze(0).to(device)


class PatchTrainer:
    """Optimizes one adversarial patch through a 3D world or 2D EoT forward model."""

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
        if simulator is None and cfg.backend == "3d_world":
            simulator = MitsubaWorldSimulator(cfg.sim3d, device=self.settings.device)
        scenes = self._load_scenes(
            dataset or SceneDataset(self.settings.coco_dir, self.settings.recorded_dir)
        )

        cfg.output_dir.mkdir(parents=True, exist_ok=True)
        config_path = cfg.output_dir / "train_config.json"
        config_path.write_text(cfg.model_dump_json(indent=2))

        patch = init_patch(cfg.patch_resolution, cfg.init_mode, cfg.seed, self.device)
        patch.requires_grad_(True)
        optimizer = torch.optim.Adam([patch], lr=cfg.lr, betas=(0.5, 0.99))
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=cfg.steps, eta_min=cfg.lr_min
        )
        streams = _Streams(
            data=np.random.default_rng(cfg.seed),
            world=np.random.default_rng(cfg.seed + 1),
            pixels=torch.Generator().manual_seed(cfg.seed),
        )

        history: list[TrainStepMetrics] = []
        for step in range(1, cfg.steps + 1):
            optimizer.zero_grad(set_to_none=True)
            metrics = self._backward_step(step, patch, scenes, streams, simulator, ensemble)
            torch.nn.utils.clip_grad_norm_([patch], 1.0, error_if_nonfinite=True)
            optimizer.step()
            scheduler.step()
            with torch.no_grad():
                patch.clamp_(*_TRAIN_RANGE)

            history.append(metrics)
            self._report_progress(metrics, patch)

        raw_path = cfg.output_dir / "patch_raw.png"
        print_path = cfg.output_dir / "patch_print_ready.png"
        save_patch_pngs(patch, raw_path, print_path, cfg.sim3d.printer)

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

    def _load_scenes(self, dataset: SceneDataset) -> list[SceneSampleImage]:
        cfg = self.cfg
        if cfg.mode == "fni":
            scenes = dataset.load_fni_samples(cfg.target_class_id, "train")
        else:
            scenes = dataset.load_fpi_backgrounds(cfg.target_class_id, "train")
        if not scenes:
            raise ValueError(
                f"no {cfg.mode} training scenes for class {cfg.target_class_name!r}; "
                "check coco_dir and target_class_id"
            )

        return scenes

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

        # Mitsuba's backward pass reads the live scene, so each render must be differentiated
        # before the next one changes the camera, mesh, and lights.
        for _ in range(batch_size):
            scene = scenes[int(streams.data.integers(len(scenes)))]
            frame = self._render_frame(patch, scene, streams, simulator)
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
    ) -> _Frame:
        cfg = self.cfg
        background, letterbox = load_image_tensor(scene.image_path, cfg.img_size, self.device)
        targets: list[Box] = []
        if cfg.mode == "fni":
            candidates = transform_norm_boxes(scene.target_boxes, letterbox)
            targets = [candidates[int(streams.data.integers(len(candidates)))]]
        placement = sample_placement_box(
            cfg.mode,
            cfg.target_class_name,
            targets,
            cfg.img_size,
            cfg.patch_scale_range,
            streams.data,
        )

        if simulator is None or cfg.backend == "2d_eot":
            image, patch_box = apply_2d_eot(patch, background, placement, rng=streams.pixels)
        else:
            image, patch_box = self._render_3d(patch, background, placement, streams, simulator)

        return _Frame(image, targets if cfg.mode == "fni" else [patch_box])

    def _render_3d(
        self,
        patch: torch.Tensor,
        background: torch.Tensor,
        placement: Box,
        streams: _Streams,
        simulator: MitsubaWorldSimulator,
    ) -> tuple[torch.Tensor, Box]:
        sim_cfg = self.cfg.sim3d
        worlds = sim_cfg.world_scene_types
        full_world = (
            self.cfg.mode == "fpi"
            and bool(worlds)
            and streams.world.random() < sim_cfg.full_world_prob
        )
        world = (
            worlds[int(streams.world.integers(len(worlds)))] if full_world else "composite_world"
        )
        sample = sample_scene_params(sim_cfg, streams.world, force_world_scene=world)

        if full_world:
            return simulator.render_full_world(
                patch,
                sample,
                img_size=self.cfg.img_size,
                calibration=self.calibration,
                rng=streams.pixels,
                spp=sim_cfg.spp_train,
            )

        return simulator.composite_onto_background(
            patch,
            background,
            placement,
            sample,
            calibration=self.calibration,
            rng=streams.pixels,
            spp=sim_cfg.spp_train,
        )

    def _attack_loss(self, frame: _Frame, ensemble: YOLOEnsemble) -> tuple[torch.Tensor, float]:
        cfg = self.cfg
        losses: list[torch.Tensor] = []
        confidences: list[float] = []
        for boxes, probs in ensemble.forward_all(frame.image):
            if cfg.mode == "fni":
                loss = compute_fni_loss(
                    boxes, probs, cfg.target_class_id, [frame.regions], cfg.losses.fni_margin
                )
            else:
                loss = compute_fpi_loss(
                    boxes, probs, cfg.target_class_id, frame.regions, cfg.losses.fpi_iou_weight
                )
            losses.append(loss)
            confidences.append(
                peak_target_confidence(cfg.mode, boxes, probs, cfg.target_class_id, frame.regions)
            )

        return torch.stack(losses).mean(), sum(confidences) / len(confidences)

    def _report_progress(self, metrics: TrainStepMetrics, patch: torch.Tensor) -> None:
        cfg = self.cfg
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
            _to_image(patch).save(checkpoint)
