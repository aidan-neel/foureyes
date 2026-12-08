"""Batched GPU training of printed patches through the physical 3D EoT forward model."""

from __future__ import annotations

import logging
import time
from collections.abc import Sequence

import numpy as np
import torch
import torch.nn.functional as F

from yolo_patch_forge.attacks.losses import (
    Box,
    compute_nps_loss,
    compute_print_fidelity_loss,
    compute_tv_loss,
    peak_target_confidence,
)
from yolo_patch_forge.attacks.optimizer import (
    TrainResult,
    TrainStepMetrics,
    build_attack_objective,
    load_training_scenes,
    optimize_patch,
)
from yolo_patch_forge.attacks.patch_io import load_patch_tensor, patch_to_image
from yolo_patch_forge.attacks.pyramid import curriculum_progress, maybe_hflip_scene
from yolo_patch_forge.config import (
    CameraCalibrationProfile,
    ForgeSettings,
    PatchMode,
    TrainConfig,
)
from yolo_patch_forge.data.datasets import (
    SceneDataset,
    SceneSampleImage,
    load_image_tensor,
    transform_norm_boxes,
)
from yolo_patch_forge.models.yolo_adapter import YOLOEnsemble
from yolo_patch_forge.sim3d.epson_matte import compute_epson_gamut_loss, epson_soft_proof_srgb
from yolo_patch_forge.sim3d.physical_eot import Physical3DEoT

logger = logging.getLogger(__name__)

SOFTPROOF_NAME = "patch_epson_softproof.png"

_MAX_CACHED = 160
_PROCEDURAL_FRACTION = 0.25


def _procedural_backdrop(size: int, rng: np.random.Generator) -> torch.Tensor:
    """A `(3, size, size)` wall-and-floor or sky-and-ground scene with a few bright openings."""
    outdoor = rng.random() < 0.4
    if outdoor:
        upper = rng.uniform((0.45, 0.60, 0.75), (0.75, 0.85, 1.0))
        lower = rng.uniform(0.20, 0.50, size=3)
    else:
        upper = rng.uniform(0.40, 0.88) + rng.uniform(-0.07, 0.07, size=3)
        lower = upper * rng.uniform(0.35, 0.75)

    horizon = int(size * rng.uniform(0.55, 0.85))
    image = torch.empty((3, size, size))
    image[:, :horizon] = torch.tensor(upper, dtype=torch.float32).view(3, 1, 1)
    image[:, horizon:] = torch.tensor(lower, dtype=torch.float32).view(3, 1, 1)

    for _ in range(int(rng.integers(1, 4))):
        width, height = (int(size * rng.uniform(0.10, 0.35)) for _ in range(2))
        left, top = int(rng.integers(size - width)), int(rng.integers(size - height))
        glow = torch.tensor(rng.uniform(0.15, 1.0, size=3), dtype=torch.float32)
        fade = torch.linspace(1.0, rng.uniform(0.5, 0.9), height)
        image[:, top : top + height, left : left + width] = glow.view(3, 1, 1) * fade.view(
            1, height, 1
        )

    ramp = torch.linspace(rng.uniform(0.65, 1.0), rng.uniform(0.9, 1.2), size)
    shade = ramp.view(1, 1, size) if rng.random() < 0.5 else ramp.view(1, size, 1)
    texture_seed = torch.Generator().manual_seed(int(rng.integers(2**31)))
    texture = torch.randn((1, 1, size // 16, size // 16), generator=texture_seed)
    texture = F.interpolate(texture, size=(size, size), mode="bilinear", align_corners=False)

    return (image * shade + 0.025 * texture[0]).clamp(0.0, 1.0)


def _to_uint8(image: torch.Tensor) -> torch.Tensor:
    return image.mul(255.0).round().to(torch.uint8)


class BackgroundPool:
    """Letterboxed backgrounds held as `uint8` in CPU RAM, so sampling never touches disk.

    `scenes` are cached in order up to `max_cached`, leaving `procedural` slots for generated
    rooms and skylines. Procedural images carry no target boxes, so use them for FPI only.
    """

    def __init__(
        self,
        scenes: Sequence[SceneSampleImage],
        img_size: int = 640,
        max_cached: int = _MAX_CACHED,
        procedural: int = 0,
        seed: int = 0,
    ) -> None:
        photos = scenes[: max(0, max_cached - procedural)]
        total = min(max_cached, len(photos) + procedural)
        if total == 0:
            raise ValueError("BackgroundPool needs at least one scene or procedural background")

        self.img_size = img_size
        self.images = torch.empty((total, 3, img_size, img_size), dtype=torch.uint8)
        self.target_boxes: list[list[Box]] = []
        for index, scene in enumerate(photos):
            image, letterbox = load_image_tensor(scene.image_path, img_size)
            self.images[index] = _to_uint8(image[0])
            self.target_boxes.append(transform_norm_boxes(scene.target_boxes, letterbox))

        rng = np.random.default_rng(seed)
        for index in range(len(photos), total):
            self.images[index] = _to_uint8(_procedural_backdrop(img_size, rng))
            self.target_boxes.append([])
        # The cache never changes after this, so asynchronous copies out of it are safe.
        if torch.cuda.is_available():
            self.images = self.images.pin_memory()

    def __len__(self) -> int:
        return len(self.images)

    def sample(
        self,
        batch_size: int,
        device: torch.device,
        rng: np.random.Generator,
        hflip: bool = False,
    ) -> tuple[torch.Tensor, list[Box] | None]:
        """A `(B, 3, S, S)` float batch in `[0, 1]` and one target box per image.

        The boxes are `None` when no sampled image is annotated, as for FPI backgrounds.
        """
        indices = rng.integers(len(self), size=batch_size)
        rows = [self.images[index].to(device, non_blocking=True) for index in indices]
        batch = torch.stack(rows).float().div_(255.0)

        annotations = [self.target_boxes[index] for index in indices]
        targets: list[Box] | None = None
        if any(annotations):
            if not all(annotations):
                raise ValueError("cannot mix annotated and unannotated backgrounds in one pool")
            targets = [boxes[int(rng.integers(len(boxes)))] for boxes in annotations]

        if not hflip:
            return batch, targets

        for index in np.flatnonzero(rng.random(batch_size) < 0.5):
            row = slice(int(index), int(index) + 1)
            boxes = targets[row] if targets else []
            batch[row], mirrored = maybe_hflip_scene(batch[row], boxes, self.img_size, True)
            if targets:
                targets[row] = mirrored

        return batch, targets


def _mean_peak_confidence(
    mode: PatchMode, boxes: torch.Tensor, probs: torch.Tensor, regions: list[list[Box]]
) -> float:
    """Batch mean of `peak_target_confidence`, with the target class in column 0 of `probs`."""
    peaks = [
        peak_target_confidence(mode, boxes[index : index + 1], probs[index : index + 1], 0, region)
        for index, region in enumerate(regions)
    ]

    return sum(peaks) / len(peaks)


class _PhysicalStep:
    """One batched forward and backward pass through the EoT and every detector."""

    def __init__(
        self,
        cfg: TrainConfig,
        device: torch.device,
        pool: BackgroundPool,
        eot: Physical3DEoT,
        ensemble: YOLOEnsemble,
    ) -> None:
        self.cfg = cfg
        self.device = device
        self.pool = pool
        self.eot = eot
        self.ensemble = ensemble
        # Losses run on the CPU over only the classes they read, because their per-image
        # branches would otherwise stall the GPU. The objective indexes those columns.
        decoy = cfg.decoy_class_id
        self.class_ids = [cfg.target_class_id] if decoy is None else [cfg.target_class_id, decoy]
        columns = {"target_class_id": 0, "decoy_class_id": None if decoy is None else 1}
        self.objective = build_attack_objective(cfg.model_copy(update=columns))
        self.data_rng = np.random.default_rng(cfg.seed)
        self.view_rng = torch.Generator().manual_seed(cfg.seed)

    def __call__(self, step: int, patch: torch.Tensor) -> TrainStepMetrics:
        cfg = self.cfg
        progress = curriculum_progress(step, cfg.steps) if cfg.curriculum else 1.0
        backgrounds, targets = self.pool.sample(
            cfg.batch_size, self.device, self.data_rng, hflip=cfg.curriculum
        )
        views, patch_boxes, _ = self.eot.forward(
            patch,
            backgrounds,
            target_boxes=targets,
            mode=cfg.mode,
            progress=progress,
            generator=self.view_rng,
        )
        attack, confidence = self._backward_attack(views, targets, patch_boxes)

        printer = cfg.sim3d.printer
        weights = cfg.losses
        tv = compute_tv_loss(patch)
        nps = compute_nps_loss(patch)
        fidelity = compute_print_fidelity_loss(patch, printer.black_floor, printer.white_ceil)
        regularizer = (
            weights.tv_weight * tv
            + weights.nps_weight * nps
            + weights.print_fidelity_weight * fidelity
        )
        if printer.profile == "epson_enhanced_matte":
            gamut = compute_epson_gamut_loss(patch)
            regularizer = regularizer + cfg.phys3d.gamut_loss_weight * gamut
        regularizer.backward()

        return TrainStepMetrics(
            step=step,
            total_loss=weights.attack_weight * attack + regularizer.item(),
            attack_loss=attack,
            tv_loss=tv.item(),
            nps_loss=nps.item(),
            print_loss=fidelity.item(),
            mean_target_conf=confidence,
        )

    def _backward_attack(
        self,
        views: torch.Tensor,
        targets: list[Box] | None,
        patch_boxes: list[Box],
    ) -> tuple[float, float]:
        cfg = self.cfg
        targets_per_img = [[box] for box in targets] if targets else [[] for _ in patch_boxes]
        regions = [[box] for box in patch_boxes] if cfg.mode == "fpi" else targets_per_img

        # Each detector backpropagates into one leaf, so only one detector graph is alive at a
        # time and the EoT graph is replayed once.
        leaf = views.detach().requires_grad_(True)
        share = 1.0 / len(self.ensemble.models)
        attack_sum, confidence_sum = 0.0, 0.0
        for detector in self.ensemble.models:
            with torch.autocast(
                self.device.type, dtype=torch.bfloat16, enabled=self.device.type == "cuda"
            ):
                boxes, probs = detector.forward_raw(leaf)
            boxes, probs = boxes.float().cpu(), probs[..., self.class_ids].float().cpu()
            attack = self.objective(boxes, probs, targets_per_img, patch_boxes)
            (cfg.losses.attack_weight * share * attack).backward()
            attack_sum += share * attack.item()
            confidence_sum += share * _mean_peak_confidence(cfg.mode, boxes, probs, regions)
        views.backward(leaf.grad)

        return attack_sum, confidence_sum


def run_physical_3d_training(
    cfg: TrainConfig,
    settings: ForgeSettings,
    calibration: CameraCalibrationProfile | None,
    dataset: SceneDataset,
    ensemble: YOLOEnsemble,
) -> TrainResult:
    """Train a printed patch in true batches and also export its Epson matte soft proof."""
    started = time.perf_counter()
    device = torch.device(settings.device)
    procedural = int(_MAX_CACHED * _PROCEDURAL_FRACTION) if cfg.mode == "fpi" else 0
    pool = BackgroundPool(
        load_training_scenes(cfg, dataset),
        img_size=cfg.img_size,
        procedural=procedural,
        seed=cfg.seed,
    )
    eot = Physical3DEoT(cfg.phys3d, cfg.sim3d.printer, calibration)
    step = _PhysicalStep(cfg, device, pool, eot, ensemble)
    logger.info(
        "%s: %d cached backgrounds, %d views per step, %d detectors",
        cfg.name,
        len(pool),
        cfg.batch_size,
        len(ensemble.models),
    )

    result = optimize_patch(cfg, device, step, started)

    # Proof the saved 8-bit patch, which is what the printer receives.
    proof = epson_soft_proof_srgb(load_patch_tensor(result.patch_raw_path))
    patch_to_image(proof).save(cfg.output_dir / SOFTPROOF_NAME)

    return result
