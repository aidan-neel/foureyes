"""Paired scene rendering: pixel masks, detection counts, and a per-sample cache."""

from __future__ import annotations

import hashlib
import math
from collections import Counter
from collections.abc import Callable
from functools import cached_property
from pathlib import Path
from typing import NamedTuple

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from pydantic import BaseModel

from yolo_patch_forge.attacks.optimizer import load_patch_tensor
from yolo_patch_forge.config import CameraCalibrationProfile, WorldSceneType
from yolo_patch_forge.data.datasets import (
    Box,
    SceneDataset,
    SceneSampleImage,
    load_image_tensor,
    sample_placement_box,
    transform_norm_boxes,
)
from yolo_patch_forge.dataset_gen.schema import (
    DatasetSplit,
    PatchRecord,
    RenderedSampleRecord,
    SceneLabel,
)
from yolo_patch_forge.eval.bench3d import matches_region
from yolo_patch_forge.eval.conditions import apparent_scale
from yolo_patch_forge.models.yolo_adapter import DifferentiableYOLO
from yolo_patch_forge.sim3d.eot2d import fit_box
from yolo_patch_forge.sim3d.isp import apply_camera_isp, srgb_to_linear
from yolo_patch_forge.sim3d.meshes import build_patch_mesh, orbit_camera, project_points
from yolo_patch_forge.sim3d.mitsuba_world import (
    _MOUNT_HEIGHT_M,
    MitsubaWorldSimulator,
    SceneSample,
    sample_scene_params,
)

_CONF_THRESHOLD = 0.25
_IOU_THRESHOLD = 0.45
_ON_OBJECT_MATCH_IOU = 0.15
_FREE_MATCH_IOU = 0.10
_MASK_ALPHA = 0.1
_POOL_LIMIT = 5000
_COCO_CLASS_COUNT = 80
_TEXTURE_SPLITS: tuple[DatasetSplit, ...] = ("train", "train", "train", "val", "test")
_FULL_WORLDS: tuple[WorldSceneType, ...] = ("outdoor_street", "indoor_office", "courtyard")


class SceneJob(NamedTuple):
    sample_id: str
    label: SceneLabel
    template: PatchRecord
    texture: Path | None
    variant: int


class _Shot(NamedTuple):
    image: torch.Tensor
    clean: torch.Tensor | None
    mask: np.ndarray | None
    target: Box | None


class _CachedSample(BaseModel):
    fingerprint: str
    record: RenderedSampleRecord


def digest(*parts: str | bytes) -> str:
    hasher = hashlib.sha256()
    for part in parts:
        hasher.update(part.encode() if isinstance(part, str) else part)
        hasher.update(b"\0")

    return hasher.hexdigest()


def write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(f"{path.name}.tmp")
    partial.write_text(text)
    partial.replace(path)


def stratified_holdout(dataset: SceneDataset) -> dict[str, DatasetSplit]:
    """Halve COCO val into val and test so each class with two or more objects reaches both.

    Rare classes choose first, because a plain hash can leave a split without any of them.
    """
    by_class = [
        [s.image_id for s in dataset.load_fni_samples(class_id, "val", max_samples=_POOL_LIMIT)]
        for class_id in range(_COCO_CLASS_COUNT)
    ]
    sides: dict[str, DatasetSplit] = {}
    for image_ids in sorted(by_class, key=len):
        held = Counter(sides[i] for i in image_ids if i in sides)
        for image_id in image_ids:
            if image_id in sides:
                continue
            sides[image_id] = "val" if held["val"] <= held["test"] else "test"
            held[sides[image_id]] += 1

    return sides


def _hashed_side(image_id: str) -> DatasetSplit:
    return "val" if int(digest(image_id)[:8], 16) % 2 == 0 else "test"


def _save_frame(frame: torch.Tensor, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pixels = frame[0].detach().clamp(0.0, 1.0).mul(255.0).round().byte()
    Image.fromarray(pixels.permute(1, 2, 0).cpu().numpy()).save(path)


def _mask_box(mask: np.ndarray) -> Box:
    rows, cols = np.nonzero(mask)
    if not len(rows):
        raise RuntimeError("the rendered overlay covers no pixels; widen patch_scale_range")

    return float(cols.min()), float(rows.min()), float(cols.max() + 1), float(rows.max() + 1)


def _composite_mask(
    simulator: MitsubaWorldSimulator,
    placement: Box,
    sample: SceneSample,
    img_size: int,
    spp: int,
    device: str,
) -> np.ndarray:
    """Overlay pixels of `composite_onto_background`, placed exactly as the simulator does."""
    # Alpha depends on geometry and the sample seed only, so any texture gives the same coverage.
    blank = torch.full((1, 3, 8, 8), 0.5, device=device)
    _, alpha = simulator.render_patch_rgba(blank, sample, spp)

    side = alpha.shape[-1]
    rows, cols = torch.nonzero(alpha[0, 0] > 0.02, as_tuple=True)
    c0, r0, c1, r1 = 0, 0, side, side
    if len(rows):
        c0, r0 = max(int(cols.min()) - 1, 0), max(int(rows.min()) - 1, 0)
        c1, r1 = min(int(cols.max()) + 2, side), min(int(rows.max()) + 2, side)

    box = fit_box(placement, (c1 - c0) / (r1 - r0), (img_size, img_size))
    x0, y0 = int(round(box[0])), int(round(box[1]))
    x1 = min(max(int(round(box[2])), x0 + 1), img_size)
    y1 = min(max(int(round(box[3])), y0 + 1), img_size)
    resized = F.interpolate(
        alpha[..., r0:r1, c0:c1],
        size=(y1 - y0, x1 - x0),
        mode="bilinear",
        align_corners=False,
        antialias=True,
    )

    mask = np.zeros((img_size, img_size), dtype=np.uint8)
    mask[y0:y1, x0:x1] = np.where(resized[0, 0].cpu().numpy() > _MASK_ALPHA, 255, 0)

    return mask


def _world_mask(
    simulator: MitsubaWorldSimulator, sample: SceneSample, img_size: int, rendered_box: Box
) -> np.ndarray:
    """Rasterized silhouette of the mounted mesh, with the camera `render_full_world` uses."""
    geometry = build_patch_mesh(
        sample.surface_type,
        simulator.patch_w_m,
        simulator.patch_h_m,
        simulator.cfg.material,
        np.random.default_rng(sample.seed),
        sample.deform_strength,
    )
    offset = np.array([0.0, _MOUNT_HEIGHT_M, 0.004 - float(geometry.vertices[:, 2].min())])
    vertices = geometry.vertices + offset

    center = np.array([0.0, _MOUNT_HEIGHT_M, 0.0])
    spread = 0.3 * sample.distance_m * math.tan(math.radians(sample.fov_deg) / 2.0)
    shift = np.random.default_rng(sample.seed + 29).uniform(-spread, spread, size=2)
    aim = center + np.array([shift[0], shift[1], 0.0])
    angles = (sample.azimuth_deg, sample.elevation_deg, sample.distance_m, sample.roll_deg)
    to_world = orbit_camera(center, aim, *angles, min_height_m=0.3)

    projected = project_points(vertices, to_world, sample.fov_deg, img_size)
    visible = projected[projected[:, 2] > 0.0, :2].clip(0.0, img_size)
    expected = (*visible.min(axis=0), *visible.max(axis=0))
    if not np.allclose(expected, rendered_box, atol=0.5):
        raise RuntimeError(
            "full-world mask camera no longer matches render_full_world; update _world_mask"
        )

    mask = np.zeros((img_size, img_size), dtype=np.uint8)
    # OpenCV puts integer coordinates at pixel centers and takes 4 fractional bits via `shift`.
    corners = np.round((projected[:, :2] - 0.5) * 16.0).astype(np.int32)
    for face in geometry.faces.astype(np.int64):
        if (projected[face, 2] > 0.0).all():
            cv2.fillConvexPoly(mask, corners[face], 255, lineType=cv2.LINE_8, shift=4)

    return mask


def plan_jobs(
    split: DatasetSplit,
    records: list[PatchRecord],
    textures: list[tuple[str, Path]],
    root: Path,
    counts: tuple[int, int | None, int | None],
) -> list[SceneJob]:
    """Negatives reuse the patches' placement and scene pools, so layout does not give them away."""
    mine = [record for record in records if record.split == split]
    if not mine:
        return []

    per_patch, benign_count, clean_count = counts
    jobs = [
        SceneJob(f"{r.patch_id}_s{i:03d}", "adversarial_patch", r, root / r.raw_path, i)
        for r in mine
        for i in range(per_patch)
    ]
    balanced = math.ceil(len(jobs) / 2)
    benign = [path for index, (_, path) in enumerate(textures) if _texture_split(index) == split]
    for index in range(balanced if benign_count is None else benign_count):
        lap, slot = divmod(index, len(mine))
        texture = benign[index % len(benign)]
        name = f"{split}_benign_{index:04d}"
        jobs.append(SceneJob(name, "benign_overlay", mine[slot], texture, lap + slot))
    for index in range(balanced if clean_count is None else clean_count):
        template = mine[index % len(mine)]
        jobs.append(SceneJob(f"{split}_clean_{index:04d}", "clean_scene", template, None, 0))

    return jobs


def _texture_split(index: int) -> DatasetSplit:
    return _TEXTURE_SPLITS[index % len(_TEXTURE_SPLITS)]


class SceneRenderer:
    """Renders planned jobs under `root`, skipping any sample whose inputs have not changed."""

    def __init__(
        self,
        root: Path,
        dataset: SceneDataset,
        simulator: MitsubaWorldSimulator,
        detector: Callable[[], DifferentiableYOLO],
        calibration: CameraCalibrationProfile | None,
        img_size: int,
        device: str,
    ) -> None:
        self.root = root
        self.dataset = dataset
        self.simulator = simulator
        self.detector = detector
        self.calibration = calibration
        self.img_size = img_size
        self.device = device
        self._pools: dict[tuple[DatasetSplit, bool, int], list[SceneSampleImage]] = {}

    @cached_property
    def _holdout(self) -> dict[str, DatasetSplit]:
        return stratified_holdout(self.dataset)

    def _pool(self, template: PatchRecord) -> list[SceneSampleImage]:
        on_object = template.mode != "fpi"
        key = (template.split, on_object, template.target_class_id)
        if key in self._pools:
            return self._pools[key]

        coco_split = "train" if template.split == "train" else "val"
        if on_object:
            scenes = self.dataset.load_fni_samples(
                template.target_class_id, coco_split, max_samples=_POOL_LIMIT
            )
        else:
            scenes = self.dataset.load_fpi_backgrounds(
                template.target_class_id,
                coco_split,
                include_recorded=False,
                max_samples=_POOL_LIMIT,
            )
        # COCO has no third split, so val and test divide its val images between them.
        if template.split != "train":
            sides = self._holdout
            scenes = [
                s
                for s in scenes
                if (sides.get(s.image_id) or _hashed_side(s.image_id)) == template.split
            ]
        if not scenes:
            raise ValueError(
                f"no {template.split} scenes for {template.mode} on "
                f"{template.target_class_name!r}; pick another class or add COCO images"
            )
        self._pools[key] = scenes

        return scenes

    def render(self, job: SceneJob, spp: int) -> RenderedSampleRecord:
        template = job.template
        rng = np.random.default_rng(int(digest(job.sample_id)[:16], 16))
        full_world = job.texture is not None and template.mode == "fpi" and job.variant % 3 == 1
        pool = self._pool(template)
        scene = pool[int(rng.integers(len(pool)))]
        world: WorldSceneType = "composite_world"
        if full_world:
            world = _FULL_WORLDS[int(rng.integers(len(_FULL_WORLDS)))]
        sample = sample_scene_params(self.simulator.cfg, rng, world, template.surface_type)
        pixel_seed = int(rng.integers(0, 2**31 - 1))
        source_id = f"world:{world}:{sample.seed}" if full_world else f"coco:{scene.image_id}"

        meta = self.root / "scenes_meta" / f"{job.sample_id}.json"
        fingerprint = digest(
            source_id,
            sample.model_dump_json(),
            job.texture.read_bytes() if job.texture else "",
            template.model_dump_json(
                include={"mode", "target_class_id", "decoy_class_id", "patch_scale_range"}
            ),
            self.calibration.model_dump_json() if self.calibration else "",
            f"{spp}/{self.img_size}",
        )
        if meta.is_file():
            cached = _CachedSample.model_validate_json(meta.read_bytes())
            files = (cached.record.image_path, cached.record.clean_path, cached.record.mask_path)
            intact = all((self.root / path).is_file() for path in files if path)
            if cached.fingerprint == fingerprint and intact:
                return cached.record

        with torch.no_grad():
            if full_world:
                shot = self._world_shot(job, sample, pixel_seed, spp)
            else:
                shot = self._composite_shot(job, scene, sample, pixel_seed, rng, spp)
        record = self._record(job, shot, sample, source_id)
        write_text(meta, _CachedSample(fingerprint=fingerprint, record=record).model_dump_json())

        return record

    def _composite_shot(
        self,
        job: SceneJob,
        scene: SceneSampleImage,
        sample: SceneSample,
        pixel_seed: int,
        rng: np.random.Generator,
        spp: int,
    ) -> _Shot:
        template, device = job.template, self.device
        background, letterbox = load_image_tensor(scene.image_path, self.img_size, device)
        target: Box | None = None
        if template.mode != "fpi":
            boxes = transform_norm_boxes(scene.target_boxes, letterbox)
            target = max(boxes, key=lambda b: (b[2] - b[0]) * (b[3] - b[1]))

        noise = torch.Generator().manual_seed(pixel_seed)
        # composite_onto_background draws printer saturation before the ISP; match that draw.
        torch.rand((1, 1, 1, 1), generator=noise)
        clean = apply_camera_isp(
            srgb_to_linear(background), self.simulator.cfg.isp, self.calibration, noise
        )
        if job.texture is None:
            return _Shot(clean, None, None, target)

        # A free-standing patch shrinks with distance; a worn one is sized by its object.
        factor = apparent_scale(sample.distance_m) if target is None else 1.0
        low, high = (min(side * factor, 1.0) for side in template.patch_scale_range)
        placement = sample_placement_box(
            "fpi" if target is None else "fni",
            template.target_class_name,
            [target] if target else [],
            self.img_size,
            (low, high),
            rng,
        )
        image, _ = self.simulator.composite_onto_background(
            load_patch_tensor(job.texture, device=device),
            background,
            placement,
            sample,
            calibration=self.calibration,
            rng=torch.Generator().manual_seed(pixel_seed),
            spp=spp,
        )
        mask = _composite_mask(self.simulator, placement, sample, self.img_size, spp, device)

        return _Shot(image, clean, mask, target)

    def _world_shot(self, job: SceneJob, sample: SceneSample, pixel_seed: int, spp: int) -> _Shot:
        if job.texture is None:
            raise ValueError("full-world shots need an overlay texture")

        patch = load_patch_tensor(job.texture, device=self.device)
        (clean, _), (image, box) = (
            self.simulator.render_full_world(
                texture,
                sample,
                img_size=self.img_size,
                calibration=self.calibration,
                rng=torch.Generator().manual_seed(pixel_seed),
                spp=spp,
            )
            for texture in (torch.full_like(patch, 0.5), patch)
        )

        return _Shot(image, clean, _world_mask(self.simulator, sample, self.img_size, box), None)

    def _count(self, frame: torch.Tensor, class_id: int, region: Box, min_iou: float) -> int:
        found = self.detector().predict_nms(frame, _CONF_THRESHOLD, _IOU_THRESHOLD)[0]

        return sum(d.class_id == class_id and matches_region(d, region, min_iou) for d in found)

    def _record(
        self, job: SceneJob, shot: _Shot, sample: SceneSample, source_id: str
    ) -> RenderedSampleRecord:
        template, split = job.template, job.template.split
        adversarial = job.label == "adversarial_patch"
        image_path = f"images/{split}/{job.sample_id}.png"
        _save_frame(shot.image, self.root / image_path)

        clean_path, mask_path, box, area = None, None, None, 0.0
        if shot.clean is not None:
            clean_path = f"clean/{split}/{job.sample_id}.png"
            _save_frame(shot.clean, self.root / clean_path)
        if shot.mask is not None:
            mask_path = f"masks/{split}/{job.sample_id}.png"
            (self.root / mask_path).parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(shot.mask).save(self.root / mask_path)
            box, area = _mask_box(shot.mask), float((shot.mask > 0).mean())

        clean_dets, patched_dets, succeeded = 0, 0, None
        region = shot.target or box
        if adversarial and shot.clean is not None and region is not None:
            min_iou = _FREE_MATCH_IOU if shot.target is None else _ON_OBJECT_MATCH_IOU
            clean_dets = self._count(shot.clean, template.target_class_id, region, min_iou)
            patched_dets = self._count(shot.image, template.target_class_id, region, min_iou)
            if template.mode == "fpi":
                succeeded = patched_dets > 0 if clean_dets == 0 else None
            elif clean_dets > 0:
                succeeded = patched_dets == 0
                if template.mode == "misclassify" and template.decoy_class_id is not None:
                    decoys = self._count(shot.image, template.decoy_class_id, region, min_iou)
                    succeeded = succeeded and decoys > 0

        return RenderedSampleRecord(
            sample_id=job.sample_id,
            split=split,
            is_adversarial=adversarial,
            label=job.label,
            patch_id=template.patch_id if adversarial else None,
            attack_mode=template.mode if adversarial else None,
            target_class_name=template.target_class_name if adversarial else None,
            source_scene_id=source_id,
            world_scene=sample.world_scene,
            surface_type=None if job.texture is None else sample.surface_type,
            lighting=("indoor" if sample.indoor else "outdoor")
            + ("_shadow" if sample.has_occluder_shadow else ""),
            distance_m=sample.distance_m,
            azimuth_deg=sample.azimuth_deg,
            elevation_deg=sample.elevation_deg,
            image_path=image_path,
            clean_path=clean_path,
            mask_path=mask_path,
            patch_box_xyxy=box,
            patch_area_frac=area,
            clean_target_dets=clean_dets,
            patched_target_dets=patched_dets,
            attack_succeeded=succeeded,
        )
