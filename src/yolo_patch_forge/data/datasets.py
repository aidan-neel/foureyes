"""COCO val2017 and recorded-frame scene sampling, letterboxing, and patch placement."""

from __future__ import annotations

import zipfile
from collections import defaultdict
from functools import cached_property
from pathlib import Path
from typing import Literal, NamedTuple

import numpy as np
import torch
from PIL import Image
from pydantic import BaseModel

from yolo_patch_forge.config import PatchMode

Box = tuple[float, float, float, float]
TrainSplit = Literal["train", "val"]

_ANNOTATION_ZIP = "annotations_trainval2017.zip"
_ANNOTATION_MEMBER = "annotations/instances_val2017.json"
_SUBSET_FILE = "clean_subset_n500_seed42.json"
_CONTROL_SESSION = "20261207T155944Z_clean_control_office"
_RECORDED_TRAIN_FRACTION = 0.8
_MIN_VISIBLE_SIDE_FRAC = 0.18
_MIN_PATCH_SIDE_PX = 24.0
_PAD_VALUE = 114 / 255


class LetterboxInfo(NamedTuple):
    """Geometry needed to map original-image coordinates into a letterboxed square."""

    scale: float
    pad_x: float
    pad_y: float
    orig_w: int
    orig_h: int
    img_size: int


class SceneSampleImage(BaseModel):
    """An image plus its target boxes as normalized `[0, 1]` `xyxy` coordinates."""

    image_path: Path
    image_id: str
    target_boxes: list[Box]
    split: Literal["train", "val", "recorded"]


class _CocoImage(BaseModel):
    id: int
    file_name: str
    width: int
    height: int


class _CocoAnnotation(BaseModel):
    image_id: int
    category_id: int
    bbox: Box
    iscrowd: int = 0


class _CocoCategory(BaseModel):
    id: int
    name: str


class _CocoInstances(BaseModel):
    images: list[_CocoImage]
    annotations: list[_CocoAnnotation]
    categories: list[_CocoCategory]


class _SubsetImage(BaseModel):
    image_id: int
    split: Literal["clean-dev", "clean-test"]


class _CleanSubset(BaseModel):
    images: list[_SubsetImage]


class SceneDataset:
    """Train/val scene samples from COCO val2017 and the recorded office control session."""

    def __init__(self, coco_dir: Path, recorded_dir: Path | None = None) -> None:
        self.coco_dir = coco_dir
        self.recorded_dir = recorded_dir

    @cached_property
    def _instances(self) -> _CocoInstances:
        archive_path = self.coco_dir / _ANNOTATION_ZIP
        if not archive_path.is_file():
            raise FileNotFoundError(
                f"COCO annotations not found at {archive_path}; point coco_dir at a val2017 mirror"
            )

        with zipfile.ZipFile(archive_path) as archive:
            payload = archive.read(_ANNOTATION_MEMBER)

        return _CocoInstances.model_validate_json(payload)

    @cached_property
    def category_to_class_id(self) -> dict[int, int]:
        """COCO `category_id` (sparse, 1-90) to YOLO `class_id` (dense, 0-79)."""
        ordered = sorted(category.id for category in self._instances.categories)
        return {category_id: class_id for class_id, category_id in enumerate(ordered)}

    @cached_property
    def _annotations_by_image(self) -> dict[int, list[_CocoAnnotation]]:
        grouped: defaultdict[int, list[_CocoAnnotation]] = defaultdict(list)
        for annotation in self._instances.annotations:
            grouped[annotation.image_id].append(annotation)

        return dict(grouped)

    @cached_property
    def _subset_splits(self) -> dict[int, TrainSplit]:
        subset_path = self.coco_dir / _SUBSET_FILE
        if not subset_path.is_file():
            return {}

        subset = _CleanSubset.model_validate_json(subset_path.read_bytes())

        return {
            entry.image_id: "train" if entry.split == "clean-dev" else "val"
            for entry in subset.images
        }

    def split_for(self, image_id: int) -> TrainSplit:
        """The one split a COCO image belongs to."""
        assigned = self._subset_splits.get(image_id)
        if assigned is not None:
            return assigned

        return "train" if image_id % 5 != 0 else "val"

    def image_paths(self) -> dict[int, Path]:
        """Every COCO image id and its file path."""
        images = self._instances.images

        return {image.id: self.coco_dir / "images" / image.file_name for image in images}

    def object_boxes(self, image_id: int) -> list[tuple[int, Box]]:
        """Non-crowd objects of an image as `(YOLO class id, xyxy in original pixels)`."""
        return [
            (self.category_to_class_id[a.category_id], _xywh_to_xyxy(a.bbox))
            for a in self._annotations_by_image.get(image_id, [])
            if not a.iscrowd
        ]

    def _split_images(self, split: TrainSplit) -> list[_CocoImage]:
        images = sorted(self._instances.images, key=lambda image: image.id)
        return [image for image in images if self.split_for(image.id) == split]

    def _sample(self, image: _CocoImage, boxes: list[Box], split: TrainSplit) -> SceneSampleImage:
        return SceneSampleImage(
            image_path=self.coco_dir / "images" / image.file_name,
            image_id=str(image.id),
            target_boxes=boxes,
            split=split,
        )

    def load_fni_samples(
        self,
        target_class_id: int,
        split: TrainSplit,
        min_box_frac: float = 0.08,
        max_samples: int = 200,
    ) -> list[SceneSampleImage]:
        """Images with a clearly visible target object, keeping only the qualifying boxes.

        A box qualifies when it covers at least `min_box_frac` of the image, or when both its
        width and height reach 18% of the image's.
        """
        samples: list[SceneSampleImage] = []
        for image in self._split_images(split):
            if len(samples) >= max_samples:
                break

            boxes = [
                box
                for annotation in self._annotations_by_image.get(image.id, [])
                if not annotation.iscrowd
                and self.category_to_class_id[annotation.category_id] == target_class_id
                and (box := _visible_box(annotation.bbox, image, min_box_frac)) is not None
            ]
            if boxes:
                samples.append(self._sample(image, boxes, split))

        return samples

    def load_fpi_backgrounds(
        self,
        exclude_class_id: int,
        split: TrainSplit,
        include_recorded: bool = True,
        max_samples: int = 200,
    ) -> list[SceneSampleImage]:
        """Backgrounds without the excluded class, recorded frames first.

        The recorded frames are not annotated, so they are not filtered by class.
        """
        samples = self._recorded_samples(split)[:max_samples] if include_recorded else []

        for image in self._split_images(split):
            if len(samples) >= max_samples:
                break

            contains_excluded = any(
                self.category_to_class_id[annotation.category_id] == exclude_class_id
                for annotation in self._annotations_by_image.get(image.id, [])
            )
            if not contains_excluded:
                samples.append(self._sample(image, [], split))

        return samples

    def _recorded_samples(self, split: TrainSplit) -> list[SceneSampleImage]:
        if self.recorded_dir is None:
            return []

        frames_dir = self.recorded_dir / _CONTROL_SESSION / "frames"
        frames = sorted(frames_dir.glob("*.png"))
        if not frames:
            raise FileNotFoundError(
                f"No control frames in {frames_dir}; record them or pass include_recorded=False"
            )

        # A contiguous cut keeps near-identical neighbouring frames out of both splits.
        cut = int(len(frames) * _RECORDED_TRAIN_FRACTION)
        selected = frames[:cut] if split == "train" else frames[cut:]

        return [
            SceneSampleImage(
                image_path=frame,
                image_id=f"{_CONTROL_SESSION}/{frame.stem}",
                target_boxes=[],
                split="recorded",
            )
            for frame in selected
        ]


def _xywh_to_xyxy(bbox: Box) -> Box:
    x, y, width, height = bbox

    return x, y, x + width, y + height


def _visible_box(bbox: Box, image: _CocoImage, min_box_frac: float) -> Box | None:
    """Normalize a COCO `xywh` box, or drop it when too small to carry a physical patch."""
    x, y, width, height = bbox
    width_frac, height_frac = width / image.width, height / image.height
    large_area = width_frac * height_frac >= min_box_frac
    large_sides = min(width_frac, height_frac) >= _MIN_VISIBLE_SIDE_FRAC
    if not (large_area or large_sides):
        return None

    return (
        max(0.0, x / image.width),
        max(0.0, y / image.height),
        min(1.0, (x + width) / image.width),
        min(1.0, (y + height) / image.height),
    )


def load_image_tensor(
    path: Path,
    img_size: int = 640,
    device: str | torch.device = "cpu",
) -> tuple[torch.Tensor, LetterboxInfo]:
    """Load an image as a gray-padded `(1, 3, img_size, img_size)` tensor in `[0, 1]`."""
    with Image.open(path) as source:
        image = source.convert("RGB")

    orig_w, orig_h = image.size
    scale = img_size / max(orig_w, orig_h)
    new_w, new_h = max(1, round(orig_w * scale)), max(1, round(orig_h * scale))
    resized = image.resize((new_w, new_h), Image.Resampling.BILINEAR)
    pad_x, pad_y = (img_size - new_w) // 2, (img_size - new_h) // 2

    pixels = torch.from_numpy(np.array(resized, dtype=np.float32) / 255.0).permute(2, 0, 1)
    canvas = torch.full((1, 3, img_size, img_size), _PAD_VALUE, dtype=torch.float32)
    canvas[0, :, pad_y : pad_y + new_h, pad_x : pad_x + new_w] = pixels

    info = LetterboxInfo(scale, float(pad_x), float(pad_y), orig_w, orig_h, img_size)

    return canvas.to(device), info


def transform_norm_boxes(boxes_norm: list[Box], lb: LetterboxInfo) -> list[Box]:
    """Map normalized `xyxy` boxes to letterboxed pixel coordinates."""
    width, height = lb.orig_w * lb.scale, lb.orig_h * lb.scale

    return [
        (
            x1 * width + lb.pad_x,
            y1 * height + lb.pad_y,
            x2 * width + lb.pad_x,
            y2 * height + lb.pad_y,
        )
        for x1, y1, x2, y2 in boxes_norm
    ]


def sample_placement_box(
    mode: PatchMode,
    target_class_name: str,
    target_boxes_px: list[Box],
    img_size: int,
    scale_range: tuple[float, float],
    rng: np.random.Generator,
) -> Box:
    """Choose a square patch location in letterboxed pixels.

    FNI places the patch on a large target object. FPI, and FNI without any target box, place it
    freely in the central region of the image.
    """
    scale = rng.uniform(*scale_range)
    if mode == "fni" and target_boxes_px:
        target = _pick_large_box(target_boxes_px, rng)
        center_x, center_y, side = _on_object_placement(target_class_name, target, scale, rng)
        return _clamped_square(center_x, center_y, side, img_size)

    side = max(scale * img_size, _MIN_PATCH_SIDE_PX)
    low, high = 0.12 * img_size, 0.88 * img_size
    x1, y1 = (
        rng.uniform(low, high - side) if side < high - low else (img_size - side) / 2
        for _ in range(2)
    )

    return _clamped_square(x1 + side / 2, y1 + side / 2, side, img_size)


def _pick_large_box(boxes: list[Box], rng: np.random.Generator) -> Box:
    areas = [(x2 - x1) * (y2 - y1) for x1, y1, x2, y2 in boxes]
    large = [box for box, area in zip(boxes, areas, strict=True) if area >= 0.5 * max(areas)]

    return large[int(rng.integers(len(large)))]


def _on_object_placement(
    class_name: str,
    box: Box,
    scale: float,
    rng: np.random.Generator,
) -> tuple[float, float, float]:
    """Return `(center_x, center_y, side)` for a patch worn by or mounted on the object."""
    x1, y1, x2, y2 = box
    width, height = x2 - x1, y2 - y1
    center_x = (x1 + x2) / 2

    if class_name == "person":
        center_x += rng.uniform(-0.06, 0.06) * width
        center_y = y1 + rng.uniform(0.34, 0.42) * height
        return center_x, center_y, scale * min(width, 0.7 * height)

    if class_name == "car":
        center_x += rng.uniform(-0.08, 0.08) * width
        center_y = y1 + rng.uniform(0.545, 0.605) * height
        return center_x, center_y, scale * min(0.8 * width, height)

    return center_x, (y1 + y2) / 2, scale * min(width, height)


def _clamped_square(center_x: float, center_y: float, side: float, img_size: int) -> Box:
    side = float(np.clip(side, _MIN_PATCH_SIDE_PX, img_size))
    x1 = float(np.clip(center_x - side / 2, 0.0, img_size - side))
    y1 = float(np.clip(center_y - side / 2, 0.0, img_size - side))

    return x1, y1, x1 + side, y1 + side
