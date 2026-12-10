"""Read-only index of the split photos photoreal patches are scored on."""

from __future__ import annotations

import io
import logging
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Literal

from PIL import Image
from pydantic import BaseModel, ConfigDict, ValidationError

from yolo_patch_forge.photoreal.coco_photos import FniPhotoRecord, FpiPhotoRecord
from yolo_patch_forge.web.catalog import NotFoundError, confined_file
from yolo_patch_forge.web.patch_metadata import PHOTOREAL_DIR
from yolo_patch_forge.web.schemas import GalleryPhoto, Objective

logger = logging.getLogger(__name__)

STOCK_DIR = "stock_people"
GALLERY_SPLITS: tuple[tuple[Objective, Literal["test", "val"]], ...] = (
    ("fni", "test"),
    ("fni", "val"),
    ("fpi", "test"),
    ("fpi", "val"),
)
_STOCK_SUFFIXES = frozenset({".jpg", ".jpeg", ".png"})
PHOTO_THUMB_PX = 224


class _GallerySplits(BaseModel):
    """The split lists the tester shows; other manifest fields are ignored."""

    model_config = ConfigDict(extra="ignore")

    fni_val: list[FniPhotoRecord]
    fni_test: list[FniPhotoRecord]
    fpi_val: list[FpiPhotoRecord]
    fpi_test: list[FpiPhotoRecord]


@dataclass(frozen=True)
class CocoPhoto:
    """One split photo plus its position, which picks the drape the benchmark used."""

    entry: GalleryPhoto
    record: FniPhotoRecord | FpiPhotoRecord
    index: int


@dataclass(frozen=True)
class StockPhoto:
    entry: GalleryPhoto
    path: Path


class PhotorealCatalog:
    """The COCO split photos and stock people photos the tester can render on."""

    def __init__(self, runs_dir: Path, coco_dir: Path) -> None:
        self.root = runs_dir / PHOTOREAL_DIR
        self.coco_dir = coco_dir

    def _splits(self) -> _GallerySplits | None:
        path = self.root / "splits.json"
        if not path.is_file():
            return None

        try:
            return _GallerySplits.model_validate_json(path.read_bytes())
        except ValidationError as error:
            logger.warning("Ignoring splits.json: %d validation errors", error.error_count())
            return None

    def coco_photos(self) -> list[CocoPhoto]:
        splits = self._splits()
        if splits is None:
            return []

        photos: list[CocoPhoto] = []
        for objective, split in GALLERY_SPLITS:
            records: list[FniPhotoRecord] | list[FpiPhotoRecord] = getattr(
                splits, f"{objective}_{split}"
            )
            for index, record in enumerate(records):
                photo_id = f"coco-{objective}-{record.image_id}"
                entry = GalleryPhoto(
                    id=photo_id,
                    source="coco",
                    objective=objective,
                    split=split,
                    label=f"COCO {record.image_id}",
                    width=record.width,
                    height=record.height,
                    thumb_url=f"/api/photoreal/photos/{photo_id}/thumb",
                )
                photos.append(CocoPhoto(entry=entry, record=record, index=index))

        return photos

    def stock_photos(self) -> list[StockPhoto]:
        folder = self.root / STOCK_DIR
        if not folder.is_dir():
            return []

        photos: list[StockPhoto] = []
        for path in sorted(folder.iterdir()):
            if not path.is_file() or path.suffix.lower() not in _STOCK_SUFFIXES:
                continue
            with Image.open(path) as image:
                width, height = image.size
            photo_id = f"stock-{path.stem}"
            entry = GalleryPhoto(
                id=photo_id,
                source="stock",
                objective="fni",
                split="stock",
                label=path.stem.replace("_", " "),
                width=width,
                height=height,
                thumb_url=f"/api/photoreal/photos/{photo_id}/thumb",
            )
            photos.append(StockPhoto(entry=entry, path=path))

        return photos

    def photo(self, photo_id: str) -> CocoPhoto | StockPhoto:
        for photo in (*self.coco_photos(), *self.stock_photos()):
            if photo.entry.id == photo_id:
                return photo

        raise NotFoundError(f"no gallery photo {photo_id!r}; pick one from the gallery")

    def photo_file(self, photo: CocoPhoto | StockPhoto) -> Path:
        if isinstance(photo, StockPhoto):
            return photo.path

        return confined_file(self.coco_dir / "images", photo.record.file_name)


@lru_cache(maxsize=1024)
def thumbnail_jpeg(path: Path, mtime_ns: int, side_px: int = PHOTO_THUMB_PX) -> bytes:
    """A small JPEG preview; `mtime_ns` keys the cache so an edited file is re-read."""
    with Image.open(path) as source:
        image = source.convert("RGB")
    image.thumbnail((side_px, side_px), Image.Resampling.LANCZOS)
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=85)

    return buffer.getvalue()
