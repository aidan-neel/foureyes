"""Read-only index of frozen photoreal patches and the split photos they were scored on."""

from __future__ import annotations

import io
import json
import logging
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Literal

from PIL import Image
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from yolo_patch_forge.photoreal.coco_photos import FniPhotoRecord, FpiPhotoRecord
from yolo_patch_forge.photoreal.config import PhotorealBenchConfig
from yolo_patch_forge.photoreal.frozen import sha256_file
from yolo_patch_forge.web.catalog import NotFoundError, confined_file
from yolo_patch_forge.web.schemas import (
    BenchmarkSummary,
    FrozenPatch,
    GalleryPhoto,
    Objective,
)

logger = logging.getLogger(__name__)

PHOTOREAL_DIR = "photoreal"
STOCK_DIR = "stock_people"
GALLERY_SPLITS: tuple[tuple[Objective, Literal["test", "val"]], ...] = (
    ("fni", "test"),
    ("fni", "val"),
    ("fpi", "test"),
    ("fpi", "val"),
)
_STOCK_SUFFIXES = frozenset({".jpg", ".jpeg", ".png"})
_THUMB_PX = 224


class _GallerySplits(BaseModel):
    """The split lists the tester shows; other manifest fields are ignored."""

    model_config = ConfigDict(extra="ignore")

    fni_val: list[FniPhotoRecord]
    fni_test: list[FniPhotoRecord]
    fpi_val: list[FpiPhotoRecord]
    fpi_test: list[FpiPhotoRecord]


class _FrozenFile(BaseModel):
    """The frozen.json fields the tester reads; fields newer trainers add are ignored."""

    model_config = ConfigDict(extra="ignore")

    objective: Objective
    patch_path: str
    patch_sha256: str = ""
    physical_side_cm: float
    config: dict[str, object] = Field(default_factory=dict)
    val_metrics: dict[str, object] | None = None
    frozen_at: str = ""
    test_benchmark_path: str | None = None


@dataclass(frozen=True)
class FrozenPatchFiles:
    entry: FrozenPatch
    patch_path: Path
    bench: PhotorealBenchConfig
    notes: tuple[str, ...] = ()


def _known_fields(model: type[BaseModel], data: dict[str, object]) -> tuple[dict, list[str]]:
    """Keep only the keys `model` declares, recursing into nested models; report the rest."""
    kept: dict[str, object] = {}
    dropped: list[str] = []
    for name, value in data.items():
        field = model.model_fields.get(name)
        if field is None:
            dropped.append(name)
            continue
        nested = field.annotation
        if isinstance(nested, type) and issubclass(nested, BaseModel) and isinstance(value, dict):
            value, inner = _known_fields(nested, value)
            dropped.extend(f"{name}.{key}" for key in inner)
        kept[name] = value

    return kept, dropped


def bench_config(
    objective: Objective, raw: dict[str, object], run: str
) -> tuple[PhotorealBenchConfig, tuple[str, ...]]:
    """The run's bench config with options this build doesn't know dropped and noted."""
    known, dropped = _known_fields(PhotorealBenchConfig, raw)
    try:
        bench = PhotorealBenchConfig.model_validate({**known, "objective": objective})
    except ValidationError as error:
        logger.warning("Using default bench config for %s: %s", run, error)
        note = f"{run} records a bench config this server can't read, so it rendered with defaults."
        return PhotorealBenchConfig(objective=objective), (note,)

    if not dropped:
        return bench, ()
    shown = ", ".join(dropped[:4]) + (" …" if len(dropped) > 4 else "")
    note = (
        f"{run} was trained with compositor options this server doesn't support yet ({shown}); "
        "it rendered with this server's compositor, so scores can differ from the benchmark."
    )

    return bench, (note,)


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


def _artifact_url(relpath: str) -> str:
    return f"/api/artifacts/{PHOTOREAL_DIR}/{relpath}"


def _summary(report: object, json_url: str | None) -> BenchmarkSummary:
    return BenchmarkSummary.model_validate(report).model_copy(update={"json_url": json_url})


def _repo_relative(root: Path, recorded: str) -> Path | None:
    """Map a `runs/photoreal/...` path from frozen.json to a file inside `root`."""
    parts = Path(recorded).parts
    if PHOTOREAL_DIR not in parts:
        return None

    relpath = Path(*parts[parts.index(PHOTOREAL_DIR) + 1 :])
    try:
        return confined_file(root, str(relpath))
    except (NotFoundError, ValueError):
        return None


def _load_frozen(root: Path, run_dir: Path) -> FrozenPatchFiles | None:
    try:
        frozen = _FrozenFile.model_validate_json((run_dir / "frozen.json").read_bytes())
    except (OSError, ValidationError) as error:
        logger.warning("Skipping %s: unreadable frozen.json (%s)", run_dir.name, error)
        return None

    patch_path = _repo_relative(root, frozen.patch_path)
    if patch_path is None:
        logger.warning("Skipping %s: patch %s is missing", run_dir.name, frozen.patch_path)
        return None

    bench, notes = bench_config(frozen.objective, frozen.config, run_dir.name)
    val = _optional_summary(frozen.val_metrics, None, run_dir.name, "val metrics")
    test = None
    test_path = _repo_relative(root, frozen.test_benchmark_path or "")
    if test_path is not None:
        try:
            report = json.loads(test_path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as error:
            logger.warning("Ignoring %s test benchmark: %s", run_dir.name, error)
        else:
            url = _artifact_url(str(test_path.relative_to(root)))
            test = _optional_summary(report, url, run_dir.name, "test benchmark")

    entry = FrozenPatch(
        id=run_dir.name,
        objective=frozen.objective,
        physical_side_cm=frozen.physical_side_cm,
        frozen_at=frozen.frozen_at,
        sha256=frozen.patch_sha256,
        sha256_matches=sha256_file(patch_path) == frozen.patch_sha256,
        image_url=_artifact_url(str(patch_path.relative_to(root))),
        test=test,
        val=val,
    )

    return FrozenPatchFiles(entry=entry, patch_path=patch_path, bench=bench, notes=notes)


def _optional_summary(
    report: object, json_url: str | None, run: str, what: str
) -> BenchmarkSummary | None:
    if report is None:
        return None
    try:
        return _summary(report, json_url)
    except ValidationError as error:
        logger.warning("Ignoring %s %s: %s", run, what, error)
        return None


class PhotorealCatalog:
    """Frozen patches under `runs/photoreal/*/frozen.json` and the gallery photos."""

    def __init__(self, runs_dir: Path, coco_dir: Path) -> None:
        self.root = runs_dir / PHOTOREAL_DIR
        self.coco_dir = coco_dir

    def patches(self) -> list[FrozenPatchFiles]:
        runs = sorted(path.parent for path in self.root.glob("*/frozen.json"))
        loaded = (_load_frozen(self.root, run_dir) for run_dir in runs)

        return [item for item in loaded if item is not None]

    def patch(self, patch_id: str) -> FrozenPatchFiles:
        for item in self.patches():
            if item.entry.id == patch_id:
                return item

        raise NotFoundError(f"no frozen photoreal patch {patch_id!r}; pick one from the list")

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


@lru_cache(maxsize=512)
def thumbnail_jpeg(path: Path, mtime_ns: int) -> bytes:
    """A small JPEG preview; `mtime_ns` keys the cache so an edited file is re-read."""
    with Image.open(path) as source:
        image = source.convert("RGB")
    image.thumbnail((_THUMB_PX, _THUMB_PX), Image.Resampling.LANCZOS)
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=85)

    return buffer.getvalue()
