"""The patch gallery: every patch on disk the tester can render, behind opaque catalog ids.

Groups, in display order: photoreal runs (frozen first), the fresh Dust II attacks, and earlier
hill-climb and dataset patches. A request names a patch only by id; paths never leave the server.
"""

from __future__ import annotations

import logging
import re
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from yolo_patch_forge.config import COCO_CLASS_IDS
from yolo_patch_forge.photoreal.config import PhotorealBenchConfig
from yolo_patch_forge.web.catalog import NotFoundError, UnsafePathError, confined_file
from yolo_patch_forge.web.patch_metadata import (
    PHOTOREAL_DIR,
    benchmark_summary,
    board_side_cm_range,
    load_frozen,
    photoreal_artifact_url,
    read_json,
    read_model,
)
from yolo_patch_forge.web.schemas import (
    BenchmarkSummary,
    FrozenPatch,
    GalleryGroup,
    GalleryPatch,
    Objective,
    PatchBadge,
    PatchObjective,
    TrainedScore,
)

logger = logging.getLogger(__name__)

FRESH_DIR = "defense_attacks"
HILLCLIMB_DIR = "hillclimb"
PATCH_FILE = "patch_raw.png"
PATCH_THUMB_PX = 160
NOT_OPTIMISED = "Not optimised for this compositor — expect weaker results."
METRICS_UNAVAILABLE = "Metrics unavailable: the benchmark files could not be read."
_FNI_SIDE_CM = 34.0
_FPI_SIDE_CM = 61.0
_POSTER_MODES = frozenset({"poster_handheld", "poster_wall"})
_FNI_LEGACY_MODES = {"v1": "v1", "v4": "v4", "v5": "v5"}
_FPI_LEGACY_MODES = {"v1": "cloth_v1", "v2": "cloth_v2"}
_CACHE_SECONDS = 5.0
_OBJECTIVE_IN_NAME = re.compile(r"(?:^|[_/-])(fni|fpi|misclassify)(?=$|[_/-])")
_ID_UNSAFE = re.compile(r"[^A-Za-z0-9_-]+")
_CLASS_NAMES = {class_id: name for name, class_id in COCO_CLASS_IDS.items()}
_NAMED_OBJECTIVES: dict[str, PatchObjective] = {
    "fni": "fni",
    "fpi": "fpi",
    "misclassify": "misclassify",
}


@dataclass(frozen=True)
class GalleryPatchFiles:
    entry: GalleryPatch
    path: Path
    bench: PhotorealBenchConfig


class _TrainConfig(BaseModel):
    model_config = ConfigDict(extra="ignore")

    objective: Objective | None = None
    target_class_id: int = 0
    physical_side_cm: float | None = None
    media: str | None = None
    composite: dict[str, object] = Field(default_factory=dict)


class _FreshAttack(BaseModel):
    model_config = ConfigDict(extra="ignore")

    objective: Objective
    target: str | None = None
    target_class_id: int = 0
    split: str | None = None


class _DatasetPatch(BaseModel):
    model_config = ConfigDict(extra="ignore")

    patch_id: str
    split: str | None = None
    mode: PatchObjective
    target_class_name: str
    target_class_id: int
    raw_path: str
    eval_asr_primary: float | None = None


def class_name(class_id: int) -> str:
    return _CLASS_NAMES.get(class_id, f"class {class_id}")


def _objective_in_name(name: str) -> PatchObjective | None:
    match = _OBJECTIVE_IN_NAME.search(name)

    return None if match is None else _NAMED_OBJECTIVES[match.group(1)]


def _default_side(objective: Objective) -> float:
    return _FNI_SIDE_CM if objective == "fni" else _FPI_SIDE_CM


def _trained_mode(config: _TrainConfig, objective: str) -> str | None:
    mode = config.composite.get(f"{objective}_mode")

    return mode if isinstance(mode, str) else None


def _trained_media(config: _TrainConfig) -> str | None:
    media = config.media or config.composite.get("media")

    return media if isinstance(media, str) else None


def _with_recorded_medium(
    bench: PhotorealBenchConfig, objective: Objective, media: str | None, mode: str | None
) -> PhotorealBenchConfig:
    """Use the medium and compositor a patch was trained on.

    Records written before paper posters carry neither, so they fall back to the cloth
    compositor instead of this build's poster default.
    """
    if mode in _POSTER_MODES or (mode is None and media == "paper"):
        updates: dict[str, object] = {"media": "paper"}
        if mode in _POSTER_MODES:
            updates[f"{objective}_mode"] = mode
    else:
        legacy = (
            _FNI_LEGACY_MODES.get(mode or "", "v5")
            if objective == "fni"
            else _FPI_LEGACY_MODES.get(mode or "", "cloth_v2")
        )
        updates = {"media": "cloth", f"{objective}_mode": legacy}
    composite = bench.composite.model_copy(update=updates)

    return bench.model_copy(update={"media": composite.media, "composite": composite})


def _caveats(
    group: GalleryGroup, objective: PatchObjective, target: str, target_class_id: int
) -> list[str]:
    caveats = [] if group == "photoreal" else [NOT_OPTIMISED]
    if objective == "misclassify":
        caveats.append(
            "Trained to make a detector mislabel its target. The tester has no misclassify scene, "
            "so it renders on the shirt and scores whether the person is hidden."
        )
    elif objective == "fni" and target_class_id != 0:
        caveats.append(
            f"Trained to hide a {target.replace('_', ' ')}. On the shirt it is scored on hiding "
            "the person."
        )

    return caveats


@dataclass(frozen=True)
class _Found:
    """What one source knows about a patch before it becomes a gallery entry."""

    key: str
    group: GalleryGroup
    badge: PatchBadge
    name: str
    source: str
    path: Path
    objective: PatchObjective
    target_class_id: int
    target_class: str | None = None
    split: str | None = None
    side_cm: float | None = None
    board_range: tuple[float, float] | None = None
    media: str | None = None
    mode: str | None = None
    metrics: BenchmarkSummary | None = None
    metrics_note: str | None = None
    trained_score: TrainedScore | None = None
    frozen: FrozenPatch | None = None
    bench: PhotorealBenchConfig | None = None
    notes: tuple[str, ...] = ()


def _files(found: _Found, patch_id: str) -> GalleryPatchFiles:
    render: Objective = "fpi" if found.objective == "fpi" else "fni"
    target = found.target_class or class_name(found.target_class_id)
    scored_class_id = found.target_class_id if render == "fpi" else 0
    bench = (found.bench or PhotorealBenchConfig(objective=render)).model_copy(
        update={"objective": render, "target_class_id": scored_class_id}
    )
    bench = _with_recorded_medium(bench, render, found.media, found.mode)
    mode = str(bench.composite.fni_mode if render == "fni" else bench.composite.fpi_mode)
    caveats = _caveats(found.group, found.objective, target, found.target_class_id)
    entry = GalleryPatch(
        id=patch_id,
        group=found.group,
        badge=found.badge,
        name=found.name,
        source=found.source,
        objective=found.objective,
        render_objective=render,
        target_class=target,
        target_class_id=found.target_class_id,
        split=found.split,
        physical_side_cm=found.side_cm or _default_side(render),
        board_side_cm_range=found.board_range,
        media=bench.composite.media,
        render_mode=mode,
        metrics=found.metrics,
        metrics_note=found.metrics_note,
        trained_score=found.trained_score,
        frozen=found.frozen,
        caveats=[*caveats, *found.notes],
        thumb_url=f"/api/photoreal/patches/{patch_id}/thumb",
        image_url=f"/api/photoreal/patches/{patch_id}/image",
    )

    return GalleryPatchFiles(entry=entry, path=found.path, bench=bench)


def _patch_files(root: Path, pattern: str) -> Iterator[Path]:
    """Patch PNGs under `root` that resolve inside it; a symlink out of `root` is skipped."""
    if not root.is_dir():
        return
    for path in sorted(root.glob(pattern)):
        try:
            yield confined_file(root, path.relative_to(root).as_posix(), frozenset({".png"}))
        except (NotFoundError, UnsafePathError) as error:
            logger.warning("Skipping patch %s: %s", path, error)


def _train_config(run_dir: Path) -> _TrainConfig:
    path = run_dir / "train_metrics.json"
    config = (read_json(path) or {}).get("config")

    return read_model(_TrainConfig, config, path) or _TrainConfig()


def _photoreal(runs_dir: Path) -> Iterator[_Found]:
    root = runs_dir / PHOTOREAL_DIR
    for path in _patch_files(root, f"**/{PATCH_FILE}"):
        run = path.parent.relative_to(root).as_posix()
        source = f"runs/{PHOTOREAL_DIR}/{run}"
        frozen = load_frozen(root, path) if (path.parent / "frozen.json").is_file() else None
        if frozen is not None:
            metrics = frozen.entry.test or frozen.entry.val
            yield _Found(
                key=f"photoreal-{run}",
                group="photoreal",
                name=run,
                path=path,
                badge="frozen",
                source=source,
                objective=frozen.entry.objective,
                target_class_id=frozen.bench.target_class_id,
                side_cm=frozen.entry.physical_side_cm,
                board_range=board_side_cm_range(path.parent),
                media=frozen.media,
                mode=frozen.mode,
                metrics=metrics,
                metrics_note=None if metrics else METRICS_UNAVAILABLE,
                frozen=frozen.entry,
                bench=frozen.bench,
                notes=frozen.notes,
            )
            continue

        objective = _objective_in_name(run) or "fni"
        config = _train_config(path.parent)
        report_path = path.parent / f"benchmark_{objective}.json"
        url = photoreal_artifact_url(f"{run}/{report_path.name}")
        metrics = benchmark_summary(read_json(report_path), url)
        yield _Found(
            key=f"photoreal-{run}",
            group="photoreal",
            name=run,
            path=path,
            badge="earlier_iteration",
            source=source,
            objective=objective,
            target_class_id=config.target_class_id,
            side_cm=config.physical_side_cm,
            board_range=board_side_cm_range(path.parent),
            media=_trained_media(config),
            mode=_trained_mode(config, objective),
            metrics=metrics,
            metrics_note=None if metrics else METRICS_UNAVAILABLE,
        )


def _fresh(runs_dir: Path) -> Iterator[_Found]:
    for path in _patch_files(runs_dir / FRESH_DIR, f"*/{PATCH_FILE}"):
        run = path.parent.name
        meta_path = path.parent / "fresh_attack.json"
        meta = read_model(_FreshAttack, read_json(meta_path), meta_path)
        config = _train_config(path.parent)
        objective = meta.objective if meta else _objective_in_name(run) or "fni"
        yield _Found(
            key=f"fresh-{run}",
            group="fresh",
            badge="fresh",
            name=run,
            source=f"runs/{FRESH_DIR}/{run}",
            path=path,
            objective=objective,
            target_class_id=meta.target_class_id if meta else config.target_class_id,
            target_class=meta.target if meta else None,
            split=meta.split if meta else None,
            side_cm=config.physical_side_cm,
            board_range=board_side_cm_range(path.parent),
            media=_trained_media(config),
            mode=_trained_mode(config, objective),
        )


def _hillclimb(runs_dir: Path) -> Iterator[_Found]:
    root = runs_dir / HILLCLIMB_DIR
    for path in _patch_files(root, f"**/{PATCH_FILE}"):
        name = path.parent.relative_to(root).as_posix()
        config = _train_config(path.parent)
        objective = config.objective or _objective_in_name(name) or "fni"
        yield _Found(
            key=f"hillclimb-{name.replace('/', '--')}",
            group="earlier",
            badge="earlier",
            name=name,
            source=f"runs/{HILLCLIMB_DIR}/{name}",
            path=path,
            objective=objective,
            target_class_id=config.target_class_id,
            side_cm=config.physical_side_cm,
            board_range=board_side_cm_range(path.parent),
            media=_trained_media(config),
            mode=_trained_mode(config, objective),
        )


def _dataset_rows(dataset_dir: Path) -> dict[str, _DatasetPatch]:
    path = dataset_dir / "patches.jsonl"
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError:
        return {}

    rows: dict[str, _DatasetPatch] = {}
    for line in filter(None, map(str.strip, lines)):
        try:
            row = _DatasetPatch.model_validate_json(line)
        except ValidationError as error:
            logger.warning("Ignoring a %s row: %d errors", path, error.error_count())
            continue
        rows[Path(row.raw_path).stem] = row

    return rows


def _dataset(dataset_dir: Path) -> Iterator[_Found]:
    rows = _dataset_rows(dataset_dir)
    for path in _patch_files(dataset_dir / "patches" / "raw", "*.png"):
        row = rows.get(path.stem)
        score = row.eval_asr_primary if row else None
        trained = (
            None if score is None else TrainedScore(label="3D-world attack success", value=score)
        )
        yield _Found(
            key=f"v1-{path.stem}",
            group="earlier",
            badge="earlier",
            name=path.stem,
            source=f"{dataset_dir.name}/patches/raw/{path.name}",
            path=path,
            objective=row.mode if row else _objective_in_name(path.stem) or "fni",
            target_class_id=row.target_class_id if row else 0,
            target_class=row.target_class_name if row else None,
            split=row.split if row else None,
            trained_score=trained,
        )


def _patch_id(key: str, taken: set[str]) -> str:
    base = _ID_UNSAFE.sub("_", key)[:120]
    patch_id, suffix = base, 2
    while patch_id in taken:
        patch_id, suffix = f"{base}-{suffix}", suffix + 1
    taken.add(patch_id)

    return patch_id


class PatchGallery:
    """Every renderable patch, rebuilt from disk at most every few seconds."""

    def __init__(
        self,
        runs_dir: Path,
        dataset_dir: Path,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.runs_dir = runs_dir.resolve()
        self.dataset_dir = dataset_dir.resolve()
        self._clock = clock
        self._cached: tuple[float, list[GalleryPatchFiles]] | None = None

    def _build(self) -> list[GalleryPatchFiles]:
        photoreal = sorted(
            _photoreal(self.runs_dir),
            key=lambda found: (found.frozen.frozen_at if found.frozen else "", found.name),
            reverse=True,
        )
        photoreal.sort(key=lambda found: (found.badge != "frozen", found.objective))
        found = [
            *photoreal,
            *_fresh(self.runs_dir),
            *_hillclimb(self.runs_dir),
            *_dataset(self.dataset_dir),
        ]
        taken: set[str] = set()

        return [_files(item, _patch_id(item.key, taken)) for item in found]

    def patches(self) -> list[GalleryPatchFiles]:
        now = self._clock()
        if self._cached is None or now - self._cached[0] > _CACHE_SECONDS:
            self._cached = (now, self._build())

        return self._cached[1]

    def patch(self, patch_id: str) -> GalleryPatchFiles:
        for item in self.patches():
            if item.entry.id == patch_id:
                return item

        raise NotFoundError(f"no patch {patch_id!r} in the gallery; pick one from the list")
