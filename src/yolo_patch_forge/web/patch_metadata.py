"""Tolerant readers for the metadata trainers write next to each patch.

Trainers keep adding fields, so a file this build can't fully read never hides its patch: the
reader keeps what it understands, logs the rest, and the gallery says "metrics unavailable".
"""

from __future__ import annotations

import json
import logging
import math
from dataclasses import dataclass
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from yolo_patch_forge.photoreal.config import PhotorealBenchConfig
from yolo_patch_forge.photoreal.frozen import sha256_file
from yolo_patch_forge.web.catalog import NotFoundError, confined_file
from yolo_patch_forge.web.schemas import BenchmarkSummary, FrozenPatch, Objective

logger = logging.getLogger(__name__)

PHOTOREAL_DIR = "photoreal"
_OTHER_OBJECTIVE_PREFIX: dict[Objective, str] = {"fni": "composite.fpi_", "fpi": "composite.fni_"}


def read_json(path: Path) -> dict[str, object] | None:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None
    except (OSError, ValueError) as error:
        logger.warning("Ignoring unreadable %s: %s", path, error)
        return None

    if not isinstance(data, dict):
        logger.warning("Ignoring %s: expected a JSON object", path)
        return None

    return data


def read_model[M: BaseModel](model: type[M], data: object, source: Path) -> M | None:
    if data is None:
        return None
    try:
        return model.model_validate(data)
    except ValidationError as error:
        logger.warning("Ignoring %s: %d validation errors", source, error.error_count())
        return None


def _numbers(values: dict[object, object]) -> dict[str, float]:
    return {
        str(key): float(value)
        for key, value in values.items()
        if isinstance(value, int | float) and not isinstance(value, bool)
    }


def _side_range(value: object) -> tuple[float, float] | None:
    if not isinstance(value, list | tuple) or len(value) != 2:
        return None
    low, high = value
    if (
        isinstance(low, bool)
        or isinstance(high, bool)
        or not isinstance(low, int | float)
        or not isinstance(high, int | float)
    ):
        return None
    low_cm, high_cm = float(low), float(high)
    if not (math.isfinite(low_cm) and math.isfinite(high_cm)) or not 0.0 < low_cm <= high_cm:
        return None

    return (low_cm, high_cm)


def board_side_cm_range(run_dir: Path) -> tuple[float, float] | None:
    """The board sizes a patch was trained at, when its metadata records them.

    Reads `board_side_cm_range` from frozen.json or train_metrics.json, falling back to the
    composite FNI/FPI range keys saved by PhotorealTrainConfig.
    """
    frozen = read_json(run_dir / "frozen.json") or {}
    metrics = read_json(run_dir / "train_metrics.json") or {}
    raw_config = metrics.get("config")
    sources: list[dict[str, object]] = [frozen, metrics]
    if isinstance(raw_config, dict):
        sources.append(raw_config)
        composite = raw_config.get("composite")
        if isinstance(composite, dict):
            sources.append(composite)
    for source in sources:
        for key in ("board_side_cm_range", "fni_board_side_cm_range", "fpi_size_range_cm"):
            parsed = _side_range(source.get(key))
            if parsed is not None:
                return parsed

    return None


class _HillArm(BaseModel):
    recall_025: float


class _HillArms(BaseModel):
    clean: _HillArm
    patch: _HillArm


class _HillModel(BaseModel):
    conf_drop: float
    conf_drop_beyond_best_control: float
    arms: _HillArms


class _HillSize(BaseModel):
    models: dict[str, _HillModel]


class _HillReport(BaseModel):
    sizes: dict[str, _HillSize]


def _hill_per_model(
    report: dict[str, object], side_cm: float
) -> dict[str, dict[str, float]] | None:
    """Per-model numbers from an FNI hill-ruler report, at the patch's own printed size."""
    try:
        hill = _HillReport.model_validate(report)
    except ValidationError:
        return None
    scored = [size for side, size in hill.sizes.items() if float(side) == side_cm]
    if not scored:
        return None

    per_model: dict[str, dict[str, float]] = {}
    for model, numbers in scored[0].models.items():
        clean, patched = numbers.arms.clean.recall_025, numbers.arms.patch.recall_025
        per_model[model] = {
            "clean_recall": clean,
            "patched_recall": patched,
            "recall_drop": round(clean - patched, 4),
            "mean_conf_drop": numbers.conf_drop,
            "conf_drop_beyond_best_control": numbers.conf_drop_beyond_best_control,
        }

    return per_model


def benchmark_summary(
    report: dict[str, object] | None,
    json_url: str | None,
    default_split: str = "test",
    side_cm: float | None = None,
) -> BenchmarkSummary | None:
    """Per-model numbers from any benchmark JSON layout the photoreal runs have written.

    A hill-ruler report scores several board sizes; `side_cm` picks the one to show.
    """
    if report is None:
        return None
    per_model = report.get("per_model")
    if not isinstance(per_model, dict):
        per_model = _hill_per_model(report, side_cm) if side_cm is not None else None
    if per_model is None:
        return None

    split = report.get("split")
    count = report.get("image_count", report.get("test_images"))

    return BenchmarkSummary(
        split=split if isinstance(split, str) else default_split,
        image_count=count if isinstance(count, int) else 0,
        per_model={
            str(model): _numbers(values)
            for model, values in per_model.items()
            if isinstance(values, dict)
        },
        json_url=json_url,
    )


def _known_fields(
    model: type[BaseModel], data: dict[str, object]
) -> tuple[dict[str, object], list[str]]:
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

    relevant = [key for key in dropped if not key.startswith(_OTHER_OBJECTIVE_PREFIX[objective])]
    if not relevant:
        return bench, ()
    shown = ", ".join(relevant[:4]) + (" …" if len(relevant) > 4 else "")
    note = (
        f"{run} was trained with compositor options this server doesn't support yet ({shown}); "
        "it rendered with this server's compositor, so scores can differ from the benchmark."
    )

    return bench, (note,)


class _FrozenFile(BaseModel):
    """The frozen.json fields the tester reads; fields newer trainers add are ignored."""

    model_config = ConfigDict(extra="ignore")

    objective: Objective
    patch_sha256: str = ""
    physical_side_cm: float
    media: str | None = None
    compositor_mode: str | None = None
    config: dict[str, object] = Field(default_factory=dict)
    val_metrics: dict[str, object] | None = None
    frozen_at: str = ""
    test_benchmark_path: str | None = None


@dataclass(frozen=True)
class FrozenRun:
    entry: FrozenPatch
    bench: PhotorealBenchConfig
    notes: tuple[str, ...]
    mode: str | None = None
    media: str | None = None


def photoreal_artifact_url(relpath: str) -> str:
    return f"/api/artifacts/{PHOTOREAL_DIR}/{relpath}"


def _photoreal_file(root: Path, recorded: str | None) -> Path | None:
    """Map a `runs/photoreal/...` path recorded in frozen.json to a file inside `root`."""
    parts = Path(recorded or "").parts
    if PHOTOREAL_DIR not in parts:
        return None

    relpath = Path(*parts[parts.index(PHOTOREAL_DIR) + 1 :])
    try:
        return confined_file(root, str(relpath))
    except (NotFoundError, ValueError):
        return None


def load_frozen(root: Path, patch_path: Path) -> FrozenRun | None:
    """The frozen record next to `patch_path`, or None when frozen.json can't be read."""
    root, run_dir = root.resolve(), patch_path.parent
    frozen = read_model(_FrozenFile, read_json(run_dir / "frozen.json"), run_dir / "frozen.json")
    if frozen is None:
        return None

    bench, notes = bench_config(frozen.objective, frozen.config, run_dir.name)
    test = None
    test_path = _photoreal_file(root, frozen.test_benchmark_path)
    if test_path is not None:
        url = photoreal_artifact_url(test_path.relative_to(root).as_posix())
        test = benchmark_summary(read_json(test_path), url, side_cm=frozen.physical_side_cm)

    entry = FrozenPatch(
        id=run_dir.name,
        objective=frozen.objective,
        physical_side_cm=frozen.physical_side_cm,
        frozen_at=frozen.frozen_at,
        sha256=frozen.patch_sha256,
        sha256_matches=sha256_file(patch_path) == frozen.patch_sha256,
        image_url=photoreal_artifact_url(patch_path.relative_to(root).as_posix()),
        test=test,
        val=benchmark_summary(frozen.val_metrics, None, default_split="val"),
    )

    return FrozenRun(
        entry=entry,
        bench=bench,
        notes=notes,
        mode=frozen.compositor_mode,
        media=frozen.media,
    )
