"""Read-only views over `runs/` and the dataset folder, with confined file lookup."""

from __future__ import annotations

import csv
import logging
import os
import re
from collections.abc import Iterator
from pathlib import Path
from typing import Literal, NamedTuple
from urllib.parse import quote

from pydantic import BaseModel, ValidationError

from yolo_patch_forge.cli import SuiteSummary
from yolo_patch_forge.config import CameraCalibrationProfile, PatchMode, TrainConfig
from yolo_patch_forge.dataset_gen.schema import (
    SPLITS,
    DatasetManifest,
    DatasetSplit,
    RenderedSampleRecord,
    SceneLabel,
)
from yolo_patch_forge.eval.bench3d import PatchBenchReport
from yolo_patch_forge.web.fpi import bench_index
from yolo_patch_forge.web.schemas import (
    BenchmarkSuiteItem,
    DatasetItem,
    DatasetPageResponse,
    FpiBenchItem,
    HillclimbRow,
    PatchItem,
)

logger = logging.getLogger(__name__)

ARTIFACT_SUFFIXES = frozenset({".png", ".pdf", ".json", ".md", ".tsv"})
DATASET_SUFFIXES = frozenset({".png", ".json", ".jsonl", ".md"})
MAX_PAGE_SIZE = 60

_SUITE_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]*")
_SUITE_LABELS = {
    "suite_v4_dust2_fni": "v4 Dust II (CS2 T-Shirt FNI)",
    "suite_v3_epson_matte": "v3 Epson Matte (Physical 3D)",
    "suite_v2_hero": "v2 Hero (Ensemble + Pyramid)",
    "suite_final": "v1 Baseline",
}
_CHARTS = {
    "overview": "2d_vs_3d_comparison.png",
    "pareto": "pareto_frontier.png",
    "dumbbell": "condition_dumbbell.png",
    "hillclimb": "hillclimb_progress.png",
    "gallery": "patch_gallery.png",
}


class UnsafePathError(ValueError):
    """A requested path tries to leave the folder it is served from."""


class NotFoundError(LookupError):
    """The requested patch or file does not exist."""


class PatchFiles(NamedTuple):
    """A catalog entry plus what the server needs to serve or render it."""

    item: PatchItem
    raw_path: Path
    print_path: Path | None
    train_config: TrainConfig
    calibration: CameraCalibrationProfile | None


class DatasetQuery(BaseModel):
    split: DatasetSplit | Literal["all"] = "all"
    label: SceneLabel | Literal["all"] = "all"
    mode: PatchMode | Literal["all"] = "all"
    target_class: str = "all"
    page: int = 1
    page_size: int = 24


def confined_file(root: Path, relpath: str, suffixes: frozenset[str] | None = None) -> Path:
    """Resolve `relpath` under `root`, refusing escapes and file types outside `suffixes`."""
    requested = Path(relpath)
    if "\0" in relpath or requested.is_absolute() or ".." in requested.parts:
        raise UnsafePathError(f"path {relpath!r} must be relative and must not contain '..'")

    resolved = (root / requested).resolve()
    if not resolved.is_relative_to(root.resolve()):
        raise UnsafePathError(f"path {relpath!r} resolves outside the served folder")

    allowed = suffixes is None or resolved.suffix.lower() in suffixes
    # os.path.isfile answers False for over-long names, where Path.is_file raises.
    if not allowed or not os.path.isfile(resolved):
        raise NotFoundError(f"no served file at {relpath!r}")

    return resolved


def artifact_file(runs_dir: Path, suite: str, relpath: str) -> Path:
    if not _SUITE_NAME.fullmatch(suite):
        raise UnsafePathError(f"suite name {suite!r} may hold only letters, digits, '_' and '-'")

    suite_dir = runs_dir / suite
    if not suite_dir.resolve().is_relative_to(runs_dir.resolve()):
        raise UnsafePathError(f"suite {suite!r} resolves outside the runs folder")

    return confined_file(suite_dir, relpath, ARTIFACT_SUFFIXES)


def _artifact_url(suite: str, relpath: str) -> str:
    return f"/api/artifacts/{suite}/{quote(relpath)}"


def _load_summary(runs_dir: Path, suite: str) -> SuiteSummary | None:
    path = runs_dir / suite / "proof_pack" / "suite_summary.json"
    if not path.is_file():
        return None

    try:
        return SuiteSummary.model_validate_json(path.read_bytes())
    except ValidationError as error:
        logger.warning("Skipping %s: invalid suite summary (%d errors)", suite, error.error_count())
        return None


def _suites(runs_dir: Path) -> Iterator[tuple[str, SuiteSummary]]:
    """Every readable suite, the labeled ones first in their preferred order."""
    if not runs_dir.is_dir():
        return

    preferred = list(_SUITE_LABELS)
    names = sorted(
        (path.name for path in runs_dir.iterdir() if _SUITE_NAME.fullmatch(path.name)),
        key=lambda name: (preferred.index(name) if name in preferred else len(preferred), name),
    )
    for name in names:
        summary = _load_summary(runs_dir, name)
        if summary is not None:
            yield name, summary


def _first_file(*candidates: Path) -> Path | None:
    return next((path for path in candidates if path.is_file()), None)


def _proof_images(runs_dir: Path, suite: str, preset: str) -> dict[str, object]:
    """Links to the proof-pack renders, which the benchmark draws from the 3D patch only."""
    proof = runs_dir / suite / "proof_pack"
    side_by_side = sorted(path.name for path in proof.glob(f"{preset}_side_by_side_*.png"))

    def link(name: str) -> str | None:
        return _artifact_url(suite, f"proof_pack/{name}") if (proof / name).is_file() else None

    return {
        "side_by_side_urls": [_artifact_url(suite, f"proof_pack/{name}") for name in side_by_side],
        "grid_url": link(f"{preset}_3d_grid.png"),
        "full_world_grid_url": link(f"{preset}_full_world_grid.png"),
    }


def _patch_files(
    runs_dir: Path,
    suite: str,
    preset: str,
    report: PatchBenchReport,
    calibration: CameraCalibrationProfile | None,
    benches: dict[Path, list[FpiBenchItem]],
) -> PatchFiles | None:
    name = report.patch_name
    try:
        patch_dir = f"{suite}/{name}"
        raw_path = confined_file(runs_dir, f"{patch_dir}/patch_raw.png")
        config_path = confined_file(runs_dir, f"{patch_dir}/train_config.json")
        train = TrainConfig.model_validate_json(config_path.read_bytes())
    except (NotFoundError, UnsafePathError, ValidationError) as error:
        logger.warning("Skipping patch %s:%s: %s", suite, name, type(error).__name__)
        return None

    candidates = [raw_path.parent / "patch_print_ready.png"]
    if train.backend != "2d_eot":
        candidates.append(runs_dir / suite / "print_ready" / f"{preset}_3d_print_ready.png")
    print_path = _first_file(*candidates)

    images: dict[str, object] = {
        "side_by_side_urls": [],
        "grid_url": None,
        "full_world_grid_url": None,
    }
    if train.backend != "2d_eot":
        images = _proof_images(runs_dir, suite, preset)

    patch_id = f"{suite}:{name}"
    y11, v8 = (report.per_model.get(model) for model in ("yolo11n.pt", "yolov8n.pt"))
    printer = train.sim3d.printer
    item = PatchItem.model_validate(
        {
            "id": patch_id,
            "suite": suite,
            "suite_label": _SUITE_LABELS.get(suite, suite),
            "preset": preset,
            "name": name,
            "mode": report.mode,
            "backend": train.backend,
            "target_class": report.target_class_name,
            "asr_yolo11n": y11 and y11.attack_success_rate,
            "asr_yolov8n": v8 and v8.attack_success_rate,
            "mean_conf_yolo11n": y11 and y11.mean_patched_conf,
            "mean_conf_yolov8n": v8 and v8.mean_patched_conf,
            "full_world_asr_yolo11n": y11 and y11.full_world_asr,
            "full_world_asr_yolov8n": v8 and v8.full_world_asr,
            "tv_loss": report.tv_loss,
            "nps_loss": report.nps_loss,
            "printability": round(100 * (1 - 0.6 * report.tv_loss - 0.4 * report.nps_loss), 2),
            "physical_width_cm": printer.physical_width_cm,
            "physical_height_cm": printer.physical_height_cm,
            "print_dpi": printer.print_dpi,
            "raw_url": f"/api/patches/{patch_id}/raw",
            "print_url": f"/api/patches/{patch_id}/print",
            "has_print_ready": print_path is not None,
            "print_sheet_urls": [
                _artifact_url(suite, f"{name}/{sheet.name}")
                for sheet in sorted(raw_path.parent.glob("*.pdf"))
            ],
            "fpi_bench": benches.get(raw_path, []),
            **images,
        }
    )

    return PatchFiles(item, raw_path, print_path, train, calibration)


def _suite_patches(
    runs_dir: Path,
    suite: str,
    summary: SuiteSummary,
    benches: dict[Path, list[FpiBenchItem]],
) -> Iterator[PatchFiles]:
    for comparison in summary.comparisons:
        for report in (comparison.baseline_2d, comparison.trained_3d):
            files = _patch_files(
                runs_dir, suite, comparison.preset_name, report, summary.calibration, benches
            )
            if files is not None:
                yield files


def list_patches(runs_dir: Path) -> list[PatchItem]:
    benches = bench_index(runs_dir)

    return [
        files.item
        for suite, summary in _suites(runs_dir)
        for files in _suite_patches(runs_dir, suite, summary, benches)
    ]


def find_patch(runs_dir: Path, patch_id: str) -> PatchFiles:
    for suite, summary in _suites(runs_dir):
        if not patch_id.startswith(f"{suite}:"):
            continue

        for files in _suite_patches(runs_dir, suite, summary, {}):
            if files.item.id == patch_id:
                return files

    raise NotFoundError(f"unknown patch {patch_id!r}; list the ids with GET /api/patches")


def list_benchmarks(runs_dir: Path) -> list[BenchmarkSuiteItem]:
    items: list[BenchmarkSuiteItem] = []
    for suite, summary in _suites(runs_dir):
        proof = runs_dir / suite / "proof_pack"
        charts = {
            key: _artifact_url(suite, f"proof_pack/{name}")
            for key, name in _CHARTS.items()
            if (proof / name).is_file()
        }
        shared = summary.model_dump(exclude={"seed", "calibration", "training", "comparisons"})
        items.append(
            BenchmarkSuiteItem(
                suite=suite,
                label=_SUITE_LABELS.get(suite, suite),
                comparisons=summary.comparisons,
                charts=charts,
                **shared,
            )
        )

    return items


def read_hillclimb_log(runs_dir: Path) -> list[HillclimbRow]:
    path = runs_dir / "hillclimb" / "decision.tsv"
    if not path.is_file():
        return []

    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(
            handle, delimiter="\t", quoting=csv.QUOTE_NONE, restkey="extra", restval=""
        )
        return [HillclimbRow.model_validate(row) for row in reader]


def _dataset_item(record: RenderedSampleRecord) -> DatasetItem:
    def link(relpath: str | None) -> str | None:
        return None if relpath is None else f"/api/dataset/file/{quote(relpath)}"

    return DatasetItem.model_validate(
        record.model_dump()
        | {
            "image_url": link(record.image_path),
            "clean_url": link(record.clean_path),
            "mask_url": link(record.mask_path),
        }
    )


def _matches(record: RenderedSampleRecord, query: DatasetQuery) -> bool:
    wanted = (
        (query.label, record.label),
        (query.mode, record.attack_mode),
        (query.target_class, record.target_class_name),
    )

    return all(choice in ("all", actual) for choice, actual in wanted)


def dataset_page(dataset_dir: Path, query: DatasetQuery) -> DatasetPageResponse:
    page = max(query.page, 1)
    page_size = min(max(query.page_size, 1), MAX_PAGE_SIZE)
    manifest_path = dataset_dir / "manifest.json"
    scene_paths = {split: dataset_dir / f"scenes_{split}.jsonl" for split in SPLITS}
    if not all(path.is_file() for path in (manifest_path, *scene_paths.values())):
        return DatasetPageResponse(available=False, page=page, page_size=page_size)

    manifest = DatasetManifest.model_validate_json(manifest_path.read_bytes())
    splits = SPLITS if query.split == "all" else (query.split,)
    records = (
        RenderedSampleRecord.model_validate_json(line)
        for split in splits
        for line in scene_paths[split].read_text(encoding="utf-8").splitlines()
        if line.strip()
    )
    matched = [record for record in records if _matches(record, query)]
    start = (page - 1) * page_size

    return DatasetPageResponse(
        available=True,
        classes=sorted({patch.target_class_name for patch in manifest.patches}),
        total=len(matched),
        page=page,
        page_size=page_size,
        items=[_dataset_item(record) for record in matched[start : start + page_size]],
        **manifest.model_dump(exclude={"created_at", "patches"}),
    )
