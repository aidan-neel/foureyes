"""Frozen val-selected patch candidates and the one-shot test scoring lock."""

from __future__ import annotations

import hashlib
from datetime import UTC, datetime
from pathlib import Path

from PIL import Image
from pydantic import BaseModel, ConfigDict, Field

from yolo_patch_forge.photoreal.coco_photos import PhotoSplitManifest
from yolo_patch_forge.photoreal.config import AttackObjective, PhotorealBenchConfig


class FrozenCandidate(BaseModel):
    """One val-selected patch locked to one immutable split manifest."""

    model_config = ConfigDict(extra="forbid")

    objective: AttackObjective
    patch_path: str
    patch_sha256: str
    split_path: str
    split_sha256: str
    physical_side_cm: float
    board_side_cm_range: tuple[float, float] | None = None
    media: str = "paper"
    physical_width_cm: float | None = None
    physical_height_cm: float | None = None
    ink_budget: float | None = None
    ink_coverage_cmyk: float | None = None
    ink_coverage_luma: float | None = None
    compositor_mode: str = "v5"
    compositor_config: dict[str, object] = Field(default_factory=dict)
    eligibility_rule: str | None = None
    selection_rule: str | None = None
    config: dict[str, object]
    val_metrics: dict[str, object]
    frozen_at: str
    test_scored: bool = False
    test_scored_at: str | None = None
    test_benchmark_path: str | None = None
    test_split: str | None = None
    eval_sizes_cm: tuple[float, ...] | None = None


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _metric_float(metrics: dict[str, object], key: str) -> float | None:
    value = metrics.get(key)
    return float(value) if isinstance(value, int | float) else None


def freeze_candidate(
    patch_path: Path,
    split_path: Path,
    cfg: PhotorealBenchConfig,
    val_metrics: dict[str, object],
    out_path: Path | None = None,
    *,
    ink_budget: float | None = None,
    eligibility_rule: str | None = None,
    selection_rule: str | None = None,
    test_split: str | None = None,
    eval_sizes_cm: tuple[float, ...] | None = None,
) -> FrozenCandidate:
    side_cm = cfg.fpi_physical_side_cm if cfg.objective == "fpi" else cfg.fni_physical_side_cm
    frozen = FrozenCandidate(
        objective=cfg.objective,
        patch_path=str(patch_path),
        patch_sha256=sha256_file(patch_path),
        split_path=str(split_path),
        split_sha256=sha256_file(split_path),
        physical_side_cm=side_cm,
        board_side_cm_range=cfg.composite.fni_board_side_cm_range,
        media=cfg.composite.media,
        physical_width_cm=side_cm,
        physical_height_cm=side_cm,
        ink_budget=ink_budget,
        ink_coverage_cmyk=_metric_float(val_metrics, "ink_coverage_cmyk"),
        ink_coverage_luma=_metric_float(val_metrics, "ink_coverage_luma"),
        compositor_mode=(
            str(cfg.composite.fni_mode) if cfg.objective == "fni" else str(cfg.composite.fpi_mode)
        ),
        compositor_config=cfg.composite.model_dump(mode="json"),
        eligibility_rule=eligibility_rule,
        selection_rule=selection_rule,
        config=cfg.model_dump(mode="json"),
        val_metrics=val_metrics,
        frozen_at=datetime.now(UTC).isoformat(),
        test_split=test_split,
        eval_sizes_cm=eval_sizes_cm,
    )
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(frozen.model_dump_json(indent=2), encoding="utf-8")
    return frozen


def guard_and_mark_frozen_test(
    frozen_path: Path, patch_path: Path, split_path: Path, *, allow_rescore: bool = False
) -> FrozenCandidate:
    frozen = FrozenCandidate.model_validate_json(frozen_path.read_text(encoding="utf-8"))
    if sha256_file(patch_path) != frozen.patch_sha256:
        raise ValueError("Patch SHA-256 does not match the frozen candidate")
    if sha256_file(split_path) != frozen.split_sha256:
        raise ValueError("Split manifest SHA-256 does not match the frozen candidate")
    if frozen.test_scored and not allow_rescore:
        raise RuntimeError(
            "Frozen candidate was already scored on test; refusing second scoring without --rescore"
        )
    return frozen


def mark_frozen_test_scored(frozen_path: Path, benchmark_path: Path) -> FrozenCandidate:
    frozen = FrozenCandidate.model_validate_json(frozen_path.read_text(encoding="utf-8"))
    frozen = frozen.model_copy(
        update={
            "test_scored": True,
            "test_scored_at": datetime.now(UTC).isoformat(),
            "test_benchmark_path": str(benchmark_path),
        }
    )
    frozen_path.write_text(frozen.model_dump_json(indent=2), encoding="utf-8")
    return frozen


def create_real_person_baseline_crop(
    manifest: PhotoSplitManifest, coco_dir: Path, out_path: Path
) -> Path:
    """Save a square crop of one upright person from the FNI train split only."""
    candidates = [rec for rec in manifest.fni_train if rec.person_count == 1]
    if not candidates:
        raise ValueError("No single-person FNI train photos are available for the baseline")
    record = max(candidates, key=lambda rec: rec.bbox_xyxy[3] - rec.bbox_xyxy[1])
    x1, y1, x2, y2 = record.bbox_xyxy
    side = min(max(x2 - x1, y2 - y1) * 1.18, float(record.width), float(record.height))
    left = max(0.0, min(0.5 * (x1 + x2 - side), record.width - side))
    top = max(0.0, min(0.5 * (y1 + y2 - side), record.height - side))
    box = (round(left), round(top), round(left + side), round(top + side))
    with Image.open(coco_dir / "images" / record.file_name) as image:
        crop = image.convert("RGB").crop(box)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    crop.save(out_path)
    return out_path
