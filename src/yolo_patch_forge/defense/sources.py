"""Discover every adversarial patch and external photo the defense split must account for."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from yolo_patch_forge.config import COCO_CLASS_IDS
from yolo_patch_forge.dataset_gen.schema import DatasetSplit, PatchRecord, RenderedSampleRecord
from yolo_patch_forge.defense.lineage import sha256_file

SourceOrigin = Literal["runs", "defense_fresh", "patch_forge_v1", "apricot", "recorded"]
SourceKind = Literal["patch", "photo"]

YOLO_PATCH_LENS_CAL_PATCH_IDS: tuple[int, ...] = (1, 10, 26, 33, 43, 53)
DUST2_GBUFFER_BACKEND = "dust2_gbuffer"
DUST2_DEFAULT_OBJECTIVE = "fni"
FRESH_ATTACK_NAME = "fresh_attack.json"

_COCO_NAMES = {class_id: name for name, class_id in COCO_CLASS_IDS.items()}
_APRICOT_TEST_ANNOTATIONS = Path("APRICOTv1.0/Annotations/apricot_annotations_test.json")
_APRICOT_TEST_IMAGES = Path("APRICOTv1.0/Images/test")


class PatchSource(BaseModel):
    """One discovered patch or photo before lineage and split assignment."""

    model_config = ConfigDict(frozen=True)

    path: str
    sha256: str
    kind: SourceKind
    origin: SourceOrigin
    family: str
    init_mode: str | None = None
    init_seed: int | None = None
    init_parent: str | None = None
    v1_split: DatasetSplit | None = None
    v1_patch_id: str | None = None
    fixed_lineage: str | None = None
    contaminated_reused: bool = False
    tags: tuple[str, ...] = ()
    intended_split: DatasetSplit | None = None
    target_class_id: int | None = None

    @model_validator(mode="after")
    def _photos_need_fixed_lineage(self) -> Self:
        if self.kind == "photo" and self.fixed_lineage is None:
            raise ValueError(
                f"photo {self.path} has no fixed_lineage; group it by the physical patch it shows"
            )
        return self


class BackgroundUse(BaseModel):
    """A background scene id one v1 render used, with the v1 patch it showed (if any)."""

    model_config = ConfigDict(frozen=True)

    source_id: str
    v1_split: DatasetSplit
    v1_patch_id: str | None


class _RunConfig(BaseModel):
    model_config = ConfigDict(extra="ignore")

    target_class_id: int
    target_class_name: str | None = None
    mode: str | None = None
    objective: str | None = None
    backend: str | None = None
    init_mode: str | None = None
    seed: int | None = None
    init_patch_path: str | None = None


class FreshAttackSpec(BaseModel):
    """The plan entry `scripts/defense_fresh_attacks.py` writes next to each fresh patch."""

    model_config = ConfigDict(extra="ignore")

    name: str
    split: DatasetSplit
    objective: Literal["fni", "fpi"]
    target: str
    target_class_id: int
    init_mode: str
    seed: int


class _ApricotPatch(BaseModel):
    id: int
    name: str
    adv_target: int
    adv_model: int


class _ApricotImage(BaseModel):
    id: int
    file_name: str


class _ApricotAnnotation(BaseModel):
    image_id: int
    patch_id: int


class _ApricotIndex(BaseModel):
    patches: list[_ApricotPatch]
    images: list[_ApricotImage]
    annotations: list[_ApricotAnnotation]


class _RecordedFrame(BaseModel):
    relpath: str


class _RecordedSession(BaseModel):
    session_id: str
    label: str
    patch_name: str | None = None
    frames: list[_RecordedFrame] = Field(default_factory=list)


def manifest_key(path: Path, root: Path) -> str:
    """Path as stored in the manifest: relative to `root` when inside it, else absolute."""
    resolved = path.resolve()
    if resolved.is_relative_to(root.resolve()):
        return resolved.relative_to(root.resolve()).as_posix()

    return resolved.as_posix()


def _read_run_config(run_dir: Path) -> _RunConfig:
    merged: dict[str, object] = {}
    config_path = run_dir / "train_config.json"
    if config_path.is_file():
        merged |= json.loads(config_path.read_text())

    metrics_path = run_dir / "train_metrics.json"
    if metrics_path.is_file():
        metrics = json.loads(metrics_path.read_text())
        merged |= {key: value for key, value in metrics["config"].items() if value is not None}
        merged.setdefault("backend", DUST2_GBUFFER_BACKEND)

    if not merged:
        raise ValueError(
            f"{run_dir} has a patch_raw.png but no train_config.json or train_metrics.json; "
            "restore the run's config so its lineage and family are known"
        )

    return _RunConfig.model_validate(merged)


def _family(objective: str, target_class_id: int, target_name: str | None, backend: str) -> str:
    name = target_name or _COCO_NAMES.get(target_class_id, f"class_{target_class_id}")

    return f"{objective}:{name}:{backend}"


def _init_parent_key(init_patch_path: str | None, root: Path) -> str | None:
    if init_patch_path is None:
        return None

    parent = Path(init_patch_path)
    parent = parent if parent.is_absolute() else root / parent
    if parent.is_file():
        return sha256_file(parent)

    return manifest_key(parent, root)


def _read_fresh_spec(run_dir: Path) -> FreshAttackSpec | None:
    path = run_dir / FRESH_ATTACK_NAME
    if not path.is_file():
        return None

    return FreshAttackSpec.model_validate_json(path.read_text())


def discover_run_patches(runs_dir: Path, root: Path) -> list[PatchSource]:
    """Every `patch_raw.png` under `runs_dir`, with family and init lineage from its run config."""
    sources: list[PatchSource] = []
    for patch_path in sorted(runs_dir.rglob("patch_raw.png")):
        if "checkpoints" in patch_path.parts:
            continue

        config = _read_run_config(patch_path.parent)
        objective = config.objective or config.mode or DUST2_DEFAULT_OBJECTIVE
        backend = config.backend or DUST2_GBUFFER_BACKEND
        target = config.target_class_name
        fresh = _read_fresh_spec(patch_path.parent)
        if fresh is not None:
            target = fresh.target

        sources.append(
            PatchSource(
                path=manifest_key(patch_path, root),
                sha256=sha256_file(patch_path),
                kind="patch",
                origin="runs" if fresh is None else "defense_fresh",
                family=_family(objective, config.target_class_id, target, backend),
                init_mode=config.init_mode,
                init_seed=config.seed,
                init_parent=_init_parent_key(config.init_patch_path, root),
                intended_split=None if fresh is None else fresh.split,
                target_class_id=config.target_class_id,
            )
        )

    return sources


def _read_jsonl[T: BaseModel](path: Path, model: type[T]) -> list[T]:
    lines = path.read_text().splitlines()

    return [model.model_validate_json(line) for line in lines if line.strip()]


def discover_v1_patches(dataset_dir: Path, root: Path) -> list[PatchSource]:
    """The raw patch PNG of every record in the v1 dataset's `patches.jsonl`."""
    sources: list[PatchSource] = []
    for record in _read_jsonl(dataset_dir / "patches.jsonl", PatchRecord):
        raw_path = dataset_dir / record.raw_path
        sources.append(
            PatchSource(
                path=manifest_key(raw_path, root),
                sha256=sha256_file(raw_path),
                kind="patch",
                origin="patch_forge_v1",
                family=_family(record.mode, record.target_class_id, None, record.backend),
                init_mode=record.init_mode,
                init_seed=record.seed,
                v1_split=record.split,
                v1_patch_id=record.patch_id,
                tags=(f"v1_origin:{record.origin}",),
                target_class_id=record.target_class_id,
            )
        )

    return sources


def discover_v1_backgrounds(dataset_dir: Path) -> list[BackgroundUse]:
    """Background scene ids (COCO image ids, world seeds) behind every v1 render, deduplicated."""
    uses: set[BackgroundUse] = set()
    for scenes_path in sorted(dataset_dir.glob("scenes_*.jsonl")):
        for sample in _read_jsonl(scenes_path, RenderedSampleRecord):
            use = BackgroundUse(
                source_id=sample.source_scene_id, v1_split=sample.split, v1_patch_id=sample.patch_id
            )
            uses.add(use)

    return sorted(uses, key=lambda use: (use.source_id, use.v1_split, use.v1_patch_id or ""))


def discover_apricot(apricot_dir: Path, cal_patch_ids: tuple[int, ...]) -> list[PatchSource]:
    """APRICOT test photos; lineage is the (model, target) pair shared by circle/square twins.

    Photos whose lineage contains a yolo-patch-lens cal-dev patch are flagged contaminated.
    """
    index = _ApricotIndex.model_validate_json((apricot_dir / _APRICOT_TEST_ANNOTATIONS).read_text())
    patches = {patch.id: patch for patch in index.patches}
    photo_patch = {annotation.image_id: annotation.patch_id for annotation in index.annotations}
    lineage_of = {pid: f"apricot:m{p.adv_model}:t{p.adv_target}" for pid, p in patches.items()}
    cal_lineages = {lineage_of[pid] for pid in cal_patch_ids}

    sources: list[PatchSource] = []
    for image in sorted(index.images, key=lambda item: item.file_name):
        patch = patches[photo_patch[image.id]]
        lineage = lineage_of[patch.id]
        tags = [f"apricot_patch:{patch.name}"]
        if patch.id in cal_patch_ids:
            tags.append("yolo_patch_lens_cal_dev")
        elif lineage in cal_lineages:
            tags.append("yolo_patch_lens_cal_dev_sibling")

        photo_path = apricot_dir / _APRICOT_TEST_IMAGES / image.file_name
        sources.append(
            PatchSource(
                path=photo_path.resolve().as_posix(),
                sha256=sha256_file(photo_path),
                kind="photo",
                origin="apricot",
                family=f"apricot:m{patch.adv_model}:t{patch.adv_target}",
                fixed_lineage=lineage,
                contaminated_reused=lineage in cal_lineages,
                tags=tuple(tags),
            )
        )

    return sources


def discover_recorded(recorded_dir: Path) -> list[PatchSource]:
    """Recorded webcam frames; all were reused for camera calibration and FPI backgrounds."""
    sources: list[PatchSource] = []
    for manifest_path in sorted(recorded_dir.glob("*/manifest.json")):
        session = _RecordedSession.model_validate_json(manifest_path.read_text())
        tags = ["camera_calibration", "fpi_background"]
        if session.patch_name:
            tags.append(f"depicts_patch:{session.patch_name}")

        for frame in session.frames:
            frame_path = manifest_path.parent / frame.relpath
            sources.append(
                PatchSource(
                    path=frame_path.resolve().as_posix(),
                    sha256=sha256_file(frame_path),
                    kind="photo",
                    origin="recorded",
                    family=f"recorded:{session.label}",
                    fixed_lineage=f"recorded:{session.session_id}",
                    contaminated_reused=True,
                    tags=tuple(tags),
                )
            )

    return sources
