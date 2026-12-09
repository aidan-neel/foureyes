"""Grouped split manifest: whole lineage components land in exactly one split."""

from __future__ import annotations

import hashlib
from collections import Counter
from collections.abc import Iterable, Mapping
from fnmatch import fnmatchcase
from pathlib import Path
from typing import Literal

from pydantic import BaseModel

from yolo_patch_forge.config import COCO_CLASS_IDS
from yolo_patch_forge.dataset_gen.schema import DatasetSplit
from yolo_patch_forge.defense.lineage import (
    LF_CORR_MIN,
    PHASH_MAX_HAMMING,
    LineageEdge,
    LineageNode,
    PatchFeatures,
    build_lineage,
    patch_features,
)
from yolo_patch_forge.defense.sources import BackgroundUse, PatchSource, SourceKind, SourceOrigin

Split = Literal["train", "val", "test_id", "test_family_holdout", "test_fresh", "external"]

FIT_SPLITS: tuple[Split, ...] = ("train", "val")
TEST_SPLITS: tuple[Split, ...] = ("test_id", "test_family_holdout", "test_fresh")
SPLIT_ORDER: tuple[Split, ...] = (
    "train",
    "val",
    "test_id",
    "test_family_holdout",
    "test_fresh",
    "external",
)
V1_TO_SPLIT: dict[DatasetSplit, Split] = {"train": "train", "val": "val", "test": "test_id"}
FRESH_TO_SPLIT: dict[DatasetSplit, Split] = {"train": "train", "val": "val", "test": "test_fresh"}
HOLDOUT_FAMILY_PATTERNS: tuple[str, ...] = (
    "runs/hillclimb/dust2_*",
    "runs/suite_v4_dust2_fni/*_3d_world/*",
    "runs/fpi/*",
)
FRESH_SPLIT_PERCENT: tuple[tuple[Split, int], ...] = (("train", 70), ("val", 15), ("test_id", 15))


class ManifestEntry(BaseModel):
    """One patch or external photo and the split its whole lineage belongs to."""

    path: str
    sha256: str
    kind: SourceKind
    origin: SourceOrigin
    lineage_id: str
    family: str
    init_mode: str | None
    init_seed: int | None
    split: Split
    v1_split: DatasetSplit | None = None
    contaminated_reused: bool = False
    tags: list[str] = []
    intended_split: DatasetSplit | None = None
    target_class_id: int | None = None


class BackgroundRecord(BaseModel):
    """A background scene id and the split of the render that used it.

    `excluded` marks v1 renders of a patch whose lineage moved to another split; those renders
    must not be reused, so the audit skips them and the patch needs fresh renders.
    """

    source_id: str
    split: Split
    v1_split: DatasetSplit | None = None
    patch_path: str | None = None
    excluded: bool = False


class SplitManifest(BaseModel):
    """Every patch and external photo with its lineage and split; the leak audit's input."""

    schema_version: Literal[1, 2] = 2
    phash_max_hamming: int = PHASH_MAX_HAMMING
    lf_corr_min: float = LF_CORR_MIN
    holdout_family_patterns: list[str] = list(HOLDOUT_FAMILY_PATTERNS)
    entries: list[ManifestEntry]
    backgrounds: list[BackgroundRecord]
    lineage_edges: list[LineageEdge]


def is_holdout_family_path(path: str) -> bool:
    """True for Dust II hill-climb, Dust II 3D-world suite, and FPI poster patches."""
    return any(fnmatchcase(path, pattern) for pattern in HOLDOUT_FAMILY_PATTERNS)


def patch_slug(entry: ManifestEntry) -> str:
    """Short unique name of a patch: a v1 patch's file stem, or a run's folder name."""
    path = Path(entry.path)

    return path.parent.name if path.stem == "patch_raw" else path.stem


def target_class_id(entry: ManifestEntry) -> int:
    """The patch's target class: recorded in the manifest, else parsed from its family."""
    if entry.target_class_id is not None:
        return entry.target_class_id

    return COCO_CLASS_IDS[entry.family.split(":")[1].replace(" ", "_")]


def resolve_key(key: str, root: Path) -> Path:
    """Filesystem path of a manifest key (relative keys live under `root`)."""
    path = Path(key)

    return path if path.is_absolute() else root / path


def _fresh_split(lineage_id: str) -> Split:
    bucket = int(hashlib.sha256(lineage_id.encode()).hexdigest(), 16) % 100
    for split, percent in FRESH_SPLIT_PERCENT:
        if bucket < percent:
            return split

        bucket -= percent

    raise ValueError(f"FRESH_SPLIT_PERCENT must sum to 100, got {FRESH_SPLIT_PERCENT}")


def _pinned_split(members: list[PatchSource], pinned: Mapping[str, Split]) -> Split | None:
    found = {pinned[member.path] for member in members if member.path in pinned}
    if len(found) > 1:
        paths = sorted(member.path for member in members if member.path in pinned)
        raise ValueError(
            f"a new patch joins earlier lineages in splits {sorted(found)} ({paths[:3]}); "
            "drop the bridging patch or rebuild without --pin-manifest"
        )

    return found.pop() if found else None


def _most_restrictive(splits: Iterable[Split]) -> Split:
    return max(splits, key=SPLIT_ORDER.index)


def component_split(
    lineage_id: str, members: Iterable[PatchSource], pinned: Mapping[str, Split] | None = None
) -> Split:
    """Split for one lineage component.

    External photos stay `external`. A component holding any patch of an earlier (pinned)
    manifest keeps that patch's split. Dust II / FPI members force `test_family_holdout`. A
    component of only fresh defense attacks takes the most restrictive intended split. Otherwise
    v1 members vote with their v1 split (ties go to the more held-out split), and components new
    to v1 hash into train/val/test_id.
    """
    members = list(members)
    if all(member.kind == "photo" for member in members):
        return "external"

    kept = _pinned_split(members, pinned or {})
    if kept is not None:
        return kept

    if any(is_holdout_family_path(member.path) for member in members):
        return "test_family_holdout"

    intended = [member.intended_split for member in members if member.origin == "defense_fresh"]
    if len(intended) == len(members):
        return _most_restrictive(FRESH_TO_SPLIT[split] for split in intended if split)

    votes = Counter(V1_TO_SPLIT[member.v1_split] for member in members if member.v1_split)
    if not votes:
        return _fresh_split(lineage_id)

    return max(votes, key=lambda split: (votes[split], SPLIT_ORDER.index(split)))


def compute_features(sources: Iterable[PatchSource], root: Path) -> dict[str, PatchFeatures]:
    """Perceptual features of every patch source, keyed by manifest path."""
    patches = (source for source in sources if source.kind == "patch")

    return {source.path: patch_features(resolve_key(source.path, root)) for source in patches}


def _patch_lineage(
    sources: list[PatchSource], features: Mapping[str, PatchFeatures]
) -> tuple[dict[str, str], list[LineageEdge]]:
    nodes = [
        LineageNode(
            key=source.path,
            sha256=source.sha256,
            features=features[source.path],
            init_mode=source.init_mode,
            init_seed=source.init_seed,
            init_parent_key=source.init_parent,
        )
        for source in sources
        if source.kind == "patch"
    ]

    return build_lineage(nodes)


def _background_records(
    uses: Iterable[BackgroundUse], entries: list[ManifestEntry], v1_paths: Mapping[str, str]
) -> list[BackgroundRecord]:
    split_of = {entry.path: entry.split for entry in entries}
    records: list[BackgroundRecord] = []
    for use in uses:
        patch_path = v1_paths[use.v1_patch_id] if use.v1_patch_id else None
        v1_split = V1_TO_SPLIT[use.v1_split]
        split = split_of[patch_path] if patch_path else v1_split
        record = BackgroundRecord(
            source_id=use.source_id,
            split=split,
            v1_split=use.v1_split,
            patch_path=patch_path,
            excluded=split != v1_split,
        )
        records.append(record)

    return sorted(records, key=lambda r: (r.source_id, r.v1_split or "", r.patch_path or ""))


def check_pinned(manifest: SplitManifest, pinned: Mapping[str, Split]) -> None:
    """Raise unless every pinned path is still in the manifest with exactly its pinned split."""
    split_of = {entry.path: entry.split for entry in manifest.entries}
    moved = sorted(path for path, split in pinned.items() if split_of.get(path) != split)
    if moved:
        raise ValueError(
            f"{len(moved)} patches left their pinned split, e.g. {moved[:3]}; restore the files "
            "or rebuild the pinned manifest first"
        )


def build_split_manifest(
    sources: Iterable[PatchSource],
    backgrounds: Iterable[BackgroundUse],
    features: Mapping[str, PatchFeatures],
    pinned: Mapping[str, Split] | None = None,
) -> SplitManifest:
    """Group sources into lineages and give each lineage one split; deterministic in its inputs.

    `pinned` maps paths of an earlier manifest to their split; those splits never change.
    """
    ordered = sorted(sources, key=lambda source: source.path)
    lineage, edges = _patch_lineage(ordered, features)
    lineage |= {source.path: source.fixed_lineage for source in ordered if source.fixed_lineage}
    components: dict[str, list[PatchSource]] = {}
    for source in ordered:
        components.setdefault(lineage[source.path], []).append(source)

    split_of = {
        lineage_id: component_split(lineage_id, members, pinned)
        for lineage_id, members in components.items()
    }
    entries = [
        ManifestEntry(
            path=source.path,
            sha256=source.sha256,
            kind=source.kind,
            origin=source.origin,
            lineage_id=lineage[source.path],
            family=source.family,
            init_mode=source.init_mode,
            init_seed=source.init_seed,
            split=split_of[lineage[source.path]],
            v1_split=source.v1_split,
            contaminated_reused=source.contaminated_reused,
            tags=list(source.tags),
            intended_split=source.intended_split,
            target_class_id=source.target_class_id,
        )
        for source in ordered
    ]
    v1_paths = {source.v1_patch_id: source.path for source in ordered if source.v1_patch_id}

    manifest = SplitManifest(
        entries=entries,
        backgrounds=_background_records(backgrounds, entries, v1_paths),
        lineage_edges=edges,
    )
    if pinned:
        check_pinned(manifest, pinned)

    return manifest


def write_manifest(manifest: SplitManifest, path: Path) -> None:
    """Write the manifest as stable, indented JSON."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(manifest.model_dump_json(indent=2) + "\n")


def load_manifest(path: Path) -> SplitManifest:
    """Read and validate a manifest written by `write_manifest`."""
    return SplitManifest.model_validate_json(path.read_text())


def pinned_splits(manifest: SplitManifest) -> dict[str, Split]:
    """Every entry's split, to pin when a later manifest adds sources."""
    return {entry.path: entry.split for entry in manifest.entries}
