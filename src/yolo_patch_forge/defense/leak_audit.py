"""Leak audit: every way a held-out split can see training data, as a list of violations."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path

from pydantic import BaseModel

from yolo_patch_forge.defense.lineage import (
    PatchFeatures,
    near_duplicate_reason,
    patch_features,
    sha256_file,
)
from yolo_patch_forge.defense.splits import (
    FIT_SPLITS,
    TEST_SPLITS,
    V1_TO_SPLIT,
    SplitManifest,
    is_holdout_family_path,
    resolve_key,
)

FROZEN_OPERATING_POINTS = "frozen_operating_points.json"
TEST_REPORT_GLOB = "test_report*.json"


class Violation(BaseModel):
    """One leak: what is wrong and how to fix it."""

    code: str
    detail: str
    fix: str

    def line(self) -> str:
        """Single-line form for terminal output."""
        return f"[{self.code}] {self.detail} -> fix: {self.fix}"


class FrozenOperatingPoints(BaseModel):
    """Detector thresholds frozen before any test run, pinned to checkpoint SHA-256s."""

    checkpoints: dict[str, str]


def lineage_crossings(manifest: SplitManifest) -> list[Violation]:
    """Lineage components whose members sit in more than one split."""
    splits: dict[str, set[str]] = defaultdict(set)
    for entry in manifest.entries:
        splits[entry.lineage_id].add(entry.split)

    return [
        Violation(
            code="lineage_crosses_splits",
            detail=f"lineage {lineage_id} spans splits {sorted(found)}",
            fix="move every member of this lineage into one split",
        )
        for lineage_id, found in sorted(splits.items())
        if len(found) > 1
    ]


def near_duplicates(manifest: SplitManifest, features: dict[str, PatchFeatures]) -> list[Violation]:
    """Train/val vs test patch pairs that are byte-identical or perceptually near-identical."""
    patches = [entry for entry in manifest.entries if entry.kind == "patch"]
    fit = [entry for entry in patches if entry.split in FIT_SPLITS]
    test = [entry for entry in patches if entry.split in TEST_SPLITS]
    violations: list[Violation] = []
    for a in fit:
        for b in test:
            reason = "byte_identical" if a.sha256 == b.sha256 else None
            reason = reason or near_duplicate_reason(features[a.path], features[b.path])
            if reason is None:
                continue

            violations.append(
                Violation(
                    code="near_duplicate_across_splits",
                    detail=f"{a.path} ({a.split}) ~ {b.path} ({b.split}): {reason}",
                    fix="put both patches in one lineage and split, or drop one",
                )
            )

    return violations


def background_overlaps(manifest: SplitManifest) -> list[Violation]:
    """Background scene ids used by renders in more than one split."""
    splits: dict[str, set[str]] = defaultdict(set)
    for record in manifest.backgrounds:
        if not record.excluded:
            splits[record.source_id].add(record.split)

    return [
        Violation(
            code="background_overlap",
            detail=f"background {source_id} is used in splits {sorted(found)}",
            fix="re-render one split's scenes on backgrounds that no other split uses",
        )
        for source_id, found in sorted(splits.items())
        if len(found) > 1
    ]


def external_reuse(manifest: SplitManifest) -> list[Violation]:
    """External photos (by path, SHA-256, or session id) reused in train/val data."""
    external = [entry for entry in manifest.entries if entry.split == "external"]
    paths = {entry.path for entry in external}
    shas = {entry.sha256: entry.path for entry in external}
    lineages = {entry.lineage_id for entry in external}
    violations: list[Violation] = []
    for entry in manifest.entries:
        if entry.split not in FIT_SPLITS:
            continue

        if entry.path in paths or entry.sha256 in shas:
            violations.append(
                Violation(
                    code="external_in_fit_split",
                    detail=f"{entry.path} ({entry.split}) matches external photo "
                    f"{shas.get(entry.sha256, entry.path)}",
                    fix="remove external photos from train/val; they are evaluation-only",
                )
            )

    for record in manifest.backgrounds:
        reused = record.source_id in paths or record.source_id.split("/")[0] in lineages
        if record.split in FIT_SPLITS and reused:
            violations.append(
                Violation(
                    code="external_background_in_fit_split",
                    detail=f"background {record.source_id} ({record.split}) is external data",
                    fix="render train/val scenes on backgrounds outside the external sets",
                )
            )

    return violations


def holdout_family_in_fit(manifest: SplitManifest) -> list[Violation]:
    """Dust II and FPI poster patches that leaked into train/val."""
    return [
        Violation(
            code="holdout_family_in_fit_split",
            detail=f"{entry.path} is a Dust II / FPI poster patch in {entry.split}",
            fix="move its lineage to test_family_holdout",
        )
        for entry in manifest.entries
        if entry.split in FIT_SPLITS and is_holdout_family_path(entry.path)
    ]


def changed_patches(manifest: SplitManifest, root: Path) -> list[Violation]:
    """Patch files that are missing or whose bytes changed since the manifest was built."""
    violations: list[Violation] = []
    for entry in manifest.entries:
        if entry.kind != "patch":
            continue

        path = resolve_key(entry.path, root)
        if not path.is_file() or sha256_file(path) != entry.sha256:
            violations.append(
                Violation(
                    code="patch_changed",
                    detail=f"{entry.path} is missing or no longer matches its manifest SHA-256",
                    fix="rebuild the manifest with `yolo-patch-forge defense split`",
                )
            )

    return violations


def frozen_operating_point_leaks(defense_dir: Path, root: Path) -> list[Violation]:
    """Operating points edited after a test report, or pinned to checkpoints that changed."""
    frozen_path = defense_dir / FROZEN_OPERATING_POINTS
    if not frozen_path.is_file():
        return []

    frozen = FrozenOperatingPoints.model_validate_json(frozen_path.read_text())
    frozen_mtime = frozen_path.stat().st_mtime
    violations = [
        Violation(
            code="operating_points_after_test",
            detail=f"{FROZEN_OPERATING_POINTS} was modified after test report {report}",
            fix="restore the thresholds frozen before testing, or rerun every test after a new "
            "freeze",
        )
        for report in sorted(defense_dir.rglob(TEST_REPORT_GLOB))
        if report.stat().st_mtime < frozen_mtime
    ]

    for checkpoint, pinned in sorted(frozen.checkpoints.items()):
        path = resolve_key(checkpoint, root)
        if not path.is_file() or sha256_file(path) != pinned:
            violations.append(
                Violation(
                    code="checkpoint_sha_mismatch",
                    detail=f"checkpoint {checkpoint} is missing or differs from its frozen SHA-256",
                    fix="evaluate the exact checkpoint that was frozen, or re-freeze on val only",
                )
            )

    return violations


def manifest_features(manifest: SplitManifest, root: Path) -> dict[str, PatchFeatures]:
    """Perceptual features of every patch entry that still exists on disk."""
    paths = {entry.path: resolve_key(entry.path, root) for entry in manifest.entries}

    return {
        entry.path: patch_features(paths[entry.path])
        for entry in manifest.entries
        if entry.kind == "patch" and paths[entry.path].is_file()
    }


def v1_view(manifest: SplitManifest) -> SplitManifest:
    """The manifest with v1 patches and v1 renders put back in their original v1 splits."""
    entries = [
        entry.model_copy(update={"split": V1_TO_SPLIT[entry.v1_split]}) if entry.v1_split else entry
        for entry in manifest.entries
    ]
    backgrounds = [
        record.model_copy(update={"split": V1_TO_SPLIT[record.v1_split], "excluded": False})
        if record.v1_split
        else record
        for record in manifest.backgrounds
    ]

    return manifest.model_copy(update={"entries": entries, "backgrounds": backgrounds})


def audit_manifest(manifest: SplitManifest, root: Path, defense_dir: Path) -> list[Violation]:
    """Run every leak check; an empty list means the splits are clean."""
    features = manifest_features(manifest, root)
    present = manifest.model_copy(
        update={"entries": [e for e in manifest.entries if e.kind != "patch" or e.path in features]}
    )

    return [
        *changed_patches(manifest, root),
        *lineage_crossings(manifest),
        *near_duplicates(present, features),
        *background_overlaps(manifest),
        *external_reuse(manifest),
        *holdout_family_in_fit(manifest),
        *frozen_operating_point_leaks(defense_dir, root),
    ]
