"""v2 leak checks: pinned and fresh-intended splits, and what the built suites actually read.

The cache checks read only suite indices (sample metadata) and G-buffer view files, never a
score, so they are safe to run before any test suite is scored.
"""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path

from yolo_patch_forge.defense.banks import BANKS, bank_of_view, view_callout
from yolo_patch_forge.defense.leak_audit import Violation
from yolo_patch_forge.defense.lineage import sha256_file
from yolo_patch_forge.defense.records import (
    FIT_SUITES,
    INDEX_NAME,
    TEST_SUITES,
    SampleRecord,
    read_index,
    suite_dir,
)
from yolo_patch_forge.defense.splits import (
    FRESH_TO_SPLIT,
    SPLIT_ORDER,
    Split,
    SplitManifest,
    resolve_key,
)
from yolo_patch_forge.defense.textures import family_of, is_unseen_family

FIT_BANK_ROLE = {"train": "fit_train", "val": "fit_val"}
SUITE_PATCH_SPLITS: dict[str, tuple[Split, ...]] = {
    "train": ("train",),
    "val": ("val",),
    "dust2_fresh": ("test_fresh",),
}


def pinned_split_changes(manifest: SplitManifest, pinned: dict[str, Split]) -> list[Violation]:
    """Entries of the earlier manifest that are missing or changed split."""
    split_of = {entry.path: entry.split for entry in manifest.entries}

    return [
        Violation(
            code="pinned_split_changed",
            detail=f"{path} was {split} in the pinned manifest, now {split_of.get(path)}",
            fix="rebuild with --pin-manifest so earlier patches keep their split",
        )
        for path, split in sorted(pinned.items())
        if split_of.get(path) != split
    ]


def fresh_split_loosened(manifest: SplitManifest) -> list[Violation]:
    """All-fresh lineages placed in a less held-out split than their members intended."""
    lineages: dict[str, list] = defaultdict(list)
    for entry in manifest.entries:
        lineages[entry.lineage_id].append(entry)

    violations: list[Violation] = []
    for lineage_id, members in sorted(lineages.items()):
        if any(member.origin != "defense_fresh" for member in members):
            continue

        wanted = max(
            (FRESH_TO_SPLIT[m.intended_split] for m in members if m.intended_split),
            key=SPLIT_ORDER.index,
        )
        if members[0].split != wanted:
            violations.append(
                Violation(
                    code="fresh_split_loosened",
                    detail=f"fresh lineage {lineage_id} is in {members[0].split}, needs {wanted}",
                    fix="give an all-fresh lineage its most restrictive intended split",
                )
            )

    return violations


def _built(cache_dir: Path) -> dict[str, list[SampleRecord]]:
    suites = [*FIT_SUITES, *TEST_SUITES]

    return {
        suite: read_index(suite, cache_dir)
        for suite in suites
        if (suite_dir(suite, cache_dir) / INDEX_NAME).is_file()
    }


def record_violations(
    suite: str, records: list[SampleRecord], split_of: dict[str, Split]
) -> list[Violation]:
    violations: list[Violation] = []
    allowed = SUITE_PATCH_SPLITS.get(suite)
    for record in records:
        family = family_of(record.texture_id) if record.texture_id else ""
        if suite in FIT_SUITES and is_unseen_family(family):
            violations.append(
                Violation(
                    code="unseen_family_in_fit",
                    detail=f"{suite}/{record.sample_id} uses test-only family {family}",
                    fix="draw fit benign textures from TEXTURE_FAMILIES only",
                )
            )

        key = record.patch_key
        if key is not None and allowed is not None and split_of.get(key) not in allowed:
            violations.append(
                Violation(
                    code="suite_patch_outside_split",
                    detail=f"{suite}/{record.sample_id} prints {key} ({split_of.get(key)})",
                    fix=f"{suite} may only print patches of splits {allowed}",
                )
            )

        if suite in FIT_SUITES and record.view_path is not None:
            role = bank_of_view(Path(record.view_path)).role
            if role != FIT_BANK_ROLE[suite]:
                violations.append(
                    Violation(
                        code="fit_view_from_wrong_bank",
                        detail=f"{suite}/{record.sample_id} reads {record.view_path} ({role})",
                        fix=f"{suite} Dust II samples must use {FIT_BANK_ROLE[suite]} banks",
                    )
                )

    return violations


def _views(records: list[SampleRecord]) -> set[str]:
    return {record.view_path for record in records if record.view_path}


def view_disjointness(
    built: dict[str, list[SampleRecord]], root: Path, hash_files: bool = True
) -> list[Violation]:
    """No view file, view id, or file content is shared by a fit suite and a test suite; fit
    reads no attack bank; the fresh test's callouts never appear in fit-train views."""
    fit = set().union(*(_views(built.get(s, [])) for s in FIT_SUITES))
    test = set().union(*(_views(built.get(s, [])) for s in TEST_SUITES))
    attack = {
        (bank.path / path.name).as_posix()
        for bank in BANKS
        if bank.role == "attack"
        for path in (root / bank.path).glob("*.pt")
    }
    violations = [
        Violation(
            code="view_shared_fit_test",
            detail=f"view {path} is read by a fit suite and a test suite or attack bank",
            fix="bake fit and test views on disjoint cameras",
        )
        for path in sorted(fit & (test | attack))
    ]
    fit_ids = {Path(p).stem for p in fit}
    violations += [
        Violation(
            code="view_id_shared_fit_test",
            detail=f"view id {stem} appears in fit and test or attack banks",
            fix="bake fit and test views on disjoint cameras",
        )
        for stem in sorted(fit_ids & {Path(p).stem for p in test | attack})
    ]
    train_callouts = {view_callout(Path(p)) for p in _views(built.get("train", []))}
    fresh_callouts = {view_callout(Path(p)) for p in _views(built.get("dust2_fresh", []))}
    violations += [
        Violation(
            code="fresh_test_callout_in_fit_train",
            detail=f"callout {callout} is in dust2_fresh and in fit-train views",
            fix="the fresh test must use callouts the fit-train banks never rendered",
        )
        for callout in sorted(train_callouts & fresh_callouts)
    ]
    if not hash_files:
        return violations

    fit_hashes = {sha256_file(resolve_key(p, root)): p for p in sorted(fit)}
    for path in sorted(test | attack):
        digest = sha256_file(resolve_key(path, root))
        if digest in fit_hashes:
            violations.append(
                Violation(
                    code="view_bytes_shared_fit_test",
                    detail=f"{path} has the same bytes as fit view {fit_hashes[digest]}",
                    fix="bake fit and test views on disjoint cameras",
                )
            )

    return violations


def audit_cache(
    manifest: SplitManifest, root: Path, cache_dir: Path, hash_files: bool = True
) -> list[Violation]:
    """Every check on the built suites: patch splits, benign families, banks, and views."""
    built = _built(cache_dir)
    split_of = {entry.path: entry.split for entry in manifest.entries}
    violations = [
        violation
        for suite, records in built.items()
        for violation in record_violations(suite, records, split_of)
    ]

    return violations + view_disjointness(built, root, hash_files)
