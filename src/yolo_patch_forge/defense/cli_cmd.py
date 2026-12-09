"""`defense` CLI: build the grouped split manifest and audit it for leaks."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

from yolo_patch_forge.config import ForgeSettings
from yolo_patch_forge.defense.cli_pipeline import register_pipeline_commands
from yolo_patch_forge.defense.leak_audit import audit_manifest, v1_view
from yolo_patch_forge.defense.leak_audit_v2 import (
    audit_cache,
    fresh_split_loosened,
    pinned_split_changes,
)
from yolo_patch_forge.defense.records import CACHE_DIR, DEFENSE_DIR, V1_DEFENSE_DIR
from yolo_patch_forge.defense.sources import (
    YOLO_PATCH_LENS_CAL_PATCH_IDS,
    PatchSource,
    discover_apricot,
    discover_recorded,
    discover_run_patches,
    discover_v1_backgrounds,
    discover_v1_patches,
)
from yolo_patch_forge.defense.splits import (
    SPLIT_ORDER,
    Split,
    SplitManifest,
    build_split_manifest,
    compute_features,
    load_manifest,
    pinned_splits,
    write_manifest,
)

_V1_DATASET = Path("datasets/patch_forge_v1")
_MANIFEST = DEFENSE_DIR / "split_manifest.json"
_PINNED = V1_DEFENSE_DIR / "split_manifest.json"


def register_defense_subcommand(
    subparsers: argparse._SubParsersAction[argparse.ArgumentParser],
) -> None:
    """Register `defense split`, `defense audit`, and the detector pipeline commands."""
    defense = subparsers.add_parser("defense", help="leak-free splits for patch defenses")
    actions = defense.add_subparsers(dest="defense_command", required=True)

    split = actions.add_parser("split", help="build the lineage-grouped split manifest")
    split.add_argument("--out", type=Path, default=_MANIFEST)
    split.add_argument("--root", type=Path, default=Path.cwd())
    split.add_argument("--runs-dir", type=Path, help="defaults to YPF_RUNS_DIR")
    split.add_argument("--v1-dataset", type=Path, default=_V1_DATASET)
    split.add_argument("--apricot-dir", type=Path, help="defaults to YPF_APRICOT_DIR")
    split.add_argument("--recorded-dir", type=Path, help="defaults to YPF_RECORDED_DIR")
    split.add_argument(
        "--apricot-cal-patch-ids",
        type=int,
        nargs="+",
        default=list(YOLO_PATCH_LENS_CAL_PATCH_IDS),
        help="APRICOT patch ids yolo-patch-lens calibrated on",
    )
    split.add_argument(
        "--pin-manifest",
        type=Path,
        default=_PINNED,
        help="earlier manifest whose patches keep their split ('none' to pin nothing)",
    )
    split.set_defaults(handler=run_split_command)

    audit = actions.add_parser("audit", help="fail when any split can see another's data")
    audit.add_argument("--manifest", type=Path, default=_MANIFEST)
    audit.add_argument("--root", type=Path, default=Path.cwd())
    audit.add_argument(
        "--view",
        choices=("manifest", "v1"),
        default="manifest",
        help="v1 audits patch_forge_v1's original split assignment instead",
    )
    audit.add_argument("--pin-manifest", type=Path, default=_PINNED)
    audit.add_argument("--cache-dir", type=Path, default=CACHE_DIR)
    audit.add_argument(
        "--skip-view-hashes", action="store_true", help="compare view paths and ids only"
    )
    audit.set_defaults(handler=run_audit_command)
    register_pipeline_commands(actions)


def _collect_sources(args: argparse.Namespace, settings: ForgeSettings) -> list[PatchSource]:
    root = args.root.resolve()
    sources = discover_run_patches(args.runs_dir or settings.runs_dir, root)
    sources += discover_v1_patches(root / args.v1_dataset, root)
    apricot_dir = args.apricot_dir or settings.apricot_dir
    if apricot_dir.is_dir():
        sources += discover_apricot(apricot_dir, tuple(args.apricot_cal_patch_ids))

    recorded_dir = args.recorded_dir or settings.recorded_dir
    if recorded_dir.is_dir():
        sources += discover_recorded(recorded_dir)

    return sources


def _summary(manifest: SplitManifest) -> list[str]:
    splits = Counter(entry.split for entry in manifest.entries)
    lineages = {
        split: {e.lineage_id for e in manifest.entries if e.split == split} for split in splits
    }
    sizes = Counter(entry.lineage_id for entry in manifest.entries if entry.kind == "patch")
    contaminated = sum(entry.contaminated_reused for entry in manifest.entries)
    lines = [
        f"{split}: {splits[split]} entries in {len(lineages[split])} lineages"
        for split in SPLIT_ORDER
        if split in splits
    ]
    histogram = Counter(sizes.values())
    lines.append(
        "patch lineage sizes: "
        + ", ".join(f"{size}x{histogram[size]}" for size in sorted(histogram, reverse=True))
    )
    lines.append(f"contaminated_reused external entries: {contaminated}")

    return lines


def _pinned(path: Path) -> dict[str, Split]:
    if path.as_posix() == "none":
        return {}

    return pinned_splits(load_manifest(path))


def run_split_command(args: argparse.Namespace, settings: ForgeSettings) -> None:
    """Discover every patch and external photo, group lineages, and write the manifest."""
    root = args.root.resolve()
    sources = _collect_sources(args, settings)
    features = compute_features(sources, root)
    backgrounds = discover_v1_backgrounds(root / args.v1_dataset)
    pinned = _pinned(args.pin_manifest)
    manifest = build_split_manifest(sources, backgrounds, features, pinned)
    write_manifest(manifest, args.out)

    print("\n".join([f"Split manifest: {args.out}", *_summary(manifest)]))


def run_audit_command(args: argparse.Namespace, settings: ForgeSettings) -> None:
    """Print every leak in one line each; raise so the CLI exits non-zero when any exist."""
    manifest = load_manifest(args.manifest)
    if args.view == "v1":
        manifest = v1_view(manifest)

    root = args.root.resolve()
    violations = audit_manifest(manifest, root, args.manifest.parent)
    if args.view == "manifest":
        violations += pinned_split_changes(manifest, _pinned(args.pin_manifest))
        violations += fresh_split_loosened(manifest)
        violations += audit_cache(manifest, root, args.cache_dir, not args.skip_view_hashes)
    if violations:
        print("\n".join(violation.line() for violation in violations), flush=True)

    if violations:
        codes = Counter(violation.code for violation in violations)
        breakdown = ", ".join(f"{code}={count}" for code, count in sorted(codes.items()))
        raise ValueError(
            f"leak audit ({args.view} view) found {len(violations)} violations ({breakdown}); "
            "fix each line above and rerun `yolo-patch-forge defense audit`"
        )

    print(f"Leak audit ({args.view} view): clean, {len(manifest.entries)} entries checked")
