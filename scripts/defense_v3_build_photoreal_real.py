"""Build the leak-free real photoreal compositor dataset for defense v3."""

from __future__ import annotations

import argparse
import os
import sys
from collections import Counter
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""

from yolo_patch_forge.defense import v3_schema as S  # noqa: E402
from yolo_patch_forge.defense.leak_audit import FROZEN_OPERATING_POINTS  # noqa: E402
from yolo_patch_forge.defense.v3_photoreal_bridge import (  # noqa: E402
    MANIFEST_NAME,
    MODE_FIELDS,
    PHOTOREAL_INDEX_NAME,
    audit_photoreal_real,
    build_photoreal_real,
)
from yolo_patch_forge.photoreal.config import PhotoSplitConfig  # noqa: E402

SUITE_CHOICES = ("fit", "test", *S.V3_FIT_SUITES, "photoreal_test")


def _resolve(root: Path, value: Path) -> Path:
    return value if value.is_absolute() else root / value


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--cache-dir", type=Path, default=S.V3_CACHE_DIR)
    parser.add_argument("--manifest", type=Path, default=None)
    parser.add_argument("--split-path", type=Path, default=None)
    parser.add_argument("--coco-dir", type=Path, default=None)
    parser.add_argument("--drapes-dir", type=Path, default=Path("runs/photoreal/drapes"))
    parser.add_argument("--suites", nargs="+", choices=SUITE_CHOICES, default=["fit"])
    parser.add_argument("--limit-per-split", type=int, default=None)
    parser.add_argument("--allow-post-freeze", action="store_true")
    parser.add_argument("--no-audit", action="store_true")

    return parser.parse_args(argv)


def _expand(suites: list[str]) -> list[str]:
    expanded: list[str] = []
    for name in suites:
        if name == "fit":
            expanded.extend(S.V3_FIT_SUITES)
        elif name == "test":
            expanded.append("photoreal_test")
        else:
            expanded.append(name)

    return list(dict.fromkeys(expanded))


def _summary(records: list[S.V3SampleRecord], suites: list[str]) -> None:
    counts: dict[str, Counter[str]] = {suite: Counter() for suite in suites}
    for record in records:
        mode = (record.view_id or "").split(":")[-1]
        counts[record.suite][f"{mode}:{'pos' if record.label else 'neg'}"] += 1
    for suite in suites:
        suite_records = [r for r in records if r.suite == suite]
        pos = sum(1 for r in suite_records if r.label)
        print(f"{suite}: {len(suite_records)} samples ({pos} pos, {len(suite_records) - pos} neg)")
        for mode in MODE_FIELDS:
            p = counts[suite][f"{mode}:pos"]
            n = counts[suite][f"{mode}:neg"]
            print(f"  {mode}: {p} pos, {n} neg")


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    root = args.root.resolve()
    suites = _expand(args.suites)
    frozen_path = root / S.DEFENSE_V3_DIR / FROZEN_OPERATING_POINTS
    if "photoreal_test" in suites and (not args.allow_post_freeze or not frozen_path.is_file()):
        print(
            f"refusing photoreal_test: requires --allow-post-freeze and {frozen_path}",
            file=sys.stderr,
        )
        return 2
    cache_dir = _resolve(root, args.cache_dir)
    manifest_path = (
        _resolve(root, args.manifest) if args.manifest else root / S.DEFENSE_V3_DIR / MANIFEST_NAME
    )
    defaults = PhotoSplitConfig()
    split_cfg = PhotoSplitConfig(
        split_path=_resolve(root, args.split_path or defaults.split_path),
        coco_dir=_resolve(root, args.coco_dir or defaults.coco_dir),
    )
    drapes_dir = _resolve(root, args.drapes_dir)
    index_path = cache_dir / PHOTOREAL_INDEX_NAME
    records = build_photoreal_real(
        suites=suites,
        cache_dir=cache_dir,
        index_path=index_path,
        manifest_path=manifest_path,
        split_cfg=split_cfg,
        drapes_dir=drapes_dir,
        limit_per_split=args.limit_per_split,
    )
    _summary(records, suites)
    if args.no_audit:
        return 0
    violations = audit_photoreal_real(index_path, manifest_path)
    for violation in violations:
        print(violation)
    print(f"audit: {len(violations)} violation(s)")

    return 1 if violations else 0


if __name__ == "__main__":
    raise SystemExit(main())
