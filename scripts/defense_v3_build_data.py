"""Build defense v3 fit suites (pre-freeze) or test suites (post-freeze), then audit leaks."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from yolo_patch_forge.defense import v3_data as D
from yolo_patch_forge.defense.v3_schema import V3_CACHE_DIR, V3_FIT_SUITES, V3_TEST_SUITES

TEST_SUITES = (*V3_TEST_SUITES, "recorded")
CHOICES = ("fit", "test", *V3_FIT_SUITES, *TEST_SUITES)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--cache-dir", type=Path, default=V3_CACHE_DIR)
    parser.add_argument("--coco-dir", type=Path, default=D.CD)
    parser.add_argument("--recorded-dir", type=Path, default=D.RD)
    parser.add_argument("--manifest", type=Path, default=None)
    parser.add_argument("--suites", nargs="+", choices=CHOICES, default=["fit"])
    parser.add_argument("--rebuild-manifest", action="store_true")
    parser.add_argument("--no-audit", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    root = args.root.resolve()
    cache_dir = args.cache_dir if args.cache_dir.is_absolute() else root / args.cache_dir
    manifest_path = args.manifest or root / D.V3DIR / D.MANIFEST
    fit: list[str] = []
    test: list[str] = []
    for name in args.suites:
        if name == "fit":
            fit += list(V3_FIT_SUITES)
        elif name == "test":
            test += list(TEST_SUITES)
        elif name in V3_FIT_SUITES:
            fit.append(name)
        else:
            test.append(name)
    fit = list(dict.fromkeys(fit))
    test = list(dict.fromkeys(test))
    counts: dict[str, int] = {}
    manifest = None
    if manifest_path.is_file() and not args.rebuild_manifest:
        manifest = json.loads(manifest_path.read_text())
    if fit:
        counts.update(D.build_fit_suites(root, cache_dir, args.coco_dir, manifest, tuple(fit)))
        manifest = json.loads(manifest_path.read_text())
    if test:
        if not manifest_path.is_file():
            raise FileNotFoundError(
                f"missing {manifest_path}; build `--suites fit` after freeze before tests"
            )
        manifest = manifest or json.loads(manifest_path.read_text())
        counts.update(
            D.build_test_suites(
                root, cache_dir, args.coco_dir, manifest, tuple(test), args.recorded_dir
            )
        )
    for suite, count in counts.items():
        print(f"{suite}: {count} samples")
    if not args.no_audit:
        violations = D.audit_v3(cache_dir, manifest)
        for violation in violations:
            print(violation.line())
        print(f"audit: {len(violations)} violation(s)")
        if violations:
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
