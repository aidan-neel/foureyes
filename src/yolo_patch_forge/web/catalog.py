"""Confined lookup of files served from `runs/` and the built frontend."""

from __future__ import annotations

import os
import re
from pathlib import Path

ARTIFACT_SUFFIXES = frozenset({".png", ".pdf", ".json", ".md", ".tsv", ".zip"})

_SUITE_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]*")


class UnsafePathError(ValueError):
    """A requested path tries to leave the folder it is served from."""


class NotFoundError(LookupError):
    """The requested patch or file does not exist."""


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
