"""Frozen Dust II poster FPI benchmark results, as `scripts/bench_dust2_fpi.py` saves them."""

from __future__ import annotations

import logging
import re
from collections import defaultdict
from pathlib import Path
from urllib.parse import quote

from pydantic import BaseModel, ValidationError

from yolo_patch_forge.web.schemas import FpiBenchItem, FpiRange

logger = logging.getLogger(__name__)

FPI_DIR = "fpi"
GRAY_CONTROL = "gray_control"
_FAR = re.compile(r"(?:^|_)far(?:_|$)")


class FpiBenchFile(BaseModel):
    """The `--save-json` output of the frozen poster benchmark."""

    patch: str
    scenes: int
    spp: int
    primary_hit_rate_trained: float
    hit_rate: dict[str, float]
    control_hit_rate: dict[str, float]
    mean_on_poster_conf: dict[str, float]
    per_mount_hits: dict[str, dict[str, int]]


def _range(path: Path) -> FpiRange:
    """The script records near or far only through `--far`, so runs name it in the file."""
    return "far" if _FAR.search(path.stem) else "near"


def _item(runs_dir: Path, path: Path, bench: FpiBenchFile) -> FpiBenchItem:
    relpath = path.relative_to(runs_dir / FPI_DIR).as_posix()

    return FpiBenchItem(
        range=_range(path),
        json_url=f"/api/artifacts/{FPI_DIR}/{quote(relpath)}",
        scenes=bench.scenes,
        spp=bench.spp,
        primary_hit_rate=bench.primary_hit_rate_trained,
        hit_rate=bench.hit_rate,
        control_hit_rate=bench.control_hit_rate,
        mean_on_poster_conf=bench.mean_on_poster_conf,
        per_mount_hits=bench.per_mount_hits,
    )


def bench_index(runs_dir: Path) -> dict[Path, list[FpiBenchItem]]:
    """Poster bench runs under `runs/fpi/`, keyed by the resolved patch PNG they measured."""
    root = runs_dir / FPI_DIR
    if not root.is_dir():
        return {}

    index: dict[Path, list[FpiBenchItem]] = defaultdict(list)
    for path in sorted(root.rglob("*.json")):
        try:
            bench = FpiBenchFile.model_validate_json(path.read_bytes())
        except ValidationError:
            logger.debug("Skipping %s: not a poster bench result", path)
            continue

        if bench.patch == GRAY_CONTROL:
            continue

        patch = Path(bench.patch)
        if not patch.is_absolute():
            patch = runs_dir.parent / patch
        index[patch.resolve()].append(_item(runs_dir, path, bench))

    for items in index.values():
        items.sort(key=lambda item: item.range != "near")

    return index
