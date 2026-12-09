"""Dust II samples for the fit splits and the fresh test suite, on the defense's own banks.

Every patch of a split is printed on both surfaces (the shirt and the poster) whatever its
objective, on views of that split's banks only. Every view a positive uses also gets benign
composites through the same path, and the first is the view's clean reference. Train composites
get a seeded texture turn/mirror and photometric EoT; val and test are deterministic.
"""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from yolo_patch_forge.attacks.patch_io import load_patch_tensor
from yolo_patch_forge.defense.banks import (
    FIT_BANKS,
    FRESH_TEST_BANKS,
    bank_named,
    bank_views,
    surface_target,
    view_key,
)
from yolo_patch_forge.defense.dust2_render import (
    DETERMINISTIC_EOT,
    TRAIN_EOT,
    Dust2Writer,
    augment_texture,
    texture_batch,
)
from yolo_patch_forge.defense.postprocess import seed_for
from yolo_patch_forge.defense.records import SampleRecord, Suite
from yolo_patch_forge.defense.splits import (
    ManifestEntry,
    Split,
    SplitManifest,
    patch_slug,
    target_class_id,
)
from yolo_patch_forge.defense.textures import (
    HARD_FAMILIES,
    TEXTURE_FAMILIES,
    TEXTURE_SIZE,
    any_texture,
)
from yolo_patch_forge.defense.textures_unseen import UNSEEN_FAMILIES

TRAIN_VIEWS_PER_PATCH = 32
BENIGN_PER_VIEW: dict[Suite, int] = {"train": 12, "val": 8, "dust2_fresh": 4}
UNSEEN_PER_VIEW: dict[Suite, int] = {"train": 0, "val": 0, "dust2_fresh": 4}
HARD_FAMILY_WEIGHT = 2.5
_SUITE_SPLIT: dict[Suite, Split] = {"train": "train", "val": "val", "dust2_fresh": "test_fresh"}


def split_patches(manifest: SplitManifest, split: Split) -> list[ManifestEntry]:
    """Every patch whose whole lineage sits in `split`."""
    return [e for e in manifest.entries if e.split == split and e.kind == "patch"]


def _bank_names(suite: Suite) -> tuple[str, str]:
    return FRESH_TEST_BANKS if suite == "dust2_fresh" else FIT_BANKS[suite]


def plan_views(
    suite: Suite, entries: list[ManifestEntry], root: Path
) -> dict[Path, list[ManifestEntry]]:
    """Views each patch is printed on: a hash-ranked subset per surface for train, all views
    for val and the fresh test."""
    plan: dict[Path, list[ManifestEntry]] = defaultdict(list)
    for name in _bank_names(suite):
        views = bank_views(bank_named(name), root)
        for entry in entries:
            ranked = sorted(views, key=lambda path: seed_for(suite, entry.path, path.stem))
            chosen = ranked[:TRAIN_VIEWS_PER_PATCH] if suite == "train" else ranked
            for view in chosen:
                plan[view].append(entry)

    return dict(sorted(plan.items()))


def benign_families(suite: Suite, view_id: str) -> list[str]:
    """Seen families for a view's benign composites; train oversamples the hard families."""
    weights = np.ones(len(TEXTURE_FAMILIES))
    if suite == "train":
        weights[[TEXTURE_FAMILIES.index(f) for f in HARD_FAMILIES]] = HARD_FAMILY_WEIGHT

    rng = np.random.default_rng(seed_for(suite, view_id, "families"))
    picks = rng.choice(
        len(TEXTURE_FAMILIES), size=BENIGN_PER_VIEW[suite], p=weights / weights.sum()
    )
    unseen = [
        UNSEEN_FAMILIES[seed_for(suite, view_id, "unseen", str(i)) % len(UNSEEN_FAMILIES)]
        for i in range(UNSEEN_PER_VIEW[suite])
    ]

    return [TEXTURE_FAMILIES[i] for i in picks] + unseen


class _FitRenderer:
    def __init__(self, suite: Suite, root: Path, photos: list[Path], cache_dir: Path, device: str):
        eot = TRAIN_EOT if suite == "train" else DETERMINISTIC_EOT
        self.writer = Dust2Writer(suite, cache_dir, device, eot)
        self.suite = suite
        self.root = root
        self.photos = photos

    def _texture(self, pixels: torch.Tensor, *salt: str) -> torch.Tensor:
        if self.suite != "train":
            return pixels

        return augment_texture(pixels, seed_for(self.suite, "turn", *salt))

    def render_view(self, path: Path, entries: list[ManifestEntry]) -> None:
        suite, writer = self.suite, self.writer
        view = torch.load(path, map_location="cpu", weights_only=True)
        surface = bank_named(path.parent.name).surface
        mask, box = surface_target(view, surface)
        view_id = view_key(path)
        shared = {
            "background_id": f"dust2:{view_id}",
            "view_id": view_id,
            "target_box_xyxy": box,
            "surface": surface,
            "view_path": path.relative_to(self.root).as_posix(),
        }
        for index, family in enumerate(benign_families(suite, view_id)):
            sample_id = f"{view_id}__benign{index}"
            pixels = any_texture(
                family, seed_for("texture", suite, view_id, str(index)), self.photos
            )
            texture = self._texture(texture_batch(pixels), sample_id)
            image = writer.composite(texture, view, seed_for(suite, "eot", sample_id))
            texture_id = f"{suite}:{family}:{view_id}:{index}"
            writer.write(
                sample_id, image, mask, label=0, kind="benign", texture_id=texture_id, **shared
            )

        for entry in entries:
            sample_id = f"{patch_slug(entry)}__{view_id}"
            texture = self._texture(
                load_patch_tensor(self.root / entry.path, TEXTURE_SIZE), sample_id
            )
            image = writer.composite(texture, view, seed_for(suite, "eot", sample_id))
            fields = {
                "label": 1,
                "kind": "patch",
                "patch_key": entry.path,
                "attack_mode": entry.family.split(":")[0],
                "target_class_id": target_class_id(entry),
                "reference_id": f"{view_id}__benign0",
            }
            writer.write(sample_id, image, mask, **fields, **shared)


def build_dust2_split(
    suite: Suite,
    manifest: SplitManifest,
    root: Path,
    photos: list[Path],
    cache_dir: Path,
    device: str = "cuda",
) -> list[SampleRecord]:
    """Dust II composites for `train`, `val` (fit banks), or `dust2_fresh` (fresh test banks).

    `photos` must come from the same split's COCO pool as the suite.
    """
    renderer = _FitRenderer(suite, root, photos, cache_dir, device)
    entries = split_patches(manifest, _SUITE_SPLIT[suite])
    if not entries:
        raise ValueError(f"no {_SUITE_SPLIT[suite]} patches in the manifest for {suite}")

    for path, planned in plan_views(suite, entries, root).items():
        renderer.render_view(path, planned)

    return renderer.writer.records
