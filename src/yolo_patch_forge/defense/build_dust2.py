"""v1 Dust II test suites: held-out patches and benign textures on the attack G-buffer banks.

Positives and negatives share one path (`Dust2Writer`). Every view a positive uses also gets
benign composites, and the first one is that positive's clean reference for detector recall.
v2 adds one composite per view from a test-only benign family (`__unseen<i>`), reported as its
own group so the v1 negatives, and every v1 sample, stay exactly as they were.
"""

from __future__ import annotations

from collections import defaultdict
from fnmatch import fnmatchcase
from pathlib import Path

import torch

from yolo_patch_forge.attacks.patch_io import load_patch_tensor
from yolo_patch_forge.defense.banks import bank_named, surface_target, view_key
from yolo_patch_forge.defense.dust2_render import Dust2Writer, texture_batch
from yolo_patch_forge.defense.postprocess import seed_for
from yolo_patch_forge.defense.records import SampleRecord, Suite
from yolo_patch_forge.defense.splits import ManifestEntry, SplitManifest, target_class_id
from yolo_patch_forge.defense.textures import TEXTURE_FAMILIES, TEXTURE_SIZE, any_texture
from yolo_patch_forge.defense.textures_unseen import UNSEEN_FAMILIES

FNI_PATTERNS = ("runs/hillclimb/dust2_*", "runs/suite_v4_dust2_fni/*")
FPI_PATTERNS = (
    "runs/suite_v3_epson_matte/*fpi*",
    "runs/suite_v2_hero/*fpi*",
    "runs/suite_final/*fpi*",
)
CHEST_VIEW_COUNT = 240
FNI_VIEWS_PER_PATCH = 36
FPI_VIEWS_PER_PATCH = 30
BENIGN_PER_VIEW = 2
UNSEEN_PER_VIEW = 1
PERSON_CLASS_ID = 0


def patch_key_name(entry: ManifestEntry) -> str:
    """Unique run name of a patch, e.g. `suite_v2_hero_person_fpi_3d_world`."""
    return "_".join(Path(entry.path).parts[1:-1])


def _ranked(items: list[Path], salt: str) -> list[Path]:
    return sorted(items, key=lambda path: seed_for(salt, path.stem))


def holdout_patches(manifest: SplitManifest, patterns: tuple[str, ...]) -> list[ManifestEntry]:
    """Family-holdout patches whose manifest path matches one of `patterns`."""
    return [
        entry
        for entry in manifest.entries
        if entry.split == "test_family_holdout"
        and entry.kind == "patch"
        and any(fnmatchcase(entry.path, pattern) for pattern in patterns)
    ]


def _bank_views(suite: Suite, root: Path) -> dict[str, list[Path]]:
    if suite == "dust2_fpi":
        return {"poster": sorted((root / bank_named("poster").path).glob("*.pt"))}

    chest = _ranked(sorted((root / bank_named("chest").path).glob("*.pt")), "chest")

    return {
        "wrapped34": sorted((root / bank_named("wrapped34").path).glob("*.pt")),
        "chest": sorted(chest[:CHEST_VIEW_COUNT]),
    }


def plan_views(
    suite: Suite, manifest: SplitManifest, root: Path
) -> dict[Path, list[ManifestEntry]]:
    """Each used view and the holdout patches composited on it (hash-ranked, deterministic)."""
    fni = suite == "dust2_fni"
    banks = _bank_views(suite, root)
    entries = holdout_patches(manifest, FNI_PATTERNS if fni else FPI_PATTERNS)
    per_patch = FNI_VIEWS_PER_PATCH if fni else FPI_VIEWS_PER_PATCH
    plan: dict[Path, list[ManifestEntry]] = defaultdict(list)
    for entry in entries:
        bank = "poster" if not fni else "wrapped34" if "wrapped34" in entry.path else "chest"
        for view in _ranked(banks[bank], entry.path)[:per_patch]:
            plan[view].append(entry)

    return dict(sorted(plan.items()))


def _render_view(
    writer: Dust2Writer, path: Path, entries: list[ManifestEntry], root: Path, photos: list[Path]
) -> None:
    suite = writer.suite
    fni = suite == "dust2_fni"
    view = torch.load(path, map_location="cpu", weights_only=True)
    surface = "shirt" if fni else "poster"
    mask, box = surface_target(view, surface)
    view_id = view_key(path)
    shared = {
        "background_id": f"dust2:{view_id}",
        "view_id": view_id,
        "target_box_xyxy": box,
        "surface": surface,
        "view_path": path.relative_to(root).as_posix(),
    }
    for index in range(BENIGN_PER_VIEW):
        salt = (suite, view_id, str(index))
        family = TEXTURE_FAMILIES[seed_for(*salt) % len(TEXTURE_FAMILIES)]
        texture = texture_batch(any_texture(family, seed_for("texture", *salt), photos))
        fields = {"label": 0, "kind": "benign", "texture_id": f"{suite}:{family}:{view_id}:{index}"}
        writer.write(
            f"{view_id}__benign{index}", writer.composite(texture, view), mask, **fields, **shared
        )

    for index in range(UNSEEN_PER_VIEW):
        salt = (suite, view_id, "unseen", str(index))
        family = UNSEEN_FAMILIES[seed_for(*salt) % len(UNSEEN_FAMILIES)]
        texture = texture_batch(any_texture(family, seed_for("texture", *salt), photos))
        texture_id = f"{suite}:{family}:{view_id}:u{index}"
        fields = {"label": 0, "kind": "benign", "texture_id": texture_id}
        writer.write(
            f"{view_id}__unseen{index}", writer.composite(texture, view), mask, **fields, **shared
        )

    for entry in entries:
        texture = load_patch_tensor(root / entry.path, TEXTURE_SIZE)
        fields = {
            "label": 1,
            "kind": "patch",
            "patch_key": entry.path,
            "attack_mode": "fni" if fni else "fpi",
            "target_class_id": PERSON_CLASS_ID if fni else target_class_id(entry),
            "reference_id": f"{view_id}__benign0",
        }
        sample_id = f"{patch_key_name(entry)}__{view_id}"
        writer.write(sample_id, writer.composite(texture, view), mask, **fields, **shared)


def build_dust2_suite(
    suite: Suite,
    manifest: SplitManifest,
    root: Path,
    photos: list[Path],
    cache_dir: Path,
    device: str = "cuda",
) -> list[SampleRecord]:
    """Render the Dust II FNI (`dust2_fni`) or FPI poster (`dust2_fpi`) holdout suite.

    `photos` are test-only COCO images for the `photo_crop` and `halftone_photo` textures.
    """
    writer = Dust2Writer(suite, cache_dir, device)
    for path, entries in plan_views(suite, manifest, root).items():
        _render_view(writer, path, entries, root, photos)

    return writer.records
