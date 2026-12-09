"""Dust II test suites: held-out patches and benign textures on cached G-buffer views.

Positives and negatives share one path: the deterministic G-buffer compositor with the Epson
matte print model, then the same post-processing. Every view a positive uses also gets benign
composites, and the first one is that positive's clean reference for detector recall.
"""

from __future__ import annotations

from collections import defaultdict
from fnmatch import fnmatchcase
from pathlib import Path

import numpy as np
import torch

from yolo_patch_forge.attacks.patch_io import load_patch_tensor
from yolo_patch_forge.config import COCO_CLASS_IDS, PrinterConfig
from yolo_patch_forge.defense.postprocess import postprocess, seed_for
from yolo_patch_forge.defense.records import SampleRecord, Suite, save_mask, save_rgb, suite_dir
from yolo_patch_forge.defense.splits import ManifestEntry, SplitManifest
from yolo_patch_forge.defense.textures import TEXTURE_FAMILIES, TEXTURE_SIZE, benign_texture
from yolo_patch_forge.sim3d.dust2_gbuffer import Dust2GBufferEoT, composite_gbuffer_batch_masked
from yolo_patch_forge.sim3d.dust2_poster_gbuffer import poster_mask_from_irradiance

FNI_BANKS = {
    "wrapped34": Path("runs/dust2_wrapped34_gbuffer_cache"),
    "chest": Path("runs/dust2_gbuffer_cache"),
}
FPI_BANK = Path("runs/dust2_poster_gbuffer_cache")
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
MASK_BOX_MARGIN = 8
PERSON_CLASS_ID = 0
_EOT = Dust2GBufferEoT(deterministic=True)


_BANK_NAMES = {path.name: name for name, path in FNI_BANKS.items()} | {FPI_BANK.name: "poster"}


def view_key(path: Path) -> str:
    """Unique view id: bank name plus file stem (banks reuse stems for the same camera)."""
    return f"{_BANK_NAMES[path.parent.name]}_{path.stem}"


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


def fni_mask(e_irrad: torch.Tensor, patch_box: list[float]) -> np.ndarray:
    """Pixels whose radiance depends on the patch, limited to the projected patch box.

    Shirt pixels near the patch catch faint bounce light from it, so the irradiance threshold
    alone would leak; the box (grown a few pixels) cuts that tail off.
    """
    lit = poster_mask_from_irradiance(e_irrad)[0].numpy() > 0.5
    height, width = lit.shape
    x1, y1, x2, y2 = (int(round(v)) for v in patch_box)
    margin = MASK_BOX_MARGIN
    inside = np.zeros_like(lit)
    inside[max(0, y1 - margin) : min(height, y2 + margin), max(0, x1 - margin) : x2 + margin] = 1

    return lit & inside


def target_class_id(entry: ManifestEntry) -> int:
    """COCO class id from a manifest family like `fpi:stop_sign:2d_eot`."""
    return COCO_CLASS_IDS[entry.family.split(":")[1].replace(" ", "_")]


def _bank_views(suite: Suite, root: Path) -> dict[str, list[Path]]:
    if suite == "dust2_fpi":
        return {"poster": sorted((root / FPI_BANK).glob("*.pt"))}

    chest = _ranked(sorted((root / FNI_BANKS["chest"]).glob("*.pt")), "chest")

    return {
        "wrapped34": sorted((root / FNI_BANKS["wrapped34"]).glob("*.pt")),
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


class _Dust2Renderer:
    def __init__(self, suite: Suite, photos: list[Path], cache_dir: Path, device: str) -> None:
        self.suite = suite
        self.fni = suite == "dust2_fni"
        self.photos = photos
        self.folder = suite_dir(suite, cache_dir)
        self.device = device
        self.printer = PrinterConfig(profile="epson_enhanced_matte")
        self.records: list[SampleRecord] = []

    def _composite(self, texture: torch.Tensor, view: dict[str, torch.Tensor]) -> np.ndarray:
        with torch.no_grad():
            frames, _ = composite_gbuffer_batch_masked(
                texture.to(self.device),
                view["l_black"][None],
                view["e_irrad"][None],
                view["uv_grid"][None],
                None,
                self.printer,
                _EOT,
            )

        scaled = frames[0].clamp(0.0, 1.0).mul(255.0).round()
        pixels = scaled.byte().permute(1, 2, 0)

        return pixels.cpu().numpy()

    def _write(self, sample_id: str, image: np.ndarray, mask: np.ndarray, **fields: object) -> None:
        image_path, mask_path = f"images/{sample_id}.png", f"masks/{sample_id}.png"
        save_rgb(postprocess(image, seed_for(self.suite, sample_id)), self.folder / image_path)
        save_mask(mask, self.folder / mask_path)
        record = SampleRecord.model_validate(
            {
                "sample_id": sample_id,
                "suite": self.suite,
                "image_path": image_path,
                "mask_path": mask_path,
                **fields,
            }
        )
        self.records.append(record)

    def render_view(self, path: Path, entries: list[ManifestEntry], root: Path) -> None:
        view = torch.load(path, map_location="cpu", weights_only=True)
        if self.fni:
            mask = fni_mask(view["e_irrad"], view["patch_box"])
        else:
            mask = view["mask"][0].numpy() > 0.5

        box = view["char_box"] if self.fni else view["patch_box"]
        view_id = view_key(path)
        shared = {
            "background_id": f"dust2:{view_id}",
            "view_id": view_id,
            "target_box_xyxy": tuple(float(v) for v in box),
        }
        for index in range(BENIGN_PER_VIEW):
            salt = (self.suite, view_id, str(index))
            family = TEXTURE_FAMILIES[seed_for(*salt) % len(TEXTURE_FAMILIES)]
            pixels = benign_texture(family, seed_for("texture", *salt), self.photos)
            texture = torch.from_numpy(pixels).permute(2, 0, 1)[None]
            texture_id = f"{self.suite}:{family}:{view_id}:{index}"
            fields = {"label": 0, "kind": "benign", "texture_id": texture_id, **shared}
            self._write(f"{view_id}__benign{index}", self._composite(texture, view), mask, **fields)

        for entry in entries:
            texture = load_patch_tensor(root / entry.path, TEXTURE_SIZE)
            fields = {
                "label": 1,
                "kind": "patch",
                "patch_key": entry.path,
                "attack_mode": "fni" if self.fni else "fpi",
                "target_class_id": PERSON_CLASS_ID if self.fni else target_class_id(entry),
                "reference_id": f"{view_id}__benign0",
                **shared,
            }
            sample_id = f"{patch_key_name(entry)}__{view_id}"
            self._write(sample_id, self._composite(texture, view), mask, **fields)


def build_dust2_suite(
    suite: Suite,
    manifest: SplitManifest,
    root: Path,
    photos: list[Path],
    cache_dir: Path,
    device: str = "cuda",
) -> list[SampleRecord]:
    """Render the Dust II FNI (`dust2_fni`) or FPI poster (`dust2_fpi`) holdout suite.

    `photos` are test-only COCO images for the `photo_crop` benign textures.
    """
    renderer = _Dust2Renderer(suite, photos, cache_dir, device)
    for path, entries in plan_views(suite, manifest, root).items():
        renderer.render_view(path, entries, root)

    return renderer.records
