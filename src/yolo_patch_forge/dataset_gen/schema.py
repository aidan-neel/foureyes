"""Dataset records, the split-leakage check, and the dataset card."""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable
from typing import Literal, Self

from pydantic import BaseModel, Field, model_validator

from yolo_patch_forge.config import (
    InitMode,
    ParamStyle,
    PatchMode,
    SimBackend,
    SurfaceType,
    WorldSceneType,
)

DatasetSplit = Literal["train", "val", "test"]
TvRegime = Literal["smooth", "balanced", "high_freq"]
SceneLabel = Literal["adversarial_patch", "benign_overlay", "clean_scene"]
PatchOrigin = Literal["trained", "ingested"]

SPLITS: tuple[DatasetSplit, ...] = ("train", "val", "test")


class PatchRecipe(BaseModel):
    """One adversarial patch to synthesize."""

    patch_id: str = Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")
    split: DatasetSplit
    mode: PatchMode
    target_class_name: str
    target_class_id: int
    decoy_class_name: str | None = None
    decoy_class_id: int | None = None
    backend: SimBackend
    param_style: ParamStyle
    tv_regime: TvRegime
    surface_type: SurfaceType
    surrogate_models: list[str] = Field(min_length=1)
    init_mode: InitMode
    seed: int
    steps: int = Field(ge=1)
    curriculum: bool = True
    ema_decay: float = Field(default=0.98, ge=0.0, lt=1.0)
    patch_scale_range: tuple[float, float] = (0.28, 0.45)

    @model_validator(mode="after")
    def _require_decoy_for_misclassify(self) -> Self:
        if self.mode == "misclassify" and self.decoy_class_id is None:
            raise ValueError(
                f"recipe {self.patch_id!r} uses misclassify mode; set decoy_class_id and name"
            )
        return self


class PatchRecord(PatchRecipe):
    """A generated patch: its recipe, files (relative to the dataset root), and metrics."""

    origin: PatchOrigin = "trained"
    raw_path: str
    print_path: str
    tv_loss: float
    nps_loss: float
    final_attack_loss: float
    eval_asr_primary: float | None = None
    eval_mean_conf_primary: float | None = None


class RenderedSampleRecord(BaseModel):
    """One rendered image for patch-detector training; paths are relative to the dataset root."""

    sample_id: str
    split: DatasetSplit
    is_adversarial: bool
    label: SceneLabel
    patch_id: str | None
    attack_mode: PatchMode | None
    target_class_name: str | None
    source_scene_id: str
    world_scene: WorldSceneType
    surface_type: SurfaceType | None
    lighting: str
    distance_m: float
    azimuth_deg: float
    elevation_deg: float
    image_path: str
    clean_path: str | None
    mask_path: str | None
    patch_box_xyxy: tuple[float, float, float, float] | None
    patch_area_frac: float
    clean_target_dets: int
    patched_target_dets: int
    attack_succeeded: bool | None


class DatasetManifest(BaseModel):
    """Top-level description of a built dataset; `scene_counts` is keyed `<split>/<label>`."""

    dataset_name: str
    version: str
    created_at: str
    patch_count: int
    benign_texture_count: int
    scene_counts: dict[str, int]
    split_disjoint_verified: bool
    patches: list[PatchRecord]


def verify_split_disjoint(
    patch_keys: Iterable[tuple[str, DatasetSplit]],
    samples: Iterable[RenderedSampleRecord],
) -> bool:
    """Raise when a patch (by id or pixel digest) or a source scene appears in two splits."""
    samples = list(samples)
    patch_pairs = list(patch_keys) + [(s.patch_id, s.split) for s in samples if s.patch_id]
    scene_pairs = [(s.source_scene_id, s.split) for s in samples]

    for kind, pairs in (("patch", patch_pairs), ("source scene", scene_pairs)):
        owner: dict[str, DatasetSplit] = {}
        for key, split in pairs:
            first = owner.setdefault(key, split)
            if first != split:
                raise ValueError(
                    f"{kind} {key!r} leaks between the {first!r} and {split!r} splits; "
                    "give each split its own patches and scenes, then rebuild"
                )

    return True


_USAGE = """```python
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset


class PatchDetectorDataset(Dataset):
    def __init__(self, root, split):
        self.root = Path(root)
        lines = (self.root / f"scenes_{split}.jsonl").read_text().splitlines()
        self.rows = [json.loads(line) for line in lines]

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        image = np.array(Image.open(self.root / row["image_path"]).convert("RGB"))
        mask = np.zeros(image.shape[:2], dtype=np.uint8)
        if row["mask_path"] and row["is_adversarial"]:
            mask = np.array(Image.open(self.root / row["mask_path"]))

        pixels = torch.from_numpy(image).permute(2, 0, 1).float() / 255.0
        target = torch.from_numpy(mask > 127).float().unsqueeze(0)
        return pixels, target
```"""


def _table(header: list[str], rows: list[list[str]]) -> str:
    lines = [header, ["---"] * len(header), *rows]

    return "\n".join(f"| {' | '.join(cells)} |" for cells in lines)


def dataset_card(manifest: DatasetManifest) -> str:
    """The README.md of a built dataset."""
    labels = ("adversarial_patch", "benign_overlay", "clean_scene")
    scene_rows = [
        [split, *(str(manifest.scene_counts.get(f"{split}/{label}", 0)) for label in labels)]
        for split in SPLITS
    ]
    patches = Counter((p.target_class_name, p.split) for p in manifest.patches)
    class_rows = [
        [name, *(str(patches[name, split]) for split in SPLITS)]
        for name in sorted({p.target_class_name for p in manifest.patches})
    ]
    modes = Counter(p.mode for p in manifest.patches)

    return f"""# {manifest.dataset_name}

Rendered adversarial patches, benign overlays, and clean scenes for training patch detectors.
Version {manifest.version}, created {manifest.created_at}.
{manifest.patch_count} patches ({", ".join(f"{m}: {n}" for m, n in sorted(modes.items()))}) and
{manifest.benign_texture_count} benign textures.

## Scenes per split

{_table(["split", *labels], scene_rows)}

No patch or source scene appears in two splits. The test patches are never seen in training.

## Patches per target class

{_table(["target class", *SPLITS], class_rows)}

## Files

- `scenes_<split>.jsonl`: one record per image. All paths are relative to this folder.
- `patches.jsonl`: recipe and metrics for every patch.
- `images/`, `clean/`: the rendered frame and its paired frame without the overlay.
- `masks/`: single-channel PNG, 255 on overlay pixels and 0 elsewhere, same size as the image.

`benign_overlay` samples also have a mask. It marks a harmless graphic, so a detector must treat
it as negative. Use the mask as a positive target only when `is_adversarial` is true.

`patch_box_xyxy` is the tight box of the mask in pixels. Detection counts and `attack_succeeded`
come from one fixed YOLO detector and are measured only on adversarial samples. They are 0 and
null for the others. `attack_succeeded` is also null when the clean frame already decides it.

## Usage

{_USAGE}
"""
