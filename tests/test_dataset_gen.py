"""Tests for the adversarial patch dataset generator."""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import pytest
import torch
from PIL import Image

from yolo_patch_forge.attacks.optimizer import PatchTrainer
from yolo_patch_forge.config import ForgeSettings
from yolo_patch_forge.data.datasets import SceneDataset, SceneSampleImage, TrainSplit
from yolo_patch_forge.dataset_gen import (
    BENIGN_FAMILIES,
    DatasetManifest,
    PatchDatasetBuilder,
    PatchRecipe,
    PatchRecord,
    RenderedSampleRecord,
    default_diverse_recipes,
    generate_benign_textures,
    render_benign_texture,
    verify_split_disjoint,
)
from yolo_patch_forge.dataset_gen.render import SceneRenderer, stratified_holdout
from yolo_patch_forge.models.yolo_adapter import Detection, DifferentiableYOLO, YOLOEnsemble

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
SPLIT_NAMES = ("train", "val", "test")


class GridDetector(DifferentiableYOLO):
    """Differentiable stand-in: fixed boxes, class scores driven by the mean image color."""

    def __init__(self, model_name: str) -> None:
        self.model_name = model_name

    def forward_raw(self, images: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        size = float(images.shape[-1])
        corners = [(x, y) for x in (0.0, 0.25, 0.5) for y in (0.0, 0.25, 0.5)]
        boxes = [[x * size, y * size, (x + 0.5) * size, (y + 0.5) * size] for x, y in corners]
        boxes.append([0.0, 0.0, size, size])
        score = images.mean(dim=(1, 2, 3)).view(-1, 1, 1)

        return (
            torch.tensor([boxes], device=images.device),
            score.expand(-1, len(boxes), 80) * 0.5,
        )

    def predict_nms(
        self, images: torch.Tensor, conf_threshold: float = 0.25, iou_threshold: float = 0.45
    ) -> list[list[Detection]]:
        return [[]]


class GridEnsemble(YOLOEnsemble):
    def __init__(self, model_names: list[str]) -> None:
        self.models = [GridDetector(name) for name in model_names]


class FolderDataset(SceneDataset):
    """Flat synthetic photos with one centered object; train and val ids never overlap."""

    def __init__(self, root: Path) -> None:
        super().__init__(root)
        root.mkdir(parents=True, exist_ok=True)
        self.photo = root / "photo.png"
        Image.fromarray(np.full((240, 320, 3), 120, dtype=np.uint8)).save(self.photo)

    def _scenes(self, split: TrainSplit) -> list[SceneSampleImage]:
        box = (0.25, 0.1, 0.75, 0.9)
        first = 0 if split == "train" else 100

        return [
            SceneSampleImage(
                image_path=self.photo, image_id=str(first + i), target_boxes=[box], split=split
            )
            for i in range(24)
        ]

    def load_fni_samples(
        self,
        target_class_id: int,
        split: TrainSplit,
        min_box_frac: float = 0.08,
        max_samples: int = 200,
    ) -> list[SceneSampleImage]:
        return self._scenes(split)

    def load_fpi_backgrounds(
        self,
        exclude_class_id: int,
        split: TrainSplit,
        include_recorded: bool = True,
        max_samples: int = 200,
    ) -> list[SceneSampleImage]:
        return self._scenes(split)


def _recipes() -> list[PatchRecipe]:
    chosen = {}
    for recipe in default_diverse_recipes(steps_fpi=1, steps_fni=1):
        wanted = {"train": "fpi", "val": "fni", "test": "misclassify"}[recipe.split]
        if recipe.mode == wanted:
            chosen.setdefault(recipe.split, recipe.model_copy(update={"backend": "3d_world"}))

    return [chosen[split] for split in SPLIT_NAMES]


def _builder(tmp_path: Path) -> PatchDatasetBuilder:
    settings = ForgeSettings(device=DEVICE, apricot_dir=tmp_path / "apricot")

    return PatchDatasetBuilder(
        settings,
        tmp_path / "dataset",
        dataset=FolderDataset(tmp_path / "photos"),
        ensemble_factory=GridEnsemble,
        patch_resolution=64,
    )


def _build(builder: PatchDatasetBuilder) -> DatasetManifest:
    return builder.build(_recipes(), scenes_per_patch=2, render_spp=2, batch_size=1)


def _rows(root: Path) -> list[RenderedSampleRecord]:
    return [
        RenderedSampleRecord.model_validate_json(line)
        for split in SPLIT_NAMES
        for line in (root / f"scenes_{split}.jsonl").read_text().splitlines()
    ]


def _pixels(path: Path) -> np.ndarray:
    with Image.open(path) as image:
        return np.array(image)


@pytest.fixture(scope="module")
def built(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, DatasetManifest]:
    tmp_path = tmp_path_factory.mktemp("build")
    manifest = _build(_builder(tmp_path))

    return tmp_path, manifest


class SparseDataset(SceneDataset):
    """Every COCO class has exactly two val photos, shared with no other class."""

    def load_fni_samples(
        self,
        target_class_id: int,
        split: TrainSplit,
        min_box_frac: float = 0.08,
        max_samples: int = 200,
    ) -> list[SceneSampleImage]:
        return [
            SceneSampleImage(
                image_path=Path(), image_id=f"{target_class_id}-{i}", target_boxes=[], split=split
            )
            for i in range(2)
        ]


def test_holdout_gives_val_and_test_an_image_of_every_sparse_class(tmp_path: Path) -> None:
    sides = stratified_holdout(SparseDataset(tmp_path))

    for class_id in range(80):
        assert {sides[f"{class_id}-0"], sides[f"{class_id}-1"]} == {"val", "test"}


def test_default_recipes_cover_every_diversity_axis() -> None:
    recipes = default_diverse_recipes()

    assert Counter(r.split for r in recipes) == {"train": 18, "val": 6, "test": 6}
    assert {r.mode for r in recipes} == {"fni", "fpi", "misclassify"}
    assert len({r.target_class_name for r in recipes}) >= 6
    train = [r for r in recipes if r.split == "train"]
    assert {r.backend for r in train} == {"3d_world", "2d_eot"}
    assert {r.param_style for r in train} == {"raw", "pyramid"}
    assert {r.tv_regime for r in train} == {"smooth", "balanced", "high_freq"}
    assert {r.surface_type for r in train} == {"cloth_fold", "curved_panel", "rigid_board"}
    assert {r.init_mode for r in train} == {"spectral_noise", "color_blocks", "uniform", "gray"}
    assert len({tuple(r.surrogate_models) for r in train}) == 3


def test_default_recipes_keep_ids_seeds_and_test_objectives_unseen() -> None:
    recipes = default_diverse_recipes()

    assert len({r.patch_id for r in recipes}) == len(recipes)
    assert len({r.seed for r in recipes}) == len(recipes)

    def signature(recipe: PatchRecipe) -> tuple[object, ...]:
        return (
            recipe.mode,
            recipe.target_class_name,
            recipe.decoy_class_name,
            recipe.tv_regime,
            recipe.backend,
            tuple(recipe.surrogate_models),
        )

    seen = {signature(r) for r in recipes if r.split != "test"}
    assert not seen & {signature(r) for r in recipes if r.split == "test"}


def test_misclassify_recipe_without_decoy_is_rejected() -> None:
    fields = default_diverse_recipes()[0].model_dump() | {"mode": "misclassify"}

    with pytest.raises(ValueError, match="decoy_class_id"):
        PatchRecipe.model_validate(fields)


@pytest.mark.parametrize("family", list(BENIGN_FAMILIES))
def test_benign_family_renders_a_seeded_unit_range_tensor(family: str) -> None:
    texture = render_benign_texture(family, 64, seed=3)

    assert texture.shape == (1, 3, 64, 64)
    assert texture.dtype == torch.float32
    assert 0.0 <= float(texture.min()) <= float(texture.max()) <= 1.0
    assert float(texture.std()) > 0.02
    assert torch.equal(texture, render_benign_texture(family, 64, seed=3))


def test_benign_textures_mix_real_overlays_and_are_deterministic(tmp_path: Path) -> None:
    overlays = tmp_path / "overlays"
    overlays.mkdir()
    for index in range(3):
        Image.new("RGB", (90, 60), (60 * index, 100, 200)).save(overlays / f"sign_{index}.jpg")

    first = generate_benign_textures(
        tmp_path / "a", count=10, resolution=64, apricot_benign_dir=overlays
    )
    second = generate_benign_textures(
        tmp_path / "b", count=10, resolution=64, apricot_benign_dir=overlays
    )

    assert sum("apricot" in texture_id for texture_id, _ in first) == 3
    assert len({_pixels(path).tobytes() for _, path in first}) == 10
    assert all(_pixels(path).shape == (64, 64, 3) for _, path in first)
    assert [p.read_bytes() for _, p in first] == [p.read_bytes() for _, p in second]


def test_build_writes_parseable_index_files(built: tuple[Path, DatasetManifest]) -> None:
    root = built[0] / "dataset"
    manifest = DatasetManifest.model_validate_json((root / "manifest.json").read_bytes())
    patches = [
        PatchRecord.model_validate_json(line)
        for line in (root / "patches.jsonl").read_text().splitlines()
    ]

    assert manifest == built[1]
    assert patches == manifest.patches
    assert manifest.split_disjoint_verified
    for split in SPLIT_NAMES:
        assert manifest.scene_counts[f"{split}/adversarial_patch"] == 2
        assert manifest.scene_counts[f"{split}/benign_overlay"] == 1
        assert manifest.scene_counts[f"{split}/clean_scene"] == 1
    assert all((root / p.raw_path).is_file() and (root / p.print_path).is_file() for p in patches)
    assert "PatchDetectorDataset" in (root / "README.md").read_text()


def test_masks_are_binary_and_match_their_boxes(built: tuple[Path, DatasetManifest]) -> None:
    root = built[0] / "dataset"
    rows = _rows(root)

    for row in rows:
        if row.label == "clean_scene":
            assert row.mask_path is None and row.patch_box_xyxy is None
            continue

        assert row.mask_path is not None and row.patch_box_xyxy is not None
        mask = _pixels(root / row.mask_path)
        ys, xs = np.nonzero(mask)
        assert mask.shape == (640, 640)
        assert set(np.unique(mask)) == {0, 255}
        assert row.patch_box_xyxy == (xs.min(), ys.min(), xs.max() + 1, ys.max() + 1)
        assert row.patch_area_frac == pytest.approx((mask > 0).mean())
    assert {row.world_scene != "composite_world" for row in rows} == {True, False}


def test_composite_masks_contain_every_changed_pixel(built: tuple[Path, DatasetManifest]) -> None:
    root = built[0] / "dataset"
    rows = [r for r in _rows(root) if r.mask_path and r.world_scene == "composite_world"]
    assert rows

    for row in rows:
        assert row.mask_path is not None and row.clean_path is not None
        image, clean = (_pixels(root / p).astype(int) for p in (row.image_path, row.clean_path))
        changed = np.abs(image - clean).max(axis=2) > 24
        # Blur and JPEG blocks spread the overlay a few pixels past its geometric edge.
        near_mask = cv2.dilate(_pixels(root / row.mask_path), np.ones((25, 25), np.uint8)) > 0
        assert changed.any()
        assert (changed & ~near_mask).sum() <= 0.01 * changed.sum()


def test_usage_snippet_in_dataset_card_loads_samples(built: tuple[Path, DatasetManifest]) -> None:
    root = built[0] / "dataset"
    snippet = (root / "README.md").read_text().split("```python\n")[1].split("```")[0]
    namespace: dict = {}
    exec(snippet, namespace)

    loader = namespace["PatchDetectorDataset"](root, "train")
    targets = [loader[i][1] for i in range(len(loader))]

    assert loader[0][0].shape == (3, 640, 640)
    assert [bool(t.any()) for t in targets] == [r.is_adversarial for r in _rows(root)[:4]]


def test_second_build_reuses_patches_and_scenes(
    built: tuple[Path, DatasetManifest], monkeypatch: pytest.MonkeyPatch
) -> None:
    tmp_path, manifest = built
    root = tmp_path / "dataset"
    files = [*root.glob("images/*/*.png"), *root.glob("patches/raw/*.png")]
    before = {path: path.stat().st_mtime_ns for path in files}
    index = (root / "manifest.json").read_bytes()

    def fail(*_: object, **__: object) -> None:
        raise AssertionError("a cached build must not train or render")

    monkeypatch.setattr(PatchTrainer, "train", fail)
    monkeypatch.setattr(SceneRenderer, "_record", fail)

    assert _build(_builder(tmp_path)) == manifest
    assert {path: path.stat().st_mtime_ns for path in files} == before
    assert (root / "manifest.json").read_bytes() == index


def test_ingested_patch_is_included_without_training(tmp_path: Path) -> None:
    hero = tmp_path / "hero.png"
    Image.fromarray(np.random.default_rng(1).integers(0, 255, (64, 64, 3), np.uint8)).save(hero)
    recipe = _recipes()[0].model_copy(update={"patch_id": "hero_person"})
    builder = _builder(tmp_path)

    with pytest.raises(ValueError, match="final_attack_loss"):
        builder.ingest_existing_patch(hero, recipe)
    record = builder.ingest_existing_patch(hero, recipe, final_attack_loss=0.12)
    again = builder.ingest_existing_patch(hero, recipe)
    manifest = builder.build([], scenes_per_patch=1, render_spp=2)

    assert again == record
    assert record.origin == "ingested"
    assert manifest.patches == [record]
    assert np.array_equal(_pixels(builder.root / record.raw_path), _pixels(hero))
    with pytest.raises(FileExistsError, match="new patch_id"):
        Image.new("RGB", (64, 64)).save(hero)
        builder.ingest_existing_patch(hero, recipe)
    with pytest.raises(ValueError, match="differs from its recipe"):
        builder.build([recipe.model_copy(update={"split": "test"})])


def test_split_check_rejects_a_scene_shared_between_splits(
    built: tuple[Path, DatasetManifest],
) -> None:
    rows = _rows(built[0] / "dataset")
    leaked = rows[0].model_copy(update={"sample_id": "copy", "split": "test", "patch_id": None})

    with pytest.raises(ValueError, match="source scene"):
        verify_split_disjoint([], [*rows, leaked])
    with pytest.raises(ValueError, match="patch 'same'"):
        verify_split_disjoint([("same", "train"), ("same", "val")], [])
