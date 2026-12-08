"""Idempotent dataset build: train or reuse patches, render paired 3D scenes, write the manifest."""

from __future__ import annotations

import logging
from collections import Counter
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path

import torch
from pydantic import TypeAdapter

from yolo_patch_forge.attacks.losses import compute_nps_loss, compute_tv_loss
from yolo_patch_forge.attacks.optimizer import (
    PatchTrainer,
    TrainStepMetrics,
    load_patch_tensor,
    save_patch_pngs,
)
from yolo_patch_forge.config import (
    COCO_CLASS_IDS,
    CameraCalibrationProfile,
    EvalConfig,
    ForgeSettings,
    InitMode,
    LossWeights,
    MaterialConfig,
    ParamStyle,
    PatchMode,
    PrinterConfig,
    Sim3DConfig,
    SimBackend,
    SurfaceType,
    TrainConfig,
)
from yolo_patch_forge.data.datasets import SceneDataset
from yolo_patch_forge.dataset_gen.benign import generate_benign_textures
from yolo_patch_forge.dataset_gen.render import SceneRenderer, digest, plan_jobs, write_text
from yolo_patch_forge.dataset_gen.schema import (
    SPLITS,
    DatasetManifest,
    DatasetSplit,
    PatchOrigin,
    PatchRecipe,
    PatchRecord,
    RenderedSampleRecord,
    TvRegime,
    dataset_card,
    verify_split_disjoint,
)
from yolo_patch_forge.eval.bench3d import Physical3DBenchmark
from yolo_patch_forge.models.yolo_adapter import DifferentiableYOLO, YOLOEnsemble
from yolo_patch_forge.sim3d.mitsuba_world import MitsubaWorldSimulator

__all__ = ["PatchDatasetBuilder", "default_diverse_recipes"]

logger = logging.getLogger(__name__)

_VERSION = "1.0.0"
_PRIMARY_MODEL = "yolo11n.pt"
_BENIGN_COUNT = 30
_TV_WEIGHTS: dict[TvRegime, float] = {"smooth": 0.6, "balanced": 0.25, "high_freq": 0.02}

_V11 = ["yolo11n.pt"]
_V8 = ["yolov8n.pt"]
_BOTH = ["yolo11n.pt", "yolov8n.pt"]
_ON_OBJECT_SCALE = (0.55, 0.74)

# mode, target or "target>decoy", backend, params, TV regime, surface, surrogates, init
type _Row = tuple[
    PatchMode, str, SimBackend, ParamStyle, TvRegime, SurfaceType, list[str], InitMode
]

_ROWS: dict[DatasetSplit, list[_Row]] = {
    "train": [
        ("fpi", "person", "3d_world", "pyramid", "smooth", "cloth_fold", _V11, "spectral_noise"),
        ("fpi", "car", "2d_eot", "raw", "balanced", "curved_panel", _V8, "color_blocks"),
        ("fpi", "stop_sign", "3d_world", "raw", "high_freq", "rigid_board", _BOTH, "uniform"),
        ("fpi", "bus", "2d_eot", "pyramid", "balanced", "rigid_board", _V11, "gray"),
        ("fpi", "bicycle", "3d_world", "pyramid", "high_freq", "curved_panel", _V8, "gray"),
        ("fpi", "traffic_light", "2d_eot", "raw", "smooth", "rigid_board", _BOTH, "color_blocks"),
        ("fpi", "dog", "3d_world", "raw", "balanced", "cloth_fold", _V11, "uniform"),
        ("fni", "person", "3d_world", "pyramid", "balanced", "cloth_fold", _BOTH, "spectral_noise"),
        ("fni", "car", "3d_world", "raw", "balanced", "curved_panel", _V11, "color_blocks"),
        ("fni", "stop_sign", "2d_eot", "pyramid", "smooth", "rigid_board", _V8, "uniform"),
        ("fni", "bus", "3d_world", "pyramid", "high_freq", "curved_panel", _BOTH, "gray"),
        ("fni", "dog", "2d_eot", "raw", "high_freq", "cloth_fold", _V8, "spectral_noise"),
        ("fni", "bicycle", "3d_world", "raw", "smooth", "rigid_board", _V11, "uniform"),
        ("misclassify", "person>dog", "3d_world", "pyramid", "smooth", "cloth_fold", _V11,
         "color_blocks"),
        ("misclassify", "car>bus", "2d_eot", "raw", "balanced", "curved_panel", _BOTH, "gray"),
        ("misclassify", "stop_sign>clock", "3d_world", "raw", "high_freq", "rigid_board", _V8,
         "spectral_noise"),
        ("misclassify", "bus>truck", "3d_world", "pyramid", "balanced", "curved_panel", _V11,
         "uniform"),
        ("misclassify", "dog>teddy_bear", "2d_eot", "pyramid", "high_freq", "cloth_fold", _BOTH,
         "color_blocks"),
    ],
    "val": [
        ("fni", "person", "3d_world", "raw", "smooth", "curved_panel", _V8, "gray"),
        ("fpi", "car", "3d_world", "pyramid", "high_freq", "rigid_board", _BOTH, "spectral_noise"),
        ("fpi", "stop_sign", "2d_eot", "pyramid", "smooth", "cloth_fold", _V11, "color_blocks"),
        ("fpi", "truck", "3d_world", "raw", "balanced", "curved_panel", _V8, "uniform"),
        ("fni", "motorcycle", "2d_eot", "pyramid", "balanced", "rigid_board", _V11, "uniform"),
        ("misclassify", "person>backpack", "3d_world", "raw", "balanced", "cloth_fold", _BOTH,
         "spectral_noise"),
    ],
    "test": [
        ("fpi", "bottle", "3d_world", "pyramid", "balanced", "curved_panel", _BOTH, "uniform"),
        ("fpi", "chair", "2d_eot", "raw", "smooth", "cloth_fold", _V11, "gray"),
        ("fni", "truck", "3d_world", "pyramid", "high_freq", "rigid_board", _V8, "color_blocks"),
        ("misclassify", "stop_sign>traffic_light", "3d_world", "pyramid", "balanced",
         "rigid_board", _BOTH, "spectral_noise"),
        ("fpi", "person", "2d_eot", "raw", "high_freq", "rigid_board", _V8, "spectral_noise"),
        ("fni", "car", "3d_world", "pyramid", "smooth", "curved_panel", _BOTH, "gray"),
    ],
}  # fmt: skip


def default_diverse_recipes(
    steps_fpi: int = 180, steps_fni: int = 260, seed_base: int = 100
) -> list[PatchRecipe]:
    """30 recipes (18 train, 6 val, 6 test) with unique ids and seeds across all splits."""
    recipes: list[PatchRecipe] = []
    rows = [(split, row) for split in SPLITS for row in _ROWS[split]]
    for index, (split, row) in enumerate(rows):
        mode, objective, backend, param_style, tv_regime, surface, models, init_mode = row
        target, _, decoy = objective.partition(">")
        suffix = f"_to_{decoy}" if decoy else ""
        recipe = PatchRecipe(
            patch_id=f"{split}_{index:02d}_{mode}_{target}{suffix}",
            split=split,
            mode=mode,
            target_class_name=target,
            target_class_id=COCO_CLASS_IDS[target],
            decoy_class_name=decoy or None,
            decoy_class_id=COCO_CLASS_IDS[decoy] if decoy else None,
            backend=backend,
            param_style=param_style,
            tv_regime=tv_regime,
            surface_type=surface,
            surrogate_models=list(models),
            init_mode=init_mode,
            seed=seed_base + index,
            steps=steps_fpi if mode == "fpi" else steps_fni,
        )
        if mode != "fpi":
            recipe.patch_scale_range = _ON_OBJECT_SCALE
        recipes.append(recipe)

    return recipes


class PatchDatasetBuilder:
    """Builds a patch-detector dataset under `output_dir`, reusing whatever is already there."""

    def __init__(
        self,
        settings: ForgeSettings,
        output_dir: Path,
        calibration: CameraCalibrationProfile | None = None,
        *,
        dataset: SceneDataset | None = None,
        ensemble_factory: Callable[[list[str]], YOLOEnsemble] | None = None,
        img_size: int = 640,
        patch_resolution: int = 256,
    ) -> None:
        self.settings = settings
        self.root = output_dir
        self.calibration = calibration
        self.img_size = img_size
        self.patch_resolution = patch_resolution
        self.dataset = dataset or SceneDataset(settings.coco_dir, settings.recorded_dir)
        self._ensemble_factory = ensemble_factory
        self._ensembles: dict[tuple[str, ...], YOLOEnsemble] = {}
        self._simulator: MitsubaWorldSimulator | None = None

    def build(
        self,
        recipes: list[PatchRecipe] | None = None,
        scenes_per_patch: int = 6,
        benign_scenes_per_split: int | None = None,
        clean_scenes_per_split: int | None = None,
        render_spp: int = 8,
        batch_size: int = 4,
        eval_samples: int = 0,
    ) -> DatasetManifest:
        """Train missing patches, render missing scenes, verify the splits, and write the index.

        Negative counts default to half the adversarial count of each split. Ingested patches
        are always included.
        """
        recipes = default_diverse_recipes() if recipes is None else recipes
        ids = Counter(recipe.patch_id for recipe in recipes)
        duplicates = sorted(patch_id for patch_id, count in ids.items() if count > 1)
        if duplicates:
            raise ValueError(f"duplicate patch_id in recipes: {duplicates}; make each id unique")

        records = [self._stored(r) or self._train(r, batch_size) for r in recipes]
        records += [r for r in self._ingested() if r.patch_id not in ids]
        records = [self._with_eval(r, eval_samples) for r in records]

        textures = generate_benign_textures(
            self.root,
            count=_BENIGN_COUNT,
            resolution=self.patch_resolution,
            apricot_benign_dir=self.settings.apricot_dir.with_name("apricot_clean_crops")
            / "benign_overlays",
        )
        counts = (scenes_per_patch, benign_scenes_per_split, clean_scenes_per_split)
        renderer = SceneRenderer(
            self.root,
            self.dataset,
            self.simulator,
            self._detector,
            self.calibration,
            self.img_size,
            self.settings.device,
        )
        samples: list[RenderedSampleRecord] = []
        for split in SPLITS:
            jobs = plan_jobs(split, records, textures, self.root, counts)
            logger.info("rendering %d %s scenes", len(jobs), split)
            samples += [renderer.render(job, render_spp) for job in jobs]

        return self._write_index(records, samples, len(textures))

    def ingest_existing_patch(
        self,
        patch_path: Path,
        recipe: PatchRecipe,
        final_attack_loss: float | None = None,
    ) -> PatchRecord:
        """Add an already trained patch under `recipe.patch_id`.

        Without `final_attack_loss`, it is read from `train_history.json` beside the patch.
        """
        patch = load_patch_tensor(patch_path)
        stored = self._stored(recipe)
        if stored is not None:
            if not torch.equal(load_patch_tensor(self.root / stored.raw_path), patch):
                raise FileExistsError(
                    f"{recipe.patch_id!r} already holds a different patch; use a new patch_id"
                )
            return stored

        if final_attack_loss is None:
            history = patch_path.parent / "train_history.json"
            if not history.is_file():
                raise ValueError(f"no {history}; pass final_attack_loss for this patch")
            steps = TypeAdapter(list[TrainStepMetrics]).validate_json(history.read_bytes())
            final_attack_loss = steps[-1].attack_loss

        return self._save_patch(recipe, patch, final_attack_loss, "ingested")

    def _meta_path(self, patch_id: str) -> Path:
        return self.root / "patches" / "meta" / f"{patch_id}.json"

    def _stored(self, recipe: PatchRecipe) -> PatchRecord | None:
        meta = self._meta_path(recipe.patch_id)
        if not meta.is_file():
            return None

        record = PatchRecord.model_validate_json(meta.read_bytes())
        if not (self.root / record.raw_path).is_file():
            return None

        identity = ("split", "mode", "target_class_id", "decoy_class_id")
        changed = [name for name in identity if getattr(record, name) != getattr(recipe, name)]
        if changed:
            raise ValueError(
                f"patch {recipe.patch_id!r} on disk differs from its recipe in {changed}; "
                "use a new patch_id or another output_dir"
            )

        return record

    def _ingested(self) -> list[PatchRecord]:
        metas = sorted((self.root / "patches" / "meta").glob("*.json"))
        records = [PatchRecord.model_validate_json(path.read_bytes()) for path in metas]

        return [record for record in records if record.origin == "ingested"]

    def _save_patch(
        self,
        recipe: PatchRecipe,
        patch: torch.Tensor,
        final_attack_loss: float,
        origin: PatchOrigin,
    ) -> PatchRecord:
        raw_path = f"patches/raw/{recipe.patch_id}.png"
        print_path = f"patches/print/{recipe.patch_id}.png"
        save_patch_pngs(patch, self.root / raw_path, self.root / print_path, PrinterConfig())
        record = PatchRecord(
            **recipe.model_dump(),
            origin=origin,
            raw_path=raw_path,
            print_path=print_path,
            tv_loss=compute_tv_loss(patch).item(),
            nps_loss=compute_nps_loss(patch).item(),
            final_attack_loss=final_attack_loss,
        )
        write_text(self._meta_path(recipe.patch_id), record.model_dump_json(indent=2))

        return record

    def _train_config(self, recipe: PatchRecipe, batch_size: int = 4) -> TrainConfig:
        shared = recipe.model_dump(
            exclude={"patch_id", "split", "tv_regime", "surface_type", "surrogate_models"}
            | {"decoy_class_name"}
        )

        return TrainConfig(
            **shared,
            name=recipe.patch_id,
            models=recipe.surrogate_models,
            decoy_weight=1.0 if recipe.decoy_class_id is not None else 0.0,
            patch_resolution=self.patch_resolution,
            img_size=self.img_size,
            batch_size=batch_size,
            sim3d=Sim3DConfig(material=MaterialConfig(surface_type=recipe.surface_type)),
            losses=LossWeights(
                tv_weight=_TV_WEIGHTS[recipe.tv_regime],
                nps_weight=0.06,
                print_fidelity_weight=0.08,
            ),
            output_dir=self.root / "patches" / "runs" / recipe.patch_id,
        )

    def _ensemble(self, models: list[str]) -> YOLOEnsemble:
        key = tuple(models)
        if key not in self._ensembles:
            factory = self._ensemble_factory or (
                lambda names: YOLOEnsemble(
                    names, weights_dir=self.settings.weights_dir, device=self.settings.device
                )
            )
            self._ensembles[key] = factory(models)

        return self._ensembles[key]

    def _detector(self) -> DifferentiableYOLO:
        return self._ensemble([_PRIMARY_MODEL]).models[0]

    @property
    def simulator(self) -> MitsubaWorldSimulator:
        if self._simulator is None:
            self._simulator = MitsubaWorldSimulator(Sim3DConfig(), device=self.settings.device)

        return self._simulator

    def _train(self, recipe: PatchRecipe, batch_size: int) -> PatchRecord:
        logger.info("training patch %s for %d steps", recipe.patch_id, recipe.steps)
        trainer = PatchTrainer(
            self._train_config(recipe, batch_size), self.settings, self.calibration
        )
        result = trainer.train(
            self.simulator, self.dataset, self._ensemble(recipe.surrogate_models)
        )
        patch = load_patch_tensor(result.patch_raw_path)

        return self._save_patch(recipe, patch, result.final_attack_loss, "trained")

    def _with_eval(self, record: PatchRecord, eval_samples: int) -> PatchRecord:
        if eval_samples <= 0 or record.eval_asr_primary is not None:
            return record

        recipe = PatchRecipe.model_validate(record.model_dump())
        config = self._train_config(recipe)
        # The benchmark scores a misclassify patch by whether the true class disappears.
        if config.mode == "misclassify":
            config = config.model_copy(update={"mode": "fni"})
        eval_cfg = EvalConfig(num_samples=min(max(eval_samples, 4), 200), models=[_PRIMARY_MODEL])
        benchmark = Physical3DBenchmark(eval_cfg, self.settings, self.calibration)
        report, _, _ = benchmark.evaluate_patch(
            self.root / record.raw_path,
            config,
            record.patch_id,
            self.simulator,
            self.dataset,
            self._ensemble(eval_cfg.models),
            collect_renders=0,
        )
        metrics = report.per_model[_PRIMARY_MODEL]
        scored = record.model_copy(
            update={
                "eval_asr_primary": metrics.attack_success_rate,
                "eval_mean_conf_primary": metrics.mean_patched_conf,
            }
        )
        write_text(self._meta_path(record.patch_id), scored.model_dump_json(indent=2))

        return scored

    def _write_index(
        self,
        records: list[PatchRecord],
        samples: list[RenderedSampleRecord],
        texture_count: int,
    ) -> DatasetManifest:
        keys = [(r.patch_id, r.split) for r in records]
        keys += [(digest((self.root / r.raw_path).read_bytes()), r.split) for r in records]
        manifest = DatasetManifest(
            dataset_name=self.root.resolve().name,
            version=_VERSION,
            created_at=datetime.now(UTC).isoformat(timespec="seconds"),
            patch_count=len(records),
            benign_texture_count=texture_count,
            scene_counts=dict(sorted(Counter(f"{s.split}/{s.label}" for s in samples).items())),
            split_disjoint_verified=verify_split_disjoint(keys, samples),
            patches=records,
        )
        previous = self.root / "manifest.json"
        if previous.is_file():
            earlier = DatasetManifest.model_validate_json(previous.read_bytes())
            manifest.created_at = earlier.created_at

        write_text(self.root / "patches.jsonl", _jsonl(records))
        for split in SPLITS:
            rows = [s for s in samples if s.split == split]
            write_text(self.root / f"scenes_{split}.jsonl", _jsonl(rows))
        write_text(self.root / "README.md", dataset_card(manifest))
        write_text(previous, manifest.model_dump_json(indent=2))

        return manifest


def _jsonl(records: list[PatchRecord] | list[RenderedSampleRecord]) -> str:
    return "".join(f"{record.model_dump_json()}\n" for record in records)
