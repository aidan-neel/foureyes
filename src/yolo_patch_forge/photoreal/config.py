"""Pydantic configuration models for the photorealistic cloth-drape patch pipeline."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

DrapeKind = Literal["torso", "hanging_pins_2", "hanging_pins_3", "rail_drape", "table_edge"]
LightPreset = Literal["soft_front", "left_key", "right_key", "top_diffuse"]
AttackObjective = Literal["fni", "fpi"]
PhotorealParamStyle = Literal["pyramid", "ms_pixel", "raw"]

HELD_OUT_MODEL = "yolo11m.pt"
DEFAULT_DRAPE_LIGHT_PRESETS: tuple[LightPreset, ...] = (
    "soft_front",
    "left_key",
    "right_key",
    "top_diffuse",
)
DEFAULT_TRAIN_MODELS: tuple[str, ...] = (
    "yolo11n.pt",
    "yolov8n.pt",
    "yolo11s.pt",
    "yolov8s.pt",
)
DEFAULT_EVAL_MODELS: tuple[str, ...] = ("yolo11n.pt", "yolov8n.pt", "yolo11m.pt")


class ClothSimConfig(BaseModel):
    """XPBD / PBD cloth simulation settings for one drape geometry."""

    model_config = ConfigDict(extra="forbid")

    drape_id: str = "torso_00"
    kind: DrapeKind = "torso"
    grid_size: int = Field(default=64, ge=8, le=128)
    width_m: float = Field(default=0.34, gt=0.05, le=2.0)
    height_m: float = Field(default=0.34, gt=0.05, le=2.0)
    steps: int = Field(default=140, ge=10, le=600)
    substeps: int = Field(default=6, ge=1, le=20)
    dt: float = Field(default=1.0 / 240.0, gt=0.0, le=0.05)
    gravity: float = Field(default=9.81, ge=0.0, le=30.0)
    damping: float = Field(default=0.985, gt=0.5, le=1.0)
    stretch_stiffness: float = Field(default=0.92, gt=0.0, le=1.0)
    shear_stiffness: float = Field(default=0.45, ge=0.0, le=1.0)
    bend_stiffness: float = Field(default=0.14, ge=0.0, le=1.0)
    slack_frac: float = Field(default=0.08, ge=0.0, le=0.30)
    wind_strength: float = Field(default=0.35, ge=0.0, le=4.0)
    seed: int = 42


class DrapeRenderConfig(BaseModel):
    """Mitsuba 3 OptiX pre-render configuration for grain-free cloth drapes."""

    model_config = ConfigDict(extra="forbid")

    output_dir: Path = Path("runs/photoreal/drapes")
    resolution: int = Field(default=1024, ge=128, le=2048)
    spp: int = Field(default=512, ge=16, le=4096)
    uv_spp: int = Field(default=32, ge=4, le=256)
    ao_spp: int = Field(default=512, ge=16, le=4096)
    max_depth: int = Field(default=6, ge=2, le=12)
    cloth_roughness: float = Field(default=0.88, ge=0.5, le=1.0)
    cloth_sheen: float = Field(default=0.35, ge=0.0, le=1.0)
    light_presets: tuple[LightPreset, ...] = DEFAULT_DRAPE_LIGHT_PRESETS
    seed: int = 1001


class PhotoSplitConfig(BaseModel):
    """Disjoint train / val / test split configuration for COCO val2017 real photos."""

    model_config = ConfigDict(extra="forbid")

    coco_dir: Path = Path("/home/aneel/datasets/coco_val2017_clean")
    split_path: Path = Path("runs/photoreal/splits.json")
    fni_train_count: int = Field(default=180, ge=4)
    fni_val_count: int = Field(default=24, ge=2)
    fni_test_count: int = Field(default=48, ge=4)
    fpi_train_count: int = Field(default=180, ge=4)
    fpi_val_count: int = Field(default=24, ge=2)
    fpi_test_count: int = Field(default=48, ge=4)
    min_person_height_frac: float = Field(default=0.35, ge=0.1, le=0.9)
    retired_test_fni_ids: list[int] = Field(default_factory=list)
    retired_test_fpi_ids: list[int] = Field(default_factory=list)
    seed: int = 202612


DEFAULT_POSTER_SIDE_CM = 101.6
MediaKind = Literal["paper", "cloth"]
FniMode = Literal["poster_handheld", "v5", "v4", "v1"]
FpiMode = Literal["poster_wall", "cloth_v2", "cloth_v1"]


class CompositeConfig(BaseModel):
    """Differentiable photo-compositing and relighting parameters."""

    model_config = ConfigDict(extra="forbid")

    shirt_flow_strength: float = Field(default=0.022, ge=0.0, le=0.15)
    drape_shading_weight: float = Field(default=0.35, ge=0.0, le=1.0)
    fni_ao_strength: float = Field(default=0.45, ge=0.0, le=1.0)
    fpi_ao_strength: float = Field(default=0.75, ge=0.0, le=1.0)
    fpi_shadow_strength: float = Field(default=0.48, ge=0.0, le=0.95)
    edge_feather_px: float = Field(default=1.6, ge=0.0, le=8.0)
    color_spill_strength: float = Field(default=0.18, ge=0.0, le=0.6)
    remove_shirt_logo: bool = True
    match_blur: bool = True
    match_noise: bool = True
    jpeg_prob: float = Field(default=0.5, ge=0.0, le=1.0)
    jpeg_quality_range: tuple[int, int] = (72, 95)
    exposure_jitter_range: tuple[float, float] = (0.86, 1.16)
    color_jitter: float = Field(default=0.06, ge=0.0, le=0.25)
    uv_jitter: float = Field(default=0.015, ge=0.0, le=0.1)
    scale_jitter_range: tuple[float, float] = (0.90, 1.10)
    hflip_prob: float = Field(default=0.5, ge=0.0, le=1.0)
    deterministic: bool = False
    media: MediaKind = "paper"
    fni_physical_side_cm: float = Field(default=DEFAULT_POSTER_SIDE_CM, gt=5.0, le=200.0)
    fni_board_side_cm_range: tuple[float, float] | None = None
    fpi_physical_side_cm: float = Field(default=DEFAULT_POSTER_SIDE_CM, gt=5.0, le=200.0)
    fpi_size_range_cm: tuple[float, float] | None = None
    fni_width_frac: float = Field(default=1.12, gt=0.4, le=1.5)
    fni_height_aspect: float = Field(default=1.25, gt=0.6, le=1.7)
    fni_synthetic_arm_occlude_prob: float = Field(default=0.0, ge=0.0, le=0.8)
    fni_shading_contrast: float = Field(default=1.25, ge=0.5, le=2.5)
    fpi_render_hardware: bool = True
    fpi_use_depth_occlusion: bool = True
    fni_mode: FniMode = "poster_handheld"
    fpi_mode: FpiMode = "poster_wall"
    poster_bow_cm: float = Field(default=1.8, ge=0.0, le=6.0)
    poster_tilt_deg: float = Field(default=8.0, ge=0.0, le=35.0)
    poster_mount_style: Literal["tape", "pins", "auto"] = "auto"
    fni_use_garment_parser: bool = True
    fni_use_depth_surface: bool = True
    fni_arc_length_strength: float = Field(default=1.0, ge=0.0, le=2.0)
    fni_crease_occlusion_strength: float = Field(default=0.75, ge=0.0, le=1.0)
    fni_weave_strength: float = Field(default=1.0, ge=0.0, le=2.0)
    fni_dark_shirt_albedo_thresh: float = Field(default=0.24, ge=0.0, le=1.0)
    fni_seam_margin_px: float = Field(default=3.0, ge=0.0, le=15.0)
    fni_white_null_space: bool = True
    fni_use_surface_cache: bool = True

    @model_validator(mode="after")
    def _validate_board_side_range(self) -> CompositeConfig:
        if self.fni_board_side_cm_range is not None:
            lo, hi = self.fni_board_side_cm_range
            if not 5.0 < lo < hi <= 200.0:
                raise ValueError("fni_board_side_cm_range must satisfy 5 < min < max <= 200")
        return self


class PhotorealTrainConfig(BaseModel):
    """Training configuration for FNI or FPI photorealistic cloth-drape adversarial patches."""

    model_config = ConfigDict(extra="forbid")

    name: str = "photoreal_fni"
    objective: AttackObjective = "fni"
    media: MediaKind = "paper"
    physical_side_cm: float = Field(default=DEFAULT_POSTER_SIDE_CM, gt=5.0, le=200.0)
    physical_width_cm: float | None = None
    physical_height_cm: float | None = None
    board_side_cm_range: tuple[float, float] | None = None
    models: tuple[str, ...] = DEFAULT_TRAIN_MODELS
    core_models_count: int = Field(default=2, ge=1)
    aux_models_per_step: int = Field(default=2, ge=0)
    target_class_id: int = 0
    img_size: int = Field(default=640, ge=320, le=1024)
    patch_resolution: int = Field(default=256, ge=64, le=512)
    steps: int = Field(default=500, ge=0)
    raw_refine_steps: int = Field(default=400, ge=0)
    batch_size: int = Field(default=6, ge=1, le=16)
    lr: float = Field(default=0.08, gt=0.0)
    raw_refine_lr: float = Field(default=0.025, gt=0.0)
    keep_raw_refine: bool = False
    weight_decay: float = Field(default=0.015, ge=0.0)
    adam_beta1: float = Field(default=0.9, gt=0.0, lt=1.0)
    min_lr_ratio: float = Field(default=0.04, gt=0.0, le=1.0)
    warmup_steps: int = Field(default=25, ge=0)
    ema_decay: float = Field(default=0.985, ge=0.0, lt=1.0)
    attack_weight: float = Field(default=1.0, gt=0.0)
    tv_weight: float = Field(default=0.22, ge=0.0)
    tv_ceiling: float | None = 0.055
    nps_weight: float = Field(default=0.06, ge=0.0)
    nps_ceiling: float | None = 0.03
    gamut_weight: float = Field(default=0.08, ge=0.0)
    init_mode: Literal["pyramid_random", "white_noise"] = "white_noise"
    init_white_level: float = Field(default=0.96, ge=0.5, le=1.0)
    init_noise_std: float = Field(default=0.04, ge=0.0, le=0.25)
    ink_budget: float | None = Field(default=None, gt=0.0, le=1.0)
    ink_budget_weight: float = Field(default=0.0, ge=0.0)
    ink_metric: Literal["cmyk", "luma"] = "cmyk"
    lse_beta: float = Field(default=8.0, gt=0.0)
    topk_anchors: int = Field(default=32, ge=1)
    fni_margin: float = Field(default=0.05, ge=0.0, lt=0.9)
    fni_use_vanish_loss: bool = True
    fni_use_pre_nms_vanish: bool = True
    fni_vanish_hinge_thresh: float = Field(default=0.10, ge=0.0, lt=0.9)
    fni_pre_nms_iou_thresh: float = Field(default=0.10, ge=0.0, lt=0.9)
    fni_vanish_topk: int = Field(default=64, ge=1, le=256)
    lambda_xcls: float = Field(default=0.0, ge=0.0)
    xcls_margin: float = Field(default=0.05, ge=0.0, lt=0.9)
    xcls_include_novel_person: bool = False
    xcls_person_exempt_iou: float | None = Field(default=None, ge=0.0, lt=0.9)
    xcls_cov_weight: float = Field(default=0.0, ge=0.0)
    xcls_cov_margin: float = Field(default=0.10, ge=0.0, lt=0.9)
    lambda_new: float = Field(default=0.0, ge=0.0)
    new_margin: float = Field(default=0.15, ge=0.0, lt=0.9)
    guard_size_power: float = Field(default=0.0, ge=0.0, le=4.0)
    guard_size_knee_cm: float | None = Field(default=None, gt=0.0, le=200.0)
    fni_logit_loss_weight: float = Field(default=0.0, ge=0.0)
    fni_pure_logit: bool = False
    fni_hybrid_loss: bool = False
    fni_feat_disrupt_weight: float = Field(default=0.0, ge=0.0)
    feat_disrupt_anneal: bool = False
    fni_box_iou_weight: float = Field(default=0.0, ge=0.0)
    size_curriculum_frac: float = Field(default=0.0, ge=0.0, le=0.8)
    attack_size_power: float = Field(default=0.0, ge=0.0, le=4.0)
    distance_zoom_min: float = Field(default=1.0, gt=0.0, le=1.0)
    distance_zoom_prob: float = Field(default=0.5, ge=0.0, le=1.0)
    distance_zoom_antialias: bool = False
    blur_eot_prob: float = Field(default=0.0, ge=0.0, le=1.0)
    blur_eot_max_sigma: float = Field(default=2.2, ge=0.0, le=5.0)
    blur_eot_max_motion_len: float = Field(default=11.0, ge=0.0, le=25.0)
    discolor_eot_prob: float = Field(default=0.0, ge=0.0, le=1.0)
    shadow_eot_prob: float = Field(default=0.0, ge=0.0, le=1.0)
    patch_cutout_prob: float = Field(default=0.0, ge=0.0, le=1.0)
    eot_curriculum_frac: float = Field(default=0.0, ge=0.0, le=0.8)
    eot_clean_anchor_frac: float = Field(default=0.0, ge=0.0, le=0.8)
    fni_v5_mix_prob: float = Field(default=0.0, ge=0.0, le=1.0)
    val_multi_size: bool = False
    normalize_model_grads: bool = False
    pcgrad: bool = False
    surrogate_shake_std: float = Field(default=0.0, ge=0.0, le=0.5)
    patch_noise_std: float = Field(default=0.0, ge=0.0, le=0.2)
    grad_clip_norm: float = Field(default=2.5, gt=0.0)
    pyramid_include_8px: bool = False
    pyramid_include_4px: bool = False
    multi_res_sizes: tuple[int, ...] | None = None
    param_style: PhotorealParamStyle = "pyramid"
    fpi_spatial_seed_bias: float = Field(default=0.0, ge=0.0, le=1.0)
    clean_cache_enabled: bool = True
    clean_cache_max_entries: int | None = Field(default=None, ge=1)
    clean_chunk: int = Field(default=16, ge=1, le=64)
    channels_last: bool = True
    fni_synthetic_arm_occlude_prob: float = Field(default=0.35, ge=0.0, le=0.8)
    fpi_size_range_cm: tuple[float, float] | None = None
    decoy_class_id: int | None = None
    decoy_weight: float = Field(default=0.0, ge=0.0, le=2.0)
    fpi_topk: int = Field(default=8, ge=1)
    fpi_class_margin: float = Field(default=0.12, ge=0.0, le=0.5)
    hard_photo_mining_frac: float = Field(default=0.45, ge=0.0, le=0.75)
    focal_hard_power: float = Field(default=0.0, ge=0.0, le=4.0)
    aux_loss_boost: float = Field(default=1.25, gt=0.0)
    worst_model_weight: float = Field(default=0.35, ge=0.0, le=1.0)
    use_bf16: bool = True
    seed: int = 42
    composite: CompositeConfig = Field(default_factory=CompositeConfig)

    @model_validator(mode="after")
    def _reject_held_out_model(self) -> PhotorealTrainConfig:
        if any(Path(m).name == HELD_OUT_MODEL for m in self.models):
            raise ValueError(
                f"{HELD_OUT_MODEL} is held out for unseen evaluation; never train on it"
            )
        if self.board_side_cm_range is not None:
            lo, hi = self.board_side_cm_range
            if not 5.0 < lo < hi <= 200.0:
                raise ValueError("board_side_cm_range must satisfy 5 < min < max <= 200")
        if self.multi_res_sizes is not None:
            if not self.multi_res_sizes:
                raise ValueError("multi_res_sizes must not be empty")
            for size in self.multi_res_sizes:
                if size % 32 != 0 or not 320 <= size <= 1024:
                    raise ValueError(
                        "multi_res_sizes entries must be multiples of 32 in [320, 1024], "
                        f"got {size}"
                    )
        return self


@dataclass(frozen=True)
class EotConfig:
    """Opt-in training degradations; every field defaults off for exact back-compat."""

    blur_eot_prob: float = 0.0
    blur_eot_max_sigma: float = 2.2
    blur_eot_max_motion_len: float = 11.0
    discolor_eot_prob: float = 0.0
    shadow_eot_prob: float = 0.0
    patch_cutout_prob: float = 0.0
    fni_v5_mix_prob: float = 0.0
    clean_anchor_frac: float = 0.0

    @classmethod
    def from_train_config(cls, cfg: PhotorealTrainConfig) -> EotConfig:
        return cls(
            blur_eot_prob=cfg.blur_eot_prob,
            blur_eot_max_sigma=cfg.blur_eot_max_sigma,
            blur_eot_max_motion_len=cfg.blur_eot_max_motion_len,
            discolor_eot_prob=cfg.discolor_eot_prob,
            shadow_eot_prob=cfg.shadow_eot_prob,
            patch_cutout_prob=cfg.patch_cutout_prob,
            fni_v5_mix_prob=cfg.fni_v5_mix_prob,
            clean_anchor_frac=cfg.eot_clean_anchor_frac,
        )

    @property
    def has_frame_eot(self) -> bool:
        return (
            max(
                self.blur_eot_prob,
                self.discolor_eot_prob,
                self.shadow_eot_prob,
                self.patch_cutout_prob,
            )
            > 0.0
        )


class PhotorealBenchConfig(BaseModel):
    """Frozen benchmark evaluation settings on held-out real COCO photos."""

    model_config = ConfigDict(extra="forbid")

    objective: AttackObjective = "fni"
    media: MediaKind = "paper"
    eval_models: tuple[str, ...] = DEFAULT_EVAL_MODELS
    img_size: int = Field(default=640, ge=320, le=1024)
    conf_threshold: float = Field(default=0.25, gt=0.0, lt=1.0)
    fni_iou_threshold: float = Field(default=0.30, gt=0.0, lt=1.0)
    fni_secondary_conf_threshold: float = Field(default=0.50, gt=0.0, lt=1.0)
    fni_physical_side_cm: float = Field(default=DEFAULT_POSTER_SIDE_CM, gt=5.0, le=200.0)
    fpi_physical_side_cm: float = Field(default=DEFAULT_POSTER_SIDE_CM, gt=5.0, le=200.0)
    fpi_box_grow: float = Field(default=0.10, ge=0.0, le=0.5)
    target_class_id: int = 0
    seed: int = 202612
    composite: CompositeConfig = Field(
        default_factory=lambda: CompositeConfig(deterministic=True, jpeg_prob=0.0)
    )
