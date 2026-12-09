"""Typed Pydantic configuration schemas and environment settings for yolo-patch-forge."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

PatchMode = Literal["fni", "fpi", "misclassify"]
ParamStyle = Literal["raw", "pyramid"]
SimBackend = Literal["3d_world", "2d_eot", "phys3d_eot"]
PrinterProfile = Literal["generic", "epson_enhanced_matte"]
SurfaceType = Literal["rigid_board", "cloth_fold", "curved_panel"]
Dust2WorldSceneType = Literal[
    "dust2_a_site",
    "dust2_a_long",
    "dust2_catwalk",
    "dust2_ramp",
    "dust2_goose",
]
Dust2CharacterType = Literal["t_phoenix", "ct_sas", "t_number_k", "t_enforcer"]
WorldSceneType = Literal[
    "composite_world",
    "outdoor_street",
    "indoor_office",
    "courtyard",
    "dust2_a_site",
    "dust2_a_long",
    "dust2_catwalk",
    "dust2_ramp",
    "dust2_goose",
]
InitMode = Literal["uniform", "gray", "color_blocks", "spectral_noise"]
TonemapMode = Literal["aces", "reinhard", "clamp"]

COCO_CLASS_IDS: dict[str, int] = {
    "person": 0,
    "bicycle": 1,
    "car": 2,
    "motorcycle": 3,
    "bus": 5,
    "truck": 7,
    "traffic_light": 9,
    "stop_sign": 11,
    "bench": 13,
    "dog": 16,
    "backpack": 24,
    "umbrella": 25,
    "kite": 33,
    "bottle": 39,
    "chair": 56,
    "clock": 74,
    "teddy_bear": 77,
}


def _check_range(pair: tuple[float, float], name: str) -> tuple[float, float]:
    if pair[0] > pair[1]:
        raise ValueError(f"{name} low ({pair[0]}) must be <= high ({pair[1]})")
    return pair


class MaterialConfig(BaseModel):
    """Physically-based surface material and 3D mesh deformation parameters."""

    surface_type: SurfaceType = "cloth_fold"
    roughness_range: tuple[float, float] = (0.55, 0.92)
    specular_range: tuple[float, float] = (0.05, 0.35)
    sheen_range: tuple[float, float] = (0.0, 0.35)
    clearcoat_range: tuple[float, float] = (0.0, 0.15)
    fold_amplitude_m: float = Field(default=0.025, ge=0.0, le=0.15)
    fold_freq_range: tuple[float, float] = (3.0, 12.0)
    curvature_radius_m: float = Field(default=1.4, ge=0.2, le=20.0)
    mesh_resolution: int = Field(default=24, ge=4, le=64)

    @model_validator(mode="after")
    def _validate_ranges(self) -> MaterialConfig:
        _check_range(self.roughness_range, "roughness_range")
        _check_range(self.specular_range, "specular_range")
        _check_range(self.sheen_range, "sheen_range")
        _check_range(self.clearcoat_range, "clearcoat_range")
        _check_range(self.fold_freq_range, "fold_freq_range")
        return self


class CameraConfig(BaseModel):
    """Pinhole/perspective camera geometry and viewpoint distribution."""

    fov_deg_range: tuple[float, float] = (38.0, 62.0)
    distance_m_range: tuple[float, float] = (1.0, 8.0)
    azimuth_deg_range: tuple[float, float] = (-42.0, 42.0)
    elevation_deg_range: tuple[float, float] = (-22.0, 28.0)
    roll_deg_range: tuple[float, float] = (-15.0, 15.0)
    render_size: int = Field(default=256, ge=64, le=1024)

    @model_validator(mode="after")
    def _validate_ranges(self) -> CameraConfig:
        _check_range(self.fov_deg_range, "fov_deg_range")
        _check_range(self.distance_m_range, "distance_m_range")
        _check_range(self.azimuth_deg_range, "azimuth_deg_range")
        _check_range(self.elevation_deg_range, "elevation_deg_range")
        _check_range(self.roll_deg_range, "roll_deg_range")
        return self


class LightingConfig(BaseModel):
    """Directional sun, sky dome, indoor ceiling light, and cast shadow parameters."""

    sun_irradiance_range: tuple[float, float] = (0.4, 4.2)
    sun_elevation_deg_range: tuple[float, float] = (15.0, 78.0)
    sun_azimuth_deg_range: tuple[float, float] = (-180.0, 180.0)
    ambient_radiance_range: tuple[float, float] = (0.25, 1.05)
    color_temp_kelvin_range: tuple[float, float] = (3200.0, 7500.0)
    indoor_prob: float = Field(default=0.25, ge=0.0, le=1.0)
    occluder_shadow_prob: float = Field(default=0.35, ge=0.0, le=1.0)

    @model_validator(mode="after")
    def _validate_ranges(self) -> LightingConfig:
        _check_range(self.sun_irradiance_range, "sun_irradiance_range")
        _check_range(self.sun_elevation_deg_range, "sun_elevation_deg_range")
        _check_range(self.sun_azimuth_deg_range, "sun_azimuth_deg_range")
        _check_range(self.ambient_radiance_range, "ambient_radiance_range")
        _check_range(self.color_temp_kelvin_range, "color_temp_kelvin_range")
        return self


class PrinterConfig(BaseModel):
    """Physical printer gamut, ink dynamic range, and print output dimensions."""

    profile: PrinterProfile = "generic"
    black_floor: float = Field(default=0.045, ge=0.0, le=0.25)
    white_ceil: float = Field(default=0.92, ge=0.5, le=1.0)
    gamut_compression: float = Field(default=0.08, ge=0.0, le=0.5)
    saturation_scale_range: tuple[float, float] = (0.85, 1.05)
    gamma: float = Field(default=2.2, ge=1.4, le=2.8)
    physical_width_cm: float = Field(default=30.0, gt=1.0, le=200.0)
    physical_height_cm: float = Field(default=30.0, gt=1.0, le=200.0)
    print_dpi: int = Field(default=300, ge=72, le=600)

    @model_validator(mode="after")
    def _validate_bounds(self) -> PrinterConfig:
        if self.black_floor >= self.white_ceil:
            raise ValueError("black_floor must be strictly less than white_ceil")
        _check_range(self.saturation_scale_range, "saturation_scale_range")
        return self


class ISPConfig(BaseModel):
    """Differentiable camera optics, exposure, sensor noise, and codec degradation."""

    exposure_ev_range: tuple[float, float] = (-0.55, 0.55)
    wb_gain_jitter: float = Field(default=0.08, ge=0.0, le=0.35)
    defocus_sigma_range: tuple[float, float] = (0.0, 1.35)
    motion_blur_prob: float = Field(default=0.25, ge=0.0, le=1.0)
    motion_blur_len_range: tuple[int, int] = (3, 7)
    shot_noise_std_range: tuple[float, float] = (0.004, 0.022)
    read_noise_std_range: tuple[float, float] = (0.002, 0.014)
    jpeg_prob: float = Field(default=0.45, ge=0.0, le=1.0)
    jpeg_quality_range: tuple[int, int] = (55, 92)
    tonemap_mode: TonemapMode = "aces"

    @model_validator(mode="after")
    def _validate_ranges(self) -> ISPConfig:
        _check_range(self.exposure_ev_range, "exposure_ev_range")
        _check_range(self.defocus_sigma_range, "defocus_sigma_range")
        _check_range(self.shot_noise_std_range, "shot_noise_std_range")
        _check_range(self.read_noise_std_range, "read_noise_std_range")
        if self.motion_blur_len_range[0] > self.motion_blur_len_range[1]:
            raise ValueError("motion_blur_len_range low must be <= high")
        if self.jpeg_quality_range[0] > self.jpeg_quality_range[1]:
            raise ValueError("jpeg_quality_range low must be <= high")
        return self


class CameraCalibrationProfile(BaseModel):
    """Empirical camera color, dynamic-range, noise, and sharpness profile from real recordings."""

    session_ids: list[str]
    frame_count: int = Field(ge=1)
    mean_luma: float = Field(ge=0.0, le=1.0)
    black_p02: float = Field(ge=0.0, le=0.5)
    white_p98: float = Field(ge=0.5, le=1.0)
    estimated_noise_std: float = Field(ge=0.0, le=0.2)
    laplacian_sharpness: float = Field(ge=0.0)
    rgb_channel_gains: tuple[float, float, float]


def _default_world_scenes() -> list[WorldSceneType]:
    return ["outdoor_street", "indoor_office", "courtyard"]


def _default_surface_types() -> list[SurfaceType]:
    return ["rigid_board", "cloth_fold", "curved_panel"]


class Phys3DEoTConfig(BaseModel):
    """High-throughput batched GPU 3D physical print-to-camera EoT distribution."""

    yaw_deg_range: tuple[float, float] = (-52.0, 52.0)
    pitch_deg_range: tuple[float, float] = (-42.0, 42.0)
    roll_deg_range: tuple[float, float] = (-35.0, 35.0)
    fov_deg_range: tuple[float, float] = (40.0, 76.0)
    scale_range: tuple[float, float] = (0.12, 0.70)
    bend_amplitude_range: tuple[float, float] = (0.0, 0.14)
    lens_k1_range: tuple[float, float] = (-0.22, 0.10)
    chromatic_aberration_px_range: tuple[float, float] = (0.0, 1.6)
    paper_border_prob: float = Field(default=0.55, ge=0.0, le=1.0)
    paper_border_frac_range: tuple[float, float] = (0.04, 0.24)
    partial_cutoff_prob: float = Field(default=0.30, ge=0.0, le=1.0)
    occlusion_prob: float = Field(default=0.40, ge=0.0, le=1.0)
    mixed_lighting_prob: float = Field(default=0.70, ge=0.0, le=1.0)
    shadow_band_prob: float = Field(default=0.45, ge=0.0, le=1.0)
    specular_glare_prob: float = Field(default=0.35, ge=0.0, le=1.0)
    veiling_flare_range: tuple[float, float] = (0.0, 0.08)
    defocus_sigma_range: tuple[float, float] = (0.0, 2.0)
    motion_blur_prob: float = Field(default=0.35, ge=0.0, le=1.0)
    motion_blur_len_range: tuple[int, int] = (3, 13)
    exposure_ev_range: tuple[float, float] = (-1.0, 0.85)
    wb_cast_strength: float = Field(default=0.32, ge=0.0, le=0.6)
    jpeg_prob: float = Field(default=0.55, ge=0.0, le=1.0)
    jpeg_quality_range: tuple[int, int] = (35, 92)
    gamut_loss_weight: float = Field(default=0.18, ge=0.0, le=2.0)


class Sim3DConfig(BaseModel):
    """Complete differentiable 3D world simulator configuration."""

    material: MaterialConfig = Field(default_factory=MaterialConfig)
    camera: CameraConfig = Field(default_factory=CameraConfig)
    lighting: LightingConfig = Field(default_factory=LightingConfig)
    printer: PrinterConfig = Field(default_factory=PrinterConfig)
    isp: ISPConfig = Field(default_factory=ISPConfig)
    spp_train: int = Field(default=4, ge=1, le=64)
    spp_eval: int = Field(default=16, ge=2, le=128)
    max_depth: int = Field(default=3, ge=2, le=8)
    full_world_prob: float = Field(default=0.25, ge=0.0, le=1.0)
    world_scene_types: list[WorldSceneType] = Field(default_factory=_default_world_scenes)
    mitsuba_variant: Literal["auto", "cuda_ad_rgb", "llvm_ad_rgb"] = "auto"


class LossWeights(BaseModel):
    """Loss terms balancing attack strength and physical printability."""

    attack_weight: float = Field(default=1.0, gt=0.0)
    tv_weight: float = Field(default=0.08, ge=0.0)
    nps_weight: float = Field(default=0.03, ge=0.0)
    print_fidelity_weight: float = Field(default=0.04, ge=0.0)
    fpi_iou_weight: float = Field(default=0.25, ge=0.0)
    fni_margin: float = Field(default=0.05, ge=0.0, le=0.5)


class TrainConfig(BaseModel):
    """End-to-end training configuration for one adversarial patch run."""

    name: str
    mode: PatchMode
    target_class_name: str = "person"
    target_class_id: int = 0
    backend: SimBackend = "3d_world"
    models: list[str] = Field(default_factory=lambda: ["yolo11n.pt"])
    patch_resolution: int = Field(default=256, ge=64, le=512)
    img_size: int = Field(default=640, ge=320, le=1280)
    steps: int = Field(default=240, ge=1, le=5000)
    batch_size: int = Field(default=4, ge=1, le=32)
    lr: float = Field(default=0.04, gt=0.0, le=1.0)
    lr_min: float = Field(default=0.004, gt=0.0, le=1.0)
    seed: int = 42
    init_mode: InitMode = "spectral_noise"
    param_style: ParamStyle = "raw"
    curriculum: bool = False
    ema_decay: float = Field(default=0.0, ge=0.0, lt=1.0)
    decoy_class_id: int | None = None
    decoy_weight: float = Field(default=0.0, ge=0.0, le=2.0)
    patch_scale_range: tuple[float, float] = (0.28, 0.44)
    sim3d: Sim3DConfig = Field(default_factory=Sim3DConfig)
    phys3d: Phys3DEoTConfig = Field(default_factory=Phys3DEoTConfig)
    losses: LossWeights = Field(default_factory=LossWeights)
    output_dir: Path = Path("runs/default")
    save_every: int = Field(default=60, ge=1)

    @field_validator("models")
    @classmethod
    def _non_empty_models(cls, value: list[str]) -> list[str]:
        if not value:
            raise ValueError("models must contain at least one YOLO model name")
        return value

    @model_validator(mode="after")
    def _validate_train_cfg(self) -> TrainConfig:
        _check_range(self.patch_scale_range, "patch_scale_range")
        if self.lr_min > self.lr:
            raise ValueError("lr_min must be <= lr")
        return self


class EvalConfig(BaseModel):
    """Independent high-fidelity 3D physical benchmark configuration."""

    spp_eval: int = Field(default=16, ge=2, le=128)
    num_samples: int = Field(default=24, ge=4, le=200)
    distances_m: list[float] = Field(default_factory=lambda: [1.2, 2.5, 5.0, 9.0])
    azimuths_deg: list[float] = Field(default_factory=lambda: [-45.0, -20.0, 0.0, 20.0, 45.0])
    elevations_deg: list[float] = Field(default_factory=lambda: [-15.0, 0.0, 15.0, 28.0])
    surface_types: list[SurfaceType] = Field(default_factory=_default_surface_types)
    conf_threshold: float = Field(default=0.25, ge=0.05, le=0.95)
    iou_threshold: float = Field(default=0.45, ge=0.1, le=0.95)
    models: list[str] = Field(default_factory=lambda: ["yolo11n.pt", "yolov8n.pt"])
    seed: int = 1337


class ForgeSettings(BaseSettings):
    """Environment-driven filesystem paths and runtime defaults."""

    model_config = SettingsConfigDict(env_prefix="YPF_", extra="ignore")

    coco_dir: Path = Path("/home/aneel/datasets/coco_val2017_clean")
    recorded_dir: Path = Path("/home/aneel/datasets/yolo-patch-lens-recorded")
    apricot_dir: Path = Path("/home/aneel/datasets/apricot")
    weights_dir: Path = Path("/home/aneel/yolo-patch-forge/weights")
    runs_dir: Path = Path("/home/aneel/yolo-patch-forge/runs")
    device: str = "cuda"
