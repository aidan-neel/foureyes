"""Request and response models of the web API."""

from __future__ import annotations

from typing import Literal, get_args

from pydantic import BaseModel, Field, model_validator

from yolo_patch_forge.config import (
    Dust2CharacterType,
    Dust2WorldSceneType,
    PatchMode,
    SimBackend,
    SurfaceType,
    WorldSceneType,
)
from yolo_patch_forge.dataset_gen.schema import RenderedSampleRecord
from yolo_patch_forge.eval.bench3d import ComparisonReport
from yolo_patch_forge.models.yolo_adapter import Detection

LightingRegime = Literal["sunny_direct", "oblique_shadow", "indoor_warm", "overcast_cool"]
DetectorName = Literal["yolo11n.pt", "yolov8n.pt", "yolo11m.pt"]
Staging = Literal["agent", "poster"]
PosterMountName = Literal["easel_flat", "easel_bowed", "wall_lean"]
FpiRange = Literal["near", "far"]


class HealthResponse(BaseModel):
    status: Literal["ok"] = "ok"
    gpu_available: bool
    gpu_name: str
    vram_used_mb: int
    vram_total_mb: int
    sim_loaded: bool
    busy: bool


class UnloadResponse(BaseModel):
    unloaded: bool


class FpiBenchItem(BaseModel):
    """One frozen 30-scene Dust II poster run: on-poster target hits per detector."""

    range: FpiRange
    json_url: str
    scenes: int
    spp: int
    primary_hit_rate: float
    hit_rate: dict[str, float]
    control_hit_rate: dict[str, float]
    mean_on_poster_conf: dict[str, float]
    per_mount_hits: dict[str, dict[str, int]]


class PatchItem(BaseModel):
    """One trained patch with its benchmark headline numbers and file links."""

    id: str
    suite: str
    suite_label: str
    preset: str
    name: str
    mode: PatchMode
    backend: SimBackend
    target_class: str
    asr_yolo11n: float | None
    asr_yolov8n: float | None
    mean_conf_yolo11n: float | None
    mean_conf_yolov8n: float | None
    full_world_asr_yolo11n: float | None
    full_world_asr_yolov8n: float | None
    tv_loss: float
    nps_loss: float
    printability: float
    physical_width_cm: float
    physical_height_cm: float
    print_dpi: int
    raw_url: str
    print_url: str
    has_print_ready: bool
    print_sheet_urls: list[str]
    fpi_bench: list[FpiBenchItem]
    side_by_side_urls: list[str]
    grid_url: str | None
    full_world_grid_url: str | None


class PatchListResponse(BaseModel):
    patches: list[PatchItem]


class SimRenderRequest(BaseModel):
    patch_id: str = Field(max_length=200)
    world_scene: WorldSceneType = "outdoor_street"
    character: Dust2CharacterType = "t_phoenix"
    surface_type: SurfaceType = "cloth_fold"
    lighting: LightingRegime = "sunny_direct"
    distance_m: float = Field(default=2.5, ge=0.8, le=12.0)
    azimuth_deg: float = Field(default=15.0, ge=-55.0, le=55.0)
    elevation_deg: float = Field(default=5.0, ge=-25.0, le=35.0)
    spp: int = Field(default=8, ge=2, le=16)
    model: DetectorName = "yolo11n.pt"
    seed: int = Field(default=42, ge=0, le=100000)
    staging: Staging = "agent"
    mount: PosterMountName = "easel_flat"

    @model_validator(mode="after")
    def _poster_needs_dust2(self) -> SimRenderRequest:
        if self.staging == "poster" and self.world_scene not in get_args(Dust2WorldSceneType):
            raise ValueError("poster staging renders only in a Dust II world; pick a dust2_ scene")

        return self


class SimRenderResponse(BaseModel):
    patch_id: str
    model: DetectorName
    world_scene: WorldSceneType
    character: Dust2CharacterType = "t_phoenix"
    staging: Staging = "agent"
    mount: PosterMountName = "easel_flat"
    surface_type: SurfaceType
    lighting: LightingRegime
    distance_m: float
    azimuth_deg: float
    elevation_deg: float
    spp: int
    elapsed_ms: float
    patch_box: list[float]
    target_box: list[float] | None
    clean_image_b64: str
    patched_image_b64: str
    clean_annotated_b64: str
    patched_annotated_b64: str
    clean_detections: list[Detection]
    patched_detections: list[Detection]


class BenchmarkSuiteItem(BaseModel):
    suite: str
    label: str
    train_steps: int
    batch_size: int
    train_models: list[str]
    eval_models: list[str]
    eval_samples: int
    eval_spp: int
    comparisons: list[ComparisonReport]
    charts: dict[str, str]


class HillclimbRow(BaseModel):
    """One row of the hillclimb decision log, kept as the text the log records."""

    round: str = ""
    subsystem: str = ""
    hypothesis: str = ""
    source: str = ""
    before: str = ""
    after: str = ""
    delta: str = ""
    tests: str = ""
    verdict: str = ""
    commit: str = ""
    note: str = ""


class BenchmarksResponse(BaseModel):
    suites: list[BenchmarkSuiteItem]
    hillclimb_log: list[HillclimbRow]


class DatasetItem(RenderedSampleRecord):
    image_url: str
    clean_url: str | None
    mask_url: str | None


class DatasetPageResponse(BaseModel):
    available: bool
    dataset_name: str = ""
    version: str = ""
    patch_count: int = 0
    benign_texture_count: int = 0
    split_disjoint_verified: bool = False
    scene_counts: dict[str, int] = Field(default_factory=dict)
    classes: list[str] = Field(default_factory=list)
    total: int = 0
    page: int = 1
    page_size: int = 24
    items: list[DatasetItem] = Field(default_factory=list)
