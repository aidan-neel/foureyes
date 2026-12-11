"""Request and response models of the web API."""

from __future__ import annotations

import math
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

Objective = Literal["fni", "fpi"]
UploadId = Annotated[str, Field(pattern=r"^[0-9a-f]{16}$")]
GalleryId = Annotated[str, Field(min_length=1, max_length=128, pattern=r"^[A-Za-z0-9_-]+$")]
PatchId = Annotated[str, Field(min_length=1, max_length=128, pattern=r"^[A-Za-z0-9_-]+$")]
GalleryGroup = Literal["photoreal", "fresh", "earlier"]
PatchBadge = Literal["frozen", "earlier_iteration", "fresh", "earlier"]
PatchObjective = Literal["fni", "fpi", "misclassify"]

PRINTED_SIDE_MIN_CM = 10.0
PRINTED_SIDE_MAX_CM = 150.0


class HealthResponse(BaseModel):
    status: Literal["ok"] = "ok"
    gpu_available: bool
    gpu_name: str
    vram_used_mb: int
    vram_total_mb: int
    models_loaded: bool
    busy: bool


class BenchmarkSummary(BaseModel):
    """Per-model metrics from one frozen benchmark run, as the benchmark JSON records them."""

    model_config = ConfigDict(extra="ignore")

    split: str
    image_count: int
    per_model: dict[str, dict[str, float]]
    json_url: str | None = None


class FrozenPatch(BaseModel):
    id: str
    objective: Objective
    physical_side_cm: float
    frozen_at: str
    sha256: str
    sha256_matches: bool
    image_url: str
    test: BenchmarkSummary | None
    val: BenchmarkSummary | None


class TrainedScore(BaseModel):
    """A score the patch's own trainer recorded, outside the photoreal benchmark."""

    label: str
    value: float


class GalleryPatch(BaseModel):
    id: str
    group: GalleryGroup
    badge: PatchBadge
    name: str
    source: str
    objective: PatchObjective
    render_objective: Objective
    target_class: str
    target_class_id: int
    split: str | None
    physical_side_cm: float
    board_side_cm_range: tuple[float, float] | None = None
    media: Literal["paper", "cloth"]
    render_mode: str
    metrics: BenchmarkSummary | None
    metrics_note: str | None
    trained_score: TrainedScore | None
    frozen: FrozenPatch | None
    caveats: list[str]
    thumb_url: str
    image_url: str


class GalleryPhoto(BaseModel):
    id: str
    source: Literal["coco", "stock"]
    objective: Objective
    split: Literal["test", "val", "stock"]
    label: str
    width: int
    height: int
    thumb_url: str


class PhotorealCatalogResponse(BaseModel):
    patches: list[GalleryPatch]
    photos: list[GalleryPhoto]
    eval_models: list[str]
    held_out_model: str


class UploadResponse(BaseModel):
    upload_id: str
    role: Literal["photo", "patch"]
    width: int
    height: int


class GalleryPatchRef(BaseModel):
    model_config = ConfigDict(extra="forbid")

    source: Literal["gallery"]
    id: PatchId


class UploadedPatchRef(BaseModel):
    model_config = ConfigDict(extra="forbid")

    source: Literal["upload"]
    upload_id: UploadId
    objective: Objective


class GalleryPhotoRef(BaseModel):
    model_config = ConfigDict(extra="forbid")

    source: Literal["gallery"]
    id: GalleryId


class UploadedPhotoRef(BaseModel):
    model_config = ConfigDict(extra="forbid")

    source: Literal["upload"]
    upload_id: UploadId


class TesterRenderRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    patch: Annotated[GalleryPatchRef | UploadedPatchRef, Field(discriminator="source")]
    photo: Annotated[GalleryPhotoRef | UploadedPhotoRef, Field(discriminator="source")]
    physical_side_cm: float | None = Field(
        default=None,
        description=(
            "Printed patch side in cm; omit to use the patch's own size. "
            f"Must be between {PRINTED_SIDE_MIN_CM:g} and {PRINTED_SIDE_MAX_CM:g} cm."
        ),
    )

    @field_validator("physical_side_cm")
    @classmethod
    def _printed_side_in_range(cls, value: float | None) -> float | None:
        if value is None:
            return None
        if not math.isfinite(value) or not (PRINTED_SIDE_MIN_CM <= value <= PRINTED_SIDE_MAX_CM):
            raise ValueError(
                f"physical_side_cm must be between {PRINTED_SIDE_MIN_CM:g} and "
                f"{PRINTED_SIDE_MAX_CM:g} cm (about 3.9 to 59.1 in); got {value:g} cm. "
                "Pick a printed size in that range, or omit physical_side_cm to use "
                "the patch's own size."
            )
        return value


class Box(BaseModel):
    x1: float
    y1: float
    x2: float
    y2: float


class PersonBox(Box):
    confidence: float


VerdictKind = Literal[
    "hidden",
    "conf_drop",
    "conf_rise",
    "not_detected_clean",
    "fake_target",
    "no_fake_target",
]


class Verdict(BaseModel):
    kind: VerdictKind
    text: str
    success: bool


class ModelResult(BaseModel):
    model: str
    held_out: bool
    clean_people: list[PersonBox]
    patched_people: list[PersonBox]
    clean_conf: float
    patched_conf: float
    verdict: Verdict


class TesterRenderResponse(BaseModel):
    objective: Objective
    target_class: str
    patch_label: str
    photo_label: str
    width: int
    height: int
    device: str
    drape_id: str
    elapsed_ms: float
    conf_threshold: float
    physical_side_cm: float
    clean_image: str
    patched_image: str
    target_box: Box | None
    patch_box: Box | None
    models: list[ModelResult]
    patch: GalleryPatch | None
    notes: list[str]
