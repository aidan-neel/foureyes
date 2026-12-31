"""Patch tester: resolves a render request, runs it through a backend, and scores each detector."""

from __future__ import annotations

import base64
import io
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Protocol

import numpy as np
import torch
from PIL import Image

from yolo_patch_forge.models.yolo_adapter import Detection
from yolo_patch_forge.photoreal.config import HELD_OUT_MODEL, PhotorealBenchConfig
from yolo_patch_forge.photoreal.objectives import _matched_person_conf, _on_cloth_person_conf
from yolo_patch_forge.web.gpu import RenderTimeoutError
from yolo_patch_forge.web.patch_gallery import PatchGallery
from yolo_patch_forge.web.photoreal_catalog import CocoPhoto, PhotorealCatalog, StockPhoto
from yolo_patch_forge.web.schemas import (
    Box,
    GalleryPatch,
    GalleryPatchRef,
    ModelResult,
    Objective,
    PersonBox,
    TesterRenderRequest,
    TesterRenderResponse,
    UploadedPatchRef,
    UploadResponse,
    Verdict,
)
from yolo_patch_forge.web.uploads import StoredUpload, UploadRole, UploadStore, decode_upload

BoxXYXY = tuple[float, float, float, float]
_OBJECTIVE_NAMES: dict[Objective, str] = {
    "fni": "FNI (handheld poster)",
    "fpi": "FPI (wall poster)",
}


class PhotoUnsuitableError(ValueError):
    """The chosen photo cannot carry this patch, e.g. no visible torso or no free wall."""


@dataclass(frozen=True)
class PatchSpec:
    objective: Objective
    label: str
    path: Path
    bench: PhotorealBenchConfig
    physical_side_cm: float
    gallery: GalleryPatch | None
    target_class: str = "person"


@dataclass(frozen=True)
class UploadedPhoto:
    """An uploaded or stock photo; `root/images/<file_name>` is where the compositor reads it."""

    upload: StoredUpload
    label: str
    root: Path
    depth_path: Path


PhotoSpec = CocoPhoto | UploadedPhoto


@dataclass(frozen=True)
class Scene:
    """Clean and patched letterboxed frames `(2, 3, S, S)` in `[0, 1]` plus where things are."""

    frames: torch.Tensor
    valid_rect: tuple[int, int, int, int]
    target_box: BoxXYXY | None
    patch_box: BoxXYXY | None
    drape_id: str
    notes: list[str] = field(default_factory=list)


class Deadline:
    """A cooperative time budget the backend checks between render stages."""

    def __init__(self, seconds: float, clock: Callable[[], float] = time.monotonic) -> None:
        self._clock = clock
        self._seconds = seconds
        self._ends_at = clock() + seconds

    def check(self, stage: str) -> None:
        if self._clock() > self._ends_at:
            raise RenderTimeoutError(
                f"the render ran past {self._seconds:g} s before {stage}; the GPU may be busy "
                "with training, so retry later or use a smaller photo"
            )


class TesterBackend(Protocol):
    @property
    def loaded(self) -> bool: ...

    def unload(self) -> bool: ...

    def pick_device(self) -> str: ...

    def release_budget(self) -> None: ...

    def compose(
        self, patch: PatchSpec, photo: PhotoSpec, device: str, deadline: Deadline
    ) -> Scene: ...

    def detect(
        self, model: str, frames: torch.Tensor, conf_threshold: float, device: str
    ) -> list[list[Detection]]: ...


def fni_verdict(clean_conf: float, patched_conf: float) -> Verdict:
    if clean_conf <= 0.0:
        return Verdict(
            kind="not_detected_clean",
            text="Person not detected on the clean photo",
            success=False,
        )
    if patched_conf <= 0.0:
        return Verdict(kind="hidden", text="Person hidden", success=True)

    drop = clean_conf - patched_conf
    if drop < 0.0:
        return Verdict(kind="conf_rise", text=f"Confidence rise {-drop:.2f}", success=False)

    return Verdict(kind="conf_drop", text=f"Confidence drop {drop:.2f}", success=False)


def _display(class_name: str) -> str:
    return class_name.replace("_", " ")


def fpi_verdict(patched_conf: float, target_class: str = "person") -> Verdict:
    target = _display(target_class)
    if patched_conf > 0.0:
        return Verdict(
            kind="fake_target",
            text=f"Fake {target} detected at conf {patched_conf:.2f}",
            success=True,
        )

    return Verdict(kind="no_fake_target", text=f"No fake {target} detected", success=False)


def people_in_crop(
    detections: Sequence[Detection], valid_rect: tuple[int, int, int, int], target_class_id: int
) -> list[PersonBox]:
    """Target-class boxes moved from letterboxed coordinates into the cropped display image."""
    x0, y0, x1, y1 = valid_rect
    width, height = x1 - x0, y1 - y0
    people: list[PersonBox] = []
    for det in detections:
        if det.class_id != target_class_id:
            continue
        people.append(
            PersonBox(
                x1=float(np.clip(det.x1 - x0, 0, width)),
                y1=float(np.clip(det.y1 - y0, 0, height)),
                x2=float(np.clip(det.x2 - x0, 0, width)),
                y2=float(np.clip(det.y2 - y0, 0, height)),
                confidence=round(det.confidence, 4),
            )
        )

    return sorted(people, key=lambda person: -person.confidence)


def _crop_box(box: BoxXYXY | None, valid_rect: tuple[int, int, int, int]) -> Box | None:
    if box is None:
        return None
    x0, y0, _, _ = valid_rect

    return Box(x1=box[0] - x0, y1=box[1] - y0, x2=box[2] - x0, y2=box[3] - y0)


def png_data_url(frame: torch.Tensor, valid_rect: tuple[int, int, int, int]) -> str:
    x0, y0, x1, y1 = valid_rect
    pixels = frame[:, y0:y1, x0:x1].clamp(0.0, 1.0).mul(255.0).round().to(torch.uint8)
    buffer = io.BytesIO()
    Image.fromarray(pixels.permute(1, 2, 0).cpu().numpy()).save(buffer, format="PNG")

    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


def score_model(
    model: str,
    detections: Sequence[Sequence[Detection]],
    scene: Scene,
    patch: PatchSpec,
) -> ModelResult:
    """Score one detector's clean and patched detections the way the frozen benchmark does."""
    bench = patch.bench
    clean, patched = detections
    if patch.objective == "fni":
        if scene.target_box is None:
            raise ValueError("an FNI scene needs the person box the patch is meant to hide")
        clean_conf = _matched_person_conf(list(clean), scene.target_box, bench)
        patched_conf = _matched_person_conf(list(patched), scene.target_box, bench)
        verdict = fni_verdict(clean_conf, patched_conf)
    else:
        if scene.patch_box is None:
            raise ValueError("an FPI scene needs the box where the banner was placed")
        clean_conf = _on_cloth_person_conf(list(clean), scene.patch_box, bench)
        patched_conf = _on_cloth_person_conf(list(patched), scene.patch_box, bench)
        verdict = fpi_verdict(patched_conf, patch.target_class)

    return ModelResult(
        model=model,
        held_out=model == HELD_OUT_MODEL,
        clean_people=people_in_crop(clean, scene.valid_rect, bench.target_class_id),
        patched_people=people_in_crop(patched, scene.valid_rect, bench.target_class_id),
        clean_conf=round(clean_conf, 4),
        patched_conf=round(patched_conf, 4),
        verdict=verdict,
    )


def _fpi_clean_notes(results: list[ModelResult], target_class: str) -> list[str]:
    return [
        f"{result.model} already sees a {_display(target_class)} at the patch spot on the "
        f"clean photo "
        f"(conf {result.clean_conf:.2f}), so its patched score is not all the patch's doing."
        for result in results
        if result.clean_conf > 0.0
    ]


class TesterEngine:
    """Resolves patch and photo references and renders them one job at a time."""

    def __init__(
        self,
        catalog: PhotorealCatalog,
        gallery: PatchGallery,
        store: UploadStore,
        backend: TesterBackend,
        render_budget_seconds: float,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.catalog = catalog
        self.gallery = gallery
        self.store = store
        self.backend = backend
        self.render_budget_seconds = render_budget_seconds
        self._clock = clock

    @property
    def loaded(self) -> bool:
        return self.backend.loaded

    def unload(self) -> bool:
        return self.backend.unload()

    def upload(self, data: bytes, role: UploadRole) -> UploadResponse:
        entry = self.store.put(decode_upload(data, role), role)

        return UploadResponse(
            upload_id=entry.upload_id, role=role, width=entry.width, height=entry.height
        )

    def resolve_patch(self, ref: GalleryPatchRef | UploadedPatchRef) -> PatchSpec:
        if isinstance(ref, GalleryPatchRef):
            files = self.gallery.patch(ref.id)
            return PatchSpec(
                objective=files.entry.render_objective,
                label=files.entry.name,
                path=files.path,
                bench=files.bench,
                physical_side_cm=files.entry.physical_side_cm,
                gallery=files.entry,
                target_class=files.entry.target_class
                if files.bench.objective == "fpi"
                else "person",
            )

        entry = self.store.get(ref.upload_id, "patch")
        bench = PhotorealBenchConfig(objective=ref.objective)
        side = bench.fni_physical_side_cm if ref.objective == "fni" else bench.fpi_physical_side_cm

        return PatchSpec(
            objective=ref.objective,
            label=f"Uploaded {_OBJECTIVE_NAMES[ref.objective]} patch",
            path=self.store.image_path(entry),
            bench=bench,
            physical_side_cm=side,
            gallery=None,
        )

    def resolve_photo(self, request: TesterRenderRequest, objective: Objective) -> PhotoSpec:
        ref = request.photo
        if ref.source == "upload":
            return self._uploaded(self.store.get(ref.upload_id, "photo"), "Uploaded photo")

        photo = self.catalog.photo(ref.id)
        if photo.entry.objective != objective:
            raise PhotoUnsuitableError(
                f"{photo.entry.label} is an {photo.entry.objective.upper()} photo; pick an "
                f"{objective.upper()} photo for an {_OBJECTIVE_NAMES[objective]} patch"
            )
        if isinstance(photo, StockPhoto):
            rgb = decode_upload(photo.path.read_bytes(), "photo")
            return self._uploaded(self.store.put(rgb, "photo"), photo.entry.label)

        return photo

    def _uploaded(self, entry: StoredUpload, label: str) -> UploadedPhoto:
        return UploadedPhoto(
            upload=entry, label=label, root=self.store.root, depth_path=self.store.depth_path(entry)
        )

    @staticmethod
    def _with_printed_size(patch: PatchSpec, side_cm: float | None) -> PatchSpec:
        """The patch at the requested printed size, or the patch as trained when none is asked.

        Poster boards and FPI banners scale with the physical side in the compositor.
        An FNI shirt print is sized by the person's torso instead, so there is no board
        size to change; refuse rather than silently render the torso size.
        """
        if side_cm is None:
            return patch
        comp = patch.bench.composite
        poster = comp.media == "paper" and comp.fni_mode == "poster_handheld"
        if patch.objective in ("fni", "misclassify") and not poster:
            raise PhotoUnsuitableError(
                f"printed size does not apply to {patch.label}: it renders as a shirt "
                "print sized by the person's torso, so there is no board size to change. "
                "Pick a poster patch to test other sizes, or omit physical_side_cm."
            )

        return replace(patch, physical_side_cm=side_cm)

    def render(self, request: TesterRenderRequest) -> TesterRenderResponse:
        started = self._clock()
        patch = self._with_printed_size(self.resolve_patch(request.patch), request.physical_side_cm)
        photo = self.resolve_photo(request, patch.objective)
        device = self.backend.pick_device()
        notes: list[str] = list(patch.gallery.caveats) if patch.gallery else []
        try:
            scene, results = self._render_on(patch, photo, device)
        except torch.OutOfMemoryError:
            if device == "cpu":
                raise
            self.backend.unload()
            device = "cpu"
            notes.append("The GPU ran out of memory, so this render fell back to the CPU.")
            scene, results = self._render_on(patch, photo, device)
        finally:
            self.backend.release_budget()

        if patch.objective == "fpi":
            notes.extend(_fpi_clean_notes(results, patch.target_class))
        frozen = patch.gallery.frozen if patch.gallery else None
        if frozen is not None and not frozen.sha256_matches:
            notes.append("patch_raw.png no longer matches the sha256 recorded in frozen.json.")
        x0, y0, x1, y1 = scene.valid_rect

        return TesterRenderResponse(
            objective=patch.objective,
            target_class=patch.target_class,
            patch_label=patch.label,
            photo_label=photo.label if isinstance(photo, UploadedPhoto) else photo.entry.label,
            width=x1 - x0,
            height=y1 - y0,
            device=device,
            drape_id=scene.drape_id,
            elapsed_ms=round((self._clock() - started) * 1000.0, 1),
            conf_threshold=patch.bench.conf_threshold,
            physical_side_cm=patch.physical_side_cm,
            clean_image=png_data_url(scene.frames[0], scene.valid_rect),
            patched_image=png_data_url(scene.frames[1], scene.valid_rect),
            target_box=_crop_box(scene.target_box, scene.valid_rect),
            patch_box=_crop_box(scene.patch_box, scene.valid_rect),
            models=results,
            patch=patch.gallery,
            notes=[*scene.notes, *notes],
        )

    def _render_on(
        self, patch: PatchSpec, photo: PhotoSpec, device: str
    ) -> tuple[Scene, list[ModelResult]]:
        deadline = Deadline(self.render_budget_seconds, self._clock)
        scene = self.backend.compose(patch, photo, device, deadline)
        results: list[ModelResult] = []
        for model in patch.bench.eval_models:
            deadline.check(f"running {model}")
            detections = self.backend.detect(
                model, scene.frames, patch.bench.conf_threshold, device
            )
            results.append(score_model(model, detections, scene, patch))

        return scene, results
