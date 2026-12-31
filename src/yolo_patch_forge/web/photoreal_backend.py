"""Real patch-tester backend: photoreal compositor, YOLO detectors, and upload annotation."""

from __future__ import annotations

import gc
import logging
import math
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from ultralytics import YOLO

from yolo_patch_forge.attacks.patch_io import load_patch_tensor
from yolo_patch_forge.config import PrinterConfig
from yolo_patch_forge.models.yolo_adapter import Detection, DifferentiableYOLO
from yolo_patch_forge.photoreal.coco_photos import (
    FniPhotoRecord,
    FpiPhotoRecord,
    prepare_fni_photo,
    prepare_fpi_photo,
)
from yolo_patch_forge.photoreal.compositor import composite_fni_batch, composite_fpi_batch
from yolo_patch_forge.photoreal.config import CompositeConfig, DrapeKind
from yolo_patch_forge.photoreal.depth_model import DEFAULT_DEPTH_CACHE_DIR, MetricDepthEstimator
from yolo_patch_forge.photoreal.depth_surface import find_best_support_mount
from yolo_patch_forge.photoreal.drape_render import BakedDrape, load_drape_bank
from yolo_patch_forge.photoreal.eligibility import fni_handheld_poster_eligible
from yolo_patch_forge.photoreal.paper_mounts import find_best_poster_wall_mount
from yolo_patch_forge.photoreal.photo_analysis import compute_torso_patch_quad
from yolo_patch_forge.web.gpu import UnavailableError
from yolo_patch_forge.web.photoreal_catalog import CocoPhoto
from yolo_patch_forge.web.photoreal_occluders import other_people_occluder_mask
from yolo_patch_forge.web.photoreal_tester import (
    Deadline,
    PatchSpec,
    PhotoSpec,
    PhotoUnsuitableError,
    Scene,
    UploadedPhoto,
)
from yolo_patch_forge.web.schemas import Objective

logger = logging.getLogger(__name__)

COCO_IMG_SIZE = 640
MAX_IMG_SIZE = 1024
_FNI_KINDS: frozenset[DrapeKind] = frozenset({"torso"})
_FPI_KINDS: frozenset[DrapeKind] = frozenset(
    {"hanging_pins_2", "hanging_pins_3", "rail_drape", "table_edge"}
)
_MOUNT_DRAPE: dict[str, DrapeKind] = {
    "wall": "hanging_pins_2",
    "rail": "rail_drape",
    "table": "table_edge",
}
_POSE_WEIGHTS = "yolo11n-pose.pt"
_SEG_WEIGHTS = "yolo11n-seg.pt"
_TORSO_KEYPOINTS = (5, 6, 11, 12)
_KEYPOINT_MIN_CONF = 0.5
_MASK_MIN_IOU = 0.3
_MIB = 1 << 20


def _round_up_32(value: int) -> int:
    return int(math.ceil(value / 32) * 32)


def upload_img_size(width: int, height: int) -> int:
    """Letterbox side for an upload: its long side rounded to a stride of 32, within 640..1024."""
    return min(max(_round_up_32(max(width, height)), COCO_IMG_SIZE), MAX_IMG_SIZE)


def letterbox_rect(width: int, height: int, img_size: int) -> tuple[int, int, int, int]:
    """The image area inside a letterboxed frame, matching `resize_and_letterbox_np`."""
    scale = img_size / max(width, height)
    new_w, new_h = max(1, round(width * scale)), max(1, round(height * scale))
    pad_x, pad_y = (img_size - new_w) // 2, (img_size - new_h) // 2

    return pad_x, pad_y, pad_x + new_w, pad_y + new_h


def _box_iou(a: np.ndarray, b: np.ndarray) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter

    return float(inter / union) if union > 0 else 0.0


def mask_box(mask: torch.Tensor) -> tuple[float, float, float, float] | None:
    """The `(x1, y1, x2, y2)` box around the pixels a `(1, H, W)` patch mask mostly covers."""
    ys, xs = torch.nonzero(mask.squeeze(0) > 0.5, as_tuple=True)
    if not xs.numel():
        return None

    return float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1)


def composite_config(patch: PatchSpec) -> CompositeConfig:
    """The benchmark's deterministic compositor settings for this patch."""
    side_key = "fni_physical_side_cm" if patch.objective == "fni" else "fpi_physical_side_cm"

    return patch.bench.composite.model_copy(
        update={
            "deterministic": True,
            "jpeg_prob": 0.0,
            side_key: patch.physical_side_cm,
        }
    )


def is_paper_poster(comp: CompositeConfig, objective: Objective) -> bool:
    """Whether this objective composes a printed paper poster rather than cloth."""
    if comp.media != "paper":
        return False

    mode = comp.fni_mode if objective == "fni" else comp.fpi_mode

    return mode == ("poster_handheld" if objective == "fni" else "poster_wall")


class PhotorealBackend:
    """Loads models lazily on one device and keeps the process under a VRAM budget."""

    def __init__(
        self,
        weights_dir: Path,
        drapes_dir: Path,
        coco_dir: Path,
        vram_budget_mb: int,
        min_free_vram_mb: int,
    ) -> None:
        self.weights_dir = weights_dir
        self.coco_dir = coco_dir
        self.drapes_dir = drapes_dir
        self.vram_budget_mb = vram_budget_mb
        self.min_free_vram_mb = min_free_vram_mb
        self._detectors: dict[str, DifferentiableYOLO] = {}
        self._annotators: dict[str, YOLO] = {}
        self._depth: MetricDepthEstimator | None = None
        self._device: str | None = None
        self._drapes: dict[Objective, list[BakedDrape]] = {}
        self._budget_set = False

    @property
    def loaded(self) -> bool:
        return bool(self._detectors or self._annotators or self._depth is not None)

    def unload(self) -> bool:
        was_loaded = self.loaded
        self._detectors.clear()
        self._annotators.clear()
        if self._depth is not None:
            self._depth.close()
        self._depth = None
        self._device = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        return was_loaded

    def pick_device(self) -> str:
        """CUDA when it has room for the tester, else CPU; never more than the VRAM budget."""
        if not torch.cuda.is_available():
            return "cpu"
        if self._device == "cuda":
            return "cuda"

        free, total = torch.cuda.mem_get_info()
        if free < self.min_free_vram_mb * _MIB:
            logger.info("Only %d MiB VRAM free; rendering on CPU", free // _MIB)
            return "cpu"
        if not self._budget_set:
            torch.cuda.set_per_process_memory_fraction(min(1.0, self.vram_budget_mb * _MIB / total))
            self._budget_set = True

        return "cuda"

    def release_budget(self) -> None:
        """Lifts the memory cap, which torch applies to the live detector in this process too."""
        if self._budget_set:
            torch.cuda.set_per_process_memory_fraction(1.0)
            self._budget_set = False

    def _use_device(self, device: str) -> None:
        if self._device is not None and self._device != device:
            self.unload()
        self._device = device

    def _drape_bank(self, objective: Objective) -> list[BakedDrape]:
        if objective not in self._drapes:
            kinds = set(_FNI_KINDS if objective == "fni" else _FPI_KINDS)
            bank = load_drape_bank(self.drapes_dir, kind_filter=kinds)
            if not bank:
                raise UnavailableError(
                    f"no {objective.upper()} drapes in {self.drapes_dir}; bake them with "
                    "scripts/photoreal_bake_drapes.py"
                )
            self._drapes[objective] = bank

        return self._drapes[objective]

    def _detector(self, model: str, device: str) -> DifferentiableYOLO:
        self._use_device(device)
        if model not in self._detectors:
            self._detectors[model] = DifferentiableYOLO(model, self.weights_dir, device)

        return self._detectors[model]

    def _annotator(self, weights: str, device: str) -> YOLO:
        self._use_device(device)
        if weights not in self._annotators:
            path = self.weights_dir / weights
            if not path.is_file():
                raise UnavailableError(f"{path} is missing; download {weights} into weights/")
            self._annotators[weights] = YOLO(str(path)).to(device)

        return self._annotators[weights]

    def _depth_model(self, device: str) -> MetricDepthEstimator:
        self._use_device(device)
        if self._depth is None:
            self._depth = MetricDepthEstimator(device=device, cache_dir=None)

        return self._depth

    def detect(
        self, model: str, frames: torch.Tensor, conf_threshold: float, device: str
    ) -> list[list[Detection]]:
        detector = self._detector(model, device)
        with torch.no_grad():
            return detector.predict_nms(frames.to(device, torch.float32), conf_threshold)

    def compose(self, patch: PatchSpec, photo: PhotoSpec, device: str, deadline: Deadline) -> Scene:
        self._use_device(device)
        patch_tensor = load_patch_tensor(patch.path, device=device).float()
        printer = PrinterConfig(
            profile="epson_enhanced_matte",
            physical_width_cm=patch.physical_side_cm,
            physical_height_cm=patch.physical_side_cm,
        )
        if patch.objective == "fni":
            return self._compose_fni(patch, photo, patch_tensor, printer, device, deadline)

        return self._compose_fpi(patch, photo, patch_tensor, printer, device, deadline)

    def _compose_fni(
        self,
        patch: PatchSpec,
        photo: PhotoSpec,
        patch_tensor: torch.Tensor,
        printer: PrinterConfig,
        device: str,
        deadline: Deadline,
    ) -> Scene:
        comp = composite_config(patch)
        poster = is_paper_poster(comp, "fni")
        drapes = self._drape_bank("fni")
        notes: list[str] = []
        depth_dir = DEFAULT_DEPTH_CACHE_DIR
        extra_fg_mask: np.ndarray | None = None
        if isinstance(photo, CocoPhoto):
            record = photo.record
            if not isinstance(record, FniPhotoRecord):
                raise PhotoUnsuitableError(f"{photo.entry.label} is not an FNI photo")
            img_size, coco_dir = patch.bench.img_size, self.coco_dir
            drape = drapes[photo.index % len(drapes)]
        else:
            deadline.check("finding the person")
            needs_depth = poster or comp.fni_mode == "v5"
            record, extra_fg_mask = self._annotate_person(photo, device, estimate_depth=needs_depth)
            if poster and not fni_handheld_poster_eligible(record):
                raise PhotoUnsuitableError(
                    f"this photo does not show a person who can hold a "
                    f"{patch.physical_side_cm / 2.54:g} in poster: stand upright facing "
                    "the camera with the head, both shoulders and both hips visible, "
                    "the whole torso in frame, and clear space below the chin"
                )
            img_size = upload_img_size(record.width, record.height)
            coco_dir, drape = photo.root, drapes[0]
            depth_dir = photo.depth_path.parent
            notes.append(
                "Person box, keypoints and mask come from yolo11n-pose and yolo11n-seg, "
                "not from COCO annotations."
            )

        deadline.check("preparing the photo")
        prepared = prepare_fni_photo(
            record,
            coco_dir,
            img_size,
            remove_shirt_logo=comp.remove_shirt_logo,
            depth_cache_dir=depth_dir,
            extra_fg_mask=extra_fg_mask,
        )
        deadline.check("compositing")
        with torch.no_grad():
            frames, masks = composite_fni_batch(patch_tensor, [prepared], [drape], printer, comp)

        return Scene(
            frames=torch.stack([prepared.image_srgb.float(), frames[0].detach().float().cpu()]),
            valid_rect=letterbox_rect(record.width, record.height, img_size),
            target_box=prepared.gt_person_box,
            patch_box=mask_box(masks[0].float().cpu()),
            drape_id=drape.drape_id,
            notes=notes,
        )

    def _compose_fpi(
        self,
        patch: PatchSpec,
        photo: PhotoSpec,
        patch_tensor: torch.Tensor,
        printer: PrinterConfig,
        device: str,
        deadline: Deadline,
    ) -> Scene:
        comp = composite_config(patch)
        poster = is_paper_poster(comp, "fpi")
        drapes = self._drape_bank("fpi")
        notes: list[str] = []
        if isinstance(photo, CocoPhoto):
            record = photo.record
            if not isinstance(record, FpiPhotoRecord):
                raise PhotoUnsuitableError(f"{photo.entry.label} is not an FPI photo")
            drape = drapes[photo.index % len(drapes)]
            prepared = prepare_fpi_photo(record, self.coco_dir, patch.bench.img_size)
        else:
            deadline.check("estimating depth")
            record = self._find_mount(photo, patch.physical_side_cm, poster, device)
            wanted = _MOUNT_DRAPE[record.mount_kind]
            drape = next((d for d in drapes if d.kind == wanted), drapes[0])
            prepared = prepare_fpi_photo(
                record,
                photo.root,
                upload_img_size(record.width, record.height),
                depth_cache_dir=photo.depth_path.parent,
            )
            notes.append(
                f"Mount found from estimated depth: {record.mount_kind} at "
                f"{record.wall_depth_m:.1f} m (score {record.surface_score:.2f})."
            )

        deadline.check("compositing")
        with torch.no_grad():
            frames, _, boxes = composite_fpi_batch(patch_tensor, [prepared], [drape], printer, comp)

        return Scene(
            frames=torch.stack([prepared.image_srgb.float(), frames[0].detach().float().cpu()]),
            valid_rect=prepared.valid_rect,
            target_box=None,
            patch_box=boxes[0],
            drape_id=drape.drape_id,
            notes=notes,
        )

    def _annotate_person(
        self, photo: UploadedPhoto, device: str, *, estimate_depth: bool = False
    ) -> tuple[FniPhotoRecord, np.ndarray | None]:
        """Person box, COCO keypoints, polygon mask, and nearer-people occluders from the models."""
        upload = photo.upload
        with Image.open(photo.root / "images" / upload.file_name) as source:
            image = source.convert("RGB")
        pose = self._annotator(_POSE_WEIGHTS, device).predict(
            image, device=device, classes=[0], verbose=False
        )[0]
        no_person = PhotoUnsuitableError(
            "no person with both shoulders and hips visible was found; use a photo of one "
            "person facing the camera with the whole torso in frame"
        )
        if pose.keypoints is None or pose.boxes is None or len(pose.boxes) == 0:
            raise no_person

        boxes = pose.boxes.xyxy.cpu().numpy()
        keypoints = pose.keypoints.data.cpu().numpy()
        torso_ok = (keypoints[:, _TORSO_KEYPOINTS, 2] >= _KEYPOINT_MIN_CONF).all(axis=1)
        if not torso_ok.any():
            raise no_person
        areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
        best = int(np.argmax(np.where(torso_ok, areas, -1.0)))
        kp = keypoints[best].copy()
        visible = kp[:, 2] >= _KEYPOINT_MIN_CONF
        kp[:, 2] = np.where(visible, 2.0, 0.0)
        kp[~visible, :2] = 0.0

        seg = self._annotator(_SEG_WEIGHTS, device).predict(
            image, device=device, classes=[0], retina_masks=True, verbose=False
        )[0]
        if seg.masks is None or seg.boxes is None or len(seg.boxes) == 0:
            raise no_person
        seg_boxes = seg.boxes.xyxy.cpu().numpy()
        ious = [_box_iou(boxes[best], seg_box) for seg_box in seg_boxes]
        match = int(np.argmax(ious))
        polygon = np.asarray(seg.masks.xy[match], dtype=np.float32)
        if ious[match] < _MASK_MIN_IOU or len(polygon) < 3:
            raise no_person

        if estimate_depth:
            depth = self._depth_model(device).predict_depth_m(np.asarray(image, dtype=np.uint8))
            np.save(photo.depth_path, depth.astype(np.float16))

        width, height = upload.width, upload.height
        quad = compute_torso_patch_quad(kp, width, height)
        extra_fg_mask = other_people_occluder_mask(
            seg.masks.data.cpu().numpy(),
            seg_boxes,
            match,
            boxes[best],
            depth if estimate_depth else None,
            (height, width),
        )

        return (
            FniPhotoRecord(
                image_id=upload.image_id,
                file_name=upload.file_name,
                width=width,
                height=height,
                bbox_xyxy=tuple(float(v) for v in boxes[best]),
                keypoints=[float(v) for v in kp.reshape(-1)],
                segmentation=[[float(v) for v in polygon.reshape(-1)]],
                torso_quad=quad.tolist(),
                plainness_score=0.0,
                person_count=int(len(boxes)),
            ),
            extra_fg_mask,
        )

    def _find_mount(
        self, photo: UploadedPhoto, side_cm: float, poster: bool, device: str
    ) -> FpiPhotoRecord:
        """A surface that fits the patch, found from estimated metric depth."""
        upload = photo.upload
        with Image.open(photo.root / "images" / upload.file_name) as source:
            rgb = np.asarray(source.convert("RGB"), dtype=np.uint8)
        depth = self._depth_model(device).predict_depth_m(rgb)
        if poster:
            mount = find_best_poster_wall_mount(
                depth, upload.width, upload.height, side_cm=side_cm, rgb_u8=rgb
            )
            missing = (
                f"no flat wall big enough for a {side_cm:g} cm ({side_cm / 2.54:.0f} in) matte "
                "poster was found; point the camera at a clear, uncluttered wall a few metres away"
            )
        else:
            mount = find_best_support_mount(rgb, depth, side_cm=side_cm)
            missing = (
                f"no flat wall, rail or table edge big enough for a {side_cm:g} cm banner was "
                "found; use a photo with a clear, uncluttered wall in view"
            )
        if mount is None or not mount.valid:
            raise PhotoUnsuitableError(missing)
        np.save(photo.depth_path, depth.astype(np.float16))

        return FpiPhotoRecord(
            image_id=upload.image_id,
            file_name=upload.file_name,
            width=upload.width,
            height=upload.height,
            placement_box_norm=mount.box_norm,
            mount_kind=mount.mount_kind,
            wall_depth_m=mount.wall_depth_m,
            plane_abc=mount.plane_abc,
            surface_score=mount.score,
        )
