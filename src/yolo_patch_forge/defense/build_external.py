"""External test suites: APRICOT photos (patch box masks) and the reserved clean COCO pool."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from pydantic import BaseModel

from yolo_patch_forge.data.datasets import SceneDataset
from yolo_patch_forge.defense.coco_pool import CocoPartition, letterbox_box, letterboxed
from yolo_patch_forge.defense.records import SampleRecord, Suite, save_mask, save_rgb, suite_dir
from yolo_patch_forge.defense.splits import SplitManifest

APRICOT_ANNOTATIONS = Path("APRICOTv1.0/Annotations/apricot_annotations_test.json")
GT_BOXES_NAME = "gt_boxes.json"


class _ApricotImage(BaseModel):
    id: int
    file_name: str


class _ApricotBox(BaseModel):
    image_id: int
    bbox: tuple[float, float, float, float]


class _ApricotIndex(BaseModel):
    images: list[_ApricotImage]
    annotations: list[_ApricotBox]


class GroundTruthBox(BaseModel):
    """A COCO object in letterboxed pixels."""

    class_id: int
    xyxy: tuple[float, float, float, float]


def _box_mask(box: tuple[float, float, float, float], size: int) -> np.ndarray:
    mask = np.zeros((size, size), dtype=bool)
    x1, y1, x2, y2 = (int(round(v)) for v in box)
    mask[max(0, y1) : min(size, y2), max(0, x1) : min(size, x2)] = True

    return mask


def build_apricot_suites(
    apricot_dir: Path, manifest: SplitManifest, cache_dir: Path
) -> dict[Suite, list[SampleRecord]]:
    """APRICOT test photos as positives: lineage-clean ones in `apricot`, the rest in
    `apricot_tainted` (photos whose patch lineage yolo-patch-lens calibrated on)."""
    index = _ApricotIndex.model_validate_json((apricot_dir / APRICOT_ANNOTATIONS).read_text())
    boxes = {box.image_id: box.bbox for box in index.annotations}
    entries = {e.path: e for e in manifest.entries if e.origin == "apricot"}
    suites: dict[Suite, list[SampleRecord]] = {"apricot": [], "apricot_tainted": []}
    for image in index.images:
        path = (apricot_dir / "APRICOTv1.0/Images/test" / image.file_name).resolve()
        entry = entries.get(path.as_posix())
        if entry is None:
            continue

        suite: Suite = "apricot_tainted" if entry.contaminated_reused else "apricot"
        pixels, info = letterboxed(path)
        x, y, width, height = boxes[image.id]
        box = letterbox_box((x, y, x + width, y + height), info)
        sample_id = Path(image.file_name).stem
        folder = suite_dir(suite, cache_dir)
        save_rgb(pixels, folder / f"images/{sample_id}.png")
        save_mask(_box_mask(box, pixels.shape[0]), folder / f"masks/{sample_id}.png")
        suites[suite].append(
            SampleRecord(
                sample_id=sample_id,
                suite=suite,
                label=1,
                kind="patch",
                image_path=f"images/{sample_id}.png",
                mask_path=f"masks/{sample_id}.png",
                patch_key=entry.lineage_id,
                background_id=f"apricot:{sample_id}",
                target_box_xyxy=box,
            )
        )

    return suites


def coco_truth(dataset: SceneDataset, image_id: int) -> list[GroundTruthBox]:
    """A COCO image's objects in the letterboxed frame every defense suite uses."""
    _, info = letterboxed(dataset.image_paths()[image_id])

    return [
        GroundTruthBox(class_id=class_id, xyxy=letterbox_box(box, info))
        for class_id, box in dataset.object_boxes(image_id)
    ]


def build_coco_reserved(
    dataset: SceneDataset, partition: CocoPartition, cache_dir: Path
) -> list[SampleRecord]:
    """Reserved clean COCO photos, letterboxed, with their objects saved for mAP50."""
    folder = suite_dir("coco_reserved", cache_dir)
    paths = dataset.image_paths()
    records: list[SampleRecord] = []
    truths: dict[str, list[GroundTruthBox]] = {}
    for image_id in partition.reserved_test:
        pixels, info = letterboxed(paths[image_id])
        sample_id = f"coco_{image_id:012d}"
        save_rgb(pixels, folder / f"images/{sample_id}.png")
        truths[sample_id] = [
            GroundTruthBox(class_id=class_id, xyxy=letterbox_box(box, info))
            for class_id, box in dataset.object_boxes(image_id)
        ]
        records.append(
            SampleRecord(
                sample_id=sample_id,
                suite="coco_reserved",
                label=0,
                kind="clean",
                image_path=f"images/{sample_id}.png",
                background_id=f"coco:{image_id}",
            )
        )

    payload = {key: [box.model_dump() for box in boxes] for key, boxes in truths.items()}
    (folder / GT_BOXES_NAME).write_text(json.dumps(payload))

    return records


def read_ground_truth(cache_dir: Path) -> dict[str, list[GroundTruthBox]]:
    """Letterboxed COCO objects of the reserved pool, by sample id."""
    raw = json.loads((suite_dir("coco_reserved", cache_dir) / GT_BOXES_NAME).read_text())

    return {
        key: [GroundTruthBox.model_validate(box) for box in boxes] for key, boxes in raw.items()
    }
