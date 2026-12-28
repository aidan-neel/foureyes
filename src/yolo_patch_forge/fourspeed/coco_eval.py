"""Exact COCO val2017 mAP evaluator and letterbox utilities for FourSpeed."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

COCO_IMG_DIR = Path("/home/aneel/datasets/coco_val2017_clean/images")
COCO_SUBSET500_PATH = Path("/home/aneel/datasets/coco_val2017_clean/clean_subset_n500_seed42.json")
COCO_ANN_PATH = Path(
    "/home/aneel/datasets/yolo_patch_lens_classifier_cache/wave7/instances_val2017.json"
)

IOU_THRESHOLDS = np.linspace(0.50, 0.95, 10, dtype=np.float64)
RECALL_THRESHOLDS = np.linspace(0.0, 1.0, 101, dtype=np.float64)


@dataclass(frozen=True)
class CocoMetrics:
    num_images: int
    map50_95: float
    map50: float
    map75: float
    num_preds: int
    eval_time_s: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "num_images": self.num_images,
            "map50_95": round(self.map50_95, 5),
            "map50": round(self.map50, 5),
            "map75": round(self.map75, 5),
            "num_preds": self.num_preds,
            "eval_time_s": round(self.eval_time_s, 3),
        }


def letterbox_rgb(
    img_rgb: np.ndarray,
    new_shape: int = 640,
    pad_value: int = 114,
) -> tuple[np.ndarray, float, tuple[float, float]]:
    """Resize and pad RGB uint8 image to square `new_shape` matching Ultralytics."""
    h, w = img_rgb.shape[:2]
    r = min(new_shape / h, new_shape / w)
    new_unpad = (int(round(w * r)), int(round(h * r)))
    dw = (new_shape - new_unpad[0]) / 2.0
    dh = (new_shape - new_unpad[1]) / 2.0
    if (w, h) != new_unpad:
        resized = cv2.resize(img_rgb, new_unpad, interpolation=cv2.INTER_LINEAR)
    else:
        resized = img_rgb
    top = int(round(dh - 0.1))
    bottom = int(round(dh + 0.1))
    left = int(round(dw - 0.1))
    right = int(round(dw + 0.1))
    out = cv2.copyMakeBorder(
        resized,
        top,
        bottom,
        left,
        right,
        cv2.BORDER_CONSTANT,
        value=(pad_value, pad_value, pad_value),
    )
    return out, r, (dw, dh)


def rescale_boxes_xyxy(
    boxes: np.ndarray,
    orig_hw: tuple[int, int],
    ratio: float,
    pad: tuple[float, float],
) -> np.ndarray:
    """Map letterboxed xyxy boxes back to original image coordinates."""
    if boxes.size == 0:
        return boxes.copy()
    out = boxes.astype(np.float64, copy=True)
    out[:, [0, 2]] -= pad[0]
    out[:, [1, 3]] -= pad[1]
    out[:, :4] /= ratio
    h, w = orig_hw
    out[:, [0, 2]] = np.clip(out[:, [0, 2]], 0.0, float(w))
    out[:, [1, 3]] = np.clip(out[:, [1, 3]], 0.0, float(h))
    return out


class CocoDataset:
    """COCO val2017 image list and ground-truth annotations."""

    def __init__(
        self,
        subset: str = "subset500",
        img_dir: Path = COCO_IMG_DIR,
        ann_path: Path = COCO_ANN_PATH,
        subset_path: Path = COCO_SUBSET500_PATH,
    ) -> None:
        self.img_dir = Path(img_dir)
        raw = json.loads(Path(ann_path).read_text())
        cats = sorted(raw["categories"], key=lambda c: c["id"])
        self.yolo_to_coco_cat = [int(c["id"]) for c in cats]
        self.coco_cat_to_yolo = {int(c["id"]): idx for idx, c in enumerate(cats)}
        self.num_classes = len(cats)

        img_by_id = {int(im["id"]): im for im in raw["images"]}
        if subset == "subset500":
            sub = json.loads(Path(subset_path).read_text())
            self.image_ids = [int(x["image_id"]) for x in sub["images"]]
        elif subset == "sorted500":
            self.image_ids = sorted(img_by_id)[:500]
        elif subset == "holdout500":
            self.image_ids = sorted(img_by_id)[500:1000]
        elif subset == "val1000":
            self.image_ids = sorted(img_by_id)[:1000]
        elif subset == "full5000":
            self.image_ids = sorted(img_by_id.keys())
        elif subset.startswith("first:"):
            n = int(subset.split(":", 1)[1])
            sub = json.loads(Path(subset_path).read_text())
            self.image_ids = [int(x["image_id"]) for x in sub["images"][:n]]
        else:
            raise ValueError(f"Unknown subset: {subset}")

        id_set = set(self.image_ids)
        self.image_paths: dict[int, Path] = {}
        self.image_hw: dict[int, tuple[int, int]] = {}
        for img_id in self.image_ids:
            info = img_by_id[img_id]
            self.image_paths[img_id] = self.img_dir / info["file_name"]
            self.image_hw[img_id] = (int(info["height"]), int(info["width"]))

        # Group ground truth: gt_by_cat_img[(yolo_cls, img_id)] -> (boxes_xyxy, iscrowd)
        gt_raw: dict[tuple[int, int], list[tuple[list[float], bool]]] = {}
        for ann in raw["annotations"]:
            img_id = int(ann["image_id"])
            if img_id not in id_set:
                continue
            cat_id = int(ann["category_id"])
            if cat_id not in self.coco_cat_to_yolo:
                continue
            y_cls = self.coco_cat_to_yolo[cat_id]
            x, y, w, h = ann["bbox"]
            box = [float(x), float(y), float(x + w), float(y + h)]
            crowd = bool(ann.get("iscrowd", 0))
            gt_raw.setdefault((y_cls, img_id), []).append((box, crowd))

        self.gt: dict[tuple[int, int], tuple[np.ndarray, np.ndarray]] = {}
        for key, items in gt_raw.items():
            # Sort non-crowd before crowd matching pycocotools
            items.sort(key=lambda t: int(t[1]))
            boxes = np.asarray([t[0] for t in items], dtype=np.float64)
            crowd = np.asarray([t[1] for t in items], dtype=bool)
            self.gt[key] = (boxes, crowd)

    def load_rgb(self, img_id: int) -> np.ndarray:
        bgr = cv2.imread(str(self.image_paths[img_id]), cv2.IMREAD_COLOR)
        if bgr is None:
            raise FileNotFoundError(self.image_paths[img_id])
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def _box_iou_and_ioa(dt: np.ndarray, gt: np.ndarray, iscrowd: np.ndarray) -> np.ndarray:
    """Compute [D, G] overlap matrix (IoU for non-crowd, IoA for crowd)."""
    ix1 = np.maximum(dt[:, None, 0], gt[None, :, 0])
    iy1 = np.maximum(dt[:, None, 1], gt[None, :, 1])
    ix2 = np.minimum(dt[:, None, 2], gt[None, :, 2])
    iy2 = np.minimum(dt[:, None, 3], gt[None, :, 3])
    inter = np.maximum(0.0, ix2 - ix1) * np.maximum(0.0, iy2 - iy1)
    dt_area = np.maximum(0.0, dt[:, 2] - dt[:, 0]) * np.maximum(0.0, dt[:, 3] - dt[:, 1])
    gt_area = np.maximum(0.0, gt[:, 2] - gt[:, 0]) * np.maximum(0.0, gt[:, 3] - gt[:, 1])
    union = dt_area[:, None] + gt_area[None, :] - inter
    iou = np.where(union > 0.0, inter / np.maximum(union, 1e-12), 0.0)
    if np.any(iscrowd):
        ioa = np.where(dt_area[:, None] > 0.0, inter / np.maximum(dt_area[:, None], 1e-12), 0.0)
        iou[:, iscrowd] = ioa[:, iscrowd]
    return iou


def evaluate_coco_predictions(
    dataset: CocoDataset,
    preds_by_img: dict[int, np.ndarray],
    max_dets: int = 100,
    eval_time_s: float = 0.0,
) -> CocoMetrics:
    """Compute exact COCO 101-point mAP@50:95, mAP@50, and mAP@75.

    Args:
        dataset: Loaded CocoDataset (ground truth).
        preds_by_img: Mapping img_id -> float array [N, 6] of (x1, y1, x2, y2, score, cls_idx)
            in original image pixel coordinates.
        max_dets: Max detections per image per category (COCO standard = 100).
    """
    # Group predictions by (cls, img_id)
    dt_by_cat_img: dict[tuple[int, int], np.ndarray] = {}
    total_preds = 0
    for img_id, arr in preds_by_img.items():
        if arr is None or len(arr) == 0:
            continue
        arr = np.asarray(arr, dtype=np.float64)
        total_preds += len(arr)
        cls_ids = arr[:, 5].astype(np.int64)
        for c in np.unique(cls_ids):
            sub = arr[cls_ids == c]
            order = np.argsort(-sub[:, 4], kind="mergesort")[:max_dets]
            dt_by_cat_img[(int(c), img_id)] = sub[order]

    num_t = len(IOU_THRESHOLDS)
    aps = np.full((num_t, dataset.num_classes), -1.0, dtype=np.float64)

    for c in range(dataset.num_classes):
        all_scores: list[np.ndarray] = []
        all_dtm: list[np.ndarray] = []
        all_dtig: list[np.ndarray] = []
        npig = 0

        for img_id in dataset.image_ids:
            gt_entry = dataset.gt.get((c, img_id))
            dt_arr = dt_by_cat_img.get((c, img_id))
            if gt_entry is None and dt_arr is None:
                continue

            if gt_entry is not None:
                gt_boxes, gt_crowd = gt_entry
                npig += int(np.sum(~gt_crowd))
            else:
                gt_boxes = np.empty((0, 4), dtype=np.float64)
                gt_crowd = np.empty((0,), dtype=bool)

            if dt_arr is None or len(dt_arr) == 0:
                continue

            d_n = len(dt_arr)
            g_n = len(gt_boxes)
            dtm = np.zeros((num_t, d_n), dtype=bool)
            dtig = np.zeros((num_t, d_n), dtype=bool)

            if g_n > 0:
                ious = _box_iou_and_ioa(dt_arr[:, :4], gt_boxes, gt_crowd)
                gtm = np.zeros((num_t, g_n), dtype=bool)
                for tind, thr in enumerate(IOU_THRESHOLDS):
                    for dind in range(d_n):
                        best_iou = min(thr, 1.0 - 1e-10)
                        best_g = -1
                        for gind in range(g_n):
                            if gtm[tind, gind] and not gt_crowd[gind]:
                                continue
                            if best_g > -1 and (not gt_crowd[best_g]) and gt_crowd[gind]:
                                break
                            val = ious[dind, gind]
                            if val < best_iou:
                                continue
                            best_iou = val
                            best_g = gind
                        if best_g == -1:
                            continue
                        if gt_crowd[best_g]:
                            dtig[tind, dind] = True
                        else:
                            dtm[tind, dind] = True
                            gtm[tind, best_g] = True

            all_scores.append(dt_arr[:, 4])
            all_dtm.append(dtm)
            all_dtig.append(dtig)

        if npig == 0:
            continue
        if not all_scores:
            aps[:, c] = 0.0
            continue

        scores = np.concatenate(all_scores)
        order = np.argsort(-scores, kind="mergesort")
        dtm_cat = np.concatenate(all_dtm, axis=1)[:, order]
        dtig_cat = np.concatenate(all_dtig, axis=1)[:, order]

        tps = dtm_cat & (~dtig_cat)
        fps = (~dtm_cat) & (~dtig_cat)
        tp_sum = np.cumsum(tps, axis=1, dtype=np.float64)
        fp_sum = np.cumsum(fps, axis=1, dtype=np.float64)

        for tind in range(num_t):
            tp = tp_sum[tind]
            fp = fp_sum[tind]
            rc = tp / npig
            pr = tp / (fp + tp + np.spacing(1))
            # Monotonic precision envelope
            pr = np.maximum.accumulate(pr[::-1])[::-1]
            inds = np.searchsorted(rc, RECALL_THRESHOLDS, side="left")
            q = np.zeros(len(RECALL_THRESHOLDS), dtype=np.float64)
            valid = inds < len(pr)
            q[valid] = pr[inds[valid]]
            aps[tind, c] = float(np.mean(q))

    valid_mask = aps[0] >= 0
    map50_95 = float(np.mean(aps[:, valid_mask])) if np.any(valid_mask) else 0.0
    map50 = float(np.mean(aps[0, valid_mask])) if np.any(valid_mask) else 0.0
    map75 = float(np.mean(aps[5, valid_mask])) if np.any(valid_mask) else 0.0
    return CocoMetrics(
        num_images=len(dataset.image_ids),
        map50_95=map50_95,
        map50=map50,
        map75=map75,
        num_preds=total_preds,
        eval_time_s=eval_time_s,
    )
