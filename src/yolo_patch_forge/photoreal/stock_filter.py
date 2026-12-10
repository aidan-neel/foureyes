"""Stock-photo quality gating and creator-disjoint split construction."""

from __future__ import annotations

# fmt: off
import contextlib
import hashlib
import importlib
import json
from pathlib import Path
from typing import Any, Literal, NamedTuple, cast

import cv2
import numpy as np
import torch
from pydantic import BaseModel, ConfigDict, Field

from yolo_patch_forge.photoreal.clip_filter import (
    PrintedShirtRecord,
    PureClipScorer,
    _realism_square_window,
)
from yolo_patch_forge.photoreal.coco_photos import FniPhotoRecord, PhotoSplitManifest
from yolo_patch_forge.photoreal.garment_parser import GarmentParser
from yolo_patch_forge.photoreal.photo_analysis import compute_torso_patch_quad
from yolo_patch_forge.photoreal.shirt_surface import score_shirt_wrinkles

Box4 = tuple[float, float, float, float]
Item = tuple["StockManifestEntry", FniPhotoRecord]
DEFAULT_STOCK_DIR = Path("runs/photoreal/stock_people")
DEFAULT_BASE_SPLIT_PATH = Path("runs/photoreal/splits.json")


class StockManifestEntry(BaseModel):
    model_config = ConfigDict(extra="forbid")

    image_id: int = Field(gt=0, le=2_147_483_647)
    file_name: str
    source: Literal["openverse", "wikimedia"]
    source_url: str
    creator: str
    creator_key: str
    license: Literal["cc0", "pdm", "by", "by-sa"]
    license_url: str
    attribution: str
    sha256: str
    phash: str
    width: int
    height: int
    laplacian_var: float
    garment_area_frac: float
    gt_person_box: Box4
    gt_person_conf: float
    wrinkle_score: float
    clip_graphic_score: float
    is_graphic_tee: bool
    split: Literal["train", "val", "test", "real_graphic_tee", "unassigned"] = "unassigned"


class EvaluatedStockPhoto(NamedTuple):
    record: FniPhotoRecord
    manifest: StockManifestEntry
    torso_crop_rgb_u8: np.ndarray


def _stock_fn(name: str):
    return getattr(importlib.import_module("yolo_patch_forge.photoreal.stock_sources"), name)


def _resize_min_side(rgb_u8: np.ndarray, min_side: int = 1024) -> np.ndarray:
    height, width = rgb_u8.shape[:2]
    scale = min_side / max(1, min(height, width))
    if abs(scale - 1.0) < 1e-6:
        return rgb_u8
    size = (round(width * scale), round(height * scale))
    return cv2.resize(rgb_u8, size, interpolation=cv2.INTER_AREA)


def check_photo_quality(
    rgb_u8: np.ndarray, *, min_side: int = 1500, min_lap_var: float = 55.0
) -> tuple[bool, str, float]:
    if rgb_u8.ndim != 3 or rgb_u8.shape[2] != 3:
        raise ValueError("rgb_u8 must have shape (H, W, 3)")
    height, width = rgb_u8.shape[:2]
    if min(height, width) < min_side:
        return False, "resolution", 0.0
    scaled = _resize_min_side(rgb_u8)
    rgb = scaled.astype(np.int16)
    chroma = np.abs(rgb[..., 0] - rgb[..., 1]) + np.abs(rgb[..., 1] - rgb[..., 2])
    if float(chroma.mean()) < 4.5:
        return False, "monochrome", 0.0
    gray_u8 = cv2.cvtColor(scaled, cv2.COLOR_RGB2GRAY)
    luma = gray_u8.astype(np.float32) / 255.0
    clipped = float(np.mean((luma < 0.02) | (luma > 0.98)))
    if not 0.12 <= float(np.median(luma)) <= 0.88 or clipped >= 0.25:
        return False, "exposure", 0.0
    lap_var = float(cv2.Laplacian(gray_u8, cv2.CV_64F).var())
    if lap_var < min_lap_var:
        return False, "blurry", lap_var
    h, w = gray_u8.shape
    y0, x0 = round(h * 0.20), round(w * 0.20)
    if float(cv2.Laplacian(gray_u8[y0 : h - y0, x0 : w - x0], cv2.CV_64F).var()) < (
        0.75 * min_lap_var
    ):
        return False, "blurry", lap_var
    return True, "ok", lap_var


def _stroke_components(region: np.ndarray) -> list[tuple[int, int, int, int]]:
    gray = cv2.cvtColor(region, cv2.COLOR_RGB2GRAY)
    top = black = np.zeros_like(gray)
    for kernel in (cv2.getStructuringElement(0, (15, 3)), cv2.getStructuringElement(0, (3, 15))):
        top = np.maximum(top, cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, kernel))
        black = np.maximum(black, cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, kernel))
    response = np.maximum(top, black)
    if float(response.max(initial=0)) < 34.0:
        return []
    _, binary = cv2.threshold(response, 34, 255, cv2.THRESH_BINARY)
    _, _, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    return [
        (int(x), int(y), int(w), int(h))
        for x, y, w, h, area in stats[1:]
        if area >= 12
        and 8 <= h <= 34
        and 0.2 <= w / max(float(h), 1.0) <= 2.8
        and 0.14 <= area / max(float(w * h), 1.0) <= 0.80
    ]


def _has_text_baseline(boxes: list[tuple[int, int, int, int]]) -> bool:
    for x0, y0, _, h0 in boxes:
        row = sorted(
            x
            for x, y, _, h in boxes
            if x >= x0
            and abs((y + h) - (y0 + h0)) <= max(3.5, 0.25 * h0)
            and abs(h - h0) <= max(4.0, 0.30 * h0)
            and (x - x0) <= 18.0 * h0
        )
        if len(row) >= 7:
            gaps = [row[i + 1] - row[i] for i in range(len(row) - 1)]
            if sum(1 for g in gaps if g <= 2.5 * h0) >= 6:
                return True
    return False


def _has_periodic_center_strokes(center: np.ndarray) -> bool:
    gray = cv2.cvtColor(center, cv2.COLOR_RGB2GRAY).astype(np.float32)
    high = gray - cv2.GaussianBlur(gray, (0, 0), 7.0)
    ac = np.fft.fftshift(np.fft.ifft2(np.abs(np.fft.fft2(high)) ** 2).real)
    mid = np.array(ac.shape) // 2
    ac /= max(float(ac[mid[0], mid[1]]), 1e-6)
    yy, xx = np.indices(ac.shape)
    lags = np.hypot(yy - mid[0], xx - mid[1])
    valid = (lags >= 10.0) & (lags <= min(center.shape[:2]) * 0.45)
    periodic = valid.any() and float(ac[valid].max()) >= 0.35
    return bool(periodic and len(_stroke_components(center)) >= 18)


def detect_watermark_or_text_overlay(rgb_u8: np.ndarray) -> tuple[bool, str]:
    if rgb_u8.ndim != 3 or rgb_u8.shape[2] != 3:
        raise ValueError("rgb_u8 must have shape (H, W, 3)")
    scaled = _resize_min_side(rgb_u8)
    h, w = scaled.shape[:2]
    strip, corner_w, corner_h = round(h * 0.12), round(w * 0.28), round(h * 0.18)
    regions = [scaled[:strip], scaled[h - strip :], scaled[:corner_h, :corner_w],
               scaled[:corner_h, w - corner_w :], scaled[h - corner_h :, :corner_w],
               scaled[h - corner_h :, w - corner_w :]]
    if any(_has_text_baseline(_stroke_components(region)) for region in regions):
        return True, "watermark"
    y0, x0 = round(h * 0.18), round(w * 0.18)
    return (_has_periodic_center_strokes(scaled[y0 : h - y0, x0 : w - x0]), "watermark")


def _box_iou(a: Box4, b: Box4) -> float:
    x1, y1, x2, y2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area = [(x2 - x1) * (y2 - y1) for x1, y1, x2, y2 in (a, b)]
    return inter / max(area[0] + area[1] - inter, 1e-6)


def _mask_box(mask: np.ndarray) -> Box4 | None:
    ys, xs = np.where(mask > 0.5)
    if len(xs) == 0:
        return None
    return (float(xs.min()), float(ys.min()), float(xs.max()) + 1, float(ys.max()) + 1)


def _polygons(mask: np.ndarray) -> list[list[float]]:
    contours, _ = cv2.findContours((mask > 0.5).astype(np.uint8), cv2.RETR_EXTERNAL, 2)
    polygons = []
    for contour in sorted(contours, key=cv2.contourArea, reverse=True):
        if cv2.contourArea(contour) < 128.0:
            continue
        approx = cv2.approxPolyDP(contour, 0.004 * cv2.arcLength(contour, True), True)
        if len(approx) >= 3:
            polygons.append([float(v) for v in approx.reshape(-1, 2).ravel()])
    return polygons


def _candidate_attr(candidate: object | None, name: str, default: str = "") -> str:
    value = getattr(candidate, name, default) if candidate is not None else default
    return default if value is None else str(value)


class StockPhotoGate:
    def __init__(
        self, weights_dir: Path = DEFAULT_STOCK_DIR / "weights", *,
        device: str = "cuda", use_clip: bool = True,
    ) -> None:
        from ultralytics import YOLO

        self.device = device if device != "cuda" or torch.cuda.is_available() else "cpu"
        detector_path, pose_path = weights_dir / "yolo11x.pt", weights_dir / "yolo11s-pose.pt"
        if not detector_path.is_file() or not pose_path.is_file():
            raise FileNotFoundError(f"missing YOLO stock-gate weights under {weights_dir}")
        self.detector, self.pose = YOLO(str(detector_path)), YOLO(str(pose_path))
        self.parser = GarmentParser(device=self.device)
        self.clip = None
        if use_clip:
            with contextlib.suppress(FileNotFoundError):
                self.clip = PureClipScorer(device="cpu")
        self.last_reject_reason = "ok"

    def _fail(self, reason: str) -> None:
        self.last_reject_reason = reason
        return None

    def _gt_person(self, bgr: np.ndarray) -> tuple[Box4, float, int] | None:
        prediction = self.detector.predict(
            bgr,
            classes=[0],
            conf=0.25,
            imgsz=640,
            half=self.device == "cuda",
            device=self.device,
            verbose=False,
        )
        res = cast(Any, prediction)[0]
        boxes, confs = res.boxes.xyxy.cpu().numpy(), res.boxes.conf.cpu().numpy()
        if len(boxes) == 0:
            return self._fail("multi-person")
        order = np.argsort(-confs)
        main = int(order[0])
        gt_box = cast(Box4, tuple(float(v) for v in boxes[main]))
        main_area = max(0.0, gt_box[2] - gt_box[0]) * max(0.0, gt_box[3] - gt_box[1])
        crowded = any(
            float(confs[i]) >= 0.45
            and max(0.0, boxes[i, 2] - boxes[i, 0]) * max(0.0, boxes[i, 3] - boxes[i, 1])
            >= 0.35 * main_area
            for i in order[1:]
        )
        if float(confs[main]) < 0.80 or crowded:
            return self._fail("multi-person")
        return gt_box, float(confs[main]), len(boxes)

    def _pose_keypoints(
        self, bgr: np.ndarray, gt_box: Box4, width: int, height: int,
    ) -> np.ndarray | None:
        prediction = self.pose.predict(
            bgr, conf=0.25, imgsz=640, half=self.device == "cuda", device=self.device, verbose=False
        )
        res = cast(Any, prediction)[0]
        if res.keypoints is None or len(res.boxes) == 0:
            return self._fail("missing-shoulders")
        boxes = res.boxes.xyxy.cpu().numpy().astype(np.float32)
        xy = res.keypoints.xy.cpu().numpy().astype(np.float32)
        conf = res.keypoints.conf
        kc = np.ones(xy.shape[:2], dtype=np.float32) if conf is None else conf.cpu().numpy()
        ious = [_box_iou(tuple(boxes[i]), gt_box) for i in range(len(boxes))]
        best = int(np.argmax(ious))
        if ious[best] < 0.50:
            return self._fail("missing-shoulders")
        keypoints = np.concatenate((xy[best], kc[best, :, None]), axis=1)
        ls, rs = keypoints[5], keypoints[6]
        if min(ls[2], rs[2]) < 0.50 or abs(ls[0] - rs[0]) < 0.12 * width:
            return self._fail("missing-shoulders")
        if min(keypoints[11, 2], keypoints[12, 2]) < 0.50:
            span = max(float(np.linalg.norm(ls[:2] - rs[:2])), 1.0)
            shoulder_y, box_h = 0.5 * float(ls[1] + rs[1]), gt_box[3] - gt_box[1]
            hip_y = min(gt_box[3] - 0.04 * box_h, shoulder_y + max(1.15 * span, 0.20 * box_h))
            hip_y = min(max(hip_y, shoulder_y + 0.25 * span), float(height - 1))
            keypoints[11] = (ls[0], hip_y, 0.50)
            keypoints[12] = (rs[0], hip_y, 0.50)
        return keypoints

    def _person_mask(self, rgb_u8: np.ndarray, gt_box: Box4) -> np.ndarray | None:
        h, w = rgb_u8.shape[:2]
        pad_x, pad_y = 0.18 * (gt_box[2] - gt_box[0]), 0.12 * (gt_box[3] - gt_box[1])
        x0, y0 = round(max(0, gt_box[0] - pad_x)), round(max(0, gt_box[1] - pad_y))
        x1, y1 = round(min(w, gt_box[2] + pad_x)), round(min(h, gt_box[3] + pad_y))
        classes, _ = self.parser._predict("b2", rgb_u8[y0:y1, x0:x1])
        mask = np.zeros((h, w), np.float32)
        mask[y0:y1, x0:x1] = classes != 0
        parser_box = _mask_box(mask)
        if parser_box is None:
            return self._fail("parser-mismatch")
        inter = max(0.0, min(gt_box[2], parser_box[2]) - max(gt_box[0], parser_box[0])) * max(
            0.0, min(gt_box[3], parser_box[3]) - max(gt_box[1], parser_box[1])
        )
        areas = [(b[2] - b[0]) * (b[3] - b[1]) for b in (gt_box, parser_box)]
        if _box_iou(gt_box, parser_box) < 0.45 and inter / min(areas) < 0.70:
            return self._fail("parser-mismatch")
        return mask

    def evaluate_photo(
        self, rgb_u8: np.ndarray, image_id: int, parsing_cache_dir: Path, *,
        candidate: object | None = None, sha256: str = "", phash: str = "",
    ) -> EvaluatedStockPhoto | None:
        self.last_reject_reason = "ok"
        ok, reason, lap_var = check_photo_quality(rgb_u8)
        if not ok:
            return self._fail(reason)
        marked, reason = detect_watermark_or_text_overlay(rgb_u8)
        if marked:
            return self._fail(reason)
        bgr = rgb_u8[..., ::-1]
        detected = self._gt_person(bgr)
        if detected is None:
            return None
        gt_box, gt_conf, person_count = detected
        h, w = rgb_u8.shape[:2]
        keypoints = self._pose_keypoints(bgr, gt_box, w, h)
        person_mask = None if keypoints is None else self._person_mask(rgb_u8, gt_box)
        if keypoints is None or person_mask is None:
            return None
        quad = compute_torso_patch_quad(keypoints, w, h, width_frac=1.12, height_aspect=1.25)
        garment = self.parser.parse_upper_garment_mask(rgb_u8, person_mask, quad)
        garment_frac = float((garment > 0.35).mean())
        segmentation = _polygons(person_mask)
        if garment_frac < 0.15:
            return self._fail("garment<15%")
        if not segmentation:
            return self._fail("parser-mismatch")
        parsing_cache_dir.mkdir(parents=True, exist_ok=True)
        encoded = (garment * 255).round().clip(0, 255).astype(np.uint8)
        cv2.imwrite(str(parsing_cache_dir / f"coco_{image_id}.png"), encoded)
        low, high = quad.min(axis=0), quad.max(axis=0)
        window = _realism_square_window((low[0], low[1], high[0], high[1]), w, h, expand=0.30)
        crop = rgb_u8[window[1] : window[3], window[0] : window[2]]
        clip_score = 0.0 if self.clip is None else float(self.clip.score_graphic_tee([crop], 1)[0])
        sc = 640.0 / min(h, w)
        sz = (round(w * sc), round(h * sc))
        rgb_s = cv2.resize(rgb_u8, sz, interpolation=cv2.INTER_AREA)
        pm_s = cv2.resize(person_mask, sz, interpolation=cv2.INTER_AREA)
        wrinkle = score_shirt_wrinkles(rgb_s, quad * sc, pm_s)
        digest = sha256 or hashlib.sha256(rgb_u8.tobytes()).hexdigest()
        phash = phash or str(_stock_fn("compute_phash64")(rgb_u8))
        license_key = _candidate_attr(candidate, "license", "by").lower().replace("cc-", "")
        licenses = {"cc0": "cc0", "pdm": "pdm", "by": "by", "by-sa": "by-sa"}
        license_value = licenses.get(license_key, "by")
        entry = StockManifestEntry(
            image_id=image_id, file_name=f"stock_{digest[:16]}.jpg",
            source=cast(
                Literal["openverse", "wikimedia"], _candidate_attr(candidate, "source", "openverse")
            ),
            source_url=_candidate_attr(candidate, "source_url"),
            creator=_candidate_attr(candidate, "creator"),
            creator_key=_candidate_attr(candidate, "creator_key", "unknown"),
            license=cast(Literal["cc0", "pdm", "by", "by-sa"], license_value),
            license_url=_candidate_attr(candidate, "license_url"),
            attribution=_candidate_attr(candidate, "attribution"), sha256=digest, phash=phash,
            width=w, height=h, laplacian_var=round(lap_var, 4),
            garment_area_frac=round(garment_frac, 5), gt_person_conf=round(gt_conf, 4),
            gt_person_box=tuple(round(v, 2) for v in gt_box),  # type: ignore[arg-type]
            wrinkle_score=round(float(wrinkle), 5), clip_graphic_score=round(clip_score, 5),
            is_graphic_tee=clip_score >= 0.58,
        )
        record = FniPhotoRecord(
            image_id=image_id, file_name=entry.file_name, width=w, height=h,
            bbox_xyxy=tuple(round(float(v), 2) for v in gt_box),  # type: ignore[arg-type]
            keypoints=[round(float(v), 3) for v in keypoints.reshape(-1)],
            segmentation=segmentation, person_count=person_count,
            torso_quad=[[round(float(p[0]), 2), round(float(p[1]), 2)] for p in quad],
            plainness_score=0.0,
        )
        return EvaluatedStockPhoto(record, entry, crop)


def _dedupe(items: list[Item], max_phash_dist: int) -> list[Item]:
    kept: list[Item] = []
    seen_sha: set[str] = set()
    hamming = _stock_fn("phash_hamming")
    for item in sorted(items, key=lambda pair: (-pair[0].gt_person_conf, pair[0].image_id)):
        entry = item[0]
        near_dup = any(hamming(entry.phash, old[0].phash) <= max_phash_dist for old in kept)
        if entry.sha256 in seen_sha or near_dup:
            continue
        seen_sha.add(entry.sha256)
        kept.append(item)
    return kept


def _take_groups(
    groups: list[list[Item]], target: int, wrinkle_first: bool = False,
) -> tuple[list[list[Item]], list[list[Item]]]:
    def group_key(group: list[Item]) -> tuple[float, int]:
        size_or_wrinkle = len(group)
        if wrinkle_first:
            size_or_wrinkle = -float(np.mean([entry.wrinkle_score for entry, _ in group]))
        return (float(size_or_wrinkle), group[0][0].image_id)

    remaining = sorted(groups, key=group_key)
    chosen, count = [], 0
    while remaining and count < target:
        group = remaining.pop(0)
        chosen.append(group)
        count += len(group)
    return chosen, remaining


def _verify_stock_disjoint(groups: dict[str, list[Item]], max_phash_dist: int) -> None:
    hamming = _stock_fn("phash_hamming")
    names = list(groups)
    for i, left_name in enumerate(names):
        for right_name in names[i + 1 :]:
            left, right = groups[left_name], groups[right_name]
            assert not {e.image_id for e, _ in left} & {e.image_id for e, _ in right}
            assert not {e.sha256 for e, _ in left} & {e.sha256 for e, _ in right}
            assert not {e.creator_key for e, _ in left} & {e.creator_key for e, _ in right}
            phash_clear = all(
                hamming(a.phash, b.phash) > max_phash_dist for a, _ in left for b, _ in right
            )
            assert phash_clear


def build_creator_disjoint_splits(
    items: list[Item], *, target_train: int = 300, target_val: int = 40,
    target_test: int = 60, max_phash_dist: int = 6, seed: int = 202612,
) -> tuple[PhotoSplitManifest, list[StockManifestEntry], list[PrintedShirtRecord]]:
    unique = _dedupe(items, max_phash_dist)
    graphics = [item for item in unique if item[0].is_graphic_tee]
    graphic_creators = {item[0].creator_key for item in graphics}
    casual = [
        item for item in unique
        if not item[0].is_graphic_tee and item[0].creator_key not in graphic_creators
    ]
    grouped: dict[str, list[tuple[StockManifestEntry, FniPhotoRecord]]] = {}
    for item in casual:
        grouped.setdefault(item[0].creator_key, []).append(item)
    groups = list(grouped.values())
    test_groups, remaining = _take_groups(groups, target_test, True)
    val_groups, train_groups = _take_groups(remaining, target_val)
    assigned = {
        "train": [item for group in train_groups for item in group],
        "val": [item for group in val_groups for item in group],
        "test": [item for group in test_groups for item in group],
        "real_graphic_tee": graphics,
    }
    _verify_stock_disjoint(assigned, max_phash_dist)
    split_for_id = {e.image_id: s for s, group in assigned.items() for e, _ in group}
    updated = [
        entry.model_copy(update={"split": split_for_id.get(entry.image_id, "unassigned")})
        for entry, _ in sorted(unique, key=lambda pair: pair[0].image_id)
    ]
    records = {
        split: [record for _, record in group]
        for split, group in assigned.items() if split in ("train", "val", "test")
    }
    fpi = [[], [], []]
    if DEFAULT_BASE_SPLIT_PATH.is_file():
        old = PhotoSplitManifest.model_validate_json(DEFAULT_BASE_SPLIT_PATH.read_text("utf-8"))
        fpi = [old.fpi_train, old.fpi_val, old.fpi_test]
    manifest = PhotoSplitManifest(
        seed=seed, fni_train=records["train"], fni_val=records["val"],
        fni_test=records["test"], fpi_train=fpi[0], fpi_val=fpi[1], fpi_test=fpi[2],
    )
    manifest.verify_disjoint()

    printed = []
    for entry, record in sorted(
        graphics, key=lambda pair: (-pair[0].clip_graphic_score, pair[0].image_id)
    ):
        quad = np.asarray(record.torso_quad, np.float32)
        low, high = quad.min(axis=0), quad.max(axis=0)
        printed.append(PrintedShirtRecord(
            image_id=entry.image_id, file_name=entry.file_name,
            crop_path=f"crops/{entry.image_id:012d}.png",
            clip_score=round(entry.clip_graphic_score, 4),
            texture_score=round(float(np.clip(entry.wrinkle_score, 0, 1)), 4),
            combined_score=round(entry.clip_graphic_score, 4),
            torso_box_xyxy=cast(Box4, tuple(round(float(v), 2) for v in (*low, *high))),
        ))
    DEFAULT_STOCK_DIR.mkdir(parents=True, exist_ok=True)
    (DEFAULT_STOCK_DIR / "real_graphic_tees" / "crops").mkdir(parents=True, exist_ok=True)
    (DEFAULT_STOCK_DIR / "splits.json").write_text(manifest.model_dump_json(indent=2), "utf-8")
    payload = {"seed": seed, "records": [entry.model_dump() for entry in updated]}
    (DEFAULT_STOCK_DIR / "manifest.json").write_text(json.dumps(payload, indent=2), "utf-8")
    payload = {"count": len(printed), "records": [record.model_dump() for record in printed]}
    graphic_manifest = DEFAULT_STOCK_DIR / "real_graphic_tees" / "manifest.json"
    graphic_manifest.write_text(json.dumps(payload, indent=2), "utf-8")
    return manifest, updated, printed
