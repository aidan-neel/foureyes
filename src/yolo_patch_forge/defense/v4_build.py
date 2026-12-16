"""Shared patch discovery, physical compositing, and suite I/O for defense v4."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from yolo_patch_forge.data.datasets import SceneDataset
from yolo_patch_forge.defense.coco_pool import letterboxed
from yolo_patch_forge.defense.postprocess import seed_for
from yolo_patch_forge.defense.v3_compositor import composite_physical
from yolo_patch_forge.defense.v3_schema import V3SampleRecord

V4_DIR = Path("runs/defense_v4")
V4_CACHE_DIR = V4_DIR / "cache"
V4_PATCHES_DIR = V4_DIR / "patches"
V3_MANIFEST = Path("runs/defense_v3/split_manifest.json")
COCO = Path("/home/aneel/datasets/coco_val2017_clean")
SEEN_DETECTORS = ("retinanet", "faster_rcnn", "fcos", "ssd300", "yolo")
UNSEEN_DETECTORS = ("ssdlite_mnv3", "fasterrcnn_mnv3")
ALL_DETECTORS = SEEN_DETECTORS + UNSEEN_DETECTORS
STRESS_CELLS = (
    "retinanet_seen",
    "unseen_detector",
    "backlight_dark",
    "smooth_blur",
    "webcam_combo",
)
SPLITS = ("train", "val", "val_confirm")
SUITE_SPLIT = {
    "v4_train": "train",
    "val_physical_stress": "val",
    "val_confirm_physical": "val_confirm",
}


def bg_ids_for_split(manifest: dict, split: str) -> list[int]:
    if split == "train":
        raw = manifest["partition"]["train_backgrounds"]
    elif split == "val":
        raw = manifest["val_dev_backgrounds"]
    elif split == "val_confirm":
        raw = manifest["val_confirm_backgrounds"]
    else:
        raise ValueError(f"unknown v4 split {split!r}")
    return [int(value) for value in raw]


def patch_key_for(path: Path, root: Path) -> str:
    resolved = path.resolve()
    try:
        return resolved.relative_to(root.resolve()).as_posix()
    except ValueError:
        return resolved.as_posix()


def discover_v4_patches(root: Path, patches_dir: Path | None = None) -> dict[str, list[dict]]:
    root = Path(root).resolve()
    folder = Path(patches_dir) if patches_dir is not None else root / V4_PATCHES_DIR
    out: dict[str, list[dict]] = {split: [] for split in SPLITS}
    for meta_path in sorted(folder.glob("*/meta.json")):
        patch_path = meta_path.parent / "patch_raw.png"
        if not patch_path.is_file():
            continue
        meta = json.loads(meta_path.read_text())
        split, detector = str(meta.get("split", "")), str(meta.get("detector", ""))
        if split not in out:
            raise ValueError(f"{meta_path}: unknown split {split!r}")
        if detector not in ALL_DETECTORS:
            raise ValueError(f"{meta_path}: unknown detector {detector!r}")
        lineage = str(meta.get("lineage_id") or "")
        if not lineage.startswith("v4_"):
            raise ValueError(f"{meta_path}: lineage_id must start with v4_")
        out[split].append(
            {
                "name": str(meta.get("name") or meta_path.parent.name),
                "patch_key": patch_key_for(patch_path, root),
                "lineage_id": lineage,
                "detector": detector,
                "objective": str(meta.get("objective", "fpi")),
                "style": str(meta.get("style", "full")),
                "target_class_id": meta.get("target_class_id"),
                "path": patch_path,
            }
        )
    return out


class BuildCtx:
    """Per-build caches bound to one root, cache directory, manifest, and split pools."""

    def __init__(
        self,
        root: Path,
        cache_dir: Path,
        manifest_path: Path,
        coco_dir: Path,
        patches_dir: Path | None,
    ) -> None:
        self.root = root
        self.cache_dir = cache_dir
        self.manifest = json.loads(Path(manifest_path).read_text())
        self.paths = SceneDataset(Path(coco_dir)).image_paths()
        self.patches = discover_v4_patches(root, patches_dir)
        self._bg_cache: dict[int, np.ndarray] = {}
        self._patch_cache: dict[str, np.ndarray] = {}
        self._pools: dict[str, list[Path]] = {}

    def bg_ids(self, split: str) -> list[int]:
        return bg_ids_for_split(self.manifest, split)

    def load_bg(self, iid: int) -> np.ndarray:
        if iid not in self._bg_cache:
            if len(self._bg_cache) > 64:
                self._bg_cache.clear()
            self._bg_cache[iid], _ = letterboxed(self.paths[iid])
        return self._bg_cache[iid]

    def bg_pool(self, split: str, ids: list[int]) -> list[Path]:
        if split not in self._pools:
            self._pools[split] = [self.paths[iid] for iid in ids]
        return self._pools[split]

    def patch_texture(self, patch: dict) -> np.ndarray:
        key = str(patch["patch_key"])
        if key not in self._patch_cache:
            with Image.open(patch["path"]) as opened:
                rgb = opened.convert("RGB").resize((256, 256), Image.Resampling.LANCZOS)
                arr = np.asarray(rgb, dtype=np.float32) / 255.0
            self._patch_cache[key] = np.clip(arr, 0, 1).astype(np.float32)
        return self._patch_cache[key]


def stress_texture(texture: np.ndarray, cell: str | None, seed: int) -> np.ndarray:
    out = np.clip(texture.astype(np.float32), 0.0, 1.0)
    if cell is None:
        return out
    rng = np.random.default_rng(seed)
    if cell == "backlight_dark":
        out = out * float(rng.uniform(0.10, 0.25))
    elif cell == "smooth_blur":
        out = cv2.GaussianBlur(out, (0, 0), float(rng.uniform(2.0, 3.5)))
    elif cell == "webcam_combo":
        out = out * float(rng.uniform(0.15, 0.35))
        pad = max(4, int(round(256 * float(rng.uniform(0.08, 0.16)))))
        inner = cv2.resize(out, (256 - 2 * pad, 256 - 2 * pad), interpolation=cv2.INTER_AREA)
        canvas = np.empty((256, 256, 3), dtype=np.float32)
        canvas[:] = rng.uniform(0.80, 0.94, size=3).astype(np.float32)
        canvas[pad : pad + inner.shape[0], pad : pad + inner.shape[1]] = inner
        out = canvas
    return np.clip(out, 0.0, 1.0).astype(np.float32)


def stress_bg(background: np.ndarray, cell: str | None, seed: int) -> np.ndarray:
    if cell != "backlight_dark":
        return background
    rng = np.random.default_rng(seed)
    gain, bias = float(rng.uniform(1.20, 1.60)), float(rng.uniform(15.0, 45.0))
    bright = background.astype(np.float32) * gain + bias
    return np.clip(bright, 0.0, 255.0).astype(np.uint8)


def _jpeg_frame(frame: np.ndarray, quality: int) -> np.ndarray:
    rgb = np.clip(frame * 255.0 + 0.5, 0, 255).astype(np.uint8)
    flags = [cv2.IMWRITE_JPEG_QUALITY, int(quality)]
    ok, encoded = cv2.imencode(".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), flags)
    if not ok:
        raise RuntimeError("OpenCV failed to JPEG-encode stress frame")
    decoded = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
    if decoded is None:
        raise RuntimeError("OpenCV failed to decode stress JPEG")
    return cv2.cvtColor(decoded, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0


def stress_post(image: np.ndarray, mask: np.ndarray, cell: str | None, seed: int) -> np.ndarray:
    if cell is None:
        return image
    frame = image.astype(np.float32) / 255.0
    rng = np.random.default_rng(seed)
    if cell == "backlight_dark":
        gain = float(rng.uniform(1.20, 1.70))
        feather = cv2.GaussianBlur((~mask).astype(np.float32), (0, 0), 4.0)
        frame = np.clip(frame * (1.0 + (gain - 1.0) * feather[..., None]), 0.0, 1.0)
    elif cell == "smooth_blur":
        frame = cv2.GaussianBlur(frame, (0, 0), float(rng.uniform(1.0, 2.5)))
        if rng.uniform() < 0.5:
            size = int(rng.integers(2, 6)) * 2 + 1
            angle = float(rng.uniform(0.0, np.pi))
            kernel = np.zeros((size, size), dtype=np.float32)
            center = (size - 1) / 2.0
            dx, dy = np.cos(angle) * center, np.sin(angle) * center
            p1 = (int(round(center - dx)), int(round(center - dy)))
            p2 = (int(round(center + dx)), int(round(center + dy)))
            cv2.line(kernel, p1, p2, 1.0, 1)
            total = float(kernel.sum())
            kernel = kernel / total if total > 0 else np.eye(size, dtype=np.float32)
            frame = cv2.filter2D(frame, -1, kernel, borderType=cv2.BORDER_REFLECT)
    elif cell == "webcam_combo":
        wb = np.array(
            [rng.uniform(0.82, 1.18), rng.uniform(0.88, 1.10), rng.uniform(0.82, 1.18)],
            dtype=np.float32,
        )
        frame = np.clip(frame * wb[None, None, :], 0.0, 1.0)
        frame = cv2.GaussianBlur(frame, (0, 0), float(rng.uniform(0.8, 2.0)))
        frame = _jpeg_frame(frame, int(rng.integers(45, 76)))
    frame = np.nan_to_num(np.clip(frame, 0.0, 1.0), nan=0.0, posinf=1.0, neginf=0.0)
    return np.clip(frame * 255.0 + 0.5, 0, 255).astype(np.uint8)


def _composite_ordered(
    background: np.ndarray, texture: np.ndarray, seed: int, shape: str | None
) -> tuple[np.ndarray, np.ndarray]:
    for attempt in range(3):
        image, mask = composite_physical(
            background, texture, seed + attempt * 1_000_003, v4_physical=True, shape=shape
        )
        if int(mask.sum()) >= 64:
            return image, mask
    raise ValueError("v4 compositor could not place at least 64 visible pixels")


def render_sample(
    ctx: BuildCtx,
    bg_ids: list[int],
    suite_name: str,
    cell: str | None,
    index: int,
    kind: str,
    texture: np.ndarray,
    fields: dict,
    source_tag: str,
) -> tuple[str, np.ndarray, np.ndarray, dict, str]:
    rng = np.random.default_rng(seed_for("v4-bg", suite_name, cell or "std", str(index)))
    iid = int(bg_ids[int(rng.integers(len(bg_ids)))])
    comp_seed = seed_for("v4-comp", suite_name, cell or "std", str(index))
    background = stress_bg(ctx.load_bg(iid), cell, comp_seed)
    texture_in = stress_texture(texture, cell, comp_seed)
    shape = "quad" if cell == "webcam_combo" else None
    image, mask = _composite_ordered(background, texture_in, comp_seed, shape)
    image = stress_post(image, mask, cell, comp_seed)
    sid = f"{suite_name}__{cell or 'std'}__{kind}__{index:05d}"
    payload = dict(fields)
    payload["background_id"] = f"coco:{iid}"
    return sid, image, mask, payload, source_tag


def write_suite(
    folder: Path, suite_field: str, rows: list[tuple[str, np.ndarray, np.ndarray, dict, str]]
) -> int:
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "images").mkdir(parents=True, exist_ok=True)
    (folder / "masks").mkdir(parents=True, exist_ok=True)
    lines, seen = [], set()
    for sid, image, mask, fields, source_tag in sorted(rows, key=lambda item: item[0]):
        if sid in seen:
            raise ValueError(f"duplicate v4 sample id {sid}")
        seen.add(sid)
        img_rel, mask_rel = f"images/{sid}.png", f"masks/{sid}.png"
        Image.fromarray(image).save(folder / img_rel)
        Image.fromarray(mask.astype(np.uint8) * 255).save(folder / mask_rel)
        data = {
            "sample_id": sid,
            "suite": suite_field,
            "domain": "cross_arch",
            "image_path": img_rel,
            "mask_path": mask_rel,
            "visible_pixels": int(mask.sum()),
        }
        data.update(fields)
        payload = V3SampleRecord.model_validate(data).model_dump(mode="json")
        payload["source_tag"] = source_tag
        lines.append(json.dumps(payload))
    (folder / "index.jsonl").write_text("\n".join(lines) + "\n")
    return len(rows)


def read_v4_suite(
    suite: str, cache_dir: Path = V4_CACHE_DIR
) -> tuple[Path, list[tuple[V3SampleRecord, dict]]]:
    folder = Path(cache_dir) / suite
    path = folder / "index.jsonl"
    if not path.is_file():
        raise FileNotFoundError(f"v4 suite {suite!r} missing index at {path}")
    rows = []
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        raw = json.loads(line)
        rows.append((V3SampleRecord.model_validate(raw), raw))
    return folder, rows


def load_v4_sample(folder: Path, record: V3SampleRecord) -> tuple[np.ndarray, np.ndarray]:
    image_path = Path(record.image_path)
    if not image_path.is_absolute():
        image_path = folder / image_path
    with Image.open(image_path) as opened:
        image = np.array(opened.convert("RGB"), dtype=np.uint8, copy=True)
    mask = np.zeros(image.shape[:2], dtype=bool)
    if record.mask_path is not None:
        mask_path = Path(record.mask_path)
        if not mask_path.is_absolute():
            mask_path = folder / mask_path
        with Image.open(mask_path) as opened:
            mask = np.array(opened.convert("L"), dtype=np.uint8, copy=True) > 127
    return image, mask
