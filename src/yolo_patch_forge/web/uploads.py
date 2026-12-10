"""Validation and a bounded on-disk LRU store for user-uploaded photos and patches."""

from __future__ import annotations

import hashlib
import io
import threading
import warnings
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
from PIL import Image, ImageOps

UploadRole = Literal["photo", "patch"]

MAX_UPLOAD_BYTES = 10 * 1024 * 1024
MAX_SIDE_PX = 4096
MIN_SIDE_PX = 256
ALLOWED_FORMATS = frozenset({"PNG", "JPEG"})
ALLOWED_CONTENT_TYPES = frozenset({"image/png", "image/jpeg"})
STORED_SIDE_PX: dict[UploadRole, int] = {"photo": 1024, "patch": 512}
_SQUARE_TOLERANCE = 0.02


class UploadError(ValueError):
    """The upload is not an image the tester can use."""


class UploadTooLargeError(UploadError):
    """The upload is over the byte limit."""


class UnsupportedMediaError(UploadError):
    """The upload is not a PNG or JPEG."""


class UploadExpiredError(LookupError):
    """The upload id is unknown, usually because the cache evicted it."""


def _open_checked(data: bytes) -> Image.Image:
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            image = Image.open(io.BytesIO(data))
            if image.format not in ALLOWED_FORMATS:
                raise UnsupportedMediaError(
                    f"got a {image.format or 'unknown'} file; upload a PNG or JPEG image"
                )
            width, height = image.size
            if max(width, height) > MAX_SIDE_PX:
                raise UploadError(
                    f"image is {width}×{height} px; resize it to at most {MAX_SIDE_PX} px "
                    "on the long side"
                )
            image.load()
    except (Image.DecompressionBombError, Image.DecompressionBombWarning) as error:
        raise UploadError("image has too many pixels; upload a smaller image") from error
    except (OSError, SyntaxError, ValueError) as error:
        if isinstance(error, UploadError):
            raise
        raise UploadError("the file could not be decoded as an image; re-export it") from error

    return image


def decode_upload(data: bytes, role: UploadRole) -> np.ndarray:
    """Decode a PNG or JPEG into `(H, W, 3)` uint8 RGB, enforcing the tester's size rules."""
    if not data:
        raise UploadError("the upload is empty; choose a PNG or JPEG file")
    if len(data) > MAX_UPLOAD_BYTES:
        raise UploadTooLargeError(
            f"the upload is {len(data) / 1e6:.1f} MB; the limit is {MAX_UPLOAD_BYTES >> 20} MB"
        )

    image = ImageOps.exif_transpose(_open_checked(data)).convert("RGB")
    width, height = image.size
    if min(width, height) < MIN_SIDE_PX:
        raise UploadError(
            f"image is {width}×{height} px; use one at least {MIN_SIDE_PX} px on each side"
        )
    if role == "patch" and abs(width - height) > _SQUARE_TOLERANCE * max(width, height):
        raise UploadError(f"patch is {width}×{height} px; crop it to a square first")

    limit = STORED_SIDE_PX[role]
    scale = limit / max(width, height)
    if scale < 1.0:
        size = (max(1, round(width * scale)), max(1, round(height * scale)))
        image = image.resize(size, Image.Resampling.LANCZOS)
    if role == "patch":
        side = min(image.size)
        image = image.resize((side, side), Image.Resampling.LANCZOS)

    return np.asarray(image, dtype=np.uint8)


@dataclass(frozen=True)
class StoredUpload:
    upload_id: str
    role: UploadRole
    width: int
    height: int
    image_id: int
    file_name: str


class UploadStore:
    """Keeps the last `capacity` uploads under `root/images/`, deleting evicted files."""

    def __init__(self, root: Path, capacity: int) -> None:
        self.root = root
        self.images_dir = root / "images"
        self.depth_dir = root / "depth"
        self.capacity = capacity
        self._entries: OrderedDict[str, StoredUpload] = OrderedDict()
        self._lock = threading.Lock()
        for folder, pattern in ((self.images_dir, "*.png"), (self.depth_dir, "*.npy")):
            folder.mkdir(parents=True, exist_ok=True)
            for stale in folder.glob(pattern):
                stale.unlink()

    def put(self, rgb: np.ndarray, role: UploadRole) -> StoredUpload:
        digest = hashlib.sha256(rgb.tobytes() + role.encode()).hexdigest()
        upload_id = digest[:16]
        height, width = rgb.shape[:2]
        entry = StoredUpload(
            upload_id=upload_id,
            role=role,
            width=width,
            height=height,
            # Negative ids never collide with the COCO ids that key the photoreal caches.
            image_id=-int(digest[16:23], 16) - 1,
            file_name=f"{upload_id}.png",
        )
        with self._lock:
            if upload_id not in self._entries:
                Image.fromarray(rgb).save(self.images_dir / entry.file_name, compress_level=1)
            self._entries[upload_id] = entry
            self._entries.move_to_end(upload_id)
            while len(self._entries) > self.capacity:
                _, evicted = self._entries.popitem(last=False)
                self._delete(evicted)

        return entry

    def get(self, upload_id: str, role: UploadRole) -> StoredUpload:
        with self._lock:
            entry = self._entries.get(upload_id)
            if entry is None or entry.role != role:
                raise UploadExpiredError(
                    f"{role} upload {upload_id} is no longer cached; upload the file again"
                )
            self._entries.move_to_end(upload_id)

        return entry

    def image_path(self, entry: StoredUpload) -> Path:
        return self.images_dir / entry.file_name

    def depth_path(self, entry: StoredUpload) -> Path:
        return self.depth_dir / f"coco_{entry.image_id}.npy"

    def _delete(self, entry: StoredUpload) -> None:
        self.image_path(entry).unlink(missing_ok=True)
        self.depth_path(entry).unlink(missing_ok=True)
