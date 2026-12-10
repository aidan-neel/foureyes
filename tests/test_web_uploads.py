import io
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from yolo_patch_forge.web.uploads import (
    MAX_UPLOAD_BYTES,
    UnsupportedMediaError,
    UploadError,
    UploadExpiredError,
    UploadStore,
    UploadTooLargeError,
    decode_upload,
)


def _encoded(size: tuple[int, int], fmt: str = "PNG", mode: str = "RGB") -> bytes:
    buffer = io.BytesIO()
    Image.new(mode, size, 90).save(buffer, format=fmt)

    return buffer.getvalue()


def test_decode_returns_rgb_and_downscales_photos_to_the_stored_limit():
    rgb = decode_upload(_encoded((2048, 1024), "JPEG"), "photo")

    assert rgb.shape == (512, 1024, 3) and rgb.dtype == np.uint8


def test_decode_converts_grayscale_and_squares_near_square_patches():
    rgb = decode_upload(_encoded((300, 298), mode="L"), "patch")

    assert rgb.shape == (298, 298, 3)


@pytest.mark.parametrize(
    ("data", "error", "message"),
    [
        (b"", UploadError, "empty"),
        (b"not an image at all", UploadError, "could not be decoded"),
        (_encoded((300, 300), "GIF"), UnsupportedMediaError, "PNG or JPEG"),
        (_encoded((100, 400)), UploadError, "at least 256"),
        (_encoded((5000, 300)), UploadError, "at most 4096"),
        (b"\0" * (MAX_UPLOAD_BYTES + 1), UploadTooLargeError, "limit is 10 MB"),
    ],
)
def test_decode_rejects_unusable_uploads_with_a_fix(data, error, message):
    with pytest.raises(error, match=message):
        decode_upload(data, "photo")


def test_decode_requires_square_patches():
    with pytest.raises(UploadError, match="crop it to a square"):
        decode_upload(_encoded((400, 300)), "patch")


def test_decode_refuses_decompression_bombs(monkeypatch):
    monkeypatch.setattr(Image, "MAX_IMAGE_PIXELS", 1000)

    with pytest.raises(UploadError, match="too many pixels"):
        decode_upload(_encoded((300, 300)), "photo")


def _rgb(value: int) -> np.ndarray:
    return np.full((260, 260, 3), value, dtype=np.uint8)


def test_store_evicts_the_least_recently_used_upload_and_deletes_its_files(tmp_path: Path):
    store = UploadStore(tmp_path, capacity=2)
    first, second = store.put(_rgb(1), "photo"), store.put(_rgb(2), "photo")
    store.depth_path(second).write_bytes(b"depth")
    store.get(first.upload_id, "photo")

    third = store.put(_rgb(3), "photo")

    assert not store.image_path(second).exists() and not store.depth_path(second).exists()
    assert store.image_path(first).exists() and store.image_path(third).exists()
    with pytest.raises(UploadExpiredError, match="upload the file again"):
        store.get(second.upload_id, "photo")


def test_store_dedups_identical_uploads_and_keeps_roles_apart(tmp_path: Path):
    store = UploadStore(tmp_path, capacity=4)
    entry = store.put(_rgb(7), "photo")

    assert store.put(_rgb(7), "photo") == entry
    assert entry.image_id < 0 and len(entry.upload_id) == 16
    with pytest.raises(UploadExpiredError):
        store.get(entry.upload_id, "patch")


def test_store_clears_files_left_by_a_previous_server(tmp_path: Path):
    stale = tmp_path / "images" / "old.png"
    stale.parent.mkdir(parents=True)
    stale.write_bytes(b"x")

    UploadStore(tmp_path, capacity=1)

    assert not stale.exists()
