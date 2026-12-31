import base64
import hashlib
import io
import json
from pathlib import Path

import pytest
import torch
from fastapi.testclient import TestClient
from PIL import Image
from web_fakes import VALID, FakeBackend, det, png

from yolo_patch_forge.config import ForgeSettings
from yolo_patch_forge.photoreal.config import CompositeConfig, PhotorealBenchConfig
from yolo_patch_forge.web.app import WebSettings, create_app
from yolo_patch_forge.web.gpu import RenderTimeoutError
from yolo_patch_forge.web.photoreal_catalog import CocoPhoto
from yolo_patch_forge.web.photoreal_tester import (
    Deadline,
    PatchSpec,
    PhotoUnsuitableError,
    TesterEngine,
    UploadedPhoto,
    fni_verdict,
    fpi_verdict,
    people_in_crop,
)


def _png_bytes(size: tuple[int, int]) -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", size, (30, 60, 90)).save(buffer, format="PNG")

    return buffer.getvalue()


def _frozen(root: Path, run: str, objective: str, **overrides: object) -> None:
    patch = root / run / "patch_raw.png"
    png(patch)
    metrics = {"split": "val", "image_count": 2, "per_model": {"yolo11n.pt": {"rate": 0.5}}}
    test = {**metrics, "split": "test", "image_count": 4, "image_ids": [1, 2]}
    (root / run / f"benchmark_{objective}_test.json").write_text(json.dumps(test))
    frozen = {
        "objective": objective,
        "patch_path": f"runs/photoreal/{run}/patch_raw.png",
        "patch_sha256": hashlib.sha256(patch.read_bytes()).hexdigest(),
        "split_path": "runs/photoreal/splits.json",
        "split_sha256": "0" * 64,
        "physical_side_cm": 34.0 if objective == "fni" else 61.0,
        "config": {"objective": objective},
        "val_metrics": metrics,
        "frozen_at": "2026-12-10T00:00:00+00:00",
        "test_benchmark_path": f"runs/photoreal/{run}/benchmark_{objective}_test.json",
        **overrides,
    }
    (root / run / "frozen.json").write_text(json.dumps(frozen))


def _fni_record(image_id: int) -> dict:
    return {
        "image_id": image_id,
        "file_name": f"{image_id}.jpg",
        "width": 64,
        "height": 48,
        "bbox_xyxy": [1, 1, 60, 47],
        "keypoints": [0.0] * 51,
        "segmentation": [[1, 1, 60, 1, 60, 47]],
        "torso_quad": [[10, 10], [40, 10], [40, 40], [10, 40]],
        "plainness_score": 0.5,
        "person_count": 1,
    }


def _fpi_record(image_id: int) -> dict:
    return {
        "image_id": image_id,
        "file_name": f"{image_id}.jpg",
        "width": 64,
        "height": 48,
        "placement_box_norm": [0.2, 0.2, 0.6, 0.6],
    }


@pytest.fixture
def backend() -> FakeBackend:
    return FakeBackend()


@pytest.fixture
def client(tmp_path: Path, backend: FakeBackend, monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    root = tmp_path / "runs" / "photoreal"
    _frozen(root, "fni_a", "fni")
    _frozen(root, "fpi_a", "fpi")
    _frozen(
        root,
        "fni_cloth",
        "fni",
        compositor_mode="v5",
        config={"objective": "fni", "composite": {"fni_mode": "v5"}},
    )
    _frozen(
        root,
        "fni_poster",
        "fni",
        physical_side_cm=101.6,
        media="paper",
        compositor_mode="poster_handheld",
        config={
            "objective": "fni",
            "media": "paper",
            "composite": {"media": "paper", "fni_mode": "poster_handheld"},
        },
    )
    (root / "broken").mkdir()
    (root / "broken" / "frozen.json").write_text("{}")
    splits = {
        "fni_val": [_fni_record(11)],
        "fni_test": [_fni_record(12), _fni_record(13)],
        "fpi_val": [_fpi_record(21)],
        "fpi_test": [_fpi_record(22)],
        "a_newer_field": True,
    }
    (root / "splits.json").write_text(json.dumps(splits))
    for image_id in (11, 12, 13, 21, 22):
        png(tmp_path / "coco" / "images" / f"{image_id}.jpg")
    png(root / "stock_people" / "street_walker.png", (300, 400))
    web = WebSettings(
        web_dist_dir=tmp_path / "dist",
        tester_cache_dir=tmp_path / "cache",
        patch_dataset_dir=tmp_path / "v1",
    )
    forge = ForgeSettings(runs_dir=tmp_path / "runs", coco_dir=tmp_path / "coco", device="cpu")

    with TestClient(create_app(web, forge, backend)) as test_client:
        yield test_client


def _render(client, patch: dict, photo: dict, side_cm: float | None = None):
    body: dict = {"patch": patch, "photo": photo}
    if side_cm is not None:
        body["physical_side_cm"] = side_cm

    return client.post("/api/photoreal/render", json=body)


def test_catalog_lists_frozen_patches_with_metrics_and_every_gallery_photo(client):
    body = client.get("/api/photoreal/catalog").json()

    assert [patch["id"] for patch in body["patches"]] == [
        "photoreal-fni_poster",
        "photoreal-fni_cloth",
        "photoreal-fni_a",
        "photoreal-fpi_a",
    ]
    fni = next(patch for patch in body["patches"] if patch["id"] == "photoreal-fni_a")
    assert fni["board_side_cm_range"] is None
    assert fni["badge"] == "frozen" and fni["frozen"]["sha256_matches"]
    assert fni["metrics"]["image_count"] == 4
    assert fni["metrics"]["json_url"] == "/api/artifacts/photoreal/fni_a/benchmark_fni_test.json"
    assert client.get(fni["image_url"]).headers["content-type"] == "image/png"
    assert [photo["id"] for photo in body["photos"]] == [
        "coco-fni-12",
        "coco-fni-13",
        "coco-fni-11",
        "coco-fpi-22",
        "coco-fpi-21",
        "stock-street_walker",
    ]
    assert body["held_out_model"] == "yolo11m.pt"


def test_gallery_thumbs_are_small_jpegs_and_unknown_ids_are_404(client):
    thumb = client.get("/api/photoreal/photos/stock-street_walker/thumb")

    assert thumb.headers["content-type"] == "image/jpeg"
    assert max(Image.open(io.BytesIO(thumb.content)).size) <= 224
    assert client.get("/api/photoreal/photos/coco-fni-99/thumb").status_code == 404
    assert client.get("/api/photoreal/photos/..%2Fsecret/thumb").status_code in (404, 422)


def test_fni_render_scores_each_model_like_the_benchmark(client, backend):
    response = _render(
        client,
        {"source": "gallery", "id": "photoreal-fni_a"},
        {"source": "gallery", "id": "coco-fni-13"},
    )

    body = response.json()
    assert response.status_code == 200
    verdicts = {model["model"]: model["verdict"]["text"] for model in body["models"]}
    assert verdicts == {
        "yolo11n.pt": "Person hidden",
        "yolov8n.pt": "Confidence drop 0.40",
        "yolo11m.pt": "Person not detected on the clean photo",
    }
    assert [model["held_out"] for model in body["models"]] == [False, False, True]
    assert body["models"][0]["clean_people"] == [
        {"x1": 10.0, "y1": 2.0, "x2": 40.0, "y2": 42.0, "confidence": 0.9}
    ]
    assert body["target_box"] == {"x1": 10.0, "y1": 2.0, "x2": 40.0, "y2": 42.0}
    assert (body["width"], body["height"], body["device"]) == (64, 48, "cuda")
    assert body["patch"]["frozen"]["id"] == "fni_a" and body["drape_id"] == "torso_00"
    patched = Image.open(io.BytesIO(base64.b64decode(body["patched_image"].split(",")[1])))
    assert patched.size == (64, 48)
    _, photo, _ = backend.composed[-1]
    assert isinstance(photo, CocoPhoto) and photo.index == 1
    assert backend.capped is False


def test_fpi_render_reports_fake_people_on_the_banner(client):
    body = _render(
        client,
        {"source": "gallery", "id": "photoreal-fpi_a"},
        {"source": "gallery", "id": "coco-fpi-21"},
    ).json()

    verdicts = {model["model"]: model["verdict"] for model in body["models"]}
    assert verdicts["yolo11m.pt"] == {
        "kind": "fake_target",
        "text": "Fake person detected at conf 0.70",
        "success": True,
    }
    assert verdicts["yolo11n.pt"]["kind"] == "no_fake_target"
    assert body["patch_box"] == {"x1": 20.0, "y1": 12.0, "x2": 40.0, "y2": 32.0}
    assert any("already sees a person" in note for note in body["notes"])


def test_uploaded_patch_and_photo_render_with_default_benchmark_settings(client, backend):
    patch = client.post(
        "/api/photoreal/uploads/patch",
        content=_png_bytes((300, 300)),
        headers={"content-type": "image/png"},
    ).json()
    photo = client.post(
        "/api/photoreal/uploads/photo",
        content=_png_bytes((400, 300)),
        headers={"content-type": "image/png"},
    ).json()

    response = _render(
        client,
        {"source": "upload", "upload_id": patch["upload_id"], "objective": "fpi"},
        {"source": "upload", "upload_id": photo["upload_id"]},
    )

    assert response.status_code == 200 and response.json()["patch"] is None
    spec, uploaded, _ = backend.composed[-1]
    assert spec.objective == "fpi" and spec.physical_side_cm == 101.6
    assert isinstance(uploaded, UploadedPhoto) and uploaded.upload.width == 400
    assert (uploaded.root / "images" / uploaded.upload.file_name).is_file()


def test_render_without_a_size_uses_and_echoes_the_patchs_own_side(client, backend):
    response = _render(
        client,
        {"source": "gallery", "id": "photoreal-fni_a"},
        {"source": "gallery", "id": "coco-fni-13"},
    )

    assert response.status_code == 200
    assert response.json()["physical_side_cm"] == 34.0
    spec, _, _ = backend.composed[-1]
    assert spec.physical_side_cm == 34.0


@pytest.mark.parametrize(
    ("patch_id", "photo_id"),
    [("photoreal-fni_poster", "coco-fni-13"), ("photoreal-fpi_a", "coco-fpi-21")],
)
def test_render_with_a_chosen_size_overrides_and_echoes_it(client, backend, patch_id, photo_id):
    response = _render(
        client,
        {"source": "gallery", "id": patch_id},
        {"source": "gallery", "id": photo_id},
        side_cm=45.72,
    )

    assert response.status_code == 200
    assert response.json()["physical_side_cm"] == 45.72
    spec, _, _ = backend.composed[-1]
    assert spec.physical_side_cm == 45.72


def test_render_size_override_applies_to_an_uploaded_patch(client, backend):
    patch = client.post(
        "/api/photoreal/uploads/patch",
        content=_png_bytes((300, 300)),
        headers={"content-type": "image/png"},
    ).json()
    photo = client.post(
        "/api/photoreal/uploads/photo",
        content=_png_bytes((400, 300)),
        headers={"content-type": "image/png"},
    ).json()

    response = _render(
        client,
        {"source": "upload", "upload_id": patch["upload_id"], "objective": "fni"},
        {"source": "upload", "upload_id": photo["upload_id"]},
        side_cm=30.48,
    )

    assert response.status_code == 200
    assert response.json()["physical_side_cm"] == 30.48
    spec, _, _ = backend.composed[-1]
    assert spec.physical_side_cm == 30.48


@pytest.mark.parametrize("side_cm", [5.0, 9.9, 150.1, 200.0])
def test_render_rejects_sizes_outside_10_to_150_cm(client, side_cm):
    response = _render(
        client,
        {"source": "gallery", "id": "photoreal-fni_a"},
        {"source": "gallery", "id": "coco-fni-13"},
        side_cm=side_cm,
    )

    assert response.status_code == 422
    detail = json.dumps(response.json())
    assert "physical_side_cm" in detail and "10" in detail and "150" in detail


def test_render_size_override_is_refused_for_a_shirt_print_but_its_own_size_renders(client):
    refused = _render(
        client,
        {"source": "gallery", "id": "photoreal-fni_cloth"},
        {"source": "gallery", "id": "coco-fni-13"},
        side_cm=45.72,
    )

    assert refused.status_code == 422
    assert "shirt" in json.dumps(refused.json())

    own = _render(
        client,
        {"source": "gallery", "id": "photoreal-fni_cloth"},
        {"source": "gallery", "id": "coco-fni-13"},
    )
    assert own.status_code == 200 and own.json()["physical_side_cm"] == 34.0


def test_printed_size_guard_refuses_shirt_prints_but_scales_banners(tmp_path):
    bench = PhotorealBenchConfig(
        objective="fni",
        media="cloth",
        composite=CompositeConfig(media="cloth", fni_mode="v5", fpi_mode="cloth_v2"),
    )

    def spec(objective: str) -> PatchSpec:
        return PatchSpec(
            objective=objective,  # ty: ignore[invalid-argument-type] -- misclassify is checked at runtime
            label="x",
            path=tmp_path / "patch.png",
            bench=bench,
            physical_side_cm=34.0,
            gallery=None,
        )

    for objective in ("fni", "misclassify"):
        with pytest.raises(PhotoUnsuitableError, match="shirt"):
            TesterEngine._with_printed_size(spec(objective), 45.72)
    assert TesterEngine._with_printed_size(spec("fpi"), 45.72).physical_side_cm == 45.72
    assert TesterEngine._with_printed_size(spec("fni"), None).physical_side_cm == 34.0


def test_stock_photos_render_as_cached_uploads(client, backend):
    response = _render(
        client,
        {"source": "gallery", "id": "photoreal-fni_a"},
        {"source": "gallery", "id": "stock-street_walker"},
    )

    _, photo, _ = backend.composed[-1]
    assert response.json()["photo_label"] == "street walker"
    assert isinstance(photo, UploadedPhoto) and photo.upload.height == 400


@pytest.mark.parametrize(
    ("patch", "photo", "status", "message"),
    [
        (
            {"source": "gallery", "id": "photoreal-fni_a"},
            {"source": "gallery", "id": "coco-fpi-21"},
            422,
            "pick an FNI photo",
        ),
        (
            {"source": "gallery", "id": "nope"},
            {"source": "gallery", "id": "coco-fni-11"},
            404,
            "pick one",
        ),
        (
            {"source": "gallery", "id": "photoreal-fni_a"},
            {"source": "upload", "upload_id": "0" * 16},
            404,
            "upload the file again",
        ),
        (
            {"source": "gallery", "id": "photoreal-fni_a", "extra": 1},
            {"source": "gallery", "id": "coco-fni-11"},
            422,
            "",
        ),
        (
            {"source": "upload", "upload_id": "../../etc"},
            {"source": "gallery", "id": "coco-fni-11"},
            422,
            "",
        ),
    ],
)
def test_render_rejects_bad_references_with_a_fix(client, patch, photo, status, message):
    response = _render(client, patch, photo)

    assert response.status_code == status
    assert message in json.dumps(response.json())


def test_gpu_out_of_memory_unloads_and_retries_on_cpu(client, backend):
    backend.oom_on = {"cuda"}

    body = _render(
        client,
        {"source": "gallery", "id": "photoreal-fni_a"},
        {"source": "gallery", "id": "coco-fni-11"},
    ).json()

    assert body["device"] == "cpu" and backend.unloads == 1
    assert backend.capped is False
    assert any("fell back to the CPU" in note for note in body["notes"])


@pytest.mark.parametrize(
    ("headers", "data", "status"),
    [
        ({"content-type": "text/plain"}, b"hello", 415),
        ({"content-type": "image/png"}, b"GIF89a" + b"\0" * 64, 400),
        ({"content-type": "image/png"}, _png_bytes((100, 100)), 400),
        ({"content-type": "image/jpeg"}, b"\0" * (10 * 1024 * 1024 + 1), 413),
    ],
)
def test_upload_route_refuses_bad_files(client, headers, data, status):
    response = client.post("/api/photoreal/uploads/photo", content=data, headers=headers)

    assert response.status_code == status
    assert response.json()["detail"]


def test_upload_route_refuses_unknown_roles(client):
    response = client.post(
        "/api/photoreal/uploads/model",
        content=_png_bytes((300, 300)),
        headers={"content-type": "image/png"},
    )

    assert response.status_code == 422


@pytest.mark.parametrize(
    ("clean", "patched", "kind", "text", "success"),
    [
        (0.9, 0.0, "hidden", "Person hidden", True),
        (0.9, 0.5, "conf_drop", "Confidence drop 0.40", False),
        (0.5, 0.8, "conf_rise", "Confidence rise 0.30", False),
        (0.0, 0.7, "not_detected_clean", "Person not detected on the clean photo", False),
    ],
)
def test_fni_verdict_names_the_outcome(clean, patched, kind, text, success):
    assert fni_verdict(clean, patched).model_dump() == {
        "kind": kind,
        "text": text,
        "success": success,
    }


def test_fpi_verdict_needs_a_person_on_the_banner():
    assert fpi_verdict(0.0).kind == "no_fake_target"
    assert fpi_verdict(0.42).text == "Fake person detected at conf 0.42"


def test_people_in_crop_keeps_people_shifts_and_clips_to_the_photo():
    dets = [det((-5, 0, 30, 70), 0.4), det((1, 9, 2, 10), 0.8, cls=3), det((5, 10, 9, 20), 0.6)]

    people = people_in_crop(dets, VALID, target_class_id=0)

    assert [(p.x1, p.y1, p.x2, p.y2, p.confidence) for p in people] == [
        (5.0, 2.0, 9.0, 12.0, 0.6),
        (0.0, 0.0, 30.0, 48.0, 0.4),
    ]


def test_deadline_stops_a_render_that_overran_its_budget():
    now = [0.0]
    deadline = Deadline(5.0, clock=lambda: now[0])
    deadline.check("compositing")
    now[0] = 6.0

    with pytest.raises(RenderTimeoutError, match="before compositing"):
        deadline.check("compositing")
