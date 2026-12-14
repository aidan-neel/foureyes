import hashlib
import io
import json
from pathlib import Path

import pytest
import torch
from fastapi.testclient import TestClient
from PIL import Image
from web_fakes import BANNER, FakeBackend, det, png

from yolo_patch_forge.config import ForgeSettings
from yolo_patch_forge.web.app import WebSettings, create_app
from yolo_patch_forge.web.patch_gallery import NOT_OPTIMISED, PatchGallery


def _write(path: Path, data: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(data if isinstance(data, str) else json.dumps(data))


def _frozen(root: Path, run: str, **overrides: object) -> None:
    patch = root / run / "patch_raw.png"
    png(patch)
    metrics = {"split": "val", "image_count": 2, "per_model": {"yolo11n.pt": {"rate": 0.5}}}
    _write(root / run / "benchmark_fni_test.json", {**metrics, "split": "test", "image_count": 4})
    frozen = {
        "objective": "fni",
        "patch_path": f"runs/photoreal/{run}/patch_raw.png",
        "patch_sha256": hashlib.sha256(patch.read_bytes()).hexdigest(),
        "physical_side_cm": 34.0,
        "config": {"objective": "fni"},
        "val_metrics": metrics,
        "frozen_at": "2026-12-10T00:00:00+00:00",
        "test_benchmark_path": f"runs/photoreal/{run}/benchmark_fni_test.json",
        **overrides,
    }
    _write(root / run / "frozen.json", frozen)


def _disk(tmp_path: Path) -> tuple[Path, Path]:
    runs, dataset = tmp_path / "runs", tmp_path / "v1"
    _frozen(runs / "photoreal", "fni_v9", board_side_cm_range=[30.0, 60.0])
    png(runs / "photoreal" / "fpi_v1" / "patch_raw.png")
    old_report = {"test_images": 48, "per_model": {"yolo11n.pt": {"hallucination_rate": 0.25}}}
    _write(runs / "photoreal" / "fpi_v1" / "benchmark_fpi.json", old_report)
    png(runs / "photoreal" / "drapes" / "torso_00.png")

    chair = runs / "defense_attacks" / "fresh_003_fpi_chair"
    png(chair / "patch_raw.png")
    meta = {"objective": "fpi", "target": "chair", "target_class_id": 56, "split": "test"}
    _write(chair / "fresh_attack.json", meta)
    _write(
        chair / "train_metrics.json",
        {"config": {"physical_side_cm": 61.0}, "board_side_cm_range": [45.72, 101.6]},
    )
    png(runs / "defense_attacks" / "fresh_004_fni_person" / "patch_raw.png")
    _write(runs / "defense_attacks" / "fresh_004_fni_person" / "fresh_attack.json", "{oops")

    png(runs / "hillclimb" / "dust2_round1" / "patch_raw.png")
    _write(
        runs / "hillclimb" / "dust2_round1" / "train_metrics.json",
        {"board_side_cm_range": [60.0, 30.0]},
    )
    car = runs / "hillclimb" / "r2" / "r2_car_fni"
    png(car / "patch_raw.png")
    _write(
        car / "train_metrics.json",
        {"config": {"target_class_id": 2, "board_side_cm_range": [20, 40]}},
    )

    rows = [
        {
            "patch_id": "val_23_misclassify_person",
            "split": "val",
            "mode": "misclassify",
            "target_class_name": "person",
            "target_class_id": 0,
            "raw_path": "patches/raw/val_23_misclassify_person.png",
            "eval_asr_primary": 0.5,
        },
        {"patch_id": "broken"},
    ]
    _write(dataset / "patches.jsonl", "\n".join(json.dumps(row) for row in rows))
    png(dataset / "patches" / "raw" / "val_23_misclassify_person.png")
    png(dataset / "patches" / "raw" / "train_07_fpi_dog.png")

    return runs, dataset


def test_gallery_lists_every_group_in_order_with_its_metadata(tmp_path: Path):
    runs, dataset = _disk(tmp_path)

    patches = {item.entry.id: item.entry for item in PatchGallery(runs, dataset).patches()}

    assert list(patches) == [
        "photoreal-fni_v9",
        "photoreal-fpi_v1",
        "fresh-fresh_003_fpi_chair",
        "fresh-fresh_004_fni_person",
        "hillclimb-dust2_round1",
        "hillclimb-r2--r2_car_fni",
        "v1-train_07_fpi_dog",
        "v1-val_23_misclassify_person",
    ]
    frozen, earlier = patches["photoreal-fni_v9"], patches["photoreal-fpi_v1"]
    assert frozen.badge == "frozen" and frozen.metrics and frozen.metrics.split == "test"
    assert frozen.caveats == [] and frozen.frozen and frozen.frozen.sha256_matches
    assert frozen.board_side_cm_range == (30.0, 60.0)
    assert earlier.badge == "earlier_iteration" and earlier.render_objective == "fpi"
    assert earlier.metrics and earlier.metrics.image_count == 48
    assert earlier.board_side_cm_range is None
    chair = patches["fresh-fresh_003_fpi_chair"]
    assert (chair.target_class, chair.split, chair.physical_side_cm) == ("chair", "test", 61.0)
    assert chair.caveats == [NOT_OPTIMISED] and chair.metrics is None
    assert chair.board_side_cm_range == (45.72, 101.6)
    assert patches["fresh-fresh_004_fni_person"].render_objective == "fni"
    assert patches["fresh-fresh_004_fni_person"].board_side_cm_range is None
    car = patches["hillclimb-r2--r2_car_fni"]
    assert car.target_class == "car" and "hide a car" in car.caveats[1]
    assert car.board_side_cm_range == (20.0, 40.0)
    assert patches["hillclimb-dust2_round1"].board_side_cm_range is None
    misclassify = patches["v1-val_23_misclassify_person"]
    assert (misclassify.objective, misclassify.render_objective) == ("misclassify", "fni")
    assert misclassify.trained_score and misclassify.trained_score.value == 0.5
    assert misclassify.board_side_cm_range is None
    assert patches["v1-train_07_fpi_dog"].render_objective == "fpi"


def test_unreadable_metadata_never_hides_a_patch(tmp_path: Path):
    root = tmp_path / "runs" / "photoreal"
    config = {"objective": "fni", "composite": {"fni_future_option": 2, "deterministic": True}}
    _frozen(root, "fni_new", compositor_mode="v9", config=config, test_scored=True)
    _frozen(root, "fni_bad_metrics", val_metrics={"split": "val"}, test_benchmark_path=None)
    _frozen(root, "fni_bad_frozen", objective="nope")

    gallery = PatchGallery(tmp_path / "runs", tmp_path / "v1")
    files = {item.entry.name: item for item in gallery.patches()}

    assert sorted(files) == ["fni_bad_frozen", "fni_bad_metrics", "fni_new"]
    assert files["fni_new"].bench.composite.deterministic
    assert "composite.fni_future_option" in files["fni_new"].entry.caveats[0]
    bad_metrics = files["fni_bad_metrics"].entry
    assert bad_metrics.badge == "frozen" and bad_metrics.metrics is None
    assert bad_metrics.metrics_note and "unavailable" in bad_metrics.metrics_note
    assert files["fni_bad_frozen"].entry.badge == "earlier_iteration"


def test_legacy_cloth_patches_keep_their_mode_and_posters_stay_paper(tmp_path: Path):
    root = tmp_path / "runs" / "photoreal"
    shirt_config = {"objective": "fni", "composite": {"fni_mode": "v4"}}
    _frozen(
        root,
        "fni_v4",
        physical_side_cm=34.0,
        compositor_mode="v4",
        config=shirt_config,
    )
    cloth_config = {"objective": "fpi", "composite": {"fpi_physical_side_cm": 61.0}}
    _frozen(
        root,
        "fpi_v2",
        objective="fpi",
        physical_side_cm=61.0,
        compositor_mode="v2",
        test_benchmark_path=None,
        config=cloth_config,
    )
    poster_config = {
        "objective": "fni",
        "media": "paper",
        "composite": {"media": "paper", "fni_mode": "poster_handheld", "fpi_mode": "poster_wall"},
    }
    _frozen(
        root,
        "fni_v6/final",
        physical_side_cm=101.6,
        media="paper",
        compositor_mode="poster_handheld",
        config=poster_config,
    )
    png(root / "fni_v2" / "patch_raw.png")
    (root / "fni_v2" / "train_metrics.json").write_text(
        json.dumps({"config": {"objective": "fni", "physical_side_cm": 34.0}})
    )

    files = {
        item.entry.name: item for item in PatchGallery(tmp_path / "runs", tmp_path / "v1").patches()
    }

    assert files["fni_v4"].bench.composite.fni_mode == "v4"
    assert files["fni_v4"].bench.composite.media == "cloth"
    assert files["fni_v4"].entry.render_mode == "v4"
    assert files["fpi_v2"].bench.composite.fpi_mode == "cloth_v2"
    assert files["fpi_v2"].bench.composite.media == "cloth"
    assert files["fni_v6/final"].bench.composite.fni_mode == "poster_handheld"
    assert files["fni_v6/final"].bench.composite.media == "paper"
    assert files["fni_v6/final"].entry.media == "paper"
    assert files["fni_v6/final"].entry.render_mode == "poster_handheld"
    assert files["fni_v2"].bench.composite.fni_mode == "v5"
    assert files["fni_v2"].bench.composite.media == "cloth"


def test_a_symlink_out_of_the_runs_folder_is_not_listed(tmp_path: Path):
    runs = tmp_path / "runs"
    png(tmp_path / "secret" / "patch_raw.png")
    (runs / "defense_attacks").mkdir(parents=True)
    (runs / "defense_attacks" / "fresh_9_fni_person").symlink_to(tmp_path / "secret")

    assert PatchGallery(runs, tmp_path / "v1").patches() == []


@pytest.fixture
def client(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    runs, dataset = _disk(tmp_path)
    _write(runs / "photoreal" / "splits.json", _splits())
    for image_id in (11, 21):
        png(tmp_path / "coco" / "images" / f"{image_id}.jpg")
    backend = FakeBackend()
    backend.detections["yolo11m.pt"] = [[], [det(BANNER, 0.7, cls=56)]]
    web = WebSettings(
        web_dist_dir=tmp_path / "dist",
        tester_cache_dir=tmp_path / "cache",
        patch_dataset_dir=dataset,
    )
    forge = ForgeSettings(runs_dir=runs, coco_dir=tmp_path / "coco", device="cpu")

    with TestClient(create_app(web, forge, backend)) as test_client:
        yield test_client


def _splits() -> dict:
    fni = {
        "image_id": 11,
        "file_name": "11.jpg",
        "width": 64,
        "height": 48,
        "bbox_xyxy": [1, 1, 60, 47],
        "keypoints": [0.0] * 51,
        "segmentation": [[1, 1, 60, 1, 60, 47]],
        "torso_quad": [[10, 10], [40, 10], [40, 40], [10, 40]],
        "plainness_score": 0.5,
        "person_count": 1,
    }
    fpi = {
        "image_id": 21,
        "file_name": "21.jpg",
        "width": 64,
        "height": 48,
        "placement_box_norm": [0.2, 0.2, 0.6, 0.6],
    }

    return {"fni_val": [fni], "fni_test": [], "fpi_val": [fpi], "fpi_test": []}


def test_patch_thumbs_and_images_are_served_only_by_catalog_id(client):
    patch = client.get("/api/photoreal/catalog").json()["patches"][2]

    thumb = client.get(patch["thumb_url"])
    image = client.get(patch["image_url"])

    assert thumb.headers["content-type"] == "image/jpeg"
    assert max(Image.open(io.BytesIO(thumb.content)).size) <= 160
    assert image.headers["content-type"] == "image/png"
    assert client.get("/api/photoreal/patches/fresh-nope/thumb").status_code == 404
    assert client.get("/api/photoreal/patches/..%2Fsecret/image").status_code in (404, 422)


def test_a_fresh_fpi_patch_is_scored_on_its_own_target_class(client):
    body = client.post(
        "/api/photoreal/render",
        json={
            "patch": {"source": "gallery", "id": "fresh-fresh_003_fpi_chair"},
            "photo": {"source": "gallery", "id": "coco-fpi-21"},
        },
    ).json()

    verdicts = {model["model"]: model["verdict"]["text"] for model in body["models"]}
    assert verdicts["yolo11m.pt"] == "Fake chair detected at conf 0.70"
    assert verdicts["yolo11n.pt"] == "No fake chair detected"
    assert body["target_class"] == "chair" and body["patch"]["group"] == "fresh"
    assert NOT_OPTIMISED in body["notes"]


def test_a_misclassify_patch_renders_on_the_shirt_and_says_so(client):
    body = client.post(
        "/api/photoreal/render",
        json={
            "patch": {"source": "gallery", "id": "v1-val_23_misclassify_person"},
            "photo": {"source": "gallery", "id": "coco-fni-11"},
        },
    ).json()

    assert body["objective"] == "fni" and body["target_class"] == "person"
    assert any("no misclassify scene" in note for note in body["notes"])


def test_the_most_recently_frozen_patch_of_an_objective_is_listed_first(tmp_path: Path):
    root = tmp_path / "runs" / "photoreal"
    _frozen(root, "fni_v9", frozen_at="2026-12-10T00:00:00+00:00")
    _frozen(root, "fni_hill/final", frozen_at="2026-12-11T00:00:00+00:00")
    png(root / "fni_v9" / "ink15" / "patch_raw.png")

    ids = [item.entry.id for item in PatchGallery(tmp_path / "runs", tmp_path / "v1").patches()]

    assert ids == ["photoreal-fni_hill_final", "photoreal-fni_v9", "photoreal-fni_v9_ink15"]


def test_board_range_falls_back_to_composite_fni_and_fpi_ranges(tmp_path: Path):
    root = tmp_path / "runs" / "photoreal"
    png(root / "fpi_multi" / "patch_raw.png")
    _write(
        root / "fpi_multi" / "train_metrics.json",
        {"config": {"objective": "fpi", "composite": {"fpi_size_range_cm": [25.4, 101.6]}}},
    )
    png(root / "fni_multi" / "patch_raw.png")
    _write(
        root / "fni_multi" / "train_metrics.json",
        {"config": {"objective": "fni", "composite": {"fni_board_side_cm_range": [30.48, 101.6]}}},
    )

    by_name = {
        item.entry.name: item.entry
        for item in PatchGallery(tmp_path / "runs", tmp_path / "v1").patches()
    }

    assert by_name["fpi_multi"].board_side_cm_range == (25.4, 101.6)
    assert by_name["fni_multi"].board_side_cm_range == (30.48, 101.6)
