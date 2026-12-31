"""CPU geometry, exposure, model and HTTP contract tests for Studio 3D."""

from __future__ import annotations

import io
import math
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import pytest
import torch
from fastapi import FastAPI
from fastapi.testclient import TestClient
from PIL import Image

from yolo_patch_forge.config import ForgeSettings
from yolo_patch_forge.sim3d import studio_pathtracer as tracer
from yolo_patch_forge.sim3d.dust2_callouts import DUST2_WORLD_SCENES
from yolo_patch_forge.sim3d.studio_worlds import (
    LIGHTING,
    MOUNTS,
    WORLDS,
    build_architecture,
    build_mount,
    project_points_aspect,
    threejs_camera_to_mitsuba,
)
from yolo_patch_forge.web import catalog, studio3d
from yolo_patch_forge.web.defense_live_render import LiveDetection
from yolo_patch_forge.web.gpu import GpuQueue
from yolo_patch_forge.web.patch_gallery import PatchGallery

API = "/api/studio3d"
ARCHITECTURE = ("urban_plaza", "gallery_hallway", "tactical_warehouse")
REQUEST = {
    "patch_id": "test-patch",
    "world_id": "urban_plaza",
    "mount_id": "easel_board",
    "lighting_id": "golden_hour",
    "sun_azimuth_deg": 42,
    "sun_elevation_deg": 18,
    "camera": WORLDS["urban_plaza"].camera(),
}
AFTER = LiveDetection(x1=1, y1=2, x2=30, y2=40, confidence=0.5, class_id=0, class_name="person")


@pytest.mark.parametrize(("width", "height"), [(1280, 720), (512, 1024), (640, 640)])
def test_camera_axes_and_pixel_scale(width, height):
    matrix, fov = threejs_camera_to_mitsuba((0, 0, 2), (0, 0, 0), (0, 1, 0), 90, width, height)
    np.testing.assert_allclose(matrix[:3, :3], np.diag([-1, 1, -1]))
    assert math.tan(math.radians(fov) / 2) == pytest.approx(width / height)
    pixels = project_points_aspect(
        np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 3]]), matrix, fov, width, height
    )
    np.testing.assert_allclose(
        pixels[:3],
        [
            [width / 2, height / 2, 2],
            [width / 2 + height / 4, height / 2, 2],
            [width / 2, height / 4, 2],
        ],
    )
    assert pixels[3, 2] < 0


def test_camera_roll_and_near_vertical():
    matrix, fov = threejs_camera_to_mitsuba((2, 3, 4), (2, 4, 4.001), (0, 1, 0), 36, 500, 300)
    np.testing.assert_allclose(matrix[:3, :3].T @ matrix[:3, :3], np.eye(3), atol=1e-8)
    assert matrix[0, 0] == pytest.approx(1)
    matrix, fov = threejs_camera_to_mitsuba((0, 0, 2), (0, 0, 0), (1, 0, 0), 36, 500, 300)
    assert project_points_aspect(np.array([[1, 0, 0]]), matrix, fov, 500, 300)[0, 1] < 150


@pytest.mark.parametrize("world", WORLDS.values(), ids=lambda w: w.id)
def test_default_sightlines(world):
    camera = studio3d.StudioCameraPose(**world.camera())
    matrix, fov = threejs_camera_to_mitsuba(
        camera.position, camera.target, camera.up, camera.vfov_deg, 768, 512
    )
    center = project_points_aspect(np.array([world.poster_position]), matrix, fov, 768, 512)
    np.testing.assert_allclose(center[0], [384, 256, world.distance])


def _valid_mesh(part):
    assert np.isfinite(part.vertices).all()
    assert part.faces.min() == 0 and part.faces.max() == len(part.vertices) - 1
    assert part.faces.shape[1] == 3
    np.testing.assert_allclose(np.linalg.norm(part.normals, axis=1), 1, atol=1e-5)
    triangle = part.vertices[part.faces]
    cross = np.cross(triangle[:, 1] - triangle[:, 0], triangle[:, 2] - triangle[:, 0])
    assert np.all(np.linalg.norm(cross, axis=1) > 0)


@pytest.mark.parametrize("mount", MOUNTS, ids=lambda mount: mount.id)
def test_mounts(mount):
    sheet, *hardware = build_mount("urban_plaza", mount.id, 80, 4, 0)
    for part in (sheet, *hardware):
        _valid_mesh(part)
    assert sheet.name == "patch"
    assert sheet.uvs is not None
    np.testing.assert_allclose(sheet.uvs[[0, -1]], [[0, 0], [1, 1]])
    assert np.ptp(sheet.vertices[:, 0]) == pytest.approx(0.8)
    assert np.ptp(sheet.vertices[:, 2]) > 0.03
    assert np.all(sheet.normals[:, 2] > 0)
    by_material = {p.material.material_key: p for p in hardware}
    if mount.id == "wall_poster":
        assert len(by_material["tape"].faces) == 4 * 12
        assert abs(sheet.vertices[0, 2]) < 1e-5
    elif mount.id == "transit_lightbox":
        assert "aluminum" in by_material and "anodized" in by_material
        pane = by_material["thindielectric"]
        assert len(pane.faces) == 2
        assert pane.vertices[:, 2].min() > sheet.vertices[:, 2].max()
    elif mount.id == "hanging_banner":
        assert by_material["steel"].vertices[:, 1].max() > 3
        assert sheet.vertices[len(sheet.vertices) // 2, 1] < 1.35
        assert len(by_material["anodized"].faces) == 24
    else:
        assert abs(by_material["oak"].vertices[:, 1].min()) < 0.002


@pytest.mark.parametrize(
    ("world_id", "required"),
    [
        ("urban_plaza", {"pavers", "brick", "concrete", "aluminum"}),
        ("gallery_hallway", {"oak", "terrazzo", "plaster"}),
        ("tactical_warehouse", {"steel", "concrete", "oak", "safety"}),
    ],
)
def test_architecture(world_id, required):
    parts = build_architecture(world_id)
    assert required <= {part.material.material_key for part in parts}
    assert len(set(p.name for p in parts)) == len(parts)
    for part in parts:
        _valid_mesh(part)
        assert part.uvs is not None
        assert part.uvs.shape == (len(part.vertices), 2)
        for tex in (part.material.texture_linear, part.material.roughness_map):
            assert tex is not None
            assert tex.dtype == np.float32
            assert 0 < tex.min() < tex.max() <= 1


def test_pair_shares_exposure_and_gray_mode_reuses_frame(monkeypatch):
    engine = tracer.Studio3DPathTracer(device="cpu")
    assert engine.variant == "llvm_ad_rgb"
    req = studio3d.StudioPathTraceRequest.model_validate(REQUEST)
    monkeypatch.setattr(engine, "_scene", lambda _: (Mock(), (0, 0, 1, 1)))
    monkeypatch.setattr(tracer.mi, "traverse", lambda _: {})
    raw = torch.full((1, 3, 4, 4), 0.2)
    raw[:, :, 0, :] = 0.9
    gray = torch.full_like(raw, 0.2)
    render = Mock(side_effect=[raw, gray, gray])
    monkeypatch.setattr(engine, "_pass", render)
    frame, control, _ = engine.render(req, torch.rand(1, 3, 16, 16))
    assert control is not None
    np.testing.assert_array_equal(frame[1:], control[1:])
    assert frame[0].mean() > control[0].mean()
    req.surface_mode = "gray_control"
    a, b, _ = engine.render(req, None)
    np.testing.assert_array_equal(a, b)
    assert render.call_count == 3
    engine.unload()


def test_llvm_scene_and_image(tmp_path):
    req = studio3d.StudioPathTraceRequest.model_validate(
        {**REQUEST, "mount_id": "transit_lightbox", "run_foureyes": False, "eval_models": []}
    )
    # Keep a real traced smoke test small and independent of optional Dust II assets.
    req = req.model_copy(update={"width": 96, "height": 64, "spp": 4, "surface_mode": "raw"})
    engine = tracer.Studio3DPathTracer(device="cpu", assets_dir=tmp_path)
    try:
        rgb, gray, box = engine.render(req, torch.zeros(1, 3, 16, 16))
        assert gray is not None
        assert rgb.shape == gray.shape == (64, 96, 3)
        assert rgb.dtype == np.uint8
        assert box[0] < 48 < box[2] and box[1] < 32 < box[3]
        assert gray[29:35, 45:51].mean() > rgb[29:35, 45:51].mean()
        cached = engine._meshes["env_brick"]
        assert engine._environment("urban_plaza")["env_brick"] is cached
    finally:
        engine.unload()
    assert not engine._meshes


def test_detector_letterbox_and_unload(tmp_path):
    engine = studio3d.Studio3DEngine(tmp_path, "cpu")
    assert not engine.loaded and not engine.unload()
    detector = Mock(device="cpu")
    person = studio3d.LiveDetection(
        x1=160, y1=240, x2=480, y2=400, class_id=0, class_name="person", confidence=0.81
    )
    pad = person.model_copy(update={"y1": 5, "y2": 40})
    detector.predict_nms.return_value = [[person, pad]]
    with patch.object(studio3d, "DifferentiableYOLO", return_value=detector) as loader:
        rgb = np.zeros((160, 320, 3), dtype=np.uint8)
        result = engine.detect(rgb, ["yolo11n.pt"], (120, 60, 200, 100))[0]
        assert result.person_count == 1 and result.on_poster_conf == 0.81
        d = result.detections[0]
        assert (d.x1, d.y1, d.x2, d.y2) == (80, 40, 240, 120)
        assert engine.detect(rgb, ["yolo11n.pt"])[0].on_poster_conf == 0
        loader.assert_called_once()
    assert engine.loaded and engine.unload() and not engine.loaded


@pytest.fixture
def api(tmp_path: Path):
    app = FastAPI()
    studio = Mock(spec=studio3d.Studio3DEngine)
    studio.assets_dir = tmp_path
    studio.unload.return_value = True
    gallery = Mock(spec=PatchGallery)
    gallery.patch.return_value.path = tmp_path / "patch.png"
    live = Mock()
    live.analyze_rgb.return_value = SimpleNamespace(
        version="v13",
        score=2.0,
        threshold=1.0,
        flagged=True,
        latency_ms=20.0,
        heatmap_jpeg_b64="data:image/jpeg;base64,heat",
        after_jpeg_b64="data:image/jpeg;base64,after",
        before_detections=[1, 2],
        after_detections=[AFTER],
        suppressed_detections=[2],
        rescued_detections=[],
        mask_frac=0.2,
    )
    app.include_router(
        studio3d.build_studio3d_router(
            ForgeSettings(device="cpu"),
            gallery,
            studio,
            GpuQueue(studio, 20, 10),
            live,
            GpuQueue(live, 20, 10),
        )
    )
    with TestClient(app) as client:
        yield client, studio, gallery, live


def test_catalog_assets_and_unload(api):
    client, studio, _, _ = api
    catalog = client.get(API + "/catalog").json()
    assert [w["id"] for w in catalog["worlds"]] == [*DUST2_WORLD_SCENES, *ARCHITECTURE]
    assert [m["id"] for m in catalog["mounts"]] == [m.id for m in MOUNTS]
    assert [p["id"] for p in catalog["lighting"]] == list(LIGHTING)
    assert catalog["eval_models"] == list(studio3d.EVAL_MODELS)
    for url, key, name in (
        ("dust2_glb_url", "dust2_available", tracer.DUST2_FILE),
        ("hdri_exr_url", "hdri_available", tracer.HDRI_FILE),
    ):
        path = catalog["assets"][url]
        assert not catalog["assets"][key]
        assert client.get(path).status_code == 404
        (studio.assets_dir / name).write_bytes(name.encode())
        assert client.get(path).content == name.encode()
        assert client.get(API + "/catalog").json()["assets"][key]
    assert client.post(API + "/unload").json() == {"unloaded": True}
    studio.unload.assert_called_once()


def test_pathtrace_gallery_and_foureyes(api):
    client, studio, gallery, live = api
    frame = np.zeros((512, 768, 3), dtype=np.uint8)
    studio.pathtrace.return_value = (
        studio3d.StudioPathTraceResponse(
            image_data_url="png",
            gray_control_data_url="gray",
            width=768,
            height=512,
            spp=32,
            render_ms=99,
            poster_box=(100, 50, 180, 130),
            models=[],
            gray_models=[],
            foureyes=None,
        ),
        frame,
    )
    response = client.post(API + "/pathtrace", json=REQUEST)
    assert response.status_code == 200
    result = response.json()
    assert result["poster_box"] == [100, 50, 180, 130] and result["gray_control_data_url"] == "gray"
    assert result["foureyes"]["mitigation"] == {
        "before_count": 2,
        "after_count": 1,
        "suppressed_count": 1,
        "rescued_count": 0,
        "mask_frac": 0.2,
    }
    assert live.analyze_rgb.call_args.args[0] is frame
    assert live.analyze_rgb.call_args.args[1].version == "v13"
    assert live.analyze_rgb.call_args.args[1].draw_boxes is False
    assert result["foureyes"]["after_detections"] == [AFTER.model_dump()]
    gallery.patch.assert_called_once_with("test-patch")
    req, path = studio.pathtrace.call_args.args
    assert path == gallery.patch.return_value.path
    assert req.eval_models == list(studio3d.EVAL_MODELS)
    assert req.surface_mode == "printed" and req.camera.aperture_radius == 0.009
    assert req.include_gray_control and req.run_foureyes
    gallery.patch.side_effect = catalog.NotFoundError("missing")
    assert client.post(API + "/pathtrace", json=REQUEST).status_code == 404


@pytest.mark.parametrize(
    "overrides",
    [
        {"spp": 129},
        {"width": 319},
        {"mount_id": "unknown"},
        {"patch_id": ""},
        {"eval_models": ["../weights.pt"]},
        {"camera": {"position": [1, 2, 3], "target": [1, 2, 3], "vfov_deg": 40}},
    ],
)
def test_invalid_request_never_renders(api, overrides):
    client, studio, _, _ = api
    assert client.post(API + "/pathtrace", json={**REQUEST, **overrides}).status_code == 422
    studio.pathtrace.assert_not_called()


@pytest.mark.parametrize(("fmt", "defense"), [("JPEG", False), ("PNG", True)])
def test_detect_frame(api, fmt, defense):
    client, studio, _, live = api
    buf = io.BytesIO()
    Image.new("RGB", (140, 80), "red").save(buf, fmt)
    studio.detect.return_value = [
        studio3d.StudioModelResult(
            model="yolo11m.pt", detections=[], on_poster_conf=0, person_count=0
        )
    ]
    response = client.post(
        API + "/detect-frame",
        content=buf.getvalue(),
        headers={"Content-Type": f"image/{fmt.lower()}"},
        params={"models": "yolo11m.pt", "run_foureyes": defense},
    )
    assert response.status_code == 200
    result = response.json()
    assert (result["width"], result["height"]) == (140, 80)
    assert result["models"][0]["model"] == "yolo11m.pt"
    assert (result["foureyes"] is not None) == defense
    assert live.analyze_rgb.called == defense
    rgb, names = studio.detect.call_args.args
    assert names == ["yolo11m.pt"]
    assert rgb[0, 0, 0] > 250 and rgb[0, 0, 2] < 5


def test_pathtrace_without_patch_or_defense(api):
    client, studio, gallery, live = api
    frame = np.zeros((512, 768, 3), dtype=np.uint8)
    studio.pathtrace.return_value = (
        studio3d.StudioPathTraceResponse(
            image_data_url="png",
            gray_control_data_url=None,
            width=768,
            height=512,
            spp=32,
            render_ms=1,
            poster_box=(100, 50, 180, 130),
            models=[],
            gray_models=[],
            foureyes=None,
        ),
        frame,
    )
    body = {
        **REQUEST,
        "patch_id": None,
        "include_gray_control": False,
        "run_foureyes": False,
        "surface_mode": "gray_control",
        "eval_models": [],
    }
    result = client.post(API + "/pathtrace", json=body)
    assert result.status_code == 200
    assert result.json()["gray_control_data_url"] is None and result.json()["foureyes"] is None
    assert studio.pathtrace.call_args.args[1] is None
    gallery.patch.assert_not_called()
    live.analyze_rgb.assert_not_called()


@pytest.mark.parametrize(("world_id", "floor"), [("gallery_hallway", 0), ("dust2_catwalk", 2.5)])
def test_tilted_mount_supports_reach_world_floor(world_id, floor):
    for mount in ("easel_board", "transit_lightbox"):
        sheet, *parts = build_mount(world_id, mount, 61, 2, 20)
        supports = [p for p in parts if p.name.startswith("support_")]
        assert len(supports) == 1
        assert supports[0].vertices[:, 1].min() == pytest.approx(floor)
        assert sheet.normals[len(sheet.vertices) // 2, 1] > 0


def test_detect_frame_errors(api):
    client, studio, _, _ = api
    url = API + "/detect-frame"
    assert client.post(url + "?models=bad.pt", content=b"x").status_code == 422
    assert client.post(url, content=b"x").status_code == 415
    assert client.post(url, content=b"x", headers={"content-type": "image/png"}).status_code == 400
    studio.detect.assert_not_called()


def test_dark_lighting_presets_render_darker_than_noon():
    assert {"night_alley", "dark_room", "flashlight_dark"}.issubset(LIGHTING)
    engine = tracer.Studio3DPathTracer(device="cpu")
    patch_t = torch.full((1, 3, 64, 64), 0.5, dtype=torch.float32)

    def _mean_luma(lighting_id: str) -> float:
        preset = LIGHTING[lighting_id]
        req = studio3d.StudioPathTraceRequest.model_validate(
            {
                **REQUEST,
                "lighting_id": lighting_id,
                "sun_azimuth_deg": preset.sun_azimuth_deg,
                "sun_elevation_deg": preset.sun_elevation_deg,
                "sun_intensity": preset.sun_intensity,
                "kelvin": preset.kelvin,
                "exposure": preset.exposure,
                "width": 320,
                "height": 240,
                "spp": 8,
                "include_gray_control": False,
                "run_foureyes": False,
                "eval_models": [],
            }
        )
        rgb_u8, _, _ = engine.render(req, patch_t)
        return float(rgb_u8.astype(np.float32).mean() / 255.0)

    noon_luma = _mean_luma("high_noon")
    for dark_id in ("night_alley", "dark_room", "flashlight_dark"):
        dark_luma = _mean_luma(dark_id)
        assert dark_luma < noon_luma * 0.72, (dark_id, dark_luma, noon_luma)


def test_dark_schema_bounds_and_eot_differentiability():
    from yolo_patch_forge.photoreal.fpi_v6_presets import PRESETS, apply_dark_space_eot

    req = studio3d.StudioPathTraceRequest(
        **{
            **REQUEST,
            "lighting_id": "flashlight_dark",
            "exposure": 0.15,
            "sun_intensity": 0.02,
        }
    )
    assert req.lighting_id == "flashlight_dark"
    assert req.exposure == pytest.approx(0.15)
    assert "night_vision" in PRESETS and PRESETS["night_vision"].dark_prob > 0.5

    frames = torch.full((2, 3, 64, 64), 0.7, dtype=torch.float32, requires_grad=True)
    dark_det = apply_dark_space_eot(frames, deterministic=True)
    dark_rnd = apply_dark_space_eot(frames, deterministic=False)
    for out in (dark_det, dark_rnd):
        assert out.shape == frames.shape
        d = out.detach()
        assert float(d.min()) >= 0.0 and float(d.max()) <= 1.0
        assert float(d.mean()) < float(frames.detach().mean()) * 0.6
    dark_rnd.mean().backward()
    assert frames.grad is not None and torch.isfinite(frames.grad).all()
    assert float(frames.grad.abs().sum()) > 0.0
