"""CPU unit tests for Defense v13 performance optimizations and packaging."""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn.functional as F

from yolo_patch_forge.defense.detectors.segnet_v3 import V3InferenceConfig
from yolo_patch_forge.defense.detectors.v7_fpn_collapse import (
    FP16SafeShiftedWindowAttentionV2,
    collapse_fpn_eval,
)
from yolo_patch_forge.defense.detectors.v11_evidence import SafeForensicBranch
from yolo_patch_forge.defense.detectors.v11_yolo_features import V11YoloRaw
from yolo_patch_forge.defense.detectors.v13_fast import (
    FrameScaleCache,
    cast_payload_fp16,
    save_cascade_bundle,
)
from yolo_patch_forge.defense.local_catalog import resolve_model_spec
from yolo_patch_forge.web import defense_live_versions as versions


def test_frame_scale_cache_reuses_feed_and_slices_batch() -> None:
    cache = FrameScaleCache()
    imgs = torch.rand(3, 3, 64, 64)
    f1, sz1, r1 = cache.get_feed(imgs, 0.75, False, None)
    f2, sz2, r2 = cache.get_feed(imgs, 0.75, False, None)
    assert f1 is f2 and sz1 == (48, 48) and sz2 == sz1 and not r1 and not r2

    raw = V11YoloRaw(
        p3=torch.rand(3, 4, 8, 8),
        p4=torch.rand(3, 4, 4, 4),
        p5=torch.rand(3, 4, 2, 2),
        stats=torch.rand(3, 24, 8, 8),
    )
    cache.yolo_raws[(0.75, False)] = raw
    cache.forensic_raws[(0.75, False)] = torch.rand(3, 12, 16, 16)

    sub = cache.slice_batch(torch.tensor([True, False, True]))
    assert sub.feeds[(0.75, False)][0].shape[0] == 2
    assert sub.yolo_raws[(0.75, False)].p3.shape[0] == 2
    assert sub.forensic_raws[(0.75, False)].shape[0] == 2


def test_cast_payload_fp16_preserves_int64_and_cascade_bundle(tmp_path: Path) -> None:
    payload = {
        "v11": True,
        "state_dict": {
            "weight": torch.randn(4, 4, dtype=torch.float32),
            "relative_position_index": torch.arange(225, dtype=torch.int64),
            "flag": torch.tensor([True, False], dtype=torch.bool),
        },
    }
    p1, p2 = tmp_path / "p1.pt", tmp_path / "p2.pt"
    torch.save(payload, p1)
    torch.save(payload, p2)
    bundle = save_cascade_bundle(
        tmp_path / "v13_test.pt", (p1, p2), version="v13", label="v13_test", fp16_weights=True
    )
    loaded = torch.load(bundle, map_location="cpu", weights_only=True)
    assert loaded["weight_dtype"] == "float16"
    assert len(loaded["models"]) == 2
    sd = loaded["models"][0]["state_dict"]
    assert sd["weight"].dtype == torch.float16
    assert sd["relative_position_index"].dtype == torch.int64
    assert int(sd["relative_position_index"].max().item()) == 224
    assert sd["flag"].dtype == torch.bool

    single = cast_payload_fp16(payload)
    assert single["state_dict"]["weight"].dtype == torch.float16
    assert single["state_dict"]["relative_position_index"].dtype == torch.int64


def test_swinv2_cached_sdpa_matches_reference_attention() -> None:
    from torchvision.models.swin_transformer import ShiftedWindowAttentionV2

    torch.manual_seed(0)
    src = ShiftedWindowAttentionV2(dim=96, window_size=[8, 8], shift_size=[4, 4], num_heads=3)
    src.eval()
    fast = FP16SafeShiftedWindowAttentionV2(src).eval()
    x = torch.randn(1, 16, 16, 96)
    with torch.inference_mode():
        ref = src(x)
        out = fast(x)
    assert float((ref - out).abs().max().item()) < 2e-5
    # Verify shift-mask cache hit across repeated calls of same spatial shape
    assert any(k[:2] == (16, 16) for k in fast._bias_cache)
    with torch.inference_mode():
        out2 = fast(x)
    assert torch.equal(out, out2)


def test_safe_forensic_fused_11x11_pool_finite_and_letterbox_masked() -> None:
    branch = SafeForensicBranch().eval()
    img = torch.rand(1, 3, 128, 128)
    # Gray letterbox border on top 16 rows
    img[:, :, :16, :] = 114.0 / 255.0
    with torch.inference_mode():
        feat = branch(img)
    assert feat.shape == (1, 7, 32, 32)
    assert bool(torch.isfinite(feat).all().item())
    # Top letterbox rows should stay zeroed by validity mask
    assert float(feat[:, :, :3, :].abs().max().item()) < 1e-5
    # Also ensure collapse_fpn_eval returns a clean eval copy of a plain module
    assert isinstance(collapse_fpn_eval(branch), SafeForensicBranch)


def test_v13_catalog_and_live_versions_and_config_flags() -> None:
    assert versions.VERSION_ORDER[0] == "v13"
    assert versions.VERSION_DIRS["v13"] == "defense_v13"
    assert versions.VERSION_DOWNLOAD_NAMES["v13"] == ("v13_opus", "v13_fable")

    fable = resolve_model_spec("fable")
    opus = resolve_model_spec("opus")
    assert fable.name == "v13_fable"
    assert opus.name == "v13_opus"
    assert fable.input_size == 576 and fable.scales == (1.0,)
    assert fable.collapse_fpn and fable.native_fp16 and fable.cuda_graph
    assert fable.cascade_gray_zone == (None, 4.0) and fable.cascade_fade_width == 1.5
    assert opus.input_size == 512 and opus.collapse_fpn and opus.native_fp16 and opus.cuda_graph

    cfg = V3InferenceConfig(
        checkpoints=(),
        native_fp16=True,
        cuda_graph=True,
        collapse_fpn=True,
        input_size=576,
    )
    assert cfg.native_fp16 and cfg.cuda_graph and cfg.collapse_fpn and cfg.input_size == 576
    # Verify F.scaled_dot_product_attention works with 4D additive bias on CPU
    q = torch.randn(1, 3, 4, 8)
    bias = torch.zeros(1, 3, 4, 4)
    assert F.scaled_dot_product_attention(q, q, q, attn_mask=bias, scale=1.0).shape == q.shape


def test_render_heatmap_preserves_clean_pixels_and_supports_all_styles() -> None:
    import numpy as np

    from yolo_patch_forge.defense.v6_temporal import TrackedPatchBox
    from yolo_patch_forge.defense.v13_viz import HEATMAP_STYLES, render_heatmap

    rng = np.random.default_rng(7)
    display = rng.integers(30, 220, size=(160, 240, 3), dtype=np.uint8)
    clean_prob = np.zeros((160, 240), dtype=np.float32)

    for style in HEATMAP_STYLES:
        clean_out = render_heatmap(display, clean_prob, style=style, flagged=False)
        assert clean_out.shape == display.shape and clean_out.dtype == np.uint8
        assert np.array_equal(clean_out, display), f"{style} darkened clean pixels"

    hot_prob = np.zeros((160, 240), dtype=np.float32)
    hot_prob[40:120, 70:170] = 0.92
    box = TrackedPatchBox(
        track_id=1,
        x1=70.0,
        y1=40.0,
        x2=170.0,
        y2=120.0,
        vx=6.0,
        vy=-3.0,
        peak_prob=0.92,
        area_px=8000,
        state="confirmed",
    )
    renders = {
        style: render_heatmap(
            display,
            hot_prob,
            style=style,
            pixel_threshold=0.15,
            dilation_px=8,
            flagged=True,
            tracked_boxes=[box],
        )
        for style in HEATMAP_STYLES
    }
    assert not np.array_equal(renders["ember"], renders["spectral"])
    assert not np.array_equal(renders["ember"], renders["contour"])
    assert not np.array_equal(renders["spectral"], renders["contour"])


def test_render_xray_maps_and_strip_multimodal_and_fallback() -> None:
    import numpy as np

    from yolo_patch_forge.defense.v13_viz import render_xray_maps, render_xray_strip

    display = np.full((120, 180, 3), 140, dtype=np.uint8)
    rgb_p = np.zeros((120, 180), dtype=np.float32)
    yolo_p = np.zeros((120, 180), dtype=np.float32)
    for_p = np.zeros((120, 180), dtype=np.float32)
    rgb_p[30:90, 50:130] = 0.90
    yolo_p[40:80, 65:115] = 0.85
    for_p[35:85, 60:120] = 0.70

    vis = render_xray_maps(
        display,
        rgb_prob=rgb_p,
        yolo_prob=yolo_p,
        forensic_prob=for_p,
        fused_prob=rgb_p,
        fusion_delta=(rgb_p * 1.5),
    )
    assert vis.composite.shape == display.shape
    assert vis.rgb_map.shape == display.shape
    assert vis.yolo_map is not None and vis.yolo_map.shape == display.shape
    assert vis.forensic_map is not None and vis.forensic_map.shape == display.shape

    strip = render_xray_strip(
        vis,
        rgb_share=0.5,
        yolo_share=0.35,
        forensic_share=0.15,
        fusion_boost=0.6,
        dominant_branch="consensus",
        supported=True,
        target_width=540,
    )
    assert strip.shape[1] == 540 and strip.shape[2] == 3

    fb = render_xray_maps(display, rgb_prob=rgb_p, yolo_prob=None, forensic_prob=None)
    assert fb.yolo_map is None and fb.forensic_map is None
    fb_strip = render_xray_strip(
        fb,
        rgb_share=1.0,
        yolo_share=0.0,
        forensic_share=0.0,
        fusion_boost=0.0,
        dominant_branch="rgb",
        supported=False,
        target_width=540,
    )
    assert fb_strip.shape[1] == 540


def test_predict_xray_and_live_api_endpoint(tmp_path: Path) -> None:
    import io
    import json

    import numpy as np
    from fastapi.testclient import TestClient
    from PIL import Image

    from yolo_patch_forge.config import ForgeSettings
    from yolo_patch_forge.defense.detectors.segnet_v3 import V3DetectorEngine
    from yolo_patch_forge.defense.v13_xray import fallback_xray_result, predict_xray
    from yolo_patch_forge.web.app import WebSettings, create_app
    from yolo_patch_forge.web.defense_live import LiveDefenseEngine
    from yolo_patch_forge.web.defense_live_render import LiveModels

    class _DummyPureRgb(torch.nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            out = torch.full((x.shape[0], 1, x.shape[2], x.shape[3]), -4.0, dtype=x.dtype)
            out[:, :, 20:50, 20:50] = 3.0
            return out

    cfg = V3InferenceConfig(checkpoints=(), scales=(1.0,), hflip=False)
    engine = V3DetectorEngine(cfg, "cpu", models=[_DummyPureRgb()])
    canvas = np.full((64, 64, 3), 120, dtype=np.uint8)
    xr = predict_xray(engine, canvas)
    with torch.inference_mode():
        _, _, std_score = engine(
            torch.from_numpy(canvas).permute(2, 0, 1).float().div(255.0).unsqueeze(0)
        )
    assert abs(xr.score - float(std_score.item())) < 1e-4
    assert xr.summary.supported is False
    assert xr.summary.dominant_branch == "rgb"

    clean_fb = fallback_xray_result(np.zeros((64, 64), dtype=np.float32), -3.5)
    assert clean_fb.summary.dominant_branch == "none" and clean_fb.summary.rgb_share == 0.0

    # Verify live FastAPI route accepts heatmap_style + xray query params
    runs, weights = tmp_path / "runs", tmp_path / "weights"
    defense = runs / "defense_v3"
    defense.mkdir(parents=True, exist_ok=True)
    weights.mkdir(parents=True, exist_ok=True)
    (defense / "a.pt").write_bytes(b"x")
    (weights / "yolo11n.pt").write_bytes(b"x")
    frozen = {
        "frozen_utc": "2026-12-16T10:53:13+00:00",
        "git_head": "deadbeef",
        "inference": {"checkpoints": ["runs/defense_v3/a.pt"], "weights": [1.0], "scales": [1.0]},
        "val": {"thr_at_1": 0.4, "thr_at_5": -2.0},
    }
    (defense / "frozen_operating_points.json").write_text(json.dumps(frozen))

    class _Idle:
        loaded = False

        def unload(self) -> bool:
            return False

    live = LiveDefenseEngine(
        runs,
        weights,
        device="cpu",
        loader=lambda _c, _w, _d: LiveModels(cascade=engine, fast=engine, yolo=None),
    )
    forge = ForgeSettings(runs_dir=runs, weights_dir=weights, coco_dir=tmp_path / "c", device="cpu")
    web = WebSettings(
        web_dist_dir=tmp_path / "d",
        tester_cache_dir=tmp_path / "t",
        patch_dataset_dir=tmp_path / "p",
    )
    buf = io.BytesIO()
    Image.new("RGB", (96, 64), (100, 120, 140)).save(buf, format="JPEG")
    with TestClient(create_app(web, forge, _Idle(), live)) as client:
        r_off = client.post(
            "/api/defense/live/frame?heatmap_style=contour&xray=false&run_yolo=false",
            content=buf.getvalue(),
            headers={"Content-Type": "image/jpeg"},
        )
        assert r_off.status_code == 200
        body_off = r_off.json()
        assert body_off["heatmap_style"] == "contour" and body_off["xray"] is None

        r_on = client.post(
            "/api/defense/live/frame?heatmap_style=spectral&xray=true&run_yolo=false",
            content=buf.getvalue(),
            headers={"Content-Type": "image/jpeg"},
        )
        assert r_on.status_code == 200
        body_on = r_on.json()
        assert body_on["heatmap_style"] == "spectral"
        assert body_on["xray"] is not None
        assert body_on["xray"]["composite_jpeg_b64"].startswith("data:image/jpeg;base64,")
        assert body_on["xray"]["rgb_jpeg_b64"].startswith("data:image/jpeg;base64,")


def test_visual_heat_decay_and_editorial_reticles_and_dashed_phase() -> None:
    import numpy as np

    from yolo_patch_forge.defense.v6_temporal import TrackedPatchBox
    from yolo_patch_forge.defense.v13_viz import VisualHeatDecay, render_heatmap

    decay = VisualHeatDecay(attack=0.75, release=0.25, floor=0.01)
    zeros = np.zeros((64, 64), dtype=np.float32)
    hot = np.zeros((64, 64), dtype=np.float32)
    hot[16:48, 16:48] = 0.90

    # Fast attack from cold start
    s0, p0 = decay.update(zeros)
    assert float(s0.max()) == 0.0 and p0 == 1.0
    s1, p1 = decay.update(hot)
    assert float(s1.max()) > 0.65 and p1 == 2.0

    # Liquid release cools smoothly over multiple frames without snapping to 0
    s2, _ = decay.update(zeros)
    s3, _ = decay.update(zeros)
    assert float(s1.max()) > float(s2.max()) > float(s3.max()) > 0.25
    decay.reset()
    assert decay.phase == 0.0

    # Dashed outer halo animates with phase, and all 3 tracker states render cleanly
    display = np.full((140, 200, 3), 120, dtype=np.uint8)
    prob = np.zeros((140, 200), dtype=np.float32)
    prob[35:105, 50:150] = 0.92
    a = render_heatmap(display, prob, style="ember", dilation_px=10, flagged=True, phase=0.0)
    b = render_heatmap(display, prob, style="ember", dilation_px=10, flagged=True, phase=4.0)
    assert not np.array_equal(a, b), "dashed safety halo should shift with animation phase"

    for state in ("tentative", "confirmed", "coasting"):
        box = TrackedPatchBox(
            track_id=2,
            x1=50.0,
            y1=35.0,
            x2=150.0,
            y2=105.0,
            vx=5.0,
            vy=-2.0,
            peak_prob=0.92,
            area_px=7000,
            state=state,
        )
        out = render_heatmap(
            display, prob, style="contour", dilation_px=10, flagged=True, tracked_boxes=[box]
        )
        assert out.shape == display.shape and out.dtype == np.uint8
