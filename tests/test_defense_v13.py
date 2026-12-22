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
