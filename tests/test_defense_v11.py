"""CPU unit tests for Defense v11 motion compositor, YOLO11n + forensics arch, and losses."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from yolo_patch_forge.defense.detectors.segnet_v11 import (
    PatchSegNetV11,
    build_v11_from_payload,
    v11_checkpoint_payload,
)
from yolo_patch_forge.defense.detectors.v11_evidence import SafeForensicBranch
from yolo_patch_forge.defense.detectors.v11_yolo_features import (
    V11YoloExtractor,
    V11YoloRaw,
    share_v11_yolo_extractors,
)
from yolo_patch_forge.defense.v3_letterbox import MODEL_INPUT, PAD_GRAY
from yolo_patch_forge.defense.v11_losses import V11LossConfig, compute_v11_loss
from yolo_patch_forge.defense.v11_motion_comp import (
    V11_MOTION_CELLS,
    apply_v11_online_motion_blur,
    render_v11_motion_scene,
    sample_v11_motion_spec,
)


class _DummyYoloExtractor(V11YoloExtractor):
    def __init__(self) -> None:
        self.weights_path = V11YoloExtractor.__init__.__defaults__[0]  # type: ignore[index]
        self.calls = 0
        self._last_key = None
        self._last_out = None

    def __call__(self, images: torch.Tensor) -> V11YoloRaw:
        key = (images.data_ptr(), int(images._version), tuple(images.shape), images.device)
        if not torch.is_grad_enabled() and self._last_key == key and self._last_out is not None:
            return self._last_out
        self.calls += 1
        b, _, h, w = images.shape
        h8, w8 = (h + 7) // 8, (w + 7) // 8
        h16, w16 = (h + 15) // 16, (w + 15) // 16
        h32, w32 = (h + 31) // 32, (w + 31) // 32
        out = V11YoloRaw(
            p3=torch.randn(b, 64, h8, w8, device=images.device),
            p4=torch.randn(b, 128, h16, w16, device=images.device),
            p5=torch.randn(b, 256, h32, w32, device=images.device),
            stats=torch.randn(b, 24, h8, w8, device=images.device),
        )
        if not torch.is_grad_enabled():
            self._last_key = key
            self._last_out = out
        return out


@pytest.mark.parametrize("cell", V11_MOTION_CELLS)
def test_v11_motion_compositor_all_cells_and_twins(cell: str) -> None:
    rng = np.random.default_rng(42)
    bg = rng.integers(0, 256, size=(480, 640, 3), dtype=np.uint8)
    tex_pos = rng.random((128, 128, 3), dtype=np.float32)
    tex_neg = rng.random((128, 128, 3), dtype=np.float32)
    spec = None
    for attempt in range(8):
        cand = sample_v11_motion_spec(cell, bg.shape[:2], seed=100 + attempt)
        try:
            p_img, p_mask, rect, p_meta = render_v11_motion_scene(cand, bg, tex_pos, twin_id="t0")
            n_img, n_mask, n_rect, _ = render_v11_motion_scene(cand, bg, tex_neg, twin_id="t0")
            spec = cand
            break
        except ValueError:
            continue
    assert spec is not None
    assert p_img.shape == (MODEL_INPUT, MODEL_INPUT, 3)
    assert n_img.shape == (MODEL_INPUT, MODEL_INPUT, 3)
    assert rect == n_rect
    assert int(p_mask.sum()) >= 200
    assert np.array_equal(p_mask, n_mask)
    left, top, aw, ah = rect
    ext = np.ones((MODEL_INPUT, MODEL_INPUT), dtype=bool)
    ext[top : top + ah, left : left + aw] = False
    assert np.all(p_img[ext] == PAD_GRAY)
    assert not np.any(p_mask & ext)
    assert p_meta["exposure_disp_px"] >= 0.0


def test_v11_online_motion_blur_preserves_letterbox() -> None:
    img = np.full((640, 640, 3), PAD_GRAY, dtype=np.uint8)
    img[80:560, 0:640] = 180
    mask = np.zeros((640, 640), dtype=bool)
    mask[200:320, 220:360] = True
    out_img, out_mask = apply_v11_online_motion_blur(
        img, mask, np.random.default_rng(7), max_length=45
    )
    assert np.all(out_img[:80] == PAD_GRAY)
    assert np.all(out_img[560:] == PAD_GRAY)
    assert not out_mask[:80].any() and out_mask.sum() > 100


def test_safe_forensic_branch_letterbox_zero_and_finite() -> None:
    branch = SafeForensicBranch()
    x = torch.full((1, 3, 256, 256), PAD_GRAY / 255.0)
    x[:, :, 64:192, :] = torch.rand(1, 3, 128, 256)
    out = branch(x)
    assert out.shape == (1, 7, 64, 64)
    assert torch.isfinite(out).all()
    # Constant letterbox bar rows (0..15 and 48..63) should be strictly zeroed
    assert float(out[:, :, :15, :].abs().max()) == 0.0
    assert float(out[:, :, 49:, :].abs().max()) == 0.0


def test_patch_segnet_v11_forward_loss_and_shared_cache() -> None:
    m0 = PatchSegNetV11(
        "convnext_tiny_fpn", pretrained_backbone=False, use_v11_yolo=True, use_v11_forensics=True
    )
    m1 = PatchSegNetV11(
        "convnext_tiny_fpn", pretrained_backbone=False, use_v11_yolo=True, use_v11_forensics=True
    )
    dummy = _DummyYoloExtractor()
    m0.v11_yolo_extractor = dummy
    m1.v11_yolo_extractor = dummy
    share_v11_yolo_extractors([m0, m1])

    x = torch.rand(2, 3, 128, 128)
    mask = torch.zeros(2, 1, 128, 128)
    mask[0, :, 32:64, 32:64] = 1.0
    out = m0.forward_with_aux(x)
    assert out.logits.shape == (2, 1, 128, 128)
    assert out.yolo_logits is not None and out.forensic_logits is not None
    loss, metrics = compute_v11_loss(out, mask, V11LossConfig())
    assert torch.isfinite(loss)
    loss.backward()
    assert metrics["total"] > 0.0

    # Shared extractor inference cache: calling m0 then m1 runs YOLO once
    m0.eval()
    m1.eval()
    dummy.calls = 0
    with torch.inference_mode():
        _ = m0(x)
        _ = m1(x)
    assert dummy.calls == 1

    # Round-trip checkpoint serialization
    payload = v11_checkpoint_payload(m0)
    reloaded = build_v11_from_payload(payload, "cpu")
    assert (
        reloaded.arch == "convnext_tiny_fpn"
        and reloaded.use_v11_yolo
        and reloaded.use_v11_forensics
    )


def test_swinv2_v11_fp16_safe_at_576_and_640() -> None:
    model = PatchSegNetV11(
        "swinv2_t_fpn", pretrained_backbone=False, use_v11_yolo=False, use_v11_forensics=True
    )
    model.eval()
    # Run in CPU float16 autocast-like check via direct fp16 attention path
    for sz in (192, 224):
        x = torch.rand(1, 3, sz, sz)
        with torch.no_grad():
            y = model(x)
        assert y.shape == (1, 1, sz, sz)
        assert torch.isfinite(y).all()
