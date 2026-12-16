"""CPU checks for Defense v4 speed, DINOv2-S FPN, distillation and export."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest
import torch
from torch import Tensor, nn

from yolo_patch_forge.defense.detectors.segnet_v3 import (
    PatchSegNetV3,
    V3DetectorEngine,
    V3InferenceConfig,
    load_v3_checkpoint,
    pool_peaks,
    save_v3_checkpoint,
)
from yolo_patch_forge.defense.detectors.v3_roi_refine import RoiRefineConfig, refine_logits_roi
from yolo_patch_forge.defense.v3_train import distillation_loss


def _export_module():
    path = Path(__file__).resolve().parents[1] / "scripts" / "defense_v4_export.py"
    spec = importlib.util.spec_from_file_location("defense_v4_export", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    return module


@torch.inference_mode()
def test_dinov2_fpn_segmenter_shapes_checkpoint_and_backbone_partition(tmp_path: Path) -> None:
    model = PatchSegNetV3(
        "dinov2_s_fpn",
        pretrained_backbone=False,
        use_forensics=True,
        use_yolo_anomaly=False,
    ).eval()
    backbone = set(model.backbone_parameters())
    assert backbone
    assert backbone | set(model.decoder_parameters()) == set(model.parameters())

    outputs = {}
    for size in (224, 518, 640):
        images = torch.rand(1, 3, size, size)
        logits = model(images)
        assert logits.shape == (1, 1, size, size)
        assert logits.isfinite().all()
        outputs[size] = (images, logits)

    path = tmp_path / "dinov2.pt"
    save_v3_checkpoint(path, model)
    restored = load_v3_checkpoint(path, "cpu")
    assert isinstance(restored, PatchSegNetV3)
    assert restored.arch == "dinov2_s_fpn" and restored.use_forensics
    assert not restored.use_yolo_anomaly
    images, logits = outputs[224]
    torch.testing.assert_close(restored(images), logits)


class _ZoomSpyEngine:
    def __init__(self) -> None:
        self.device = torch.device("cpu")
        self.calls = 0

    def zoom_logits(
        self, crops: Tensor, model: nn.Module | None = None, *, skip_yolo: bool = False
    ) -> Tensor:
        self.calls += 1

        return torch.ones((len(crops), 1, 32, 32))


@torch.inference_mode()
def test_roi_refine_fast_paths_clean_and_large_patches_but_zooms_borderline() -> None:
    images = torch.rand(1, 3, 64, 64)
    cfg = RoiRefineConfig(crop_size=32, roi_input_size=32)

    clean_engine = _ZoomSpyEngine()
    clean = torch.full((1, 1, 64, 64), -10.0)
    out = refine_logits_roi(clean_engine, images, clean, cfg)
    assert clean_engine.calls == 0
    torch.testing.assert_close(out, clean)

    skip_engine = _ZoomSpyEngine()
    large = torch.full((1, 1, 64, 64), 5.0)
    assert float(pool_peaks(large, (12,))[0, 0]) >= 4.0
    skip_cfg = RoiRefineConfig(crop_size=32, roi_input_size=32, skip_above_logit=4.0)
    out = refine_logits_roi(skip_engine, images, large, skip_cfg)
    assert skip_engine.calls == 0
    torch.testing.assert_close(out, large)

    batch_engine = _ZoomSpyEngine()
    batch = torch.cat([large, torch.full_like(large, 0.5)])
    batch_images = torch.rand(2, 3, 64, 64)
    out = refine_logits_roi(batch_engine, batch_images, batch, skip_cfg)
    assert batch_engine.calls == 1
    torch.testing.assert_close(out[:1], batch[:1])
    assert not torch.allclose(out[1:], batch[1:])

    borderline_engine = _ZoomSpyEngine()
    borderline = torch.full((1, 1, 64, 64), 0.5)
    out = refine_logits_roi(borderline_engine, images, borderline, skip_cfg)
    assert borderline_engine.calls == 1
    assert out.shape == borderline.shape and not torch.equal(out, borderline)

    borderline_cfg = RoiRefineConfig(crop_size=32, roi_input_size=32)
    borderline_engine = _ZoomSpyEngine()
    out = refine_logits_roi(borderline_engine, images, borderline, borderline_cfg)
    assert borderline_engine.calls == 1
    assert not torch.equal(out, borderline)


class _ShapeRecorder(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.shapes: list[tuple[int, ...]] = []

    def forward(self, images: Tensor) -> Tensor:
        self.shapes.append(tuple(images.shape))

        return images[:, :1] * 2.0


@torch.inference_mode()
def test_inference_input_size_preserves_original_output_shape() -> None:
    model = _ShapeRecorder()
    engine = V3DetectorEngine(V3InferenceConfig(input_size=512), "cpu", models=[model])
    images = torch.rand(1, 3, 48, 80)
    probs, logits, scores = engine(images)

    assert model.shapes == [(1, 3, 512, 512)]
    assert logits.shape == (1, 1, 48, 80)
    assert probs.shape == (1, 1, 48, 80)
    assert scores.shape == (1,)
    torch.testing.assert_close(probs, logits.sigmoid())


class _Teacher(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.conv = nn.Conv2d(3, 1, 3, padding=1)

    def forward(self, images: Tensor) -> Tensor:
        return self.conv(images)


def test_soft_logit_distillation_loss_gives_finite_positive_gradient() -> None:
    torch.manual_seed(0)
    teacher = _Teacher().eval().requires_grad_(False)
    images = torch.rand(2, 3, 32, 32)
    student_logits = torch.randn(2, 1, 32, 32, requires_grad=True)
    loss = distillation_loss(student_logits, [teacher], images, weight=0.5, temp=2.0)
    assert torch.isfinite(loss).all() and loss.item() > 0
    loss.backward()
    assert student_logits.grad is not None
    assert student_logits.grad.isfinite().all()
    assert student_logits.grad.abs().sum().item() > 0
    assert teacher.conv.weight.grad is None

    zero = distillation_loss(student_logits, [teacher], images, weight=0.0, temp=2.0)
    assert zero.item() == 0.0


@torch.inference_mode()
def test_fused_guard_matches_eager_and_traces_to_torchscript(tmp_path: Path) -> None:
    fused_cls = _export_module().FusedPatchGuardModule
    model = PatchSegNetV3(
        "lraspp_mnv3",
        pretrained_backbone=False,
        use_forensics=False,
        use_yolo_anomaly=False,
    ).eval()
    fused = fused_cls(model).eval()
    images = torch.rand(1, 3, 64, 64)
    logits = model(images)
    expected_probs = logits.sigmoid()
    expected_score = pool_peaks(logits, (12,))[:, 0]
    probs, score = fused(images)
    torch.testing.assert_close(probs, expected_probs, atol=1e-5, rtol=0)
    torch.testing.assert_close(score, expected_score, atol=1e-5, rtol=0)

    traced = torch.jit.trace(fused, images)
    path = tmp_path / "fused.pt"
    traced.save(str(path))
    loaded = torch.jit.load(str(path), map_location="cpu")
    loaded_probs, loaded_score = loaded(images)
    torch.testing.assert_close(loaded_probs, expected_probs, atol=1e-5, rtol=0)
    torch.testing.assert_close(loaded_score, expected_score, atol=1e-5, rtol=0)

    with pytest.raises(ValueError, match="use_yolo_anomaly"):
        model.use_yolo_anomaly = True
        fused_cls(model)
