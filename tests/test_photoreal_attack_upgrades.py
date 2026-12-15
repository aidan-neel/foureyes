"""CPU-only tests for pure-logit FNI, neck feature disruption, box/IoU loss, and curriculum."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import cast

import pytest
import torch
from torch import nn

from yolo_patch_forge.models.yolo_adapter import YOLOEnsemble
from yolo_patch_forge.photoreal.batch_ops import PhotoBatch, forward_ensemble_step
from yolo_patch_forge.photoreal.config import PhotorealTrainConfig
from yolo_patch_forge.photoreal.feature_disrupt import (
    CleanNeckCache,
    NeckFeatureCapture,
    compute_neck_feature_disruption_loss,
)
from yolo_patch_forge.photoreal.objectives import (
    _objective_terms,
    compute_box_iou_disruption_loss,
    compute_logit_margin_fni_loss,
)
from yolo_patch_forge.photoreal.train_schedule import curriculum_size_range

TARGET = 0
PERSON_BOX = (90.0, 90.0, 210.0, 310.0)
INSIDE_CENTER = (150.0, 200.0)
OUTSIDE_CENTER = (450.0, 500.0)
_SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "photoreal_train.py"


def _train_script():
    spec = importlib.util.spec_from_file_location("photoreal_train", _SCRIPT)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)

    return module


class _Detect(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.calls = 0

    def forward(self, features: list[torch.Tensor]) -> list[torch.Tensor]:
        self.calls += 1

        return features


class _TinyNet(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.model = nn.ModuleList([nn.Identity(), _Detect()])

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        batch = images.shape[0]
        pooled = images.mean(dim=(1, 2, 3)).view(batch, 1, 1, 1)
        p3 = pooled.expand(batch, 2, 8, 8)
        p4 = pooled.expand(batch, 2, 4, 4)
        p5 = pooled.expand(batch, 2, 2, 2)
        self.model[-1]([p3, p4, p5])

        return pooled


class _HookDetector:
    def __init__(self, bias: float = 0.3) -> None:
        self.bias = bias
        self.net = _TinyNet()

    def forward_raw(self, images: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        self.net(images)
        batch = images.shape[0]
        pooled = images.mean(dim=(1, 2, 3)).view(batch, 1, 1)
        probs = (self.bias + pooled).expand(batch, 4, 80).contiguous()
        boxes = torch.zeros((batch, 4, 4), device=images.device)

        return boxes, probs


class _FakeEnsemble:
    def __init__(self) -> None:
        self.models = [_HookDetector(0.30), _HookDetector(0.40)]


def test_neck_feature_capture_collects_hook_features_and_cleans_up() -> None:
    detector = _HookDetector()
    capture = NeckFeatureCapture(SimpleNamespace(models=[detector]))
    frames = torch.rand((2, 3, 32, 32), generator=torch.Generator().manual_seed(0))

    assert capture.hook_count == 1
    with capture.capture(0):
        detector.forward_raw(frames)
        feats = capture.take(0)

    assert feats is not None
    assert [tuple(feat.shape) for feat in feats] == [
        (2, 2, 8, 8),
        (2, 2, 4, 4),
        (2, 2, 2, 2),
    ]
    assert detector.net.model[-1].calls == 1
    assert capture.take(0) is None
    head = detector.net.model[-1]
    assert len(head._forward_pre_hooks) == 1
    capture.remove()
    assert capture.hook_count == 0
    assert len(head._forward_pre_hooks) == 0
    with capture.capture(0):
        detector.forward_raw(frames)
        assert capture.take(0) is None


def test_neck_feature_capture_handles_mock_detectors_without_a_net() -> None:
    capture = NeckFeatureCapture(SimpleNamespace(models=[object()]))

    assert capture.hook_count == 0
    with capture.capture(0):
        assert capture.take(0) is None
    capture.remove()


def _uniform_feats(batch: int, h: int, w: int, channel: int) -> tuple[torch.Tensor, ...]:
    scales = []
    for factor in (1, 2, 4):
        feats = torch.zeros((batch, 2, max(1, h // factor), max(1, w // factor)))
        feats[:, channel] = 1.0
        scales.append(feats)

    return tuple(scales)


def test_neck_feature_disruption_is_directional_and_backprops() -> None:
    clean = _uniform_feats(1, 16, 16, 0)
    identical = tuple(feat.clone() for feat in clean)
    orthogonal = _uniform_feats(1, 16, 16, 1)
    inverted = tuple(-feat for feat in clean)
    boxes = [(0.0, 0.0, 64.0, 64.0)]

    same = compute_neck_feature_disruption_loss(identical, clean, boxes, (64, 64))
    ortho = compute_neck_feature_disruption_loss(orthogonal, clean, boxes, (64, 64))
    opp = compute_neck_feature_disruption_loss(inverted, clean, boxes, (64, 64))

    assert same.item() > ortho.item() > opp.item()
    patched = tuple(feat.clone().requires_grad_(True) for feat in identical)
    loss = compute_neck_feature_disruption_loss(patched, clean, boxes, (64, 64))
    loss.backward()
    for feat in patched:
        assert feat.grad is not None
        assert torch.isfinite(feat.grad).all()
        assert feat.grad.abs().sum().item() > 0.0


def test_neck_feature_disruption_uses_sample_weights_and_falls_back_when_box_empty() -> None:
    clean0 = _uniform_feats(1, 8, 8, 0)
    clean1 = _uniform_feats(1, 8, 8, 0)
    patched0 = _uniform_feats(1, 8, 8, 1)
    patched1 = tuple(feat.clone() for feat in clean1)
    clean = tuple(torch.cat([a, b], dim=0) for a, b in zip(clean0, clean1, strict=True))
    patched = tuple(torch.cat([a, b], dim=0) for a, b in zip(patched0, patched1, strict=True))
    boxes = [(0.0, 0.0, 64.0, 64.0), (300.0, 300.0, 320.0, 320.0)]
    single0 = compute_neck_feature_disruption_loss(patched0, clean0, [boxes[0]], (64, 64))
    single1 = compute_neck_feature_disruption_loss(patched1, clean1, [boxes[0]], (64, 64))
    weight = torch.tensor([0.25, 0.75])

    unweighted = compute_neck_feature_disruption_loss(patched, clean, boxes, (64, 64))
    weighted = compute_neck_feature_disruption_loss(
        patched, clean, boxes, (64, 64), sample_weight=weight
    )

    assert unweighted.item() == pytest.approx((single0.item() + single1.item()) / 2, rel=1e-5)
    assert weighted.item() == pytest.approx(0.25 * single0.item() + 0.75 * single1.item(), rel=1e-5)


def test_box_iou_disruption_loss_backprops_directly_into_boxes() -> None:
    boxes = torch.tensor(
        [[[110.0, 100.0, 210.0, 300.0], [400.0, 400.0, 450.0, 450.0]]],
        requires_grad=True,
    )
    probs = torch.zeros((1, 2, 80))
    probs[0, 0, TARGET] = 0.90
    probs[0, 1, TARGET] = 0.05

    loss = compute_box_iou_disruption_loss(boxes, probs, [(100.0, 100.0, 200.0, 300.0)])

    assert loss.item() > 0.0
    loss.backward()
    assert boxes.grad is not None
    assert torch.isfinite(boxes.grad).all()
    assert boxes.grad[0, 0].abs().sum().item() > 0.0


def _box(center: tuple[float, float], half: float = 20.0) -> tuple[float, float, float, float]:
    cx, cy = center

    return (cx - half, cy - half, cx + half, cy + half)


def test_fni_pure_logit_uses_logit_margin_and_keeps_a_strong_gradient_at_high_confidence() -> None:
    probs = torch.zeros((1, 2, 80))
    probs[0, 0, TARGET] = 0.95
    probs.requires_grad_(True)
    boxes = torch.tensor([[_box(INSIDE_CENTER), _box(OUTSIDE_CENTER)]], dtype=torch.float32)
    target = [PERSON_BOX]
    cfg = PhotorealTrainConfig(name="pure", fni_pure_logit=True)
    expected, _ = compute_logit_margin_fni_loss(probs, boxes, target, TARGET)

    loss, _ = _objective_terms(probs, boxes, torch.zeros((1, 1, 8, 8)), target, cfg)
    loss.backward()

    assert PhotorealTrainConfig(name="default").fni_pure_logit is False
    assert loss.item() == pytest.approx(expected.item(), rel=1e-6)
    assert probs.grad is not None
    assert torch.isfinite(probs.grad).all()
    p_grad = probs.grad[0, 0, TARGET].item()
    hinge_p = torch.tensor(0.95, requires_grad=True)
    torch.nn.functional.relu(hinge_p - cfg.fni_vanish_hinge_thresh).backward()
    assert hinge_p.grad is not None
    assert p_grad > 8.0 * hinge_p.grad.item()


def test_curriculum_size_range_interpolates_monotonically_to_the_endpoints() -> None:
    size = (20.0, 100.0)

    assert curriculum_size_range(None, 0, 100, 0.5) is None
    assert curriculum_size_range(size, 0, 100, 0.0) == size
    assert curriculum_size_range(size, 0, 1, 0.5) == size
    assert curriculum_size_range(size, 0, 100, 0.5) == pytest.approx((70.0, 100.0))
    assert curriculum_size_range(size, 25, 100, 0.5) == pytest.approx((45.0, 100.0))
    assert curriculum_size_range(size, 50, 100, 0.5) == pytest.approx((20.0, 100.0))
    assert curriculum_size_range(size, 75, 100, 0.5) == pytest.approx((20.0, 100.0))
    lows: list[float] = []
    for step in range(60):
        current = curriculum_size_range(size, step, 100, 0.5)
        assert current is not None
        lows.append(current[0])
    assert all(later <= earlier for earlier, later in zip(lows, lows[1:], strict=False))
    assert all(20.0 <= low <= 70.0 for low in lows)


def test_attack_upgrade_cli_flags_parse_and_default_off() -> None:
    parser = _train_script()._build_parser()
    defaults = parser.parse_args(["--out-dir", "x"])

    assert defaults.fni_pure_logit is False
    assert defaults.fni_feat_disrupt_weight == 0.0
    assert defaults.fni_box_iou_weight == 0.0
    assert defaults.size_curriculum_frac == 0.0
    parsed = parser.parse_args(
        [
            "--out-dir",
            "x",
            "--fni-pure-logit",
            "--fni-feat-disrupt-weight",
            "0.8",
            "--fni-box-iou-weight",
            "0.4",
            "--size-curriculum-frac",
            "0.3",
        ]
    )
    assert parsed.fni_pure_logit is True
    assert parsed.fni_feat_disrupt_weight == pytest.approx(0.8)
    assert parsed.fni_box_iou_weight == pytest.approx(0.4)
    assert parsed.size_curriculum_frac == pytest.approx(0.3)
    defaults_cfg = PhotorealTrainConfig(name="default")
    assert defaults_cfg.fni_feat_disrupt_weight == 0.0
    assert defaults_cfg.fni_box_iou_weight == 0.0
    assert defaults_cfg.size_curriculum_frac == 0.0


def test_forward_ensemble_step_adds_neck_disruption_and_cleans_up_hooks() -> None:
    ensemble = _FakeEnsemble()
    capture = NeckFeatureCapture(ensemble)
    cache = CleanNeckCache(store_dtype=torch.float32)
    frames = torch.rand((2, 3, 64, 64), generator=torch.Generator().manual_seed(4))
    masks = torch.zeros((2, 1, 64, 64))
    masks[..., 16:48, 16:48] = 1.0
    boxes = [(20.0, 20.0, 44.0, 44.0), (20.0, 20.0, 44.0, 44.0)]
    batch = PhotoBatch(
        frames,
        masks,
        boxes,
        clean=frames.clone(),
        image_ids=(101, 202),
        flips=(False, True),
    )
    cfg = PhotorealTrainConfig(
        name="features",
        models=("yolo11n.pt", "yolov8n.pt"),
        core_models_count=2,
        aux_models_per_step=0,
        fni_feat_disrupt_weight=1.0,
        normalize_model_grads=False,
    )

    grad, attack, _, _ = forward_ensemble_step(
        cast(YOLOEnsemble, ensemble),
        batch,
        cfg,
        False,
        0,
        torch.zeros(2).numpy(),
        None,
        capture,
        cache,
    )
    capture.remove()

    assert torch.isfinite(grad).all()
    assert grad.abs().sum().item() > 0.0
    assert attack > 0.0
    assert len(cache) == 4
    for model in ensemble.models:
        assert len(model.net.model[-1]._forward_pre_hooks) == 0
