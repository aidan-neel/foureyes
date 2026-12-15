"""CPU-only tests for the photoreal adversarial optimization upgrades."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn

from yolo_patch_forge.attacks.pyramid import PatchParameterization, init_patch, patch_coarse_sizes
from yolo_patch_forge.photoreal.batch_ops import PhotoBatch, resize_batch_for_yolo
from yolo_patch_forge.photoreal.config import PhotorealTrainConfig
from yolo_patch_forge.photoreal.objectives import (
    _objective_terms,
    compute_logit_margin_fni_loss,
    compute_pre_nms_vanishing_fni_loss,
)
from yolo_patch_forge.photoreal.surrogate_shake import SurrogateShakeHooks
from yolo_patch_forge.photoreal.train_schedule import (
    annealed_feat_disrupt_weight,
    combine_model_grads,
)

TARGET = 0
PERSON_BOX = (90.0, 90.0, 210.0, 310.0)
INSIDE_CENTER = (150.0, 200.0)
OUTSIDE_CENTER = (450.0, 500.0)
CPU = torch.device("cpu")
_SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "photoreal_train.py"


def _train_script():
    spec = importlib.util.spec_from_file_location("photoreal_train", _SCRIPT)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)

    return module


def test_pcgrad_removes_opposing_conflict_and_preserves_aligned_gradients() -> None:
    first = torch.tensor([1.0, 0.0])
    opposite = combine_model_grads([first, -first], [0.5, 0.5], pcgrad=True)
    assert torch.allclose(opposite, torch.zeros_like(opposite), atol=1e-6)

    aligned = torch.tensor([2.0, 0.0])
    plain = combine_model_grads([first, aligned], [0.5, 0.5])
    projected = combine_model_grads([first, aligned], [0.5, 0.5], pcgrad=True)
    assert torch.allclose(projected, plain, atol=1e-6)

    conflict = torch.tensor([-0.5, 1.0])
    unit_a, unit_b = first / first.norm(), conflict / conflict.norm()
    plain_conflict = combine_model_grads([first, conflict], [0.5, 0.5])
    pc_conflict = combine_model_grads(
        [first, conflict],
        [0.5, 0.5],
        pcgrad=True,
        rng=np.random.default_rng(0),
    )
    assert torch.dot(pc_conflict, unit_a) > torch.dot(plain_conflict, unit_a)
    assert torch.dot(pc_conflict, unit_b) > torch.dot(plain_conflict, unit_b)


class _DetectHead(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.last_feats: list[torch.Tensor] | None = None

    def forward(self, feats: list[torch.Tensor]) -> list[torch.Tensor]:
        self.last_feats = feats

        return feats


class _DetectorNet(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.model = nn.ModuleList([nn.Identity(), _DetectHead()])


class _Detector:
    def __init__(self) -> None:
        self.net = _DetectorNet()


def _head(detector: _Detector) -> _DetectHead:
    head = detector.net.model[-1]
    assert isinstance(head, _DetectHead)

    return head


def test_surrogate_shake_hooks_perturb_when_enabled_and_are_exact_no_op_when_disabled() -> None:
    detector = _Detector()
    ensemble = SimpleNamespace(models=[detector])
    feat = torch.ones((2, 3, 4, 4))
    head = _head(detector)
    shake = SurrogateShakeHooks(ensemble, 0.25)

    assert shake.hook_count == 1
    head([feat])
    assert head.last_feats is not None
    assert torch.equal(head.last_feats[0], feat)

    shake.enable(0)
    head([feat])
    assert head.last_feats is not None
    shaken = head.last_feats[0]
    assert not torch.allclose(shaken, feat)
    assert torch.isfinite(shaken).all()
    assert float(shaken.min()) >= 0.75 - 1e-6
    assert float(shaken.max()) <= 1.25 + 1e-6

    shake.disable()
    head([feat])
    assert head.last_feats is not None
    assert torch.equal(head.last_feats[0], feat)

    shake.remove()
    assert shake.hook_count == 0
    assert len(head._forward_pre_hooks) == 0


def _box(center: tuple[float, float], half: float = 20.0) -> tuple[float, float, float, float]:
    cx, cy = center

    return (cx - half, cy - half, cx + half, cy + half)


def _hybrid_parts(
    probs: torch.Tensor,
    boxes: torch.Tensor,
    target: list[tuple[float, float, float, float]],
    cfg: PhotorealTrainConfig,
) -> tuple[torch.Tensor, torch.Tensor]:
    vanish, _ = compute_pre_nms_vanishing_fni_loss(
        probs,
        boxes,
        target,
        TARGET,
        iou_thresh=cfg.fni_pre_nms_iou_thresh,
        hinge_thresh=cfg.fni_vanish_hinge_thresh,
        topk=cfg.fni_vanish_topk,
    )
    logit, _ = compute_logit_margin_fni_loss(
        probs,
        boxes,
        target,
        TARGET,
        iou_thresh=cfg.fni_pre_nms_iou_thresh,
        hinge_thresh=cfg.fni_vanish_hinge_thresh,
        topk=cfg.fni_vanish_topk,
    )

    return vanish, logit


@pytest.mark.parametrize("prob_value", [0.95, 0.35])
def test_fni_hybrid_loss_combines_quadratic_and_logit_terms_with_finite_gradients(
    prob_value: float,
) -> None:
    probs = torch.zeros((1, 2, 80))
    probs[0, 0, TARGET] = prob_value
    probs[0, 1, TARGET] = prob_value
    probs.requires_grad_(True)
    boxes = torch.tensor([[_box(INSIDE_CENTER), _box(OUTSIDE_CENTER)]], dtype=torch.float32)
    target = [PERSON_BOX]
    cfg = PhotorealTrainConfig(name="hybrid", fni_hybrid_loss=True)
    vanish, logit = _hybrid_parts(probs, boxes, target, cfg)
    expected = vanish + 0.45 * logit

    loss, _ = _objective_terms(probs, boxes, torch.zeros((1, 1, 8, 8)), target, cfg)
    loss.backward()

    assert PhotorealTrainConfig(name="default").fni_hybrid_loss is False
    assert loss.item() == pytest.approx(expected.item(), rel=1e-5)
    assert probs.grad is not None
    assert torch.isfinite(probs.grad).all()
    assert probs.grad.abs().sum().item() > 0.0


def test_fni_hybrid_loss_honours_an_explicit_logit_weight() -> None:
    probs = torch.zeros((1, 2, 80))
    probs[0, 0, TARGET] = 0.6
    boxes = torch.tensor([[_box(INSIDE_CENTER), _box(OUTSIDE_CENTER)]], dtype=torch.float32)
    target = [PERSON_BOX]
    cfg = PhotorealTrainConfig(
        name="hybrid_weight", fni_hybrid_loss=True, fni_logit_loss_weight=1.25
    )
    vanish, logit = _hybrid_parts(probs, boxes, target, cfg)

    loss, _ = _objective_terms(probs, boxes, torch.zeros((1, 1, 8, 8)), target, cfg)

    assert loss.item() == pytest.approx((vanish + 1.25 * logit).item(), rel=1e-5)


def test_feat_disrupt_anneal_cosine_endpoints_and_raw_refine_hold() -> None:
    assert annealed_feat_disrupt_weight(0.8, 0, 100, anneal=False) == pytest.approx(0.8)
    assert annealed_feat_disrupt_weight(0.8, 0, 100, anneal=True) == pytest.approx(0.8)
    assert annealed_feat_disrupt_weight(0.8, 99, 100, anneal=True) == pytest.approx(0.2)
    assert annealed_feat_disrupt_weight(0.8, 0, 100, anneal=True, raw_refine=True) == pytest.approx(
        0.2
    )


def test_four_pixel_pyramid_octave_includes_four_and_eight_and_reconstructs_init() -> None:
    sizes = patch_coarse_sizes(False, True)
    assert sizes == (4, 8, 16, 32, 64, 128)
    assert patch_coarse_sizes(False) is None
    assert patch_coarse_sizes(True) == (8, 16, 32, 64, 128)

    initial = init_patch(128, "spectral_noise", 7, CPU)
    param = PatchParameterization(initial, "pyramid", coarse_sizes=sizes)
    rendered = param.render()

    assert 4 in param.level_sizes
    assert 8 in param.level_sizes
    assert param.level_sizes == (4, 8, 16, 32, 64, 128)
    assert torch.allclose(rendered, initial, atol=1e-4)


def test_resize_batch_for_yolo_resizes_tensors_scales_boxes_and_keeps_gradients() -> None:
    frames = torch.rand((2, 3, 64, 64), generator=torch.Generator().manual_seed(0))
    frames.requires_grad_(True)
    masks = torch.zeros((2, 1, 64, 64))
    masks[..., 16:48, 16:48] = 1.0
    clean = torch.rand((2, 3, 64, 64), generator=torch.Generator().manual_seed(1))
    boxes = [(8.0, 16.0, 32.0, 48.0), (4.0, 8.0, 20.0, 28.0)]
    side = torch.tensor([50.0, 60.0])
    batch = PhotoBatch(
        frames,
        masks,
        boxes,
        clean=clean,
        board_side_cm=side,
        image_ids=(11, 22),
        flips=(False, True),
        zoomed=False,
        clean_dirty=False,
    )

    out = resize_batch_for_yolo(batch, 32)

    assert out.frames.shape == (2, 3, 32, 32)
    assert out.masks.shape == (2, 1, 32, 32)
    assert out.clean is not None and out.clean.shape == (2, 3, 32, 32)
    assert out.target_boxes is not None
    assert out.target_boxes[0] == pytest.approx((4.0, 8.0, 16.0, 24.0))
    assert out.target_boxes[1] == pytest.approx((2.0, 4.0, 10.0, 14.0))
    assert out.clean_dirty is True
    assert out.image_ids == (11, 22)
    assert out.flips == (False, True)
    assert out.board_side_cm is side
    out.frames.sum().backward()
    assert frames.grad is not None
    assert torch.isfinite(frames.grad).all()
    assert frames.grad.abs().sum().item() > 0.0

    assert resize_batch_for_yolo(out, 32) is out


def test_goal_upgrade_config_defaults_validation_and_cli_parsing() -> None:
    cfg = PhotorealTrainConfig(name="default")
    assert cfg.pcgrad is False
    assert cfg.surrogate_shake_std == 0.0
    assert cfg.patch_noise_std == 0.0
    assert cfg.fni_hybrid_loss is False
    assert cfg.feat_disrupt_anneal is False
    assert cfg.pyramid_include_4px is False
    assert cfg.multi_res_sizes is None
    assert PhotorealTrainConfig(name="multi", multi_res_sizes=(512, 640, 768)).multi_res_sizes == (
        512,
        640,
        768,
    )
    for bad in ((300,), (512, 500), (1152,), ()):
        with pytest.raises(ValueError):
            PhotorealTrainConfig(name="bad", multi_res_sizes=bad)

    parser = _train_script()._build_parser()
    defaults = parser.parse_args(["--out-dir", "x"])
    assert defaults.pcgrad is False
    assert defaults.surrogate_shake_std == 0.0
    assert defaults.patch_noise_std == 0.0
    assert defaults.fni_hybrid_loss is False
    assert defaults.feat_disrupt_anneal is False
    assert defaults.pyramid_include_4px is False
    assert defaults.multi_res_sizes is None
    parsed = parser.parse_args(
        [
            "--out-dir",
            "x",
            "--pcgrad",
            "--surrogate-shake-std",
            "0.15",
            "--patch-noise-std",
            "0.05",
            "--fni-hybrid-loss",
            "--feat-disrupt-anneal",
            "--pyramid-include-4px",
            "--multi-res-sizes",
            "512,640,768",
        ]
    )
    assert parsed.pcgrad is True
    assert parsed.surrogate_shake_std == pytest.approx(0.15)
    assert parsed.patch_noise_std == pytest.approx(0.05)
    assert parsed.fni_hybrid_loss is True
    assert parsed.feat_disrupt_anneal is True
    assert parsed.pyramid_include_4px is True
    assert parsed.multi_res_sizes == (512, 640, 768)
