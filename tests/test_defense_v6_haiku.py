"""CPU unit tests for Haiku architectures, BN freezing/recalibration/folding, and KD loss."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
from torch import nn

from yolo_patch_forge.defense.detectors.segnet_v3 import (
    PatchSegNetV3,
    load_v3_checkpoint,
    save_v3_checkpoint,
)
from yolo_patch_forge.defense.detectors.v6_haiku import (
    FusedHaikuGuard,
    ResNet18TinyFPN,
    fold_bn_eval,
    recalibrate_bn,
)
from yolo_patch_forge.defense.v6_haiku_train import haiku_kd_loss


@pytest.mark.parametrize("arch", ["resnet18_tinyfpn", "turbo_512"])
def test_haiku_arch_roundtrip_and_shapes(tmp_path: Path, arch: str):
    model = PatchSegNetV3(arch, pretrained_backbone=False, use_forensics=False).eval()
    x = torch.rand(2, 3, 128, 128)
    with torch.inference_mode():
        y = model(x)
    assert y.shape == (2, 1, 128, 128)
    assert torch.isfinite(y).all()

    ckpt = tmp_path / f"{arch}.pt"
    save_v3_checkpoint(ckpt, model)
    loaded = load_v3_checkpoint(ckpt, "cpu")
    assert isinstance(loaded, PatchSegNetV3) and loaded.arch == arch
    with torch.inference_mode():
        assert torch.allclose(y, loaded(x), atol=1e-6)


def test_resnet18_freezes_backbone_bn_stats_but_trains_affine_and_decoder_bn():
    net = ResNet18TinyFPN(pretrained=False, freeze_backbone_bn=True)
    net.train(True)

    bb_bns = [m for m in net.backbone.modules() if isinstance(m, nn.BatchNorm2d)]
    dec_bns = [m for m in net.smooth.modules() if isinstance(m, nn.BatchNorm2d)]
    assert len(bb_bns) > 0 and len(dec_bns) == 1
    assert all(not m.training for m in bb_bns)
    assert all(m.training for m in dec_bns)

    before_mean = bb_bns[0].running_mean.clone()
    before_dec = dec_bns[0].running_mean.clone()
    x = torch.randn(4, 3, 128, 128) * 3.0 + 2.0
    out = net(x)
    out.square().mean().backward()

    assert torch.equal(bb_bns[0].running_mean, before_mean)
    assert not torch.equal(dec_bns[0].running_mean, before_dec)
    assert bb_bns[0].weight.grad is not None and bb_bns[0].weight.grad.abs().sum() > 0


@pytest.mark.parametrize("arch", ["resnet18_tinyfpn", "turbo_512"])
def test_fold_bn_eval_parity_and_fp16_finiteness(arch: str):
    torch.manual_seed(7)
    model = PatchSegNetV3(arch, pretrained_backbone=False, use_forensics=False).eval()
    for mod in model.modules():
        if isinstance(mod, nn.BatchNorm2d):
            mod.running_mean.uniform_(-0.5, 0.5)
            mod.running_var.uniform_(0.2, 2.0)
            mod.weight.data.uniform_(0.5, 1.5)
            mod.bias.data.uniform_(-0.2, 0.2)

    folded = fold_bn_eval(model)
    assert not any(isinstance(m, nn.BatchNorm2d) for m in folded.modules())

    x = torch.rand(1, 3, 128, 128)
    with torch.inference_mode():
        diff = (model(x) - folded(x)).abs().max().item()
    assert diff < 1e-4

    folded_fp16 = fold_bn_eval(model).half()
    for probe in (
        torch.zeros(1, 3, 128, 128, dtype=torch.float16),
        torch.ones(1, 3, 128, 128, dtype=torch.float16),
        torch.full((1, 3, 128, 128), 114.0 / 255.0, dtype=torch.float16),
        x.half(),
    ):
        with torch.inference_mode():
            assert torch.isfinite(folded_fp16(probe)).all()


def test_recalibrate_bn_only_decoder_preserves_backbone_stats():
    model = PatchSegNetV3("resnet18_tinyfpn", pretrained_backbone=False, use_forensics=False).eval()
    bb_bn = next(m for m in model.net.backbone.modules() if isinstance(m, nn.BatchNorm2d))
    dec_bn = next(m for m in model.net.smooth.modules() if isinstance(m, nn.BatchNorm2d))
    bb_bn.running_mean.fill_(0.42)
    before_bb = bb_bn.running_mean.clone()

    loader = [(torch.randn(2, 3, 128, 128) * 2.0 + 1.0,) for _ in range(4)]
    n = recalibrate_bn(model, loader, "cpu", max_batches=3, only_decoder=True, input_size=128)
    assert n == 3
    assert torch.equal(bb_bn.running_mean, before_bb)
    assert dec_bn.num_batches_tracked.item() == 3


def test_haiku_kd_loss_patch_max_bg_mean_and_contradiction_masking():
    student = torch.zeros(1, 1, 32, 32, requires_grad=True)
    masks = torch.zeros(1, 1, 32, 32)
    masks[:, :, 8:16, 8:16] = 1.0

    # Contradictory teachers everywhere: negative inside patch, positive on background -> zero BCE
    t_bad = [torch.where(masks > 0.5, torch.full_like(masks, -3.0), torch.full_like(masks, 3.0))]
    loss_bad, comps_bad = haiku_kd_loss(student, t_bad, masks, kd_weight=0.5, score_l1_weight=0.0)
    assert comps_bad["kd_bce"] == pytest.approx(0.0, abs=1e-7)
    assert float(loss_bad) == pytest.approx(0.0, abs=1e-7)

    # Consistent teachers: teacher 1 strong (+4) inside patch, teacher 2 weak (+0.5) inside patch
    t1 = torch.where(masks > 0.5, torch.full_like(masks, 4.0), torch.full_like(masks, -4.0))
    t2 = torch.where(masks > 0.5, torch.full_like(masks, 0.5), torch.full_like(masks, -2.0))
    loss, comps = haiku_kd_loss(student, [t1, t2], masks, kd_weight=0.5, score_l1_weight=0.05)
    assert comps["kd_bce"] > 0 and comps["kd_l1"] > 0
    loss.backward()
    assert student.grad is not None and torch.isfinite(student.grad).all()
    # Inside patch gradient should push student logits UP (negative grad on student)
    assert student.grad[:, :, 10, 10].item() < 0
    # Background gradient should push student logits DOWN (positive grad on student)
    assert student.grad[:, :, 2, 2].item() > 0


def test_folded_resnet18_traces_to_torchscript_cleanly():
    model = PatchSegNetV3("resnet18_tinyfpn", pretrained_backbone=False, use_forensics=False).eval()
    folded = fold_bn_eval(model)
    guard = FusedHaikuGuard(folded).eval()
    x = torch.rand(1, 3, 128, 128)
    traced = torch.jit.trace(guard, x)
    with torch.inference_mode():
        ref = guard(x)
        got = traced(x)
    assert all(torch.allclose(a, b, atol=1e-5) for a, b in zip(ref, got, strict=True))
