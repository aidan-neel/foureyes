"""Unit tests for attack losses, patch initialization, PNG export, and presets."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
from PIL import Image

from yolo_patch_forge.attacks import (
    PRESET_NAMES,
    PRINTABLE_RGB_30,
    box_iou_1_to_n,
    build_preset_config,
    compute_fni_loss,
    compute_fpi_loss,
    compute_misclassify_loss,
    compute_nps_loss,
    compute_print_fidelity_loss,
    compute_tv_loss,
    init_patch,
    load_patch_tensor,
    save_patch_pngs,
)
from yolo_patch_forge.config import InitMode, PrinterConfig, SimBackend

TARGET_BOX = (100.0, 100.0, 300.0, 300.0)


def _detections() -> tuple[torch.Tensor, torch.Tensor]:
    boxes = torch.tensor(
        [
            [
                [100.0, 100.0, 300.0, 300.0],
                [120.0, 110.0, 310.0, 290.0],
                [180.0, 180.0, 220.0, 220.0],
                [400.0, 400.0, 500.0, 500.0],
            ]
        ]
    )
    logits = torch.zeros(1, 4, 3, requires_grad=True)

    return boxes, logits


def test_tv_loss_is_zero_for_flat_patch_and_positive_for_noise() -> None:
    flat = torch.full((1, 3, 16, 16), 0.5)
    noise = torch.rand(1, 3, 16, 16, generator=torch.Generator().manual_seed(0))

    assert compute_tv_loss(flat).item() == pytest.approx(0.0, abs=1e-6)
    assert compute_tv_loss(noise).item() > 0.1


def test_nps_loss_is_zero_on_printable_color_and_positive_off_gamut() -> None:
    printable = torch.tensor(PRINTABLE_RGB_30[7]).view(1, 3, 1, 1).expand(1, 3, 8, 8)
    neon = torch.tensor([0.0, 1.0, 0.0]).view(1, 3, 1, 1).expand(1, 3, 8, 8)

    assert len(PRINTABLE_RGB_30) == 30
    assert compute_nps_loss(printable).item() == pytest.approx(0.0, abs=1e-5)
    assert compute_nps_loss(neon).item() > 0.3


def test_print_fidelity_loss_penalizes_clipped_tones_and_extreme_chroma() -> None:
    safe = torch.full((1, 3, 8, 8), 0.5)
    crushed = torch.zeros(1, 3, 8, 8)
    saturated = torch.tensor([0.92, 0.05, 0.05]).view(1, 3, 1, 1).expand(1, 3, 8, 8)

    assert compute_print_fidelity_loss(safe).item() == 0.0
    assert compute_print_fidelity_loss(crushed).item() == pytest.approx(0.045)
    assert compute_print_fidelity_loss(saturated).item() > 0.0


def test_box_iou_matches_hand_computed_overlap() -> None:
    boxes = torch.tensor([[0.0, 0.0, 10.0, 10.0], [5.0, 0.0, 15.0, 10.0], [20.0, 20.0, 30.0, 30.0]])

    iou = box_iou_1_to_n((0.0, 0.0, 10.0, 10.0), boxes)

    assert iou.tolist() == pytest.approx([1.0, 1.0 / 3.0, 0.0])


def test_fni_gradient_step_lowers_target_probability_in_roi() -> None:
    boxes, logits = _detections()

    loss = compute_fni_loss(boxes, logits.sigmoid(), 0, [[TARGET_BOX]])
    loss.backward()

    assert logits.grad is not None
    assert (logits.grad[0, :3, 0] > 0).all()
    assert torch.count_nonzero(logits.grad[..., 1:]) == 0
    updated = (logits - logits.grad).detach().sigmoid()
    assert (updated[0, :3, 0] < 0.5).all()


@pytest.mark.parametrize("confidence", [0.05, 0.95])
def test_fni_gradient_stays_nonzero_across_confidence_range(confidence: float) -> None:
    boxes, _ = _detections()
    probs = torch.full((1, 4, 3), confidence, requires_grad=True)

    compute_fni_loss(boxes, probs, 0, [[TARGET_BOX]]).backward()

    assert probs.grad is not None
    assert probs.grad[0, :3, 0].sum().item() >= 0.85


def test_fni_without_target_boxes_scores_all_anchors() -> None:
    boxes, logits = _detections()

    compute_fni_loss(boxes, logits.sigmoid(), 0, [[]]).backward()

    assert logits.grad is not None
    assert (logits.grad[0, :, 0] > 0).all()


def test_fpi_gradient_step_raises_target_probability_inside_patch_only() -> None:
    boxes, logits = _detections()

    loss = compute_fpi_loss(boxes, logits.sigmoid(), 0, [TARGET_BOX])
    loss.backward()

    assert logits.grad is not None
    assert (logits.grad[0, :3, 0] < 0).all()
    assert logits.grad[0, 3, 0].item() == 0.0


def test_fpi_gradient_survives_near_zero_probability() -> None:
    boxes, _ = _detections()
    logits = torch.full((1, 4, 3), -16.0, requires_grad=True)

    compute_fpi_loss(boxes, logits.sigmoid(), 0, [TARGET_BOX]).backward()

    assert logits.grad is not None
    assert (logits.grad[0, :3, 0] < 0).all()


def test_fpi_falls_back_to_closest_anchors_and_improves_their_boxes() -> None:
    boxes = torch.tensor([[[0.0, 0.0, 40.0, 40.0]]], requires_grad=True)
    probs = torch.full((1, 1, 1), 0.5)

    compute_fpi_loss(boxes, probs, 0, [(30.0, 30.0, 90.0, 90.0)]).backward()

    assert boxes.grad is not None
    assert boxes.grad[0, 0, 2].item() < 0.0


def test_fpi_concentrates_gradient_on_the_best_aligned_anchor() -> None:
    boxes, _ = _detections()
    probs = torch.full((1, 4, 3), 0.5, requires_grad=True)

    compute_fpi_loss(boxes, probs, 0, [TARGET_BOX]).backward()

    assert probs.grad is not None
    peak, others = probs.grad[0, 0, 0].item(), probs.grad[0, 1:3, 0]
    assert (others < 0).all()
    assert peak < 3.0 * others.min().item()


def test_fni_decoy_raises_decoy_on_patch_while_suppressing_target() -> None:
    boxes, logits = _detections()
    patch_box = (150.0, 150.0, 250.0, 250.0)

    compute_fni_loss(
        boxes,
        logits.sigmoid(),
        0,
        [[TARGET_BOX]],
        decoy_class_id=1,
        decoy_weight=0.5,
        patch_boxes_per_img=[patch_box],
    ).backward()

    assert logits.grad is not None
    assert (logits.grad[0, :3, 0] > 0).all()
    assert (logits.grad[0, :3, 1] < 0).any()
    assert torch.count_nonzero(logits.grad[0, :, 2]) == 0


def test_fni_decoy_requires_patch_boxes_and_is_off_at_zero_weight() -> None:
    boxes, logits = _detections()
    probs = logits.sigmoid()

    plain = compute_fni_loss(boxes, probs, 0, [[TARGET_BOX]])
    zero_weight = compute_fni_loss(boxes, probs, 0, [[TARGET_BOX]], decoy_class_id=1)

    assert torch.equal(plain, zero_weight)
    with pytest.raises(ValueError, match="patch_boxes_per_img"):
        compute_fni_loss(boxes, probs, 0, [[TARGET_BOX]], decoy_class_id=1, decoy_weight=1.0)


def test_misclassify_loss_is_target_suppression_plus_weighted_decoy_induction() -> None:
    boxes, _ = _detections()
    probs = torch.rand(1, 4, 3, generator=torch.Generator().manual_seed(0))
    patch_box = (150.0, 150.0, 250.0, 250.0)

    loss = compute_misclassify_loss(boxes, probs, 0, 1, [[TARGET_BOX]], [patch_box], 0.05, 0.7)

    expected = compute_fni_loss(boxes, probs, 0, [[TARGET_BOX]]) + 0.7 * compute_fpi_loss(
        boxes, probs, 1, [patch_box], iou_weight=0.15
    )
    assert loss.item() == pytest.approx(expected.item())


@pytest.mark.parametrize("init_mode", ["uniform", "gray", "color_blocks", "spectral_noise"])
def test_init_patch_is_seeded_and_bounded(init_mode: InitMode) -> None:
    device = torch.device("cpu")

    first = init_patch(64, init_mode, 3, device)
    second = init_patch(64, init_mode, 3, device)

    assert first.shape == (1, 3, 64, 64)
    assert first.min().item() >= 0.05 - 1e-6
    assert first.max().item() <= 0.95 + 1e-6
    assert torch.equal(first, second)


def test_spectral_noise_is_smoother_than_uniform_noise() -> None:
    device = torch.device("cpu")

    spectral = compute_tv_loss(init_patch(128, "spectral_noise", 1, device))
    uniform = compute_tv_loss(init_patch(128, "uniform", 1, device))

    assert spectral.item() < 0.25 * uniform.item()


def test_save_patch_pngs_embeds_dpi_and_physical_pixel_size(tmp_path: Path) -> None:
    patch = init_patch(64, "spectral_noise", 5, torch.device("cpu"))
    printer = PrinterConfig(physical_width_cm=10.0, physical_height_cm=15.0, print_dpi=300)
    raw_path, print_path = tmp_path / "raw.png", tmp_path / "out" / "print.png"

    save_patch_pngs(patch, raw_path, print_path, printer)

    with Image.open(raw_path) as raw, Image.open(print_path) as printed:
        assert raw.size == (64, 64)
        assert printed.size == (1181, 1772)
        assert printed.info["dpi"] == pytest.approx((300.0, 300.0), abs=0.05)
    assert torch.allclose(load_patch_tensor(raw_path), patch, atol=1.0 / 255.0)
    assert load_patch_tensor(raw_path, resolution=32).shape == (1, 3, 32, 32)


def test_save_patch_pngs_lowers_dpi_to_keep_size_when_clamped(tmp_path: Path) -> None:
    patch = torch.full((1, 3, 64, 64), 0.5)
    printer = PrinterConfig(physical_width_cm=100.0, physical_height_cm=50.0, print_dpi=300)

    save_patch_pngs(patch, tmp_path / "raw.png", tmp_path / "print.png", printer)

    with Image.open(tmp_path / "print.png") as printed:
        assert printed.size == (4096, 2048)
        width_cm = printed.width / printed.info["dpi"][0] * 2.54
    assert width_cm == pytest.approx(100.0, rel=1e-3)


@pytest.mark.parametrize("backend", ["3d_world", "2d_eot"])
@pytest.mark.parametrize("preset_name", PRESET_NAMES)
def test_build_preset_config_is_valid_for_each_backend(
    preset_name: str, backend: SimBackend, tmp_path: Path
) -> None:
    cfg = build_preset_config(preset_name, backend=backend, output_root=tmp_path)
    printer = cfg.sim3d.printer

    assert cfg.backend == backend
    assert cfg.mode == preset_name.rsplit("_", 1)[1]
    assert cfg.target_class_name == preset_name.rsplit("_", 1)[0]
    assert cfg.output_dir == tmp_path / f"{preset_name}_{backend}"
    assert (cfg.param_style, cfg.curriculum, cfg.ema_decay) == ("pyramid", True, 0.985)
    assert cfg.models == ["yolo11n.pt"]
    longest_cm = max(printer.physical_width_cm, printer.physical_height_cm)
    assert longest_cm / 2.54 * printer.print_dpi <= 4096


def test_build_preset_config_applies_overrides_and_rejects_unknown_name() -> None:
    cfg = build_preset_config("car_fni", steps=12, models=["yolov8n.pt"], seed=7)

    assert (cfg.steps, cfg.models, cfg.seed) == (12, ["yolov8n.pt"], 7)
    assert cfg.target_class_id == 2
    assert cfg.sim3d.material.curvature_radius_m == 1.6
    with pytest.raises(ValueError, match="person_fni"):
        build_preset_config("dog_fni")
