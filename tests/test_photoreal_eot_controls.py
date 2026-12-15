"""CPU-only tests for EoT curriculum and clean-anchor controls."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest
import torch

from yolo_patch_forge.photoreal.config import EotConfig, PhotorealTrainConfig
from yolo_patch_forge.photoreal.eot_degradations import apply_training_eot_layers
from yolo_patch_forge.photoreal.train_schedule import curriculum_eot
from yolo_patch_forge.photoreal.train_transforms import maybe_distance_zoom

_SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "photoreal_train.py"


def _train_script():
    spec = importlib.util.spec_from_file_location("photoreal_train", _SCRIPT)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)

    return module


def _batch_inputs(batch: int = 4, seed: int = 0) -> tuple[torch.Tensor, ...]:
    gen = torch.Generator().manual_seed(seed)
    frames = torch.rand((batch, 3, 32, 32), generator=gen)
    masks = torch.zeros((batch, 1, 32, 32))
    masks[:, :, 8:24, 8:24] = 1.0
    clean = torch.rand((batch, 3, 32, 32), generator=torch.Generator().manual_seed(seed + 1))

    return frames, masks, clean


def test_curriculum_eot_ramps_probs_and_blur_sizes_and_is_identity_at_zero_frac() -> None:
    eot = EotConfig(
        blur_eot_prob=0.4,
        blur_eot_max_sigma=2.0,
        blur_eot_max_motion_len=10.0,
        discolor_eot_prob=0.3,
        shadow_eot_prob=0.2,
        patch_cutout_prob=0.1,
        clean_anchor_frac=0.25,
    )

    same, same_zoom = curriculum_eot(eot, 0.5, 25, 100, 0.0)
    assert same is eot
    assert same_zoom == pytest.approx(0.5)

    start, start_zoom = curriculum_eot(eot, 0.5, 0, 100, 0.5)
    assert start.blur_eot_prob == 0.0
    assert start.discolor_eot_prob == 0.0
    assert start.shadow_eot_prob == 0.0
    assert start.patch_cutout_prob == 0.0
    assert start.blur_eot_max_sigma == pytest.approx(2.0 * 0.3)
    assert start.blur_eot_max_motion_len == pytest.approx(10.0 * 0.3)
    assert start.clean_anchor_frac == pytest.approx(0.25)
    assert start_zoom == 0.0

    middle, middle_zoom = curriculum_eot(eot, 0.5, 25, 100, 0.5)
    assert middle.blur_eot_prob == pytest.approx(0.4 * 0.5)
    assert middle.discolor_eot_prob == pytest.approx(0.3 * 0.5)
    assert middle.shadow_eot_prob == pytest.approx(0.2 * 0.5)
    assert middle.patch_cutout_prob == pytest.approx(0.1 * 0.5)
    assert middle.blur_eot_max_sigma == pytest.approx(2.0 * (0.3 + 0.7 * 0.5))
    assert middle.blur_eot_max_motion_len == pytest.approx(10.0 * (0.3 + 0.7 * 0.5))
    assert middle_zoom == pytest.approx(0.5 * 0.5)

    end, end_zoom = curriculum_eot(eot, 0.5, 50, 100, 0.5)
    assert end == eot
    assert end_zoom == pytest.approx(0.5)
    beyond, beyond_zoom = curriculum_eot(eot, 0.5, 80, 100, 0.5)
    assert beyond == eot
    assert beyond_zoom == pytest.approx(0.5)


def test_train_config_defaults_new_eot_controls_off_and_maps_to_eot_config() -> None:
    cfg = PhotorealTrainConfig(name="defaults")
    assert cfg.eot_curriculum_frac == 0.0
    assert cfg.eot_clean_anchor_frac == 0.0
    assert EotConfig().clean_anchor_frac == 0.0

    configured = PhotorealTrainConfig(
        name="anchors",
        blur_eot_prob=0.5,
        eot_curriculum_frac=0.25,
        eot_clean_anchor_frac=0.5,
    )
    eot = EotConfig.from_train_config(configured)
    assert eot.blur_eot_prob == pytest.approx(0.5)
    assert eot.clean_anchor_frac == pytest.approx(0.5)


def test_clean_anchor_frac_keeps_leading_samples_and_gradients_intact() -> None:
    frames, masks, clean = _batch_inputs(batch=4, seed=8)
    frames.requires_grad_(True)
    cfg = EotConfig(
        blur_eot_prob=1.0,
        discolor_eot_prob=1.0,
        shadow_eot_prob=1.0,
        patch_cutout_prob=1.0,
        clean_anchor_frac=0.5,
    )

    out_frames, out_masks, out_clean, dirty = apply_training_eot_layers(
        frames, masks, clean, cfg, torch.Generator().manual_seed(5)
    )

    assert dirty is True
    assert out_clean is not None
    assert torch.equal(out_frames[:2].detach(), frames[:2].detach())
    assert torch.equal(out_masks[:2], masks[:2])
    assert torch.equal(out_clean[:2], clean[:2])
    assert not torch.allclose(out_frames[2:].detach(), frames[2:].detach())
    assert not torch.allclose(out_clean[2:], clean[2:])
    out_frames.square().mean().backward()
    assert frames.grad is not None
    assert bool(torch.isfinite(frames.grad).all())
    for index in range(4):
        assert float(frames.grad[index].abs().sum()) > 0.0


def test_maybe_distance_zoom_leaves_unzoomed_anchors_and_boxes_unchanged() -> None:
    frames, masks, clean = _batch_inputs(batch=4, seed=9)
    frames.requires_grad_(True)
    boxes = [(1.0 + i, 2.0, 10.0 + i, 12.0) for i in range(4)]
    out = maybe_distance_zoom(
        frames,
        masks,
        clean,
        boxes,
        min_scale=0.5,
        prob=1.0,
        rng=torch.Generator().manual_seed(11),
        unzoomed_count=2,
    )

    assert out.zoomed is True
    assert out.clean is not None
    assert out.target_boxes is not None
    assert torch.equal(out.frames[:2].detach(), frames[:2].detach())
    assert torch.equal(out.masks[:2], masks[:2])
    assert torch.equal(out.clean[:2], clean[:2])
    assert out.target_boxes[:2] == boxes[:2]
    assert not torch.allclose(out.frames[2:].detach(), frames[2:].detach())
    assert not torch.allclose(out.masks[2:], masks[2:])
    assert not torch.allclose(out.clean[2:], clean[2:])
    assert out.target_boxes[2:] != boxes[2:]
    out.frames.square().mean().backward()
    assert frames.grad is not None
    assert bool(torch.isfinite(frames.grad).all())
    for index in range(4):
        assert float(frames.grad[index].abs().sum()) > 0.0


def test_cli_parses_eot_curriculum_and_clean_anchor_flags() -> None:
    parser = _train_script()._build_parser()

    defaults = parser.parse_args(["--out-dir", "x"])
    assert defaults.eot_curriculum_frac == 0.0
    assert defaults.eot_clean_anchor_frac == 0.0

    parsed = parser.parse_args(
        [
            "--out-dir",
            "x",
            "--eot-curriculum-frac",
            "0.25",
            "--eot-clean-anchor-frac",
            "0.5",
        ]
    )
    assert parsed.eot_curriculum_frac == pytest.approx(0.25)
    assert parsed.eot_clean_anchor_frac == pytest.approx(0.5)
