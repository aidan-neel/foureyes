"""CPU-only tests for differentiable multi-axis EoT degradations and wiring knobs."""

from __future__ import annotations

import importlib.util
import math
import sys
from pathlib import Path
from typing import cast

import numpy as np
import pytest
import torch

from yolo_patch_forge.config import PrinterConfig
from yolo_patch_forge.models.yolo_adapter import YOLOEnsemble
from yolo_patch_forge.photoreal.batch_ops import PhotoBatch, PreparedPhoto
from yolo_patch_forge.photoreal.config import (
    CompositeConfig,
    EotConfig,
    PhotorealTrainConfig,
)
from yolo_patch_forge.photoreal.drape_render import BakedDrape
from yolo_patch_forge.photoreal.eot_degradations import (
    apply_blur_eot,
    apply_discolor_eot,
    apply_mask_cutout_eot,
    apply_shadow_band_eot,
    apply_training_eot_layers,
)
from yolo_patch_forge.photoreal.train_transforms import apply_distance_zoom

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


def _sample_inputs(seed: int = 0) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    gen = torch.Generator().manual_seed(seed)
    frames = torch.rand((2, 3, 32, 32), generator=gen)
    masks = torch.zeros((2, 1, 32, 32))
    masks[:, :, 8:24, 8:24] = 1.0
    clean = torch.rand((2, 3, 32, 32), generator=torch.Generator().manual_seed(seed + 1))

    return frames, masks, clean


def test_zero_probability_is_an_exact_no_op_identity() -> None:
    frames, masks, clean = _sample_inputs()
    rng = torch.Generator().manual_seed(0)

    assert apply_blur_eot(frames, 0.0, 2.2, 11.0, rng=rng) is frames
    assert apply_discolor_eot(frames, 0.0, rng=rng) is frames
    assert apply_shadow_band_eot(frames, masks, 0.0, rng=rng) is frames
    cut_frames, cut_masks = apply_mask_cutout_eot(frames, masks, clean, 0.0, rng=rng)
    assert cut_frames is frames
    assert cut_masks is masks


def test_degradations_stay_bounded_and_modify_active_samples() -> None:
    frames, masks, clean = _sample_inputs(seed=3)
    rng = torch.Generator().manual_seed(7)

    blurred = apply_blur_eot(frames, 1.0, 2.2, 11.0, rng=rng)
    discolored = apply_discolor_eot(frames, 1.0, rng=rng)
    shadowed = apply_shadow_band_eot(frames, masks, 1.0, rng=rng)
    cut_frames, cut_masks = apply_mask_cutout_eot(frames, masks, clean, 1.0, rng=rng)

    for output in (blurred, discolored, shadowed, cut_frames):
        assert bool(torch.isfinite(output).all())
        assert float(output.detach().min()) >= 0.0
        assert float(output.detach().max()) <= 1.0
    assert not torch.allclose(blurred, frames)
    assert not torch.allclose(discolored, frames)
    assert not torch.allclose(shadowed, frames)
    assert not torch.allclose(cut_frames, frames)
    assert float(cut_masks.max()) <= float(masks.max())
    assert float(cut_masks.sum()) < float(masks.sum())


def test_blur_eot_passes_gradients_to_frames() -> None:
    frames, _, _ = _sample_inputs(seed=4)
    frames.requires_grad_(True)

    out = apply_blur_eot(frames, 1.0, 1.8, 6.0, rng=torch.Generator().manual_seed(1))
    out.square().mean().backward()

    assert frames.grad is not None
    assert bool(torch.isfinite(frames.grad).all())
    assert float(frames.grad.abs().sum()) > 0.0


def test_discolor_eot_passes_gradients_to_frames() -> None:
    frames, _, _ = _sample_inputs(seed=5)
    frames.requires_grad_(True)

    out = apply_discolor_eot(frames, 1.0, rng=torch.Generator().manual_seed(2))
    out.square().mean().backward()

    assert frames.grad is not None
    assert bool(torch.isfinite(frames.grad).all())
    assert float(frames.grad.abs().sum()) > 0.0


def test_shadow_band_eot_passes_gradients_to_frames() -> None:
    frames, masks, _ = _sample_inputs(seed=6)
    frames.requires_grad_(True)

    out = apply_shadow_band_eot(frames, masks, 1.0, rng=torch.Generator().manual_seed(3))
    out.square().mean().backward()

    assert frames.grad is not None
    assert bool(torch.isfinite(frames.grad).all())
    assert float(frames.grad.abs().sum()) > 0.0


def test_mask_cutout_eot_passes_gradients_and_masks_out_holes() -> None:
    frames, masks, clean = _sample_inputs(seed=7)
    frames.requires_grad_(True)

    out_frames, out_masks = apply_mask_cutout_eot(
        frames, masks, clean, 1.0, rng=torch.Generator().manual_seed(4)
    )
    (out_frames.square().mean() + 0.0 * out_masks.sum()).backward()

    assert frames.grad is not None
    assert bool(torch.isfinite(frames.grad).all())
    assert float(frames.grad.abs().sum()) > 0.0
    assert bool((out_masks <= masks + 1e-6).all())


def test_training_eot_layers_degrade_clean_and_report_dirty() -> None:
    frames, masks, clean = _sample_inputs(seed=8)
    frames.requires_grad_(True)
    cfg = EotConfig(
        blur_eot_prob=1.0,
        discolor_eot_prob=1.0,
        shadow_eot_prob=1.0,
        patch_cutout_prob=1.0,
    )

    out_frames, out_masks, out_clean, dirty = apply_training_eot_layers(
        frames, masks, clean, cfg, torch.Generator().manual_seed(5)
    )

    assert dirty is True
    assert out_clean is not None
    assert not torch.allclose(out_clean, clean)
    assert float(out_frames.detach().max()) <= 1.0
    assert float(out_clean.detach().min()) >= 0.0
    assert float(out_masks.max()) <= float(masks.max())
    out_frames.square().mean().backward()
    assert frames.grad is not None
    assert bool(torch.isfinite(frames.grad).all())
    assert float(frames.grad.abs().sum()) > 0.0


def test_antialiased_distance_zoom_keeps_gradients_and_changes_sampling() -> None:
    frames, masks, clean = _sample_inputs(seed=9)
    frames.requires_grad_(True)
    scales = torch.tensor([0.5, 0.5])
    offsets = torch.tensor([4.0, 4.0])

    plain = apply_distance_zoom(frames, masks, clean, None, scales, offsets, offsets)
    anti = apply_distance_zoom(frames, masks, clean, None, scales, offsets, offsets, antialias=True)

    assert anti.zoomed
    assert not torch.allclose(anti.frames, plain.frames)
    assert bool(torch.isfinite(anti.frames).all())
    anti.frames.square().mean().backward()
    assert frames.grad is not None
    assert bool(torch.isfinite(frames.grad).all())
    assert float(frames.grad.abs().sum()) > 0.0


def test_new_train_config_fields_default_off() -> None:
    cfg = PhotorealTrainConfig(name="default")

    assert cfg.distance_zoom_antialias is False
    assert cfg.blur_eot_prob == 0.0
    assert cfg.blur_eot_max_sigma == 2.2
    assert cfg.blur_eot_max_motion_len == 11.0
    assert cfg.discolor_eot_prob == 0.0
    assert cfg.shadow_eot_prob == 0.0
    assert cfg.patch_cutout_prob == 0.0
    assert cfg.fni_v5_mix_prob == 0.0
    assert cfg.val_multi_size is False
    assert cfg.composite.poster_tilt_deg == 8.0


def test_poster_tilt_bound_accepts_oblique_angles_up_to_35() -> None:
    cfg = CompositeConfig(poster_tilt_deg=35.0, poster_bow_cm=4.0)

    assert cfg.poster_tilt_deg == 35.0
    with pytest.raises(ValueError):
        CompositeConfig(poster_tilt_deg=35.1)


def test_validation_composites_expand_to_lo_mid_hi_when_enabled() -> None:
    from yolo_patch_forge.photoreal import trainer

    fni = PhotorealTrainConfig(name="multi", board_side_cm_range=(25.4, 101.6), val_multi_size=True)
    configs = trainer._validation_composites(fni)
    sides = [c.fni_physical_side_cm for c in configs]

    assert len(configs) == 3
    assert sides == pytest.approx([25.4, math.sqrt(25.4 * 101.6), 101.6])
    assert all(c.deterministic for c in configs)

    single = trainer._validation_composites(fni.model_copy(update={"val_multi_size": False}))
    assert len(single) == 1
    assert single[0].fni_physical_side_cm == pytest.approx(math.sqrt(25.4 * 101.6))

    fpi = PhotorealTrainConfig(
        name="multi_fpi",
        objective="fpi",
        fpi_size_range_cm=(30.0, 120.0),
        val_multi_size=True,
    )
    fpi_sides = [c.fpi_physical_side_cm for c in trainer._validation_composites(fpi)]
    assert fpi_sides == pytest.approx([30.0, math.sqrt(30.0 * 120.0), 120.0])


def test_validation_score_adds_a_deterministic_blur_pass_when_enabled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from yolo_patch_forge.photoreal import trainer

    class _FakeDetector:
        def __init__(self) -> None:
            self.calls = 0

        def forward_raw(self, images: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            self.calls += 1
            batch = images.shape[0]
            probs = torch.full((batch, 4, 80), 0.2, device=images.device)

            return torch.zeros((batch, 4, 4), device=images.device), probs

    class _FakeEnsemble:
        def __init__(self) -> None:
            self.model = _FakeDetector()
            self.models = [self.model]

    seen: list[CompositeConfig] = []

    def fake_composite(*args: object, **_kwargs: object) -> PhotoBatch:
        seen.append(cast(CompositeConfig, args[4]))
        frames = torch.zeros((1, 3, 64, 64))
        masks = torch.ones((1, 1, 64, 64))

        return PhotoBatch(frames, masks, [(0.0, 0.0, 64.0, 64.0)])

    monkeypatch.setattr(trainer, "composite_batch", fake_composite)
    cfg = PhotorealTrainConfig(
        name="multi_blur",
        models=("yolo11n.pt",),
        board_side_cm_range=(25.4, 101.6),
        val_multi_size=True,
        blur_eot_prob=0.3,
    )
    ensemble = _FakeEnsemble()
    ctx = trainer._TrainContext(
        cfg,
        [],
        [cast(PreparedPhoto, object())],
        [cast(BakedDrape, object())],
        cast(YOLOEnsemble, ensemble),
        PrinterConfig(),
        torch.ones((1, 3, 1, 1)),
        np.random.default_rng(0),
        torch.Generator().manual_seed(0),
        CPU,
        False,
        0.0,
        [],
    )

    score = trainer._validation_score(ctx, torch.full((1, 3, 64, 64), 0.5))

    assert math.isfinite(score)
    assert len(seen) == 3
    assert ensemble.model.calls == 6


def test_cli_exposes_multi_axis_eot_and_validation_flags() -> None:
    parser = _train_script()._build_parser()

    defaults = parser.parse_args(["--out-dir", "x"])
    assert defaults.distance_zoom_antialias is False
    assert defaults.blur_eot_prob == 0.0
    assert defaults.blur_eot_max_sigma == 2.2
    assert defaults.blur_eot_max_motion_len == 11.0
    assert defaults.discolor_eot_prob == 0.0
    assert defaults.shadow_eot_prob == 0.0
    assert defaults.patch_cutout_prob == 0.0
    assert defaults.fni_v5_mix_prob == 0.0
    assert defaults.val_multi_size is False

    parsed = parser.parse_args(
        [
            "--out-dir",
            "x",
            "--distance-zoom-antialias",
            "--blur-eot-prob",
            "0.4",
            "--blur-eot-max-sigma",
            "2.0",
            "--blur-eot-max-motion-len",
            "9.0",
            "--discolor-eot-prob",
            "0.3",
            "--shadow-eot-prob",
            "0.2",
            "--patch-cutout-prob",
            "0.15",
            "--fni-v5-mix-prob",
            "0.5",
            "--val-multi-size",
            "--poster-tilt-deg",
            "30.0",
            "--poster-bow-cm",
            "4.0",
        ]
    )

    assert parsed.distance_zoom_antialias is True
    assert parsed.blur_eot_prob == pytest.approx(0.4)
    assert parsed.blur_eot_max_sigma == pytest.approx(2.0)
    assert parsed.blur_eot_max_motion_len == pytest.approx(9.0)
    assert parsed.discolor_eot_prob == pytest.approx(0.3)
    assert parsed.shadow_eot_prob == pytest.approx(0.2)
    assert parsed.patch_cutout_prob == pytest.approx(0.15)
    assert parsed.fni_v5_mix_prob == pytest.approx(0.5)
    assert parsed.val_multi_size is True
    assert parsed.poster_tilt_deg == pytest.approx(30.0)
    assert parsed.poster_bow_cm == pytest.approx(4.0)
