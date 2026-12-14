"""CPU-only tests for the photoreal trainer's stage selection and refine-only arms."""

from __future__ import annotations

import hashlib
import importlib.util
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch

from yolo_patch_forge.attacks.pyramid import (
    PatchParameterization,
    init_patch,
    patch_coarse_sizes,
)
from yolo_patch_forge.photoreal.batch_ops import PhotoBatch, forward_ensemble_step
from yolo_patch_forge.photoreal.config import PhotorealTrainConfig
from yolo_patch_forge.photoreal.frame_loss import CleanProbsCache
from yolo_patch_forge.photoreal.train_init import init_patch_provenance
from yolo_patch_forge.photoreal.train_schedule import combine_model_grads, keep_refined
from yolo_patch_forge.photoreal.train_transforms import (
    apply_distance_zoom,
    inverse_size_weights,
    maybe_distance_zoom,
)

CPU = torch.device("cpu")
BOXES = [(0.0, 0.0, 8.0, 8.0)]

_SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "photoreal_train.py"


def _train_script():
    spec = importlib.util.spec_from_file_location("photoreal_train", _SCRIPT)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)

    return module


def test_refined_stage_replaces_the_first_only_when_it_scores_better() -> None:
    assert keep_refined(False, 0.40, 0.39)
    assert not keep_refined(False, 0.40, 0.40)
    assert not keep_refined(False, 0.40, 0.55)


def test_keep_raw_refine_flag_always_keeps_the_refined_stage() -> None:
    assert keep_refined(True, 0.40, 0.55)
    assert keep_refined(True, 0.40, 0.41)


def test_keep_raw_refine_defaults_off() -> None:
    assert PhotorealTrainConfig(name="default").keep_raw_refine is False
    assert PhotorealTrainConfig(name="arm", keep_raw_refine=True).keep_raw_refine is True


def test_keep_raw_refine_flag_is_on_the_cli() -> None:
    parser = _train_script()._build_parser()

    assert parser.parse_args(["--out-dir", "x"]).keep_raw_refine is False
    assert parser.parse_args(["--out-dir", "x", "--keep-raw-refine"]).keep_raw_refine is True


def test_xcls_person_exempt_iou_flag_is_on_the_cli_and_unset_by_default() -> None:
    parser = _train_script()._build_parser()

    assert parser.parse_args(["--out-dir", "x"]).xcls_person_exempt_iou is None
    parsed = parser.parse_args(["--out-dir", "x", "--xcls-person-exempt-iou", "0.3"])
    assert parsed.xcls_person_exempt_iou == pytest.approx(0.3)


@pytest.mark.parametrize("steps", [0, 1])
def test_zero_pyramid_steps_with_a_refine_budget_is_valid(steps: int) -> None:
    cfg = PhotorealTrainConfig(steps=steps, raw_refine_steps=250)

    assert cfg.steps == steps


def test_init_patch_provenance_records_the_repo_relative_path_and_hash(tmp_path: Path) -> None:
    root = tmp_path / "repo"
    patch = root / "runs" / "photoreal" / "fni_hill" / "r12_new_s101" / "patch_raw.png"
    patch.parent.mkdir(parents=True)
    patch.write_bytes(b"init-patch-bytes")

    provenance = init_patch_provenance(patch, root)

    assert provenance == {
        "path": "runs/photoreal/fni_hill/r12_new_s101/patch_raw.png",
        "sha256": hashlib.sha256(b"init-patch-bytes").hexdigest(),
    }


def test_init_patch_provenance_keeps_an_outside_path_absolute(tmp_path: Path) -> None:
    root = tmp_path / "repo"
    root.mkdir()
    patch = tmp_path / "elsewhere" / "patch_raw.png"
    patch.parent.mkdir()
    patch.write_bytes(b"init-patch-bytes")

    provenance = init_patch_provenance(patch, root)

    assert provenance is not None
    assert provenance["path"] == patch.resolve().as_posix()


def test_init_patch_provenance_is_none_without_an_init_patch(tmp_path: Path) -> None:
    assert init_patch_provenance(None, tmp_path) is None


def test_init_patch_provenance_names_a_missing_init_patch(tmp_path: Path) -> None:
    missing = tmp_path / "absent.png"

    with pytest.raises(FileNotFoundError, match="absent.png is not a file"):
        init_patch_provenance(missing, tmp_path)


def test_combine_model_grads_gives_equal_direction_weight_to_unequal_gradients() -> None:
    big = torch.zeros(4)
    big[0] = 100.0
    small = torch.zeros(4)
    small[1] = 1.0

    combined = combine_model_grads([big, small], [0.5, 0.5])

    assert combined[0].item() == pytest.approx(combined[1].item())
    assert combined[0].item() == pytest.approx(0.5 * (100.0 + 1.0) / 2.0)
    assert combined.norm().item() == pytest.approx((100.0 + 1.0) / 2.0 * 2**0.5 / 2.0)


def test_combine_model_grads_rejects_a_weight_mismatch() -> None:
    with pytest.raises(ValueError, match="one weight per gradient"):
        combine_model_grads([torch.ones(2)], [0.5, 0.5])


def test_normalize_model_grads_defaults_off_and_is_on_the_cli() -> None:
    parser = _train_script()._build_parser()

    assert PhotorealTrainConfig(name="default").normalize_model_grads is False
    assert parser.parse_args(["--out-dir", "x"]).normalize_model_grads is False
    assert (
        parser.parse_args(["--out-dir", "x", "--normalize-model-grads"]).normalize_model_grads
        is True
    )


def test_distance_zoom_maps_frames_masks_clean_and_boxes_together() -> None:
    frames = torch.rand((1, 3, 32, 32), generator=torch.Generator().manual_seed(0))
    frames.requires_grad_(True)
    masks = torch.zeros((1, 1, 32, 32))
    masks[..., :16, :16] = 1.0
    clean = frames.detach().clone()
    boxes = [(4.0, 4.0, 12.0, 12.0)]

    out = apply_distance_zoom(
        frames, masks, clean, boxes, torch.tensor([0.5]), torch.tensor([8.0]), torch.tensor([4.0])
    )

    assert out.zoomed
    assert out.frames.shape == frames.shape
    assert out.masks.shape == masks.shape
    assert out.clean is not None and torch.allclose(out.frames, out.clean)
    assert out.target_boxes is not None
    assert out.target_boxes[0] == pytest.approx((10.0, 6.0, 14.0, 10.0))
    out.frames.sum().backward()
    assert frames.grad is not None
    assert torch.isfinite(frames.grad).all()
    assert frames.grad.abs().sum().item() > 0.0


def test_maybe_distance_zoom_is_a_no_op_when_disabled_or_deterministic() -> None:
    frames = torch.rand((2, 3, 32, 32))
    masks = torch.ones((2, 1, 32, 32))
    rng = torch.Generator().manual_seed(0)

    off = maybe_distance_zoom(frames, masks, None, None, min_scale=1.0, prob=1.0, rng=rng)
    deterministic = maybe_distance_zoom(
        frames, masks, None, None, min_scale=0.45, prob=1.0, rng=None
    )

    assert not off.zoomed and off.frames is frames
    assert not deterministic.zoomed and deterministic.frames is frames


def test_maybe_distance_zoom_samples_a_far_distance_scale_and_keeps_boxes_in_frame() -> None:
    frames = torch.rand((2, 3, 64, 64))
    masks = torch.ones((2, 1, 64, 64))
    boxes = [(10.0, 10.0, 40.0, 40.0), (20.0, 20.0, 50.0, 50.0)]

    out = maybe_distance_zoom(
        frames,
        masks,
        frames.clone(),
        boxes,
        min_scale=0.45,
        prob=1.0,
        rng=torch.Generator().manual_seed(3),
    )

    assert out.zoomed
    assert out.target_boxes is not None
    for (x1, y1, x2, y2), (ox1, oy1, ox2, oy2) in zip(out.target_boxes, boxes, strict=True):
        assert 0.0 <= x1 < x2 <= 64.0
        assert 0.0 <= y1 < y2 <= 64.0
        assert (x2 - x1) <= (ox2 - ox1)
        assert (y2 - y1) <= (oy2 - oy1)


def test_eight_pixel_pyramid_octave_reconstructs_init_and_backprops() -> None:
    initial = init_patch(128, "spectral_noise", 11, CPU)

    param = PatchParameterization(initial, "pyramid", coarse_sizes=patch_coarse_sizes(True))
    rendered = param.render()

    assert patch_coarse_sizes(False) is None
    assert param.level_sizes == (8, 16, 32, 64, 128)
    assert torch.allclose(rendered, initial, atol=1e-4)
    rendered.sum().backward()
    for level in param.levels:
        assert level.grad is not None
        assert torch.isfinite(level.grad).all()


def test_default_pyramid_ladder_is_unchanged_without_the_8px_flag() -> None:
    initial = init_patch(128, "spectral_noise", 5, CPU)

    param = PatchParameterization(initial, "pyramid")

    assert param.level_sizes == (16, 32, 64, 128)
    assert torch.allclose(param.render(), initial, atol=1e-4)


def test_speedup_and_breakthrough_knobs_default_off_and_parse_on_the_cli() -> None:
    cfg = PhotorealTrainConfig(name="default")
    parser = _train_script()._build_parser()
    parsed = parser.parse_args(
        [
            "--out-dir",
            "x",
            "--fni-logit-loss-weight",
            "0.5",
            "--attack-size-power",
            "1.5",
            "--distance-zoom-min",
            "0.45",
            "--distance-zoom-prob",
            "0.7",
            "--pyramid-include-8px",
            "--fpi-spatial-seed-bias",
            "0.2",
            "--param-style",
            "ms_pixel",
            "--adam-beta1",
            "0.5",
            "--grad-clip-norm",
            "10.0",
            "--focal-hard-power",
            "2.0",
            "--no-clean-cache",
            "--aux-models",
            "yolov8m.pt",
            "yolo11l.pt",
        ]
    )

    assert cfg.distance_zoom_min == 1.0
    assert cfg.pyramid_include_8px is False
    assert cfg.clean_cache_enabled is True
    assert cfg.channels_last is True
    assert cfg.clean_chunk == 16
    assert (parsed.fni_logit_loss_weight, parsed.attack_size_power) == (0.5, 1.5)
    assert (parsed.distance_zoom_min, parsed.distance_zoom_prob) == (0.45, 0.7)
    assert parsed.pyramid_include_8px is True
    assert parsed.fpi_spatial_seed_bias == pytest.approx(0.2)
    assert (cfg.param_style, cfg.adam_beta1, cfg.grad_clip_norm, cfg.focal_hard_power) == (
        "pyramid",
        0.9,
        2.5,
        0.0,
    )
    assert (parsed.param_style, parsed.adam_beta1, parsed.grad_clip_norm) == ("ms_pixel", 0.5, 10.0)
    assert parsed.focal_hard_power == 2.0
    assert parsed.clean_cache is False
    assert _train_script()._training_models(parsed)[-2:] == ("yolov8m.pt", "yolo11l.pt")


def test_aux_models_wiring_never_accepts_the_held_out_detector() -> None:
    parser = _train_script()._build_parser()
    parsed = parser.parse_args(["--out-dir", "x", "--aux-models", "yolo11m.pt"])
    models = _train_script()._training_models(parsed)

    with pytest.raises(ValueError, match="held out"):
        PhotorealTrainConfig(name="aux", models=models)


def test_inverse_size_weights_up_weight_smaller_sizes_to_a_batch_mean_of_one() -> None:
    sizes = torch.tensor([60.96, 101.6, 101.6])

    weight = inverse_size_weights(sizes, 1.0, reference=101.6)

    assert weight is not None
    assert float(weight.mean()) == pytest.approx(1.0)
    assert weight[0].item() > weight[1].item()
    assert weight[1].item() == pytest.approx(weight[2].item())
    assert inverse_size_weights(sizes, 0.0, reference=101.6) is None
    assert inverse_size_weights(None, 1.0) is None


class _FakeDetector:
    """Differentiable stand-in for `DifferentiableYOLO` with a fixed pre-NMS anchor grid."""

    def __init__(self, bias: float) -> None:
        self.bias = bias

    def forward_raw(self, images: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        batch = images.shape[0]
        pooled = images.mean(dim=(1, 2, 3)).view(batch, 1, 1)
        probs = (self.bias + pooled).expand(batch, 4, 80).contiguous()

        return torch.zeros((batch, 4, 4), device=images.device), probs


class _FakeEnsemble:
    def __init__(self) -> None:
        self.models = [_FakeDetector(0.30), _FakeDetector(0.40)]


def _fake_batch() -> PhotoBatch:
    frames = torch.rand((2, 3, 64, 64), generator=torch.Generator().manual_seed(4))
    masks = torch.zeros((2, 1, 64, 64))
    masks[..., 16:48, 16:48] = 1.0
    boxes = [(20.0, 20.0, 44.0, 44.0), (20.0, 20.0, 44.0, 44.0)]

    return PhotoBatch(
        frames,
        masks,
        boxes,
        clean=frames.clone(),
        board_side_cm=torch.tensor([40.0, 90.0]),
        image_ids=(101, 202),
        flips=(False, True),
    )


def _smoke_cfg(**updates: object) -> PhotorealTrainConfig:
    base = PhotorealTrainConfig(
        name="smoke",
        models=("yolo11n.pt", "yolov8n.pt"),
        core_models_count=2,
        aux_models_per_step=0,
        lambda_new=1.0,
        fni_logit_loss_weight=0.5,
        attack_size_power=1.0,
        board_side_cm_range=(30.0, 100.0),
        normalize_model_grads=True,
    )

    return base.model_copy(update=updates) if updates else base


def test_forward_ensemble_step_accumulates_a_finite_balanced_gradient() -> None:
    batch = _fake_batch()
    cache = CleanProbsCache(store_dtype=torch.float32)
    model_ema = np.full((2,), 0.3)

    grad, attack, peaks, image_peaks = forward_ensemble_step(
        _FakeEnsemble(), batch, _smoke_cfg(), False, 0, model_ema, cache
    )

    assert grad.shape == batch.frames.shape
    assert torch.isfinite(grad).all()
    assert grad.abs().sum().item() > 0.0
    assert attack > 0.0
    assert set(peaks) == {"yolo11n.pt", "yolov8n.pt"}
    assert image_peaks.shape == (2,)
    assert len(cache) == 4


def test_forward_ensemble_step_bypasses_the_cache_for_zoomed_frames() -> None:
    batch = replace(_fake_batch(), zoomed=True)
    cache = CleanProbsCache(store_dtype=torch.float32)

    grad, _, _, _ = forward_ensemble_step(
        _FakeEnsemble(), batch, _smoke_cfg(), False, 0, np.full((2,), 0.3), cache
    )

    assert torch.isfinite(grad).all()
    assert len(cache) == 0


def test_forward_ensemble_step_runs_with_the_cache_and_grad_normalisation_off() -> None:
    batch = _fake_batch()

    grad, _, _, _ = forward_ensemble_step(
        _FakeEnsemble(),
        batch,
        _smoke_cfg(normalize_model_grads=False, clean_cache_enabled=False),
        False,
        0,
        np.full((2,), 0.3),
        None,
    )

    assert torch.isfinite(grad).all()
    assert grad.abs().sum().item() > 0.0


def test_ms_pixel_ladder_reconstructs_the_init_and_carries_a_unit_gradient() -> None:
    initial = init_patch(128, "spectral_noise", 3, CPU)
    bright = torch.full((1, 3, 128, 128), 0.96)

    pixel, logit = (PatchParameterization(initial, style) for style in ("ms_pixel", "pyramid"))
    hot_pixel, hot_logit = (
        PatchParameterization(bright, style) for style in ("ms_pixel", "pyramid")
    )

    assert pixel.level_sizes == (16, 32, 64, 128)
    assert torch.allclose(pixel.render(), initial, atol=1e-5)
    assert torch.allclose(logit.render(), initial, atol=1e-4)
    assert torch.allclose(hot_pixel.render(), bright, atol=1e-5)
    for param in (hot_pixel, hot_logit):
        param.render().sum().backward()
    assert hot_pixel.levels[-1].grad.abs().mean() > 40.0 * hot_logit.levels[-1].grad.abs().mean()


def test_ms_pixel_projection_holds_the_render_in_range_and_keeps_the_gradient() -> None:
    param = PatchParameterization(torch.full((1, 3, 64, 64), 0.90), "ms_pixel")
    optimizer = torch.optim.SGD(param.parameters(), lr=10.0)

    for _ in range(3):
        optimizer.zero_grad()
        param.render().sum().backward()
        optimizer.step()
        param.clamp_if_raw()
        rendered = param.render()
        assert rendered.min().item() >= 0.02 - 1e-6
        assert rendered.max().item() <= 0.98 + 1e-6

    param.zero_grad()
    param.render().sum().backward()
    assert param.render().max().item() < 0.021
    assert param.levels[-1].grad.abs().mean().item() > 0.2


def _fake_composite(seen: list[object]):
    def fake(*args: object, **_kwargs: object) -> PhotoBatch:
        seen.append(args[4])

        return PhotoBatch(torch.zeros((1, 3, 8, 8)), torch.ones((1, 1, 8, 8)), BOXES)

    return fake


def test_validation_scores_the_midpoint_of_the_configured_size_range(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from yolo_patch_forge.config import PrinterConfig
    from yolo_patch_forge.photoreal import trainer

    cases = (
        (PhotorealTrainConfig(name="fni", board_side_cm_range=(25.4, 101.6)), "fni", 50.8),
        (
            PhotorealTrainConfig(name="fpi", objective="fpi", fpi_size_range_cm=(30.0, 100.0)),
            "fpi",
            3000.0**0.5,
        ),
        (PhotorealTrainConfig(name="fixed"), "fni", 101.6),
    )
    seen: list[object] = []
    monkeypatch.setattr(trainer, "composite_batch", _fake_composite(seen))
    for cfg, _, _ in cases:
        trainer._validation_score(
            trainer._TrainContext(
                cfg,
                [],
                [object()],
                [object()],
                _FakeEnsemble(),
                PrinterConfig(),
                torch.ones((1, 3, 1, 1)),
                np.random.default_rng(0),
                torch.Generator().manual_seed(0),
                CPU,
                False,
                0.0,
                [],
            ),
            torch.full((1, 3, 8, 8), 0.5),
        )

    for (_, objective, mid_cm), cfg_seen in zip(cases, seen, strict=True):
        key = f"{objective}_physical_side_cm"
        assert float(getattr(cfg_seen, key)) == pytest.approx(mid_cm)
        assert cfg_seen.deterministic is True
