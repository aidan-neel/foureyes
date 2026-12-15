"""CPU-only tests for deterministic poster tilt, split locks, and stress degradations."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import pytest
import torch
from test_photoreal_paper_poster import SIZE, _fni_photo

from yolo_patch_forge.photoreal import stress_eval
from yolo_patch_forge.photoreal.config import CompositeConfig
from yolo_patch_forge.photoreal.paper_geometry import compute_handheld_poster_quad
from yolo_patch_forge.photoreal.stress_eval import (
    SEALED_STRESS_SPLITS,
    blur_defocus,
    blur_motion,
    discolor_cool_glare,
    discolor_fade,
    discolor_warm_dark,
    evaluate_stress,
    shadow_occlude,
    validate_split,
    zoom_045x,
    zoom_065x,
)

_DEFAULT_POSE = {
    "yaw": -1.6905440037528634,
    "pitch": -0.740884123988776,
    "roll": -1.1379399158440704,
}


def test_deterministic_tilt_25deg_scales_pose_strictly_beyond_default() -> None:
    photo = _fni_photo()
    cfg = CompositeConfig(deterministic=True, fni_mode="poster_handheld")
    _, default_meta = compute_handheld_poster_quad(photo, SIZE, SIZE, cfg=cfg)
    _, tilt_8 = compute_handheld_poster_quad(photo, SIZE, SIZE, cfg=cfg, tilt_deg=8.0)
    _, tilt_25 = compute_handheld_poster_quad(photo, SIZE, SIZE, cfg=cfg, tilt_deg=25.0)
    _, tilt_huge = compute_handheld_poster_quad(photo, SIZE, SIZE, cfg=cfg, tilt_deg=1000.0)

    for key, expected in _DEFAULT_POSE.items():
        assert default_meta[key] == expected
        assert tilt_8[key] == expected
        assert abs(tilt_25[key]) > abs(tilt_8[key])
    assert abs(tilt_huge["yaw"]) <= 35.0
    assert abs(tilt_huge["pitch"]) <= 25.0
    assert abs(tilt_huge["roll"]) <= 25.0


@pytest.mark.parametrize("split", sorted(SEALED_STRESS_SPLITS))
def test_sealed_and_burned_splits_are_rejected_before_loading_photos(split: str) -> None:
    missing = Path("/nonexistent")
    with pytest.raises(ValueError, match="sealed/burned"):
        validate_split(split)
    with pytest.raises(ValueError, match="sealed/burned"):
        evaluate_stress(
            missing / "missing.png",
            split,
            split_path=missing / "missing_splits.json",
            device="cpu",
        )


def test_sealed_set_covers_fni_and_fpi_burned_splits() -> None:
    assert {
        "fni_test",
        "fni_test_v4",
        "fni_test_v5",
        "fni_test_v1_burned",
        "fni_test_v2_burned",
        "fni_test_v4_burned",
        "fpi_test",
        "fpi_test_v1_burned",
        "fpi_test_v2_burned",
    } <= SEALED_STRESS_SPLITS
    assert not (SEALED_STRESS_SPLITS & stress_eval.ALLOWED_STRESS_SPLITS)
    assert stress_eval.validate_split("fni_val") == "fni_val"
    assert stress_eval.validate_split("fpi_val") == "fpi_val"
    for split in ("fni_val", "fni_hill_val", "fni_train", "fpi_val", "fpi_train"):
        assert validate_split(split) == split
    with pytest.raises(ValueError, match="not allowed"):
        validate_split("fpi_test_v3")
    assert "tilt_25deg" not in stress_eval.resolve_conditions("fpi", None)
    assert "cloth_v5" not in stress_eval.resolve_conditions("fpi", None)
    assert stress_eval.resolve_conditions("fni", ("zoom_0.45x", "clean")) == (
        "clean",
        "zoom_0.45x",
    )


def _synthetic_image() -> torch.Tensor:
    rng = torch.Generator().manual_seed(1234)
    image = torch.rand((1, 3, 64, 64), generator=rng)
    ramp = torch.linspace(0.05, 0.95, 64).view(1, 1, 64, 1)

    return (0.65 * image + 0.35 * ramp).clamp(0.0, 1.0)


_DEGRADATIONS = [
    ("blur_defocus", lambda image: blur_defocus(image)),
    ("blur_motion", lambda image: blur_motion(image)),
    ("discolor_warm_dark", lambda image: discolor_warm_dark(image)),
    ("discolor_cool_glare", lambda image: discolor_cool_glare(image)),
    ("discolor_fade", lambda image: discolor_fade(image)),
    ("shadow_occlude", lambda image: shadow_occlude(image)),
    ("zoom_065x", lambda image: zoom_065x(image)[0]),
    ("zoom_045x", lambda image: zoom_045x(image)[0]),
]


@pytest.mark.parametrize(("name", "helper"), _DEGRADATIONS, ids=[n for n, _ in _DEGRADATIONS])
def test_degradation_helper_preserves_shape_bounds_and_effect(
    name: str, helper: Callable[[torch.Tensor], torch.Tensor]
) -> None:
    image = _synthetic_image()
    first = helper(image)
    second = helper(image)

    assert first.shape == image.shape
    assert bool(torch.isfinite(first).all())
    assert float(first.min()) >= 0.0
    assert float(first.max()) <= 1.0
    assert torch.equal(first, second)
    assert float((first - image).abs().max()) > 1e-3


def test_zoom_helpers_map_boxes_to_the_centered_smaller_canvas() -> None:
    image = _synthetic_image()
    box = [(8.0, 8.0, 56.0, 56.0)]
    zoomed, boxes = zoom_065x(image, box)
    assert boxes is not None
    x1, y1, x2, y2 = boxes[0]
    shift = 0.5 * 63.0 * 0.35
    assert x1 == pytest.approx(8.0 * 0.65 + shift)
    assert y1 == pytest.approx(8.0 * 0.65 + shift)
    assert x2 == pytest.approx(56.0 * 0.65 + shift)
    assert y2 == pytest.approx(56.0 * 0.65 + shift)
    assert float(zoomed[:, :, :4, :].max()) > 0.0
