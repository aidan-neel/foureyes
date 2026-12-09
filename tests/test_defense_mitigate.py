"""Tests for mask filling, box suppression, and attack outcome rules."""

from __future__ import annotations

import numpy as np

from yolo_patch_forge.defense.mitigate import (
    GRAY,
    dilate,
    fill,
    hallucinated,
    object_found,
    suppress_inside,
)
from yolo_patch_forge.models.yolo_adapter import Detection


def _det(box: tuple[float, float, float, float], class_id: int = 0) -> Detection:
    x1, y1, x2, y2 = box

    return Detection(x1=x1, y1=y1, x2=x2, y2=y2, confidence=0.9, class_id=class_id, class_name="c")


def _mask() -> np.ndarray:
    mask = np.zeros((64, 64), dtype=bool)
    mask[16:32, 16:32] = True

    return mask


def test_gray_fill_changes_only_masked_pixels() -> None:
    image = np.random.default_rng(0).integers(0, 256, size=(64, 64, 3), dtype=np.uint8)
    filled = fill(image, _mask(), "gray")

    assert (filled[_mask()] == GRAY).all()
    assert np.array_equal(filled[~_mask()], image[~_mask()])


def test_telea_fill_leaves_unmasked_pixels_untouched() -> None:
    image = np.random.default_rng(1).integers(0, 256, size=(64, 64, 3), dtype=np.uint8)
    filled = fill(image, _mask(), "telea")

    assert np.array_equal(filled[~_mask()], image[~_mask()])
    assert not np.array_equal(filled[_mask()], image[_mask()])


def test_dilate_grows_the_mask_by_the_radius() -> None:
    grown = dilate(_mask(), 4)

    assert grown.sum() > _mask().sum()
    assert grown[12, 24] and not grown[10, 24]


def test_suppress_inside_drops_boxes_mostly_in_the_mask_and_keeps_others() -> None:
    inside, outside = _det((18, 18, 30, 30)), _det((40, 40, 60, 60))

    assert suppress_inside([inside, outside], _mask()) == [outside]


def test_object_found_needs_overlap_with_the_target_box() -> None:
    target = (10.0, 10.0, 50.0, 50.0)

    assert object_found([_det((12, 12, 48, 48))], 0, target)
    assert not object_found([_det((52, 52, 60, 60))], 0, target)
    assert not object_found([_det((12, 12, 48, 48), class_id=2)], 0, target)
    assert object_found([_det((52, 52, 60, 60))], 0, None)


def test_hallucination_counts_target_boxes_centred_on_the_grown_patch_box() -> None:
    patch = (20.0, 20.0, 40.0, 40.0)

    assert hallucinated([_det((15, 15, 45, 45), class_id=11)], 11, patch)
    assert hallucinated([_det((30, 30, 52, 52), class_id=11)], 11, patch)
    assert not hallucinated([_det((50, 50, 70, 70), class_id=11)], 11, patch)
    assert not hallucinated([_det((15, 15, 45, 45), class_id=0)], 11, patch)
