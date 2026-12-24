"""The bleed field and its grain must be independent of the adversarial core."""

import cv2
import numpy as np
import pytest

from yolo_patch_forge.defense.mitigate import GRAY, dilate, fill
from yolo_patch_forge.web.defense_live_render import mitigate


@pytest.mark.parametrize("margin", [0, 2, 4, 12])
def test_bleed_replaces_core_even_with_small_or_no_dilation(margin):
    rng = np.random.default_rng(4)
    image = rng.integers(256, size=(223, 271, 3), dtype=np.uint8)
    core = np.zeros(image.shape[:2], bool)
    core[:97, :74] = core[112:156, 118:225] = core[-1, -1] = True
    changed = image.copy()
    changed[core] = 255 - changed[core]
    mask, first = mitigate(image, core, True, "bleed", margin)
    _, second = mitigate(changed, core, True, "bleed", margin)
    assert np.array_equal(mask, dilate(core, margin))
    assert np.array_equal(first, second)
    assert np.array_equal(first[~mask], image[~mask])
    assert np.array_equal(first, mitigate(image, core, True, "bleed", margin)[1])


def test_bleed_normalizes_support_and_feathers_only_the_outer_four_pixels():
    image = np.full((240, 320, 3), (48, 92, 136), np.uint8)
    mask = np.zeros(image.shape[:2], bool)
    mask[20:220, 40:280] = True
    original = image.copy()
    image[mask] = 255
    out = fill(image, mask, "bleed")
    inside = (
        cv2.erode(mask.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))) > 0
    )
    assert np.array_equal(out[inside], fill(original, mask, "bleed")[inside])
    assert np.allclose(out[inside].mean(axis=0), (48, 92, 136), atol=0.1)
    assert 1.3 < out[inside][:, 0].std() < 1.8
    assert np.all(np.diff(out[120, 40:45, 0].astype(float)) < 0)
    assert np.array_equal(out[~mask], image[~mask])


def test_bleed_matches_local_lighting_and_falls_back_at_deep_border():
    image = np.broadcast_to(np.arange(240, dtype=np.uint8)[None, :, None], (192, 240, 3)).copy()
    mask = np.zeros(image.shape[:2], bool)
    mask[20:-20, 70:170] = True
    out = fill(image, mask, "bleed")
    assert out[60:120, 82].mean() + 50 < out[60:120, 158].mean()
    image = np.full((360, 640, 3), (25, 100, 175), np.uint8)
    mask = np.zeros(image.shape[:2], bool)
    mask[:, :500] = True
    image[mask] = 255
    assert np.allclose(
        fill(image, mask, "bleed")[:, :100].mean(axis=(0, 1)), (25, 100, 175), atol=1
    )


def test_bleed_empty_and_huge_masks():
    image = np.zeros((60, 100, 3), np.uint8)
    mask = np.zeros(image.shape[:2], bool)
    out = fill(image, mask, "bleed")
    assert np.array_equal(out, image) and not np.shares_memory(out, image)
    for w in (86, 100):
        mask[:, :w] = True
        out = fill(image, mask, "bleed")
        assert abs(out[mask].mean() - GRAY) < 0.1 and 1 < out[mask].std() < 2
        assert np.array_equal(out[~mask], image[~mask])
        assert np.array_equal(out, fill(image, mask, "bleed"))


def test_bleed_excludes_letterbox_gray_bars_and_guards_empty_known_ring():
    image = np.full((320, 320, 3), GRAY, np.uint8)
    image[80:240, :] = 215
    mask = np.zeros((320, 320), bool)
    mask[60:160, 80:240] = True
    image[mask] = 20
    out = fill(image, mask, "bleed")
    # Bright scene must not be dragged toward letterbox gray 114
    assert out[90:150, 95:225].mean() > 200.0
    assert np.array_equal(out[~mask], image[~mask])

    # Mask covering the entire active strip inside letterbox bars falls back cleanly to GRAY
    image2 = np.full((320, 320, 3), GRAY, np.uint8)
    image2[80:240, :] = 215
    full_active = np.zeros((320, 320), bool)
    full_active[80:240, :] = True
    out_full = fill(image2, full_active, "bleed")
    assert abs(out_full[full_active].mean() - GRAY) < 2.0
    assert np.isfinite(out_full).all()


def test_bleed_keeps_gray_scenery_that_only_looks_like_a_letterbox_bar():
    image = np.full((320, 320, 3), GRAY, np.uint8)
    image[:, :20] = image[:, -20:] = image[:20] = image[-20:] = 60
    image[150:170, 90:94] = (254, 21, 21)
    mask = np.zeros((320, 320), bool)
    mask[110:210, 100:200] = True
    out = fill(image, mask, "bleed")
    assert np.abs(out[130:190, 130:190].mean(axis=(0, 1)) - GRAY).max() < 12
