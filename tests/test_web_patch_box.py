import torch

from yolo_patch_forge.web.photoreal_backend import mask_box


def test_mask_box_bounds_the_pixels_the_patch_covers():
    mask = torch.zeros((1, 1, 20, 30))
    mask[0, 0, 4:9, 10:25] = 1.0
    mask[0, 0, 12, 0] = 0.4

    assert mask_box(mask[0]) == (10.0, 4.0, 25.0, 9.0)


def test_mask_box_is_none_when_the_patch_covers_nothing():
    assert mask_box(torch.zeros((1, 8, 8))) is None
