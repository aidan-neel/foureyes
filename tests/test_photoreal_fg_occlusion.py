"""CPU-only tests for foreground occlusion of printed posters and shirts."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest
import torch
from test_photoreal_cloth_and_compositor import (
    IMG_H,
    IMG_W,
    _det_composite_cfg,
    _make_drape,
    _make_fni_photo,
    _make_fpi_photo,
)
from test_photoreal_paper_poster import LIGHTING, SIZE, _fni_photo, _image, _paper_cfg

from yolo_patch_forge.config import PrinterConfig
from yolo_patch_forge.photoreal.coco_photos import PreparedFniPhoto, PreparedFpiPhoto
from yolo_patch_forge.photoreal.compositor import composite_fni_batch, composite_fpi_batch
from yolo_patch_forge.photoreal.depth_surface import compute_fni_foreground_occluder_mask
from yolo_patch_forge.photoreal.paper_geometry import _project_poster_quad


def test_fni_poster_is_occluded_by_a_foreground_mask() -> None:
    occluder = torch.zeros((1, SIZE, SIZE), dtype=torch.float16)
    occluder[0, 24:72, 20:44] = 1.0
    photo = replace(_fni_photo(), fg_occluder_mask=occluder)
    patch = torch.full((1, 3, 32, 32), 0.95)
    frames, _ = composite_fni_batch(patch, [photo], [], PrinterConfig(), _paper_cfg("fni"))
    original = photo.image_srgb.float().unsqueeze(0)

    hidden = (frames[0, :, 50, 30] - original[0, :, 50, 30]).abs().max()
    printed = (frames[0, :, 50, 60] - original[0, :, 50, 60]).abs().max()
    contact = float(frames[0, :, 50, 45].mean())
    clear = float(frames[0, :, 50, 55].mean())

    assert float(hidden) < 2e-3
    assert float(printed) > 0.05
    assert contact < clear - 0.01


def test_fni_depth_occluder_keeps_near_pixels_and_drops_speckle() -> None:
    depth = np.full((SIZE, SIZE), 2.4, dtype=np.float32)
    torso = np.zeros((SIZE, SIZE), dtype=np.float32)
    torso[20:76, 24:72] = 1.0
    depth[40:70, 30:50] = 1.5
    depth[0:2, 0:2] = 0.4
    mask = compute_fni_foreground_occluder_mask(depth, 2.4, torso)

    assert float(mask[50, 40]) > 0.9
    assert float(mask[30, 60]) == 0.0
    assert float(mask[0, 0]) == 0.0


def test_fpi_poster_keystone_and_gradients_stay_finite() -> None:
    photo = PreparedFpiPhoto(
        image_id=8,
        image_srgb=_image(),
        valid_rect=(0, 0, SIZE, SIZE),
        placement_box=(20.0, 20.0, 76.0, 76.0),
        lighting=LIGHTING,
        wall_depth_m=3.0,
        plane_abc=(0.9, 0.0, 3.0),
    )
    patch = torch.full((1, 3, 32, 32), 0.95, requires_grad=True)
    frames, masks, _ = composite_fpi_batch(patch, [photo], [], PrinterConfig(), _paper_cfg("fpi"))
    _, flat_masks, _ = composite_fpi_batch(
        patch.detach(), [replace(photo, plane_abc=None)], [], PrinterConfig(), _paper_cfg("fpi")
    )
    (frames.sum() + masks.sum()).backward()
    quad, _ = _project_poster_quad(48.0, 48.0, 56.0, (SIZE, SIZE), 0.9 * SIZE, (-15.5, 0.0, 0.0))
    right_edge = float(np.linalg.norm(quad[1] - quad[2]))
    left_edge = float(np.linalg.norm(quad[0] - quad[3]))

    assert bool(torch.isfinite(frames).all())
    assert float(masks.sum()) > 100.0
    assert patch.grad is not None
    assert bool(torch.isfinite(patch.grad).all())
    assert float(patch.grad.abs().sum()) > 0.0
    assert right_edge < left_edge - 1.0
    assert not torch.allclose(masks, flat_masks)


def test_fni_poster_keeps_finite_gradients_through_a_foreground_mask() -> None:
    occluder = torch.zeros((1, SIZE, SIZE), dtype=torch.float16)
    occluder[0, 24:72, 20:44] = 1.0
    photo = replace(_fni_photo(), fg_occluder_mask=occluder)
    patch = torch.full((1, 3, 32, 32), 0.95, requires_grad=True)
    frames, masks = composite_fni_batch(patch, [photo], [], PrinterConfig(), _paper_cfg("fni"))
    (frames.sum() + masks.sum()).backward()

    assert bool(torch.isfinite(frames).all())
    assert patch.grad is not None
    assert bool(torch.isfinite(patch.grad).all())
    assert float(patch.grad.abs().sum()) > 0.0


def _occluded_fni_photo() -> PreparedFniPhoto:
    occluder = np.zeros((1, IMG_H, IMG_W), dtype=np.float32)
    occluder[0, 30:70, 30:48] = 1.0
    photo = _make_fni_photo()

    return replace(photo, fg_occluder_mask=torch.from_numpy(occluder).to(torch.float16))


@pytest.mark.parametrize("mode", ["v4", "v5"])
def test_fni_cloth_is_occluded_by_a_foreground_mask(mode: str) -> None:
    photo = _occluded_fni_photo()
    cfg = _det_composite_cfg().model_copy(update={"fni_mode": mode})
    patch = torch.rand(1, 3, 64, 64) * 0.6 + 0.2
    frames, masks = composite_fni_batch(patch, [photo], [_make_drape()], PrinterConfig(), cfg)
    rendered = frames[0].detach().float().permute(1, 2, 0).numpy()
    original = photo.image_srgb.float().permute(1, 2, 0).numpy()
    hidden = np.abs(rendered - original)[40, 38].max()
    printed = np.abs(rendered - original)[40, 60].mean()

    assert float(hidden) < 5e-3
    assert float(printed) > 0.02
    assert float(masks[0, 0, 40, 38]) < 0.02


def test_fni_cloth_contact_shadow_hugs_the_occluder_edge() -> None:
    photo = _occluded_fni_photo()
    patch = torch.ones(1, 3, 64, 64)
    frames, _ = composite_fni_batch(
        patch, [photo], [_make_drape()], PrinterConfig(), _det_composite_cfg()
    )
    edge = float(frames[0, :, 40, 49].mean())
    clear = float(frames[0, :, 40, 58].mean())

    assert edge < clear - 0.004


@pytest.mark.parametrize("mode", ["v4", "v5"])
def test_fni_cloth_keeps_finite_gradients_through_a_foreground_mask(mode: str) -> None:
    photo = _occluded_fni_photo()
    cfg = _det_composite_cfg().model_copy(update={"fni_mode": mode})
    patch = (torch.rand(1, 3, 64, 64) * 0.6 + 0.2).requires_grad_(True)
    frames, masks = composite_fni_batch(patch, [photo], [_make_drape()], PrinterConfig(), cfg)
    (frames.sum() + masks.sum()).backward()

    assert bool(torch.isfinite(frames).all())
    assert patch.grad is not None
    assert bool(torch.isfinite(patch.grad).all())
    assert float(patch.grad.abs().sum()) > 0.0


def test_fpi_cloth_keeps_finite_gradients_through_a_foreground_mask() -> None:
    occluder = torch.zeros((1, IMG_H, IMG_W), dtype=torch.float16)
    occluder[0, 34:62, 30:46] = 1.0
    photo = replace(_make_fpi_photo((32.0, 32.0, 64.0, 64.0)), fg_occluder_mask=occluder)
    patch = (torch.rand(1, 3, 64, 64) * 0.6 + 0.2).requires_grad_(True)
    frames, masks, _ = composite_fpi_batch(
        patch, [photo], [_make_drape("hanging_pins_2")], PrinterConfig(), _det_composite_cfg()
    )
    (frames.sum() + masks.sum()).backward()
    rendered = frames[0].detach().float().permute(1, 2, 0).numpy()
    original = photo.image_srgb.float().permute(1, 2, 0).numpy()

    assert bool(torch.isfinite(frames).all())
    assert float(masks[0, 0, 40, 38]) < 0.02
    assert float(np.abs(rendered - original)[40, 38].max()) < 5e-3
    assert patch.grad is not None
    assert bool(torch.isfinite(patch.grad).all())
    assert float(patch.grad.abs().sum()) > 0.0
