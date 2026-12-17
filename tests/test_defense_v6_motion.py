"""CPU unit tests for Defense v6 motion compositor, online blur, and sampler routing."""

from __future__ import annotations

import math

import cv2
import numpy as np
import pytest
import torch

from yolo_patch_forge.defense import v3_train
from yolo_patch_forge.defense.v3_letterbox import PAD_GRAY
from yolo_patch_forge.defense.v3_schema import V3LoadedSample, V3SampleRecord
from yolo_patch_forge.defense.v3_train import V3TrainConfig, V3TrainSet
from yolo_patch_forge.defense.v3_train_data import _sampling_groups, draw_epoch, sample_weights
from yolo_patch_forge.defense.v6_data import NEG_FAMILIES, _family_schedule
from yolo_patch_forge.defense.v6_motion_comp import (
    V6_MOTION_CELLS,
    apply_active_online_motion_blur,
    composite_motion_frame,
    render_motion_scene,
    sample_motion_scene_spec,
    subpixel_motion_kernel,
)


def _bg(height: int = 480, width: int = 640) -> np.ndarray:
    yy, xx = np.mgrid[0:height, 0:width]
    img = np.stack(
        [xx * 255 // max(1, width - 1), yy * 255 // max(1, height - 1), (xx + yy) % 256], -1
    )
    return img.astype(np.uint8)


def _tex(seed: int = 11, size: int = 96) -> np.ndarray:
    return np.random.default_rng(seed).random((size, size, 3), dtype=np.float32)


def _exterior(rect: tuple[int, int, int, int]) -> np.ndarray:
    left, top, nw, nh = rect
    ext = np.ones((640, 640), dtype=bool)
    ext[top : top + nh, left : left + nw] = False
    return ext


@pytest.mark.parametrize("cell", V6_MOTION_CELLS)
def test_composite_motion_cells_valid_bars_and_masks(cell: str) -> None:
    img, mask, rect, meta = composite_motion_frame(_bg(), _tex(11), cell, 123)
    left, top, nw, nh = rect
    assert tuple(V6_MOTION_CELLS) == (
        "obj_motion_mild",
        "obj_motion_fast",
        "rot_motion",
        "rolling_shutter",
        "webcam_motion_combo",
    )
    assert img.shape == (640, 640, 3) and img.dtype == np.uint8
    assert mask.shape == (640, 640) and mask.dtype == bool
    assert int(mask.sum()) >= 200
    assert (nw, nh) in ((640, 360), (640, 480), (640, 640))
    assert left == (640 - nw) // 2 and top == (640 - nh) // 2
    ext = _exterior(rect)
    assert np.all(img[ext] == PAD_GRAY)
    assert not mask[ext].any()
    assert meta["cell"] == cell and meta["exposure_disp_px"] > 0 and meta["twin_id"] is None


def test_viewport_letterbox_variety_and_exact_bars() -> None:
    seen = set()
    for seed in range(24):
        img, mask, rect, _ = composite_motion_frame(_bg(), _tex(seed), "obj_motion_mild", seed)
        seen.add(rect)
        ext = _exterior(rect)
        assert np.all(img[ext] == PAD_GRAY)
        assert not mask[ext].any()
    assert {rect[3] for rect in seen} >= {360, 480}


def test_subpixel_motion_kernel_normalized_and_rotationally_consistent() -> None:
    kernels = []
    for angle in (0.0, math.pi / 4.0, 0.61):
        kernel = subpixel_motion_kernel(12.0, angle)
        assert kernel.dtype == np.float32 and kernel.ndim == 2
        assert kernel.shape[0] == kernel.shape[1] and kernel.shape[0] % 2 == 1
        assert float(kernel.min()) >= 0.0
        assert float(kernel.sum()) == pytest.approx(1.0, abs=1e-5)
        kernels.append(kernel)

    def trace_var(kernel: np.ndarray) -> float:
        size = kernel.shape[0]
        yy, xx = np.mgrid[0:size, 0:size].astype(np.float64)
        weights = kernel.astype(np.float64)
        mx, my = (weights * xx).sum(), (weights * yy).sum()
        return float(((weights * (xx - mx) ** 2).sum()) + ((weights * (yy - my) ** 2).sum()))

    horizontal, diagonal = trace_var(kernels[0]), trace_var(kernels[1])
    assert diagonal == pytest.approx(horizontal, rel=0.12)
    rows_h = np.ptp(np.argwhere(kernels[0] > 0)[:, 0])
    diag_span = np.argwhere(kernels[1] > 0)
    assert rows_h <= 1
    assert np.ptp(diag_span[:, 0]) >= 6 and np.ptp(diag_span[:, 1]) >= 6
    assert np.ptp(diag_span[:, 0]) + np.ptp(diag_span[:, 1]) >= 12


@pytest.mark.parametrize("cell", V6_MOTION_CELLS)
def test_blank_board_motion_has_empty_mask(cell: str) -> None:
    img, mask, rect, meta = composite_motion_frame(_bg(), _tex(5), cell, 9, blank_board=True)
    assert img.shape == (640, 640, 3) and img.dtype == np.uint8
    assert int(mask.sum()) == 0
    assert not mask[_exterior(rect)].any()
    assert meta["cell"] == cell and float(img.reshape(-1, 3).std()) > 5.0


@pytest.mark.parametrize("cell", ("obj_motion_mild", "rot_motion", "webcam_motion_combo"))
def test_irregular_crop_renders_cleanly(cell: str) -> None:
    img, mask, rect, _ = composite_motion_frame(_bg(), _tex(8), cell, 33, irregular_crop=True)
    assert img.shape == (640, 640, 3) and mask.shape == (640, 640)
    assert int(mask.sum()) >= 200
    assert not mask[_exterior(rect)].any()
    assert np.all(img[_exterior(rect)] == PAD_GRAY)


@pytest.mark.parametrize("cell", V6_MOTION_CELLS)
def test_immutable_scene_spec_twins_swap_only_texture(cell: str) -> None:
    bg = _bg()
    spec = sample_motion_scene_spec(cell, bg.shape[:2], 2024)
    with pytest.raises(AttributeError):
        spec.cell = "mutated"  # type: ignore[misc]
    with pytest.raises(TypeError):
        spec.motion_params["mutated"] = 1  # type: ignore[index]
    with pytest.raises(TypeError):
        spec.optics_params["mutated"] = 1  # type: ignore[index]
    img1, mask1, rect1, meta1 = render_motion_scene(spec, bg, _tex(1), twin_id="twin-7")
    img2, mask2, rect2, meta2 = render_motion_scene(spec, bg, _tex(2), twin_id="twin-7")
    assert rect1 == rect2 and np.array_equal(mask1, mask2)
    assert meta1["twin_id"] == meta2["twin_id"] == "twin-7"
    ext = _exterior(rect1)
    assert np.array_equal(img1[ext], img2[ext])
    assert not np.array_equal(img1[mask1], img2[mask1])
    if cell == "obj_motion_mild":
        near = cv2.dilate(mask1.astype(np.uint8), np.ones((61, 61), np.uint8)) > 0
        assert np.array_equal(img1[~near], img2[~near])


def test_apply_active_online_motion_blur_preserves_bars_and_exterior_mask() -> None:
    img = np.full((640, 640, 3), PAD_GRAY, dtype=np.uint8)
    yy, xx = np.mgrid[0:360, 0:640]
    active = np.stack([xx * 255 // 639, yy * 255 // 359, (xx + yy) % 256], -1).astype(np.uint8)
    img[140:500] = active
    mask = np.zeros((640, 640), dtype=bool)
    mask[140:500, 120:520] = True
    mask[0, 0] = True
    out, out_mask = apply_active_online_motion_blur(img, mask, np.random.default_rng(7))
    ext = _exterior((0, 140, 640, 360))
    assert out.shape == img.shape and out.dtype == np.uint8 and out_mask.dtype == bool
    assert np.all(out[ext] == PAD_GRAY)
    assert not out_mask[ext].any()
    assert not np.array_equal(out[140:500], active)
    fimg = img.astype(np.float32) / 255.0
    fout, fmask = apply_active_online_motion_blur(fimg, mask, np.random.default_rng(7))
    assert fout.dtype == np.float32
    assert np.allclose(fout[ext], PAD_GRAY / 255.0, atol=1e-5)
    assert not fmask[ext].any()


def _rec(
    sid: str,
    label: int,
    view_id: str | None,
    *,
    domain: str = "cross_arch",
    lineage: str | None = None,
    kind: str | None = None,
) -> V3SampleRecord:
    return V3SampleRecord(
        sample_id=sid,
        suite="train",
        domain=domain,
        label=label,
        kind=kind or ("patch" if label else "benign"),
        image_path="x.png",
        background_id="coco:1",
        visible_pixels=500,
        lineage_id=lineage,
        view_id=view_id,
    )


def test_v6_motion_sampling_shares_and_per_cell_lineage_balance() -> None:
    pos = [
        _rec("a1", 1, "v6_motion:obj_motion_mild", lineage="la"),
        _rec("a2", 1, "v6_motion:obj_motion_mild", lineage="la"),
        _rec("a3", 1, "v6_motion:obj_motion_mild", lineage="lb"),
        _rec("b1", 1, "v6_motion:rot_motion", lineage="lc"),
        _rec("b2", 1, "v6_motion:rot_motion", lineage="ld"),
    ]
    neg = [
        _rec("n1", 0, "v6_motion:obj_motion_mild_benign_dark_poster"),
        _rec("n2", 0, "v6_motion:rot_motion_benign_blank_foamboard"),
    ]
    clean = [_rec("c1", 0, None, domain="clean_coco", kind="clean")]
    shares = {"v6_motion:1": 0.4, "v6_motion:0": 0.4, "clean_coco:0": 0.2}
    weights = sample_weights(pos + neg + clean, shares)
    assert weights[:5].sum() == pytest.approx(0.4)
    assert weights[5:7].sum() == pytest.approx(0.4)
    assert weights[7] == pytest.approx(0.2)
    assert weights[0] + weights[1] == pytest.approx(weights[2])
    assert weights[3] == pytest.approx(weights[4])


def test_sampling_groups_distinguish_extra_datasets() -> None:
    records = [
        _rec("v6", 0, "v6_motion:obj_motion_mild_benign_dark_poster"),
        _rec("v5", 0, "v5_webcam:edge_crop_board_benign_dark_poster"),
        _rec("v4", 0, "v4_train:backlight_dark_benign"),
        _rec("pr", 0, "photoreal_real:v5"),
        _rec("ca", 0, None, domain="cross_arch"),
    ]
    shares = {
        "v6_motion:1": 0.1,
        "v6_motion:0": 0.1,
        "v5_webcam:1": 0.1,
        "v5_webcam:0": 0.1,
        "v4_train:1": 0.1,
        "v4_train:0": 0.1,
        "photoreal_real:1": 0.1,
        "photoreal_real:0": 0.1,
    }
    assert _sampling_groups(records, shares) == [
        "v6_motion:0",
        "v5_webcam:0",
        "v4_train:0",
        "photoreal_real:0",
        "cross_arch:0",
    ]


def test_hard_negative_replay_is_group_scoped_not_domain_scoped() -> None:
    v6 = [_rec(f"v6_{i}", 0, "v6_motion:obj_motion_mild_benign_dark_poster") for i in range(300)]
    v5 = [_rec(f"v5_{i}", 0, "v5_webcam:edge_crop_board_benign_dark_poster") for i in range(300)]
    v4 = [_rec(f"v4_{i}", 0, "v4_train:backlight_dark_benign") for i in range(300)]
    clean = [_rec(f"cl_{i}", 0, None, domain="clean_coco", kind="clean") for i in range(20)]
    cfg = V3TrainConfig(
        name="replay",
        samples_per_epoch=400,
        domain_shares={"clean_coco:0": 1.0},
        v6_motion_neg_share=0.02,
        v5_webcam_neg_share=0.45,
        v4_train_neg_share=0.45,
        hard_neg_replay_frac=0.25,
        hard_neg_max_repeats=100,
    )
    hard = {i: float(100 + i) for i in range(25)}
    draws = draw_epoch(v6 + v5 + v4 + clean, cfg, hard, np.random.default_rng(0))
    replayed = sum(1 for index in draws if int(index) in hard)
    assert 0 < replayed < 25


def test_train_set_skips_online_blur_and_downup_for_v6_motion(
    monkeypatch: pytest.MonkeyPatch, tmp_path: object
) -> None:
    rgb = np.random.default_rng(0).random((64, 64, 3), dtype=np.float32)
    mask = np.zeros((64, 64), dtype=bool)
    mask[10:30, 10:30] = True

    def fake_load(record: V3SampleRecord, cache_dir: object) -> V3LoadedSample:
        return V3LoadedSample(record=record, image=(rgb * 255).astype(np.uint8), mask=mask.copy())

    def fake_augment(
        image: np.ndarray,
        target: np.ndarray,
        rng: np.random.Generator,
        crop: int,
        zoom: tuple[float, float],
        positive: bool,
        strength: float = 0.0,
    ) -> tuple[np.ndarray, np.ndarray]:
        return rgb.copy(), target.copy()

    monkeypatch.setattr(v3_train, "load_v3_sample", fake_load)
    monkeypatch.setattr(v3_train, "augment", fake_augment)
    cfg = V3TrainConfig(
        name="motion",
        samples_per_epoch=1,
        domain_shares={"cross_arch:1": 1.0},
        full_frame_prob=0.0,
        motion_blur_prob=1.0,
        down_up_prob=1.0,
        num_workers=0,
    )
    v6_rec = _rec("v6", 1, "v6_motion:obj_motion_mild")
    plain_rec = _rec("plain", 1, None)
    v6_out, v6_mask, _ = V3TrainSet([v6_rec], cfg, tmp_path, 1, {})[0]  # type: ignore[arg-type]
    plain_out, _, _ = V3TrainSet([plain_rec], cfg, tmp_path, 1, {})[0]  # type: ignore[arg-type]
    base = torch.from_numpy(rgb).permute(2, 0, 1)
    torch.testing.assert_close(v6_out, base)
    torch.testing.assert_close(v6_mask, torch.from_numpy(mask)[None])
    assert not torch.allclose(plain_out, base)


def test_v6_family_schedule_proportions() -> None:
    fam = _family_schedule(300, np.random.default_rng(0))
    assert len(fam) == 300
    assert {name: fam.count(name) for name in NEG_FAMILIES} == {
        "blank_foamboard": 60,
        "coco_object_crop": 60,
        "irregular_crop": 45,
        "dark_poster": 45,
        "smooth_graphic": 30,
        "paper_document": 30,
        "photo_collage": 30,
    }
    small = _family_schedule(60, np.random.default_rng(1))
    assert small.count("blank_foamboard") == 12 and small.count("irregular_crop") == 9
