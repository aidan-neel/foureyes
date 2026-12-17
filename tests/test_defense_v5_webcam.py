"""CPU unit tests for Defense v5 handheld-webcam compositor, soft-OR fusion, and sampling."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pytest
import torch
from PIL import Image
from torch import nn

from yolo_patch_forge.defense.detectors.segnet_v3 import V3DetectorEngine, V3InferenceConfig
from yolo_patch_forge.defense.detectors.v3_scoring import _fuse_logits
from yolo_patch_forge.defense.v3_metrics import _cache_dirs
from yolo_patch_forge.defense.v3_schema import V3SampleRecord
from yolo_patch_forge.defense.v3_train import V3TrainConfig, teacher_probability
from yolo_patch_forge.defense.v3_train_data import sample_weights
from yolo_patch_forge.defense.v5_data import _discover_v3_split_patches
from yolo_patch_forge.defense.v5_webcam_comp import (
    V5_WEBCAM_CELLS,
    composite_webcam_board,
    sample_v5_benign_texture,
)

PAD_GRAY = 114


def _dummy_bg(size: int = 640) -> np.ndarray:
    yy, xx = np.mgrid[0:size, 0:size]
    img = np.stack(
        [(xx * 255 // size), (yy * 255 // size), ((xx + yy) * 127 // size)],
        axis=-1,
    )
    return img.astype(np.uint8)


def _raw_bg(height: int = 480, width: int = 640) -> np.ndarray:
    yy, xx = np.mgrid[0:height, 0:width]
    img = np.stack(
        [
            (xx * 255 // max(1, width - 1)),
            (yy * 255 // max(1, height - 1)),
            ((xx + yy) * 127 // max(1, width + height - 2)),
        ],
        axis=-1,
    )
    return img.astype(np.uint8)


def _dummy_tex(size: int = 256) -> np.ndarray:
    rng = np.random.default_rng(123)
    return rng.uniform(0.1, 0.9, size=(size, size, 3)).astype(np.float32)


@pytest.mark.parametrize("cell", V5_WEBCAM_CELLS)
def test_composite_webcam_board_all_cells_valid(cell: str) -> None:
    bg = _dummy_bg(640)
    tex = _dummy_tex(256)
    image, mask = composite_webcam_board(bg, tex, cell, seed=42)
    assert image.shape == (640, 640, 3)
    assert image.dtype == np.uint8
    assert mask.shape == (640, 640)
    assert mask.dtype == bool
    assert int(mask.sum()) >= 220


@pytest.mark.parametrize("cell", V5_WEBCAM_CELLS)
def test_active_viewport_letterbox_never_contains_mask(cell: str) -> None:
    bg = _raw_bg(480, 640)
    tex = _dummy_tex(256)
    saw_bars = False
    for seed in range(12):
        image, mask = composite_webcam_board(bg, tex, cell, seed=seed)
        assert image.shape == (640, 640, 3)
        bar_rows = np.all(image == PAD_GRAY, axis=(1, 2))
        bar_cols = np.all(image == PAD_GRAY, axis=(0, 2))
        if bar_rows.any() or bar_cols.any():
            saw_bars = True
            assert not mask[bar_rows].any()
            assert not mask[:, bar_cols].any()
    assert saw_bars


def test_edge_crop_board_touches_active_frame_boundary() -> None:
    bg = _dummy_bg(640)
    tex = _dummy_tex(256)
    touched = 0
    for seed in range(12):
        image, mask = composite_webcam_board(bg, tex, "edge_crop_board", seed=100 + seed)
        bar_rows = np.all(image == PAD_GRAY, axis=(1, 2))
        active_rows = np.flatnonzero(~bar_rows)
        first_row, last_row = int(active_rows[0]), int(active_rows[-1])
        if (
            mask[last_row, :].any()
            or mask[first_row, :].any()
            or mask[:, 0].any()
            or mask[:, -1].any()
        ):
            touched += 1
    assert touched >= 6


def test_blank_board_renders_continuous_board_with_empty_mask() -> None:
    for cell in ("edge_crop_board", "backlit_indoor_window"):
        image, mask = composite_webcam_board(
            _raw_bg(480, 640), _dummy_tex(256), cell, seed=42, blank_board=True
        )
        assert image.shape == (640, 640, 3)
        assert image.dtype == np.uint8
        assert mask.shape == (640, 640)
        assert mask.dtype == bool
        assert int(mask.sum()) == 0
        active = ~np.all(image == PAD_GRAY, axis=(1, 2))
        assert active.any()
        assert float(image[active].std()) > 5.0


def test_matched_seed_blank_negative_shares_scene_and_optics() -> None:
    bg = _raw_bg(480, 640)
    tex = _dummy_tex(256)
    for seed in (7, 42, 101):
        pos_img, pos_mask = composite_webcam_board(bg, tex, "edge_crop_board", seed=seed)
        blank_img, blank_mask = composite_webcam_board(
            bg, tex, "edge_crop_board", seed=seed, blank_board=True
        )
        assert int(blank_mask.sum()) == 0
        assert int(pos_mask.sum()) >= 220
        pos_bars = np.all(pos_img == PAD_GRAY, axis=(1, 2))
        blank_bars = np.all(blank_img == PAD_GRAY, axis=(1, 2))
        np.testing.assert_array_equal(pos_bars, blank_bars)
        dilated = cv2.dilate(pos_mask.astype(np.uint8), np.ones((41, 41), np.uint8)) > 0
        assert np.array_equal(pos_img[~dilated], blank_img[~dilated])


def test_photoreal_patch_objective_resolved_from_path(tmp_path: Path) -> None:
    cache = tmp_path / "runs" / "defense_v3" / "cache" / "val"
    cache.mkdir(parents=True)
    patch_pixels = (_dummy_tex(32) * 255).astype(np.uint8)
    rows = []
    for lineage, rel in (
        ("lin_fni", "runs/photoreal/fni_alpha/patch_raw.png"),
        ("lin_fpi", "runs/photoreal/fpi_beta/patch_raw.png"),
        ("lin_bad", "runs/photoreal/unknown_gamma/patch_raw.png"),
    ):
        patch_path = tmp_path / rel
        patch_path.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(patch_pixels).save(patch_path)
        rows.append(
            {
                "sample_id": f"sample_{lineage}",
                "label": 1,
                "patch_key": rel,
                "lineage_id": lineage,
                "domain": "photoreal",
                "attack_mode": None,
            }
        )
    (cache / "index.jsonl").write_text("\n".join(json.dumps(row) for row in rows) + "\n")
    manifest = {"photoreal_lineage_split": {"lin_fni": "val", "lin_fpi": "val", "lin_bad": "val"}}
    photoreal, v1_patches = _discover_v3_split_patches(tmp_path, manifest, "val")
    objectives = {patch["lineage_id"]: patch["objective"] for patch in photoreal}
    assert objectives == {"lin_fni": "fni", "lin_fpi": "fpi"}
    assert v1_patches == []


def test_v3_metrics_cache_key_includes_input_size_and_scale_fusion(tmp_path: Path) -> None:
    checkpoint = tmp_path / "model.pt"
    checkpoint.write_bytes(b"weights")

    class DummyModel(nn.Module):
        def forward(self, images: torch.Tensor) -> torch.Tensor:
            return torch.zeros((images.shape[0], 1, 8, 8), device=images.device)

    def cache_folder(cfg: V3InferenceConfig) -> Path:
        engine = V3DetectorEngine(cfg, "cpu", models=[DummyModel()])
        return _cache_dirs(engine, tmp_path / "cache", "val")[0]

    base = cache_folder(V3InferenceConfig(checkpoints=(checkpoint,)))
    sized = cache_folder(V3InferenceConfig(checkpoints=(checkpoint,), input_size=512))
    fused = cache_folder(V3InferenceConfig(checkpoints=(checkpoint,), scale_fusion="max"))
    assert len({base, sized, fused}) == 3


def test_v5_benign_textures_blank_and_crop(tmp_path: Path) -> None:
    bg_path = tmp_path / "bg.png"
    Image.fromarray(_dummy_bg(320)).save(bg_path)
    rng = np.random.default_rng(7)
    for fam in ("blank_foamboard", "coco_object_crop", "dark_poster"):
        tex = sample_v5_benign_texture(rng, [bg_path], fam, res=128)
        assert tex.shape == (128, 128, 3)
        assert tex.dtype == np.float32
        assert float(tex.min()) >= 0.0 and float(tex.max()) <= 1.0


def test_soft_or_fusion_preserves_strong_single_model_hit() -> None:
    a = torch.full((1, 1, 8, 8), 3.2)
    b = torch.full((1, 1, 8, 8), -4.3)
    prob_avg = _fuse_logits([a, b], [0.5, 0.5], "prob")
    soft_or = _fuse_logits([a, b], [0.5, 0.5], "soft_or")
    assert float(prob_avg.mean()) < 0.0
    assert float(soft_or.mean()) > 3.0

    c1 = torch.full((1, 1, 8, 8), -4.5)
    c2 = torch.full((1, 1, 8, 8), -5.0)
    clean_or = _fuse_logits([c1, c2], [0.5, 0.5], "soft_or")
    assert float(clean_or.mean()) < -3.8


def test_scale_fusion_max_beats_mean_on_scale_selective_model() -> None:
    class ScaleSelective(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            val = 4.0 if x.shape[-1] < 60 else -4.0
            return torch.full((x.shape[0], 1, x.shape[-2], x.shape[-1]), val, device=x.device)

    model = ScaleSelective()
    img = torch.zeros((1, 3, 64, 64))
    cfg_mean = V3InferenceConfig(scales=(0.75, 1.0), scale_fusion="mean")
    cfg_max = V3InferenceConfig(scales=(0.75, 1.0), scale_fusion="max")
    _, log_mean, _ = V3DetectorEngine(cfg_mean, "cpu", models=[model])(img)
    _, log_max, _ = V3DetectorEngine(cfg_max, "cpu", models=[model])(img)
    assert float(log_mean.mean()) == pytest.approx(0.0, abs=1e-4)
    assert float(log_max.mean()) == pytest.approx(4.0, abs=1e-4)


def test_v5_webcam_sampling_and_soft_or_distillation() -> None:
    recs = [
        V3SampleRecord(
            sample_id="p1",
            suite="train",
            domain="cross_arch",
            label=1,
            kind="patch",
            image_path="a.png",
            mask_path="m.png",
            background_id="coco:1",
            visible_pixels=500,
            lineage_id="lin1",
            view_id="v5_webcam:edge_crop_board",
        ),
        V3SampleRecord(
            sample_id="n1",
            suite="train",
            domain="cross_arch",
            label=0,
            kind="benign",
            image_path="b.png",
            mask_path="m.png",
            background_id="coco:2",
            visible_pixels=500,
            view_id="v5_webcam:edge_crop_board_benign",
        ),
        V3SampleRecord(
            sample_id="c1",
            suite="train",
            domain="clean_coco",
            label=0,
            kind="clean",
            image_path="c.png",
            background_id="coco:3",
            visible_pixels=0,
        ),
    ]
    w = sample_weights(recs, {"v5_webcam:1": 0.4, "v5_webcam:0": 0.4, "clean_coco:0": 0.2})
    assert w == pytest.approx(np.array([0.4, 0.4, 0.2]))

    class ConstModel(nn.Module):
        def __init__(self, val: float) -> None:
            super().__init__()
            self.val = val

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return torch.full((x.shape[0], 1, 8, 8), self.val, device=x.device)

    prob = teacher_probability(
        [ConstModel(4.0), ConstModel(-4.0)], torch.zeros((1, 3, 16, 16)), 1.0, (8, 8), "soft_or"
    )
    assert float(prob.mean()) > 0.97

    cfg = V3TrainConfig(name="v5_test", full_frame_sizes=(448, 512, 640), distill_fusion="soft_or")
    assert cfg.full_frame_sizes == (448, 512, 640)
    assert cfg.distill_fusion == "soft_or"
