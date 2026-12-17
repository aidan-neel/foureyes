"""CPU unit tests for Defense v5 handheld-webcam compositor, soft-OR fusion, and sampling."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image
from torch import nn

from yolo_patch_forge.defense.detectors.segnet_v3 import V3DetectorEngine, V3InferenceConfig
from yolo_patch_forge.defense.detectors.v3_scoring import _fuse_logits
from yolo_patch_forge.defense.v3_schema import V3SampleRecord
from yolo_patch_forge.defense.v3_train import V3TrainConfig, teacher_probability
from yolo_patch_forge.defense.v3_train_data import sample_weights
from yolo_patch_forge.defense.v5_webcam_comp import (
    V5_WEBCAM_CELLS,
    composite_webcam_board,
    sample_v5_benign_texture,
)


def _dummy_bg(size: int = 640) -> np.ndarray:
    yy, xx = np.mgrid[0:size, 0:size]
    img = np.stack(
        [(xx * 255 // size), (yy * 255 // size), ((xx + yy) * 127 // size)],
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


def test_edge_crop_board_touches_frame_boundary() -> None:
    bg = _dummy_bg(640)
    tex = _dummy_tex(256)
    touched = 0
    for seed in range(12):
        _, mask = composite_webcam_board(bg, tex, "edge_crop_board", seed=100 + seed)
        if mask[-1, :].any() or mask[:, 0].any() or mask[:, -1].any():
            touched += 1
    assert touched >= 6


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
