"""CPU checks for Defense v4 Step 0 core fixes."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pytest
import torch
from torch import nn

from yolo_patch_forge.defense import v3_train
from yolo_patch_forge.defense.detectors.segnet_v3 import (
    PatchSegNetV3,
    ScoreRule,
    V3DetectorEngine,
    V3InferenceConfig,
)
from yolo_patch_forge.defense.v3_compositor import (
    _sample_spec,
    _shape_geometry,
    composite_physical,
    sample_physical_spec,
)
from yolo_patch_forge.defense.v3_letterbox import (
    MODEL_INPUT,
    PAD_GRAY,
    letterbox_rgb,
    unpad_prob_map,
)
from yolo_patch_forge.defense.v3_schema import V3SampleRecord, write_v3_index
from yolo_patch_forge.defense.v3_train import V3TrainConfig, load_train_records


def test_letterbox_noop_on_640_and_roundtrip_on_1080p() -> None:
    rgb = np.random.default_rng(0).integers(0, 256, (640, 640, 3), dtype=np.uint8)
    canvas, rect = letterbox_rgb(rgb)
    assert canvas is rgb and rect == (0, 0, 640, 640)
    prob = np.zeros((640, 640), dtype=np.float32)
    assert unpad_prob_map(prob, rect, (640, 640)) is prob

    wide = np.random.default_rng(1).integers(0, 256, (1080, 1920, 3), dtype=np.uint8)
    canvas, rect = letterbox_rgb(wide)
    assert canvas.shape == (MODEL_INPUT, MODEL_INPUT, 3)
    assert rect == (0, 140, 640, 360)
    assert np.all(canvas[:140] == PAD_GRAY) and np.all(canvas[500:] == PAD_GRAY)
    resized = cv2.resize(wide, (640, 360), interpolation=cv2.INTER_AREA)
    assert np.array_equal(canvas[140:500], resized)

    prob = np.random.default_rng(2).random((640, 640)).astype(np.float32)
    unpadded = unpad_prob_map(prob, rect, (1080, 1920))
    assert unpadded.shape == (1080, 1920) and np.isfinite(unpadded).all()


def test_composite_halo_fix_keeps_feathered_edges_within_bounds() -> None:
    background = np.full((640, 640, 3), 226, dtype=np.uint8)
    texture = np.ones((256, 256, 3), dtype=np.float32)
    spec = sample_physical_spec(28, shape="quad", apply_post=False)
    assert spec.blur_sigma > 0 and not spec.paper_border and not spec.occluder
    assert not spec.uneven_light and not spec.grayscale

    image, mask = composite_physical(background, texture, 28, shape="quad", apply_post=False)
    lit_peak = int(round(0.92 * 255))
    assert mask.any() and int(image.max()) <= max(int(background.max()), lit_peak)


def test_composite_antialiased_downscaling_aligns_with_alpha_printed() -> None:
    seed = 32
    rng = np.random.default_rng(seed)
    spec = _sample_spec(rng, None, (0.0, 0.0, 640.0, 640.0), "tiny", "quad", False)
    assert spec.size < 256
    geometry_rng = np.random.default_rng(
        (seed * 6364136223846793005 + 1442695040888963407) & (2**32 - 1)
    )
    _, alpha_printed, _ = _shape_geometry(spec, geometry_rng, spec.size, 640, 256)

    background = np.full((640, 640, 3), 220, dtype=np.uint8)
    texture = np.zeros((256, 256, 3), dtype=np.float32)
    image, mask = composite_physical(
        background, texture, seed, size_bucket="tiny", shape="quad", apply_post=False
    )
    assert np.array_equal(mask, alpha_printed > 0.5)
    assert image[mask].mean() < 60 and image[~mask].mean() > 200


def test_v4_physical_composite_produces_valid_frame_and_mask() -> None:
    background = np.full((640, 640, 3), 90, dtype=np.uint8)
    texture = np.random.default_rng(5).random((256, 256, 3), dtype=np.float32)
    for seed in (0, 1, 2):
        image, mask = composite_physical(background, texture, seed, v4_physical=True)
        assert image.shape == (640, 640, 3) and image.dtype == np.uint8
        assert np.isfinite(image.astype(np.float32)).all()
        assert mask.shape == (640, 640) and mask.dtype == np.bool_
        assert mask.any()

    again, _ = composite_physical(background, texture, 3, v4_physical=True)
    first, _ = composite_physical(background, texture, 3, v4_physical=True)
    assert np.array_equal(first, again)


def test_forensics_dropout_drops_in_train_and_preserves_in_eval() -> None:
    torch.manual_seed(0)
    model = PatchSegNetV3(
        "lraspp_mnv3",
        pretrained_backbone=False,
        use_forensics=True,
        forensics_dropout_prob=1.0,
    )
    assert model.forensic_proj is not None
    with torch.no_grad():
        model.forensic_proj.gamma.fill_(1.0)
    images = torch.rand(2, 3, 64, 64)

    model.eval()
    with torch.no_grad():
        base_eval = model.net((images - model.mean) / model.std)["out"]
        eval_logits = model(images)
    assert not torch.allclose(eval_logits, base_eval)

    model.train()
    with torch.no_grad():
        base_train = model.net((images - model.mean) / model.std)["out"]
        train_logits = model(images)
    torch.testing.assert_close(train_logits, base_train, rtol=0, atol=1e-6)

    model.forensics_dropout_prob = 0.0
    with torch.no_grad():
        kept_train = model(images)
    assert not torch.allclose(kept_train, base_train)

    with pytest.raises(ValueError, match="forensics_dropout_prob"):
        PatchSegNetV3("lraspp_mnv3", pretrained_backbone=False, forensics_dropout_prob=1.5)


class _WindowModel(nn.Module):
    def __init__(self, channel: int) -> None:
        super().__init__()
        self.channel = channel
        self.batch_sizes: list[int] = []

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        self.batch_sizes.append(len(images))
        return images[:, self.channel : self.channel + 1]


def test_one_sided_cascade_keeps_high_exit_and_checks_low_scores() -> None:
    images = torch.zeros(2, 3, 32, 32)
    images[0, 0] = -10.0
    images[1, 0] = 6.0
    images[:, 1] = 10.0
    first, second = _WindowModel(0), _WindowModel(1)
    cfg = V3InferenceConfig(
        weights=(1, 1),
        cascade_gray_zone=(None, 4.0),
        score_rule=ScoreRule(kind="topk", topk=1),
    )
    engine = V3DetectorEngine(cfg, "cpu", models=[first, second])
    _, logits, scores = engine(images)

    assert second.batch_sizes == [1]
    assert engine.cascade_total_frames == 2
    assert engine.cascade_secondary_calls == 1
    expected = torch.tensor([0.0, 6.0]).view(2, 1, 1, 1).expand_as(logits)
    torch.testing.assert_close(logits, expected)
    torch.testing.assert_close(scores, torch.tensor([0.0, 6.0]))

    with pytest.raises(ValueError, match="at least one bound"):
        V3InferenceConfig(cascade_gray_zone=(None, None))
    with pytest.raises(ValueError, match="lo < hi"):
        V3InferenceConfig(cascade_gray_zone=(2.0, 1.0))


def test_comma_separated_extra_train_indices_load_generic_v4_indices(tmp_path: Path) -> None:
    cache = tmp_path / "cache"
    orig = V3SampleRecord.model_validate(
        {
            "sample_id": "orig",
            "suite": "train",
            "domain": "synth_2d",
            "label": 0,
            "kind": "benign",
            "image_path": "images/orig.png",
            "background_id": "coco:1",
        }
    )
    write_v3_index([orig], cache / "train")

    for name in ("v4_a", "v4_b"):
        (cache / "images").mkdir(parents=True, exist_ok=True)
        (cache / "masks").mkdir(parents=True, exist_ok=True)
        (cache / "images" / f"{name}.png").write_bytes(b"image")
        (cache / "masks" / f"{name}.png").write_bytes(b"mask")

    first = cache / "v4_multi_index.jsonl"
    first.write_text(
        "\n".join(
            json.dumps(row)
            for row in (
                {
                    "sample_id": "v4_a",
                    "suite": "train",
                    "domain": "photoreal",
                    "label": 1,
                    "kind": "patch",
                    "image_path": "images/v4_a.png",
                    "mask_path": "masks/v4_a.png",
                    "background_id": "coco:2",
                    "source_tag": "v4_multi:retina",
                },
                {
                    "sample_id": "v4_val",
                    "suite": "val",
                    "domain": "photoreal",
                    "label": 1,
                    "kind": "patch",
                    "image_path": "images/v4_a.png",
                    "background_id": "coco:2",
                    "source_tag": "v4_multi:retina",
                },
            )
        )
        + "\n"
    )
    second = cache / "v4_physical_index.jsonl"
    second.write_text(
        json.dumps(
            {
                "sample_id": "v4_b",
                "suite": "train",
                "label": 1,
                "kind": "patch",
                "image_path": "images/v4_b.png",
                "mask_path": "masks/v4_b.png",
                "background_id": "coco:3",
                "source_tag": "cross_arch:retina",
            }
        )
        + "\n"
    )
    cfg = V3TrainConfig(name="multi", extra_train_index=f"{first},{second}")
    loaded = load_train_records(cache, cfg.extra_train_index)
    by_id = {record.sample_id: record for record in loaded}
    assert set(by_id) == {"orig", "v4_a", "v4_b"}
    assert by_id["v4_a"].domain == "photoreal"
    assert by_id["v4_a"].view_id == "v4_multi:retina"
    assert by_id["v4_b"].domain == "cross_arch"
    assert by_id["v4_b"].view_id == "cross_arch:retina"
    assert Path(by_id["v4_a"].image_path).is_absolute()
    assert Path(by_id["v4_b"].mask_path).is_absolute()

    weights = v3_train.sample_weights(loaded, {"photoreal:1": 0.5, "cross_arch:1": 0.5})
    assert weights[[by_id["v4_a"].sample_id == r.sample_id for r in loaded]].sum() > 0.0
    assert weights[[by_id["v4_b"].sample_id == r.sample_id for r in loaded]].sum() > 0.0
