"""Tests for v2 training sampling and augmentation, grouped val metrics, and mitigation rules."""

from __future__ import annotations

from typing import Literal

import numpy as np
import pytest
import torch

from yolo_patch_forge.defense.detectors.segnet import topk_score
from yolo_patch_forge.defense.mitigate import (
    CONF_THRESHOLD,
    MitigationRecipe,
    covers,
    fill,
    mask_box,
    rescue,
)
from yolo_patch_forge.defense.mitigation_select import selection_groups
from yolo_patch_forge.defense.records import SampleRecord, Surface
from yolo_patch_forge.defense.train_data import augment, photometric, sample_weights
from yolo_patch_forge.defense.val_metrics import SampleResult, val_report
from yolo_patch_forge.models.yolo_adapter import Detection


def _record(
    sample_id: str,
    label: Literal[0, 1],
    surface: Surface | None = None,
    texture: str | None = None,
    **fields: object,
) -> SampleRecord:
    return SampleRecord.model_validate(
        {
            "sample_id": sample_id,
            "suite": "val",
            "label": label,
            "kind": "patch" if label else "benign",
            "image_path": "x.png",
            "background_id": "b",
            "surface": surface,
            "texture_id": f"val:{texture}:v:0" if texture else None,
            **fields,
        }
    )


def test_sampler_gives_each_group_its_share_whatever_its_size() -> None:
    records = [_record(f"a{i}", 1) for i in range(90)]
    records += [_record(f"b{i}", 0, "shirt", "plain") for i in range(10)]
    shares = {"2d:1": 0.5, "shirt:0": 0.5}

    weights = sample_weights(records, shares)

    assert weights[:90].sum() == pytest.approx(weights[90:].sum())


def test_sampler_boosts_hard_families_inside_their_group_only() -> None:
    records = [_record("hard", 0, "shirt", "graffiti"), _record("easy", 0, "shirt", "plain")]
    records.append(_record("pos", 1, "shirt"))

    weights = sample_weights(records, {"shirt:0": 0.5, "shirt:1": 0.5}, hard_weight=3.0)

    assert weights[0] == pytest.approx(3 * weights[1])
    assert weights[0] + weights[1] == pytest.approx(weights[2])


def test_augment_returns_a_crop_with_the_mask_still_aligned() -> None:
    image = np.zeros((640, 640, 3), dtype=np.uint8)
    mask = np.zeros((640, 640), dtype=bool)
    mask[300:330, 300:330] = True
    image[mask] = 255
    for seed in range(6):
        rng = np.random.default_rng(seed)
        crop, crop_mask = augment(image, mask, rng, 256, (0.5, 2.0), positive=True)

        assert crop.shape == (256, 256, 3) and crop_mask.shape == (256, 256)
        if crop_mask.any():
            assert crop[crop_mask].mean() > crop[~crop_mask].mean()


def test_val_report_reads_every_domain_at_the_all_negatives_threshold() -> None:
    records = [_record("p2d", 1), _record("n2d", 0, texture="plain")]
    records += [_record("pshirt", 1, "shirt", attack_mode="fni")]
    records += [_record(f"nshirt{i}", 0, "shirt", "stripes") for i in range(19)]
    scores = {"p2d": 0.9, "n2d": 0.1, "pshirt": 0.15}
    scores |= {f"nshirt{i}": 0.5 if i == 0 else 0.2 for i in range(19)}
    results = [SampleResult(sample_id=k, score=v, iou=0.5) for k, v in scores.items()]

    report = val_report(records, results)

    assert report.groups["2d"].tpr_at_5 == 1.0
    assert report.groups["shirt"].tpr_at_5 == 0.0
    assert report.groups["shirt:fni"].positives == 1
    assert report.benign_family_fpr_at_5["shirt:stripes"] == pytest.approx(1 / 19)
    assert 0.0 < report.selection < 1.0


def _det(box: tuple[float, float, float, float], conf: float, class_id: int = 0) -> Detection:
    x1, y1, x2, y2 = box

    return Detection(x1=x1, y1=y1, x2=x2, y2=y2, confidence=conf, class_id=class_id, class_name="")


def test_rescue_lifts_only_low_person_boxes_that_cover_the_filled_region() -> None:
    region = (40.0, 40.0, 60.0, 60.0)
    dets = [
        _det((30, 20, 70, 120), 0.12),
        _det((30, 20, 70, 120), 0.05),
        _det((100, 100, 140, 200), 0.12),
        _det((30, 20, 70, 120), 0.12, class_id=2),
    ]

    lifted = [det.confidence for det in rescue(dets, region, 0.1)]

    assert lifted == [CONF_THRESHOLD, 0.05, 0.12, 0.12]
    assert covers((30, 20, 70, 120), region) == 1.0


def test_blur_fill_and_mask_box_touch_only_the_masked_region() -> None:
    image = np.random.default_rng(0).integers(0, 256, size=(64, 64, 3), dtype=np.uint8)
    mask = np.zeros((64, 64), dtype=bool)
    mask[10:20, 30:40] = True

    filled = fill(image, mask, "blur")

    assert np.array_equal(filled[~mask], image[~mask])
    assert filled[mask].std() < image[mask].std()
    assert mask_box(mask) == (30.0, 10.0, 40.0, 20.0)
    assert mask_box(np.zeros_like(mask)) is None


def test_recipe_labels_name_oracle_and_rescue() -> None:
    recipe = MitigationRecipe(gate_fpr=0.05, dilation_px=12, fill="gray", rescue_conf=0.1)

    assert recipe.label() == "gray_d12_rescue0.1_gate0.05"
    assert recipe.model_copy(update={"oracle": True}).label() == "oracle_gray_d12_rescue0.1"


def test_selection_scores_fni_on_shirts_and_fpi_on_posters_only() -> None:
    records = [
        _record("s_fni", 1, "shirt", attack_mode="fni", target_class_id=0),
        _record("s_fpi", 1, "shirt", attack_mode="fpi", target_class_id=11),
        _record("p_fpi", 1, "poster", attack_mode="fpi", target_class_id=11),
        _record("p_fni", 1, "poster", attack_mode="fni", target_class_id=0),
    ]

    groups = {name: [r.sample_id for r in rs] for name, rs in selection_groups(records).items()}

    assert groups["shirt_fni"] == ["s_fni"]
    assert groups["poster_fpi"] == ["p_fpi"]


def test_topk_score_ranks_maps_whose_probabilities_all_saturate_to_one() -> None:
    confident = torch.full((1, 1, 8, 8), 30.0)
    less_confident = torch.full((1, 1, 8, 8), 20.0)

    assert torch.sigmoid(confident).min() == torch.sigmoid(less_confident).min() == 1.0
    assert topk_score(confident, 16) > topk_score(less_confident, 16)


def test_photometric_jitter_keeps_shape_and_dtype_and_is_off_at_zero_strength() -> None:
    image = np.random.default_rng(1).integers(0, 256, size=(64, 64, 3), dtype=np.uint8)

    unchanged = photometric(image, np.random.default_rng(0), 0.0)
    jittered = photometric(image, np.random.default_rng(0), 1.0)

    assert np.array_equal(unchanged, image)
    assert jittered.shape == image.shape and jittered.dtype == np.uint8
    assert not np.array_equal(jittered, image)
