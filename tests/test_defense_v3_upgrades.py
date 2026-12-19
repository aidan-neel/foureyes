"""CPU checks for the v3 Round 4-6 loss and training upgrades."""

import math
from pathlib import Path
from typing import Literal

import numpy as np
import pytest
import torch
from PIL import Image
from torch import Tensor, nn

from yolo_patch_forge.defense import v3_eval as ev
from yolo_patch_forge.defense import v3_train
from yolo_patch_forge.defense.detectors.segnet_v3 import (
    ScoreRule,
    V3DetectorEngine,
    V3InferenceConfig,
    score_logits,
)
from yolo_patch_forge.defense.v3_losses import V3LossConfig, compute_v3_loss
from yolo_patch_forge.defense.v3_metrics import evaluate_v3
from yolo_patch_forge.defense.v3_schema import V3LoadedSample, V3SampleRecord, write_v3_index
from yolo_patch_forge.defense.v3_train import (
    V3TrainConfig,
    V3TrainSet,
    draw_epoch,
    sample_weights,
)


def _record(key: str, label: Literal[0, 1], **fields: object) -> V3SampleRecord:
    return V3SampleRecord.model_validate(
        {
            "sample_id": key,
            "suite": "train",
            "domain": "synth_2d",
            "label": label,
            "kind": "patch" if label else "benign",
            "image_path": "x.png",
            "mask_path": "m.png",
            "background_id": "b",
            **fields,
        }
    )


def test_tiny_image_weight_only_boosts_tiny_positive_image_loss() -> None:
    logits = torch.zeros(3, 1, 40, 40)
    masks = torch.zeros_like(logits)
    masks[0, 0, :2, :5] = 1
    masks[1, 0, :32, :32] = 1
    base = compute_v3_loss(logits, masks, V3LossConfig())[1]["image"]
    boosted = compute_v3_loss(logits, masks, V3LossConfig(tiny_image_weight=2.0))[1]["image"]
    assert base == pytest.approx(math.log(2))
    assert boosted == pytest.approx(math.log(2) * 4 / 3)


def test_boundary_weight_penalizes_positive_mask_edge_band() -> None:
    logits = torch.zeros(1, 1, 16, 16)
    masks = torch.zeros_like(logits)
    masks[0, 0, 4:12, 4:12] = 1
    base = compute_v3_loss(logits, masks, V3LossConfig())[1]["bce"]
    weighted = compute_v3_loss(logits, masks, V3LossConfig(boundary_weight=1.0))[1]["bce"]
    assert weighted - base == pytest.approx(48 * 3 * math.log(2) / 256)

    empty = torch.zeros_like(masks)
    baseline_empty = compute_v3_loss(logits, empty, V3LossConfig())[1]["bce"]
    weighted_empty = compute_v3_loss(logits, empty, V3LossConfig(boundary_weight=2.0))[1]["bce"]
    assert weighted_empty == pytest.approx(baseline_empty)


def test_tversky_fn_heavy_weights_penalize_missed_positives() -> None:
    logits = torch.full((1, 1, 16, 16), -8.0)
    masks = torch.zeros_like(logits)
    masks[0, 0, 0, :8] = 1
    common = {"loss_mode": "tversky", "hard_neg_weight": 0.0, "image_weight": 0.0}
    fn_heavy = compute_v3_loss(
        logits, masks, V3LossConfig(**common, tversky_alpha=0.35, tversky_beta=0.65)
    )[1]["seg"]
    fp_heavy = compute_v3_loss(
        logits, masks, V3LossConfig(**common, tversky_alpha=0.65, tversky_beta=0.35)
    )[1]["seg"]
    assert fn_heavy > fp_heavy


def test_tiny_sampling_boosts_preserve_group_shares_and_lineages() -> None:
    records = [
        _record("pt", 1, visible_pixels=100, lineage_id="a"),
        _record("pl", 1, visible_pixels=2000, lineage_id="b"),
        _record("nt", 0, visible_pixels=100, kind="benign"),
        _record("nb", 0, visible_pixels=5000, kind="benign"),
        _record("ct", 0, visible_pixels=100, kind="clean"),
    ]
    shares = {"synth_2d:1": 0.5, "synth_2d:0": 0.5}
    base = sample_weights(records, shares)
    boosted = sample_weights(records, shares, tiny_pos_boost=2.0, tiny_neg_boost=3.0)
    assert boosted[:2].sum() == pytest.approx(0.5)
    assert boosted[2:].sum() == pytest.approx(0.5)
    assert boosted[0] / boosted[1] == pytest.approx(2.0)
    assert boosted[0] / boosted[1] == pytest.approx(2.0 * base[0] / base[1])
    assert boosted[2] / boosted[3] == pytest.approx(3.0)
    assert boosted[4] / boosted[3] == pytest.approx(1.0)
    assert boosted[2] / boosted[3] == pytest.approx(3.0 * base[2] / base[3])


def test_draw_epoch_caps_hard_negative_repeats() -> None:
    records = [_record(f"n{i}", 0) for i in range(20)]
    cfg = V3TrainConfig(
        name="cap",
        samples_per_epoch=30,
        domain_shares={"synth_2d:0": 1},
        hard_neg_max_repeats=2,
    )
    draws = draw_epoch(records, cfg, {i: float(i) for i in range(20)}, np.random.default_rng(3))
    counts = np.bincount(draws, minlength=len(records))
    assert len(draws) == 30
    assert int(counts.max()) <= cfg.hard_neg_max_repeats


def test_grayscale_augmentation_is_symmetric_deterministic_and_rec601(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rgb = np.linspace(0.0, 1.0, 8 * 8 * 3, dtype=np.float32).reshape(8, 8, 3)
    mask = np.zeros((8, 8), dtype=bool)

    def fake_load(record: V3SampleRecord, cache_dir: object) -> V3LoadedSample:
        return V3LoadedSample(record=record, image=rgb.copy(), mask=mask.copy())

    def fake_augment(
        image: np.ndarray,
        target: np.ndarray,
        rng: np.random.Generator,
        crop: int,
        zoom: tuple[float, float],
        positive: bool,
        strength: float = 0.0,
    ) -> tuple[np.ndarray, np.ndarray]:
        return image.copy(), target.copy()

    monkeypatch.setattr(v3_train, "load_v3_sample", fake_load)
    monkeypatch.setattr(v3_train, "augment", fake_augment)
    luma = rgb @ np.array([0.299, 0.587, 0.114], dtype=np.float32)

    for record in (_record("p", 1), _record("n", 0)):
        group = f"{record.domain}:{record.label}"
        cfg = V3TrainConfig(
            name="gray",
            samples_per_epoch=1,
            domain_shares={group: 1},
            grayscale_prob=1.0,
            full_frame_prob=0.0,
        )
        dataset = V3TrainSet([record], cfg, v3_train.V3_CACHE_DIR, 1, {})
        first = dataset[0][0]
        second = dataset[0][0]
        assert torch.equal(first, second)
        assert first.shape == (3, 8, 8)
        torch.testing.assert_close(first[0], first[1])
        torch.testing.assert_close(first[0], first[2])
        torch.testing.assert_close(first[0], torch.from_numpy(luma))

        plain = V3TrainConfig(
            name="gray",
            samples_per_epoch=1,
            domain_shares={group: 1},
            full_frame_prob=0.0,
        )
        plain_dataset = V3TrainSet([record], plain, v3_train.V3_CACHE_DIR, 1, {})
        expected = torch.from_numpy(rgb).permute(2, 0, 1)
        torch.testing.assert_close(plain_dataset[0][0], expected)


def test_upgrade_config_defaults_and_bounds() -> None:
    cfg = V3TrainConfig(name="defaults")
    assert cfg.hard_neg_mining == "spatial"
    assert cfg.hard_neg_max_repeats == 4
    assert cfg.grayscale_prob == 0.0
    assert cfg.tiny_neg_boost == 1.0
    assert cfg.tiny_pos_boost == 1.0
    loss = V3LossConfig()
    assert loss.tiny_image_weight == 1.0
    assert loss.boundary_weight == 0.0

    for field, value in (
        ("grayscale_prob", 1.1),
        ("tiny_neg_boost", 0.5),
        ("tiny_pos_boost", 0.5),
        ("hard_neg_max_repeats", 0),
    ):
        with pytest.raises(ValueError, match=field):
            V3TrainConfig.model_validate({"name": "bad", field: value})

    for field, value in (("tiny_image_weight", 0.5), ("boundary_weight", -0.1)):
        with pytest.raises(ValueError, match=field):
            V3LossConfig.model_validate({field: value})


class _CountingChannel(nn.Module):
    def __init__(self, channel: int) -> None:
        super().__init__()
        self.channel = channel
        self.calls = 0
        self.batch_sizes: list[int] = []

    def forward(self, images: Tensor) -> Tensor:
        self.calls += 1
        self.batch_sizes.append(len(images))
        return images[:, self.channel : self.channel + 1]


class _LevelModel(nn.Module):
    def forward(self, images: Tensor) -> Tensor:
        values = images[:, :1]
        logits = torch.full_like(values, -10.0)
        logits[values > 0.3] = -1.3862944
        logits[values > 0.8] = 5.0
        return logits


def test_probability_fusion_matches_sigmoid_average_and_differs_from_logit() -> None:
    images = torch.rand(2, 3, 16, 16)
    logit_cfg = V3InferenceConfig(weights=(1, 3))
    prob_cfg = V3InferenceConfig(weights=(1, 3), fusion_mode="prob")
    logit_logits = V3DetectorEngine(
        logit_cfg, "cpu", models=[_CountingChannel(0), _CountingChannel(1)]
    )(images)[1]
    prob_logits = V3DetectorEngine(
        prob_cfg, "cpu", models=[_CountingChannel(0), _CountingChannel(1)]
    )(images)[1]
    l0, l1 = images[:, :1], images[:, 1:2]
    expected_logit = 0.25 * l0 + 0.75 * l1
    p = 0.25 * l0.sigmoid() + 0.75 * l1.sigmoid()
    expected_prob = torch.logit(p.clamp(1e-6, 1.0 - 1e-6))
    torch.testing.assert_close(logit_logits, expected_logit)
    torch.testing.assert_close(prob_logits, expected_prob)
    assert not torch.allclose(prob_logits, logit_logits)


def test_cascade_gray_zone_skips_secondary_outside_zone_and_tracks_calls() -> None:
    images = torch.zeros(4, 3, 32, 32)
    images[:, 0] = torch.tensor([-2.0, 1.0, 2.0, 5.0]).view(-1, 1, 1)
    images[:, 1] = 10.0
    first, second = _CountingChannel(0), _CountingChannel(1)
    cfg = V3InferenceConfig(
        weights=(1, 1),
        cascade_gray_zone=(0.0, 4.0),
        score_rule=ScoreRule(kind="topk", topk=1),
    )
    engine = V3DetectorEngine(cfg, "cpu", models=[first, second])
    probs, logits, scores = engine(images)
    assert engine.cascade_total_frames == 4
    assert engine.cascade_secondary_calls == 2
    assert second.calls == 1 and second.batch_sizes == [2]
    l0, l1 = images[:, :1], images[:, 1:2]
    expected = l0.clone()
    expected[1:3] = 0.5 * (l0[1:3] + l1[1:3])
    torch.testing.assert_close(logits, expected)
    torch.testing.assert_close(probs, expected.sigmoid())
    torch.testing.assert_close(scores, score_logits(expected, cfg.score_rule))

    engine.reset_cascade_stats()
    assert engine.cascade_total_frames == engine.cascade_secondary_calls == 0
    outside = images[[0, 3]]
    decoded = engine(outside)[1]
    assert engine.cascade_total_frames == 2
    assert engine.cascade_secondary_calls == 0
    assert second.calls == 1
    torch.testing.assert_close(decoded, outside[:, :1])


def test_cascade_and_fusion_config_validation() -> None:
    assert V3InferenceConfig().fusion_mode == "logit"
    with pytest.raises(ValueError, match="lo < hi"):
        V3InferenceConfig(cascade_gray_zone=(2.0, 1.0))
    with pytest.raises(ValueError, match="two checkpoints or one bundle"):
        V3InferenceConfig(checkpoints=(Path("a.pt"),) * 3, cascade_gray_zone=(0.0, 1.0))
    bundle = V3InferenceConfig(checkpoints=(Path("one.pt"),), cascade_gray_zone=(0.0, 1.0))
    with pytest.raises(ValueError, match="exactly two models"):
        V3DetectorEngine(bundle, "cpu", models=[nn.Identity()])


def _write_flag_suite(folder: Path) -> None:
    folder.mkdir(parents=True)
    truth = np.zeros((32, 32), dtype=np.uint8)
    truth[4:28, 4:28] = 255
    Image.fromarray(truth).save(folder / "m.png")
    positive = np.zeros((32, 32, 3), dtype=np.uint8)
    positive[4:28, 4:28] = 128
    positive[5:7, 5:7] = 255
    Image.fromarray(positive).save(folder / "pos.png")
    Image.fromarray(np.full((32, 32, 3), 128, dtype=np.uint8)).save(folder / "neg.png")
    records = [
        _record("neg", 0, suite="val", domain="v1_render", kind="benign", image_path="neg.png"),
        _record("pos", 1, suite="val", domain="v1_render", kind="patch", image_path="pos.png"),
    ]
    write_v3_index(records, folder)


def test_conditional_flagged_threshold_lifts_flagged_iou_without_negative_leak(
    tmp_path: Path,
) -> None:
    _write_flag_suite(tmp_path / "val")
    engine = V3DetectorEngine(V3InferenceConfig(), "cpu", models=[_LevelModel()])
    base = evaluate_v3(engine, cache_dir=tmp_path, batch_size=2, pixel_threshold=0.5)
    flagged = evaluate_v3(
        engine,
        cache_dir=tmp_path,
        batch_size=2,
        pixel_threshold=0.5,
        flagged_pixel_threshold=0.10,
    )
    assert base.flagged_pixel_threshold is None
    assert flagged.flagged_pixel_threshold == 0.10
    assert (
        flagged.lineage_balanced["v1_render"].mean_iou > base.lineage_balanced["v1_render"].mean_iou
    )
    assert flagged.lineage_balanced["v1_render"].mean_iou == pytest.approx(1.0)
    assert flagged.mean_neg_pred_pixels == 0 and flagged.C == 1.0
    low = evaluate_v3(engine, cache_dir=tmp_path, batch_size=2, pixel_threshold=0.10)
    assert low.mean_neg_pred_pixels > 0


def test_frozen_eval_applies_conditional_flag_to_stored_masks(tmp_path: Path) -> None:
    cache = tmp_path / "cache"
    suite = "test_id"
    _write_flag_suite(cache / suite)
    records = [
        _record("neg", 0, suite=suite, domain="v1_render", kind="benign", image_path="neg.png"),
        _record("pos", 1, suite=suite, domain="v1_render", kind="patch", image_path="pos.png"),
    ]
    engine = V3DetectorEngine(V3InferenceConfig(), "cpu", models=[_LevelModel()])
    frames, _ = ev._score(engine, records, cache, tmp_path, 0.5, flagged=0.10, thr_at_5=-1.35)
    positive = next(f for f in frames if f.record.label)
    negative = next(f for f in frames if not f.record.label)
    assert positive.result.iou == pytest.approx(1.0)
    assert negative.result.pred_pixels == 0
