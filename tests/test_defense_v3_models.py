"""Offline v3 segmentation, validation and training checks."""

import json
from collections.abc import Iterator
from pathlib import Path
from typing import Literal, get_args

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from PIL import Image
from torch import Tensor, nn

from yolo_patch_forge.defense.detectors.segnet import PatchSegNet, save_segnet
from yolo_patch_forge.defense.detectors.segnet_v3 import (
    PatchSegNetV3,
    ScoreRule,
    V3DetectorEngine,
    V3InferenceConfig,
    V3SegArch,
    load_v3_checkpoint,
    save_v3_checkpoint,
    score_logits,
)
from yolo_patch_forge.defense.detectors.v3_roi_refine import RoiRefineConfig, refine_logits_roi
from yolo_patch_forge.defense.detectors.v3_signals import (
    ForensicDiscrepancyBranch,
    YoloAnomalyExtractor,
)
from yolo_patch_forge.defense.v3_losses import V3LossConfig, compute_v3_loss
from yolo_patch_forge.defense.v3_metrics import (
    V3SampleResult,
    evaluate_v3,
    format_v3_val_report,
    v3_val_report,
)
from yolo_patch_forge.defense.v3_schema import POSITIVE_VAL_DOMAINS, V3SampleRecord, write_v3_index
from yolo_patch_forge.defense.v3_train import (
    V3TrainConfig,
    V3TrainSet,
    draw_epoch,
    sample_weights,
    train_v3,
)


def _record(key: str, label: Literal[0, 1], **fields: object) -> V3SampleRecord:
    return V3SampleRecord.model_validate(
        {
            "sample_id": key,
            "suite": "val",
            "domain": "synth_2d",
            "label": label,
            "kind": "patch" if label else "benign",
            "image_path": "x.png",
            "mask_path": "m.png",
            "background_id": "b",
            **fields,
        }
    )


def _result(key: str, score: float, iou: float | None = None, pixels: int = 0) -> V3SampleResult:
    return V3SampleResult(
        sample_id=key, score=score, iou=iou, pred_pixels=pixels, fp_pixels_outside_gt=pixels
    )


def test_threshold_excludes_tied_negatives_on_float32_detector_outputs() -> None:
    records = [_record("p", 1), _record("a", 0), _record("b", 0)]
    results = [_result("p", 2, 1), _result("a", 1), _result("b", 1)]
    report = v3_val_report(records, results)
    decisions = torch.ones(2, dtype=torch.float32) >= report.thr_at_1

    assert decisions.float().mean().item() == report.pooled.fpr_at_1 == 0


@pytest.fixture(scope="module", autouse=True)
def _cpu_threads() -> Iterator[None]:
    previous = torch.get_num_threads()
    torch.set_num_threads(2)

    try:
        yield
    finally:
        torch.set_num_threads(previous)


@pytest.mark.parametrize("arch", get_args(V3SegArch))
@torch.no_grad()
def test_segmenters_preserve_odd_sizes_and_partition_parameters(arch: V3SegArch) -> None:
    model = PatchSegNetV3(arch, pretrained_backbone=False, use_highpass=True).eval()
    images = torch.rand(1, 3, 65, 79)
    logits = model(images)
    assert logits.shape == (1, 1, 65, 79)
    assert logits.isfinite().all()

    backbone = set(model.backbone_parameters())
    decoder = set(model.decoder_parameters())
    assert backbone and decoder and not backbone & decoder
    assert backbone | decoder == set(model.parameters())

    model.highpass = None
    torch.testing.assert_close(model(images), logits)


@torch.no_grad()
def test_checkpoint_loader_preserves_v2_and_v3_logits(tmp_path: Path) -> None:
    x = torch.rand(1, 3, 64, 64)
    path = tmp_path / "model.pt"
    baseline = PatchSegNet(pretrained_backbone=False).eval()
    save_segnet(baseline, path)
    torch.testing.assert_close(load_v3_checkpoint(path, "cpu")(x), baseline(x))

    model = PatchSegNetV3("lraspp_mnv3", pretrained_backbone=False, use_highpass=True).eval()
    save_v3_checkpoint(path, model, {"epoch": 2})
    torch.testing.assert_close(load_v3_checkpoint(path, "cpu")(x), model(x))


def test_spatial_scores_distinguish_isolated_peaks_from_connected_support() -> None:
    x = torch.full((2, 1, 32, 32), -10.0)
    x[0, 0, 5, 4] = 100
    x[1, 0, 3:19, 4:20] = 4
    assert score_logits(x, ScoreRule(kind="topk", topk=1)).tolist() == [100, 4]

    for rule in (ScoreRule(), ScoreRule(kind="cc_topk")):
        a, b = score_logits(x, rule)
        assert a < b == 4

    calibrated = ScoreRule(kind="multiscale_pool", neg_mean=[2, 0, 1], neg_std=[1, 4, 1])
    assert score_logits(x, calibrated)[1].item() == pytest.approx(2)


class _Channel(nn.Module):
    def __init__(self, channel: int) -> None:
        super().__init__()
        self.channel = channel

    def forward(self, x: Tensor) -> Tensor:
        return x[:, self.channel : self.channel + 1]


def test_ensemble_aligns_tta_before_weighted_logit_average() -> None:
    cfg = V3InferenceConfig(scales=(1, 1.5), hflip=True, weights=(1, 3))
    engine = V3DetectorEngine(cfg, "cpu", models=[_Channel(0), _Channel(1)])
    images = torch.rand(2, 3, 32, 48)
    probs, logits, scores = engine(images)
    base = (images[:, :1] + 3 * images[:, 1:2]) / 4
    large = F.interpolate(base, scale_factor=1.5, mode="bilinear")
    expected = (base + F.interpolate(large, size=(32, 48), mode="bilinear")) / 2

    torch.testing.assert_close(logits, expected)
    torch.testing.assert_close(probs, expected.sigmoid())
    torch.testing.assert_close(scores, score_logits(expected, cfg.score_rule))


@pytest.mark.parametrize("mode", ["dice", "tversky"])
def test_loss_uses_visible_masks_and_hard_background_in_both_classes(
    mode: Literal["dice", "tversky"],
) -> None:
    x = torch.zeros(2, 1, 16, 16, dtype=torch.bfloat16)
    x[0, 0, 0, 0] = 6
    x[0, 0, 1, 0] = 3
    x[1, 0, 1, 0] = 5
    mask = torch.zeros_like(x)
    mask[0, 0, 0, :8] = 1
    mask[1, 0, 0, :7] = 1
    cfg = V3LossConfig(loss_mode=mode, hard_neg_topk=1)
    total, parts = compute_v3_loss(x.requires_grad_(), mask, cfg)
    assert total.dtype == torch.float32
    assert parts["hard_neg"] == pytest.approx(F.softplus(torch.tensor([3.0, 5.0])).mean().item())
    assert parts["seg"] == pytest.approx(compute_v3_loss(x[:1], mask[:1], cfg)[1]["seg"])
    peaks = torch.tensor([9 / 64, 5 / 64])
    expected = F.binary_cross_entropy_with_logits(peaks, torch.tensor([1.0, 0.0]))
    assert parts["image"] == pytest.approx(expected.item())

    total.backward()
    assert x.grad is not None and x.grad.isfinite().all()


def test_loss_handles_no_visible_patch_or_insufficient_background() -> None:
    x = torch.zeros(2, 1, 8, 8)
    masks = torch.zeros_like(x)
    assert compute_v3_loss(x, masks, V3LossConfig())[1]["seg"] == 0

    masks[0] = 1
    masks[1, 0, :7] = 1
    _, parts = compute_v3_loss(x, masks, V3LossConfig())
    assert parts["hard_neg"] == pytest.approx(np.log(2) / 2)


def test_selection_gives_equal_weight_to_lineages_and_calibrates_by_negative_domain() -> None:
    records, results = [], []

    for domain, count in (("synth_2d", 500), ("clean_coco", 50)):
        for i in range(count):
            key = f"{domain}{i}"
            score = 100 - i if domain == "clean_coco" else 0
            records.append(_record(key, 0, domain=domain, is_unseen_benign=i == 0))
            results.append(_result(key, score, pixels=64 if i == 0 else 0))

    for d in POSITIVE_VAL_DOMAINS:
        for i in range(3):
            key = f"{d}p{i}"
            records.append(_record(key, 1, domain=d, lineage_id=str(i // 2), visible_pixels=8))
            results.append(_result(key, 101 if i < 2 else -1, float(i < 2)))

    report = v3_val_report(records, results[::-1])
    assert report.pooled.fpr_at_1 == pytest.approx(1 / 550)
    assert report.clean_coco and report.clean_coco.fpr_at_5 == 0.1
    assert report.val_unseen_benign and report.val_unseen_benign.fpr_at_1 == 0.5
    assert report.sample_weighted["synth_2d"].tpr_at_1 == pytest.approx(2 / 3)
    assert report.lineage_balanced["synth_2d"].tpr_at_1 == 0.5
    assert report.lineage_balanced["photoreal"].fpr_at_1 == 0.02
    assert pytest.approx(0.13) == report.P
    assert pytest.approx(0.85 * 0.5 + 0.1 * 2 / 3 + 0.05 * 548 / 550 - 0.13) == report.J
    assert "val_unseen_benign" in format_v3_val_report(report)


def test_sampling_balances_lineages_and_replays_only_training_negatives() -> None:
    positives = [_record(str(i), 1, suite="train", lineage_id=str(i // 10)) for i in range(11)]
    negatives = [_record(f"n{i}", 0, suite="train") for i in range(100)]
    records = positives + negatives
    weights = sample_weights(records, {"synth_2d:1": 0.5, "synth_2d:0": 0.5})
    assert weights[:10].sum() == pytest.approx(weights[10])
    assert weights[11:].sum() == pytest.approx(0.5)

    cfg = V3TrainConfig(name="test", samples_per_epoch=100, domain_shares={"synth_2d:0": 1})
    hard = {i: float(i) for i in range(len(records))}
    draws = draw_epoch(records, cfg, hard, np.random.default_rng(4))
    assert set(range(91, 111)).issubset(draws)
    assert min(draws) >= 11

    with pytest.raises(ValueError, match="train records only"):
        draw_epoch([_record("val", 0)], cfg, {}, np.random.default_rng(4))


def test_training_saves_ema_and_caches_calibrated_validation_logits(tmp_path: Path) -> None:
    cache = tmp_path / "cache"
    for suite in ("train", "val"):
        records = [_record("n", 0, suite=suite), _record("p", 1, suite=suite)]
        folder = cache / suite
        write_v3_index(records, folder)
        Image.new("RGB", (64, 64), "white").save(folder / "x.png")
        Image.new("L", (64, 64), 255).save(folder / "m.png")

    cfg = V3TrainConfig(
        name="smoke",
        arch="lraspp_mnv3",
        pretrained_backbone=False,
        epochs=1,
        samples_per_epoch=5,
        grad_accum_steps=2,
        crop_size=48,
        full_frame_size=64,
        domain_shares={"synth_2d:0": 1},
        num_workers=0,
    )
    dataset = V3TrainSet([_record("n", 0, suite="train")], cfg, cache, 1, {})
    assert not dataset[0][1].any()
    assert dataset[0][0].shape == dataset[1][0].shape

    run = train_v3(cfg, cache, "cpu", tmp_path)
    assert (run / "last.pt").exists()
    history = json.loads((run / "history.jsonl").read_text())
    assert history["val"]["J"] == json.loads((run / "meta.json").read_text())["best_J"]
    inference = V3InferenceConfig(
        checkpoints=(run / "best_ema.pt",), score_rule=ScoreRule(kind="multiscale_pool")
    )
    engine = V3DetectorEngine(inference, "cpu")
    report = evaluate_v3(engine, cache_dir=cache, logits_cache=tmp_path / "maps")
    assert report.score_rule and report.score_rule.neg_mean is not None
    assert list((tmp_path / "maps").rglob("*.pt"))
    assert report == evaluate_v3(engine, cache_dir=cache, logits_cache=tmp_path / "maps")


class _MockDetector(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.scale = nn.Parameter(torch.ones(()))
        self.reverse = False

    def forward(self, images: Tensor) -> tuple[list[Tensor], list[Tensor]]:
        assert not self.training and not torch.is_grad_enabled()
        pyramid = [F.avg_pool2d(images * self.scale, s) for s in (8, 16, 32)]
        logits = [(x - 0.5) * 32 for x in pyramid]
        scores = [x.flip(1) if self.reverse else x for x in logits]

        return pyramid[:2], scores


def test_forensics_is_local_bounded_and_differentiable() -> None:
    branch = ForensicDiscrepancyBranch()
    images = torch.full((2, 3, 129, 131), 0.5)
    images[1, :, 48:72, 48:72] = torch.rand(3, 24, 24)
    maps = branch(images.requires_grad_())

    assert maps.shape == (2, branch.channels, 33, 33)
    assert maps[0].abs().max() < 1e-4
    patch_peaks = maps[1, :, 12:18, 12:18].abs().amax((1, 2))
    assert patch_peaks.min() > 0.5
    assert maps[1, :, -4:, -4:].abs().max() < 1e-4
    assert maps.abs().max() <= 3

    maps.square().mean().backward()
    assert images.grad is not None and images.grad.isfinite().all()


def test_anomaly_maps_ignore_class_order_and_other_images() -> None:
    detector = _MockDetector()
    extract = YoloAnomalyExtractor(detector=detector)
    images = torch.rand(2, 3, 77, 65, requires_grad=True)
    maps = extract(images)
    assert maps.shape == (2, extract.channels, 10, 9)
    assert not maps.requires_grad and not detector.scale.requires_grad
    assert maps.abs().max() <= 3
    assert maps[:, :6].std() > 0.1 and maps[:, 6:].std() > 0.1

    detector.reverse = True
    torch.testing.assert_close(extract(images[:1]), maps[:1], atol=1e-4, rtol=1e-4)


def test_hybrid_starts_at_rgb_and_roundtrips_without_detector_weights(tmp_path: Path) -> None:
    model = PatchSegNetV3(
        "lraspp_mnv3", pretrained_backbone=False, use_forensics=True, use_yolo_anomaly=True
    ).eval()
    detector = _MockDetector()
    model.yolo_extractor = YoloAnomalyExtractor(detector=detector)
    assert detector.scale not in set(model.parameters())
    images = torch.rand(2, 3, 64, 64)
    logits = model(images)
    baseline = model.net((images - model.mean) / model.std)["out"]
    torch.testing.assert_close(logits, baseline, rtol=0, atol=0)
    logits.square().mean().backward()

    for projection in (model.forensic_proj, model.yolo_proj):
        assert projection is not None
        assert projection.gamma.grad is not None and projection.gamma.grad.abs() > 0
        with torch.no_grad():
            projection.gamma.fill_(1.0)

    path = tmp_path / "hybrid.pt"
    save_v3_checkpoint(path, model)
    restored = load_v3_checkpoint(path, "cpu")
    assert isinstance(restored, PatchSegNetV3)
    assert restored.use_forensics and restored.use_yolo_anomaly
    assert restored.yolo_extractor is None
    restored.yolo_extractor = model.yolo_extractor
    torch.testing.assert_close(restored(images), model(images))
    assert not torch.allclose(model(images), baseline)


def test_training_drops_entire_yolo_modality_per_sample_only() -> None:
    model = PatchSegNetV3("lraspp_mnv3", pretrained_backbone=False, use_yolo_anomaly=True)
    model.yolo_extractor = YoloAnomalyExtractor(detector=_MockDetector())
    torch.manual_seed(7)
    images = torch.rand(16, 3, 64, 64)
    full = model.eval()._anomalies(images)
    masked = model.train()._anomalies(images)
    kept = masked.abs().sum((1, 2, 3)) > 0

    assert 0 < kept.sum() < len(images)
    torch.testing.assert_close(masked[kept], full[kept])
    assert not masked[~kept].any()


class _ZoomModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.shapes: list[torch.Size] = []

    def forward(self, images: Tensor) -> Tensor:
        self.shapes.append(images.shape)
        if images.shape[-1] == 64:
            return images[:, 1:2]

        return images[:, :1]


def test_roi_skips_clean_frames_and_batches_disjoint_peaks_with_hann_blending() -> None:
    model = _ZoomModel()
    roi = RoiRefineConfig(crop_size=32, roi_input_size=64)
    engine = V3DetectorEngine(V3InferenceConfig(roi_refine=roi), "cpu", models=[model])
    images = torch.full((2, 3, 96, 128), -10.0)
    clean = engine(images)[1]
    torch.testing.assert_close(clean, images[:, :1])
    assert model.shapes == [(2, 3, 96, 128)]

    images[1, 0, 20:28, 20:28] = 6
    images[1, 0, 20:28, 36:44] = 5
    images[1, 0, 68:76, 92:100] = 4
    images[1, 0, 68:76, 20:28] = 3
    images[1, 1] = -5
    images[1, 1, 56:, 80:] = 10
    probs, logits, scores = engine(images)

    assert model.shapes[1:] == [(2, 3, 96, 128), (2, 3, 64, 64)]
    torch.testing.assert_close(logits[0], clean[0])
    assert logits[1, 0, 24, 24] < 0
    assert logits[1, 0, 72, 96] > 7
    assert logits[1, 0, 72, 24] == 3
    assert logits[1, 0, 24, 40] == 5
    assert logits[1, 0, 8, 24] == -10
    assert -10 < logits[1, 0, 9, 24] < -9
    torch.testing.assert_close(probs, logits.sigmoid())
    torch.testing.assert_close(scores, score_logits(logits, engine.config.score_rule))


def test_roi_expands_wide_blobs_clamps_edges_and_preserves_coarse_input() -> None:
    cfg = RoiRefineConfig(crop_size=16, roi_input_size=64, max_rois=1)
    engine = V3DetectorEngine(
        V3InferenceConfig(weights=(1, 3)), "cpu", models=[_Channel(0), _Channel(1)]
    )
    images = torch.zeros(1, 3, 81, 107)
    images[:, 1] = 8
    coarse = torch.full_like(images[:, :1], -10)
    coarse[:, :, :12, :48] = 2
    coarse[:, :, 70:, 96:] = 1
    original = coarse.clone()
    refined = refine_logits_roi(engine, images, coarse, cfg)

    torch.testing.assert_close(coarse, original)
    assert refined[0, 0, 30, 30] == pytest.approx(0.4, abs=0.03)
    assert refined[0, 0, 75, 102] == 1
    assert refined[0, 0, 0, 15] == 2
    assert refined[0, 0, 30, 59] == -10


def test_roi_config_rejects_invalid_screen_and_blend_parameters() -> None:
    for field, value in (("max_rois", 0), ("trigger_prob", 1), ("blend_alpha", -0.1)):
        with pytest.raises(ValueError, match=field):
            RoiRefineConfig.model_validate({field: value})
