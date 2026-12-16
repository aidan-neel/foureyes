"""CPU checks for the Round 7 v3 training and inference upgrades."""

import importlib.util
from pathlib import Path
from types import SimpleNamespace
from typing import Literal

import numpy as np
import pytest
import torch
from torch import Tensor, nn

from yolo_patch_forge.defense import v3_mitigation as mit
from yolo_patch_forge.defense import v3_train
from yolo_patch_forge.defense.detectors.segnet_v3 import (
    PatchSegNetV3,
    ScoreRule,
    V3DetectorEngine,
    V3InferenceConfig,
    pool_peaks,
    score_logits,
)
from yolo_patch_forge.defense.detectors.v3_roi_refine import RoiRefineConfig, _window
from yolo_patch_forge.defense.detectors.v3_signals import YOLO_WEIGHTS
from yolo_patch_forge.defense.v3_metrics import (
    V3SampleResult,
    format_v3_val_report,
    v3_val_report,
)
from yolo_patch_forge.defense.v3_schema import V3LoadedSample, V3SampleRecord
from yolo_patch_forge.defense.v3_train import V3TrainConfig, V3TrainSet, draw_epoch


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


def test_flat_top_roi_window_shape_and_config_defaults() -> None:
    cfg = RoiRefineConfig()
    assert cfg.window_kind == "flat_top"
    assert cfg.skip_yolo_on_roi is True

    flat = _window(100, "flat_top", torch.device("cpu"))
    hann = _window(100, "hann", torch.device("cpu"))
    torch.testing.assert_close(flat[20:80, 20:80], torch.ones(60, 60))
    assert flat[0, 50] == pytest.approx(0.0)
    assert 0.0 < flat[5, 50] < 1.0
    assert flat[5, 50] > hann[5, 50] > 0.0
    assert flat[50, 5] == pytest.approx(flat[5, 50])

    axis = torch.hann_window(100, periodic=False)
    torch.testing.assert_close(hann, torch.outer(axis, axis))
    with pytest.raises(ValueError, match="window_kind"):
        RoiRefineConfig(window_kind="triangle")


class _ZoomSpy(PatchSegNetV3):
    def __init__(self) -> None:
        nn.Module.__init__(self)
        self.use_recon_ae = False
        self.use_yolo_anomaly = False
        self.calls: list[tuple[tuple[int, ...], bool]] = []

    def forward(self, images: Tensor, *, skip_yolo: bool = False) -> Tensor:
        self.calls.append((tuple(images.shape), skip_yolo))
        if images.shape[-1] == 64:
            return images[:, 1:2] * 2 + 1

        return images[:, :1]


def test_roi_refine_propagates_skip_yolo_to_zoom_crops() -> None:
    spy = _ZoomSpy()
    roi = RoiRefineConfig(crop_size=32, roi_input_size=64, trigger_prob=0.06, max_rois=1)
    engine = V3DetectorEngine(V3InferenceConfig(roi_refine=roi), "cpu", models=[spy])
    images = torch.zeros(1, 3, 96, 128)
    images[:, 0] = 2.0
    engine(images)

    assert [call[1] for call in spy.calls] == [False, True]
    assert spy.calls[-1][0] == (1, 3, 64, 64)


class _CountingExtractor:
    def __init__(self) -> None:
        self.calls = 0

    def __call__(self, images: Tensor) -> Tensor:
        self.calls += 1
        return images.new_zeros((len(images), 18, 8, 8))


@torch.inference_mode()
def test_model_forward_skip_yolo_skips_extractor() -> None:
    model = PatchSegNetV3("lraspp_mnv3", pretrained_backbone=False, use_yolo_anomaly=True)
    extractor = _CountingExtractor()
    model.yolo_extractor = extractor  # type: ignore[assignment]
    model.eval()
    images = torch.rand(1, 3, 64, 64)

    model(images, skip_yolo=True)
    assert extractor.calls == 0
    model(images)
    assert extractor.calls == 1


class _FakeYoloModel(nn.Module):
    def __init__(self, extractor: object | None = None) -> None:
        super().__init__()
        self.use_yolo_anomaly = True
        self.use_recon_ae = False
        self.yolo_extractor = extractor


class _DummyExtractor:
    weights_path = YOLO_WEIGHTS


def test_engine_shares_yolo_extractor_across_models() -> None:
    extractor = _DummyExtractor()
    first = _FakeYoloModel(extractor)
    second = _FakeYoloModel()
    V3DetectorEngine(V3InferenceConfig(), "cpu", models=[first, second])

    assert first.yolo_extractor is extractor
    assert second.yolo_extractor is extractor


def test_pool12_score_rule() -> None:
    logits = torch.zeros(1, 1, 40, 40)
    logits[0, 0, 10:22, 10:22] = 5.0
    rule = ScoreRule(kind="pool12")
    scores = score_logits(logits, rule)
    torch.testing.assert_close(scores, pool_peaks(logits, (12,))[:, 0])
    assert scores.item() == pytest.approx(5.0)


def test_down_up_prob_applies_identically_to_positive_and_negative(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    rgb = np.random.default_rng(0).random((8, 8, 3), dtype=np.float32)
    mask = np.zeros((8, 8), dtype=bool)
    mask[2:5, 3:6] = True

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
    outputs = []

    for record in (_record("pos", 1), _record("neg", 0)):
        group = f"{record.domain}:{record.label}"
        cfg = V3TrainConfig(
            name="downup",
            samples_per_epoch=1,
            domain_shares={group: 1},
            full_frame_prob=0.0,
            down_up_prob=1.0,
        )
        dataset = V3TrainSet([record], cfg, tmp_path, 1, {})
        first, first_mask, index = dataset[0]
        assert index == 0 and torch.equal(first, dataset[0][0])
        expected = mask if record.label else np.zeros_like(mask)
        torch.testing.assert_close(first_mask, torch.from_numpy(expected)[None])
        outputs.append(first)

    torch.testing.assert_close(outputs[0], outputs[1])
    assert not torch.allclose(outputs[0], torch.from_numpy(rgb).permute(2, 0, 1))


def test_photoreal_real_sampling_targets_v5_and_group_share() -> None:
    modes = ("v5", "v4", "poster_handheld", "poster_wall", "cloth_v2")
    records = []

    for mode in modes:
        for lineage in range(3):
            for rep in range(2):
                records.append(
                    _record(
                        f"pr_{mode}_{lineage}_{rep}",
                        1,
                        domain="photoreal",
                        view_id=f"photoreal_real:{mode}",
                        lineage_id=f"{mode}-lin-{lineage}",
                    )
                )

    records += [_record(f"base_pos_{i}", 1) for i in range(30)]
    records += [_record(f"base_neg_{i}", 0, kind="benign") for i in range(100)]
    cfg = V3TrainConfig(
        name="photoreal-real",
        samples_per_epoch=8000,
        domain_shares={"synth_2d:1": 0.46, "synth_2d:0": 0.46},
        photoreal_real_pos_share=0.08,
        photoreal_real_v5_frac=0.5,
        hard_neg_replay_frac=0.0,
    )
    draws = draw_epoch(records, cfg, {}, np.random.default_rng(11))
    drawn = [records[int(index)] for index in draws]
    real_pos = [r for r in drawn if (r.view_id or "").startswith("photoreal_real:")]
    v5 = [r for r in real_pos if r.view_id == "photoreal_real:v5"]

    assert len(real_pos) / len(drawn) == pytest.approx(0.08, abs=0.015)
    assert len(v5) / len(real_pos) == pytest.approx(0.5, abs=0.05)


class _FakeEngine:
    def __call__(self, images: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        maps = torch.zeros((2, 1, 4, 4))
        maps[:, :, 1, 1] = 0.3
        scores = torch.tensor([5.0, 1.0])
        return maps, maps.clamp(1e-6, 1.0 - 1e-6).logit(), scores


def test_val_detector_applies_flagged_threshold_only_to_flagged_frames() -> None:
    images = torch.zeros(2, 3, 4, 4)
    flagged = mit._ValDetector(_FakeEngine(), 0.5, 0.2, 3.0)
    maps, _ = flagged.outputs(images)
    assert maps[0, 0, 1, 1] == 1.0 and maps[0].sum() == 1.0
    assert maps[1].sum() == 0.0

    plain = mit._ValDetector(_FakeEngine(), 0.5)
    maps, _ = plain.outputs(images)
    assert maps.sum() == 0.0


def test_select_mitigation_passes_flagged_pixel_threshold(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    captured: dict[str, object] = {}

    class _DetectorSpy:
        def __init__(
            self,
            engine: object,
            pixel_threshold: float,
            flagged_pixel_threshold: float | None = None,
            thr_at_5: float | None = None,
        ) -> None:
            captured.update(
                pixel=pixel_threshold,
                flagged=flagged_pixel_threshold,
                thr=thr_at_5,
            )

    class _BankSpy:
        def __init__(self, *args: object) -> None:
            pass

    def fake_outcomes(*args: object) -> list[dict[str, object]]:
        return [{} for _ in args[5]]

    monkeypatch.setattr(mit, "_val_selection_samples", lambda cache: [])
    monkeypatch.setattr(
        mit, "selection_records", lambda paired: [SimpleNamespace(label=0, sample_id="neg")]
    )
    monkeypatch.setattr(mit, "selection_groups", lambda records: {"v1_fni": [SimpleNamespace()]})
    monkeypatch.setattr(mit, "_ValDetector", _DetectorSpy)
    monkeypatch.setattr(mit, "_ValBank", _BankSpy)
    monkeypatch.setattr(mit, "collect_outcomes", fake_outcomes)
    monkeypatch.setattr(
        mit,
        "score_recipe",
        lambda recipe, groups, negatives, outcome: mit.RecipeVal(
            recipe=recipe, objective=0.0, attacks={}, negatives_cost=[], negative_flagged_rate=0.0
        ),
    )
    val = SimpleNamespace(
        pixel_threshold=0.5, flagged_pixel_threshold=0.2, thr_at_1=1.0, thr_at_5=3.0
    )
    best, trials = mit.select_mitigation(
        SimpleNamespace(device="cpu"),
        val,
        tmp_path,
        tmp_path,
        flagged_pixel_threshold=0.2,
        thr_at_5=3.0,
    )

    assert captured == {"pixel": 0.5, "flagged": 0.2, "thr": 3.0}
    assert best.recipe in [trial.recipe for trial in trials]
    assert len(trials) == len(mit.RECIPES) + 1


def test_format_v3_val_report_prints_pre_penalty_j() -> None:
    records = [
        _record("n", 0, suite="val", domain="v1_render", kind="benign"),
        _record("p", 1, suite="val", domain="v1_render", lineage_id="l"),
    ]
    results = [
        V3SampleResult(sample_id="n", score=0.0, iou=None, pred_pixels=0, fp_pixels_outside_gt=0),
        V3SampleResult(sample_id="p", score=2.0, iou=0.5, pred_pixels=10, fp_pixels_outside_gt=0),
    ]
    report = v3_val_report(records, results)
    text = format_v3_val_report(report)
    assert f"preP={report.J + report.P:.5f}" in text


def test_train_script_exposes_new_flags() -> None:
    path = Path(__file__).resolve().parents[1] / "scripts" / "defense_v3_train.py"
    spec = importlib.util.spec_from_file_location("defense_v3_train", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    train_args = module._parser().parse_args(
        [
            "train",
            "--name",
            "flags",
            "--down-up-prob",
            "0.25",
            "--photoreal-real-pos-share",
            "0.08",
            "--photoreal-real-neg-share",
            "0.04",
            "--photoreal-real-v5-frac",
            "0.5",
        ]
    )
    cfg = V3TrainConfig.model_validate(
        {
            "name": "flags",
            "down_up_prob": train_args.down_up_prob,
            "photoreal_real_pos_share": train_args.photoreal_real_pos_share,
            "photoreal_real_neg_share": train_args.photoreal_real_neg_share,
            "photoreal_real_v5_frac": train_args.photoreal_real_v5_frac,
        }
    )
    assert cfg.down_up_prob == 0.25 and cfg.photoreal_real_pos_share == 0.08
    eval_args = module._parser().parse_args(
        [
            "eval-val",
            "--checkpoints",
            "m.pt",
            "--roi-window-kind",
            "hann",
            "--no-skip-yolo-on-roi",
        ]
    )
    assert eval_args.window_kind == "hann" and eval_args.skip_yolo_on_roi is False
    roi = module._roi_options(eval_args)[0]
    assert roi is not None and roi.window_kind == "hann" and roi.skip_yolo_on_roi is False


def test_svd80_fill_reduces_rank_inside_mask_only() -> None:
    from yolo_patch_forge.defense.mitigate import fill

    rng = np.random.default_rng(11)
    img = rng.integers(0, 256, size=(64, 64, 3), dtype=np.uint8)
    mask = np.zeros((64, 64), dtype=bool)
    mask[12:44, 16:48] = True

    out = fill(img, mask, "svd80")
    assert out.shape == img.shape and out.dtype == np.uint8
    assert np.array_equal(out[~mask], img[~mask])
    assert not np.array_equal(out[mask], img[mask])

    s_before = np.linalg.svd(img[12:44, 16:48, 0].astype(np.float32), compute_uv=False)
    s_after = np.linalg.svd(out[12:44, 16:48, 0].astype(np.float32), compute_uv=False)
    keep = max(1, int(round(32 * 0.20)))
    assert float((s_after[keep:] ** 2).sum()) < 0.02 * float((s_before[keep:] ** 2).sum())
