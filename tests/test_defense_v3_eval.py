"""Offline checks for the reconstruction signal and final evaluation."""

from collections.abc import Iterator, Sequence
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from yolo_patch_forge.defense import v3_eval as ev
from yolo_patch_forge.defense import v3_mitigation as mit
from yolo_patch_forge.defense.detectors.segnet_v3 import (
    PatchSegNetV3,
    V3DetectorEngine,
    V3InferenceConfig,
    save_v3_checkpoint,
)
from yolo_patch_forge.defense.detectors.v3_recon_ae import (
    CleanReconAE,
    ReconAEExtractor,
    mask_blocks,
    reconstruction_loss,
)
from yolo_patch_forge.defense.v3_schema import V3SampleRecord, write_v3_index
from yolo_patch_forge.models.yolo_adapter import Detection


def test_clean_reconstruction_preserves_odd_shape_and_learns_from_block_means() -> None:
    x = torch.rand(2, 3, 65, 79)
    masked = mask_blocks(x, probability=1)
    torch.testing.assert_close(masked[:, :, 0, 0], x[:, :, :16, :16].mean((2, 3)))
    model = CleanReconAE()
    output = model(masked)
    assert output.shape == x.shape
    loss = reconstruction_loss(output, x)
    loss.backward()
    assert loss.isfinite() and all(p.grad is not None for p in model.parameters())

    extractor = ReconAEExtractor(model=model)
    features = extractor(x.requires_grad_())
    assert not features.requires_grad
    assert features.shape == (2, 4, 33, 40)
    assert features[:, :3].abs().max() <= 3
    assert extractor.ae_anomaly_score(x).isfinite().all()


@torch.no_grad()
def test_external_ae_projection_drops_out_and_roundtrips_without_weights(tmp_path: Path) -> None:
    ae = tmp_path / "ae.pt"
    torch.save({"state_dict": CleanReconAE().state_dict()}, ae)
    model = PatchSegNetV3(
        "lraspp_mnv3", False, use_recon_ae=True, recon_ae_checkpoint=ae, aux_dropout_prob=1
    )
    x = torch.rand(2, 3, 64, 64)
    assert model.recon_proj is not None
    baseline = model.train()(x)
    model.recon_proj.gamma.fill_(1)
    torch.testing.assert_close(model(x), baseline)
    assert model.recon_extractor is not None
    assert not set(model.parameters()) & set(model.recon_extractor.model.parameters())

    checkpoint = tmp_path / "seg.pt"
    save_v3_checkpoint(checkpoint, model)
    payload = torch.load(checkpoint, weights_only=True)
    assert payload["use_recon_ae"] and "recon_ae_checkpoint" not in payload
    cfg = V3InferenceConfig(checkpoints=(checkpoint,), use_recon_ae=True)
    with pytest.raises(ValueError, match="recon_ae_checkpoint"):
        V3DetectorEngine(cfg, "cpu")

    cfg.recon_ae_checkpoint = ae
    engine = V3DetectorEngine(cfg, "cpu")
    expected = model.eval()(x)
    torch.testing.assert_close(engine(x)[1], expected, atol=1e-5, rtol=1e-4)
    model.recon_proj.gamma.zero_()
    assert not torch.allclose(model(x), expected)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA timing needs a GPU")
@torch.inference_mode()
def test_ae_cuda_bf16_frame_latency() -> None:
    model = CleanReconAE().cuda().eval()
    torch.nn.utils.convert_conv2d_weight_memory_format(model, torch.channels_last)
    x = torch.rand(1, 3, 640, 640, device="cuda").contiguous(memory_format=torch.channels_last)
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)

    with torch.autocast("cuda", dtype=torch.bfloat16):
        for _ in range(10):
            model(x)

        start.record()
        for _ in range(30):
            output = model(x)

        end.record()

    end.synchronize()
    assert output.dtype == torch.bfloat16 and output.shape == x.shape
    assert start.elapsed_time(end) / 30 > 0


@pytest.fixture(scope="module", autouse=True)
def _threads() -> Iterator[None]:
    previous = torch.get_num_threads()
    torch.set_num_threads(2)
    try:
        yield
    finally:
        torch.set_num_threads(previous)


class _OfflineBank:
    def __init__(self, names: Sequence[str], weights: Path, device: str) -> None:
        self.models = dict.fromkeys(names)

    def detect(self, name: str, images: Sequence[np.ndarray]) -> list[list[Detection]]:
        return [[] for image in images]


@pytest.fixture
def evaluated(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setattr(ev, "_clean_head", lambda root: "abc")
    monkeypatch.setattr(ev, "YoloBank", _OfflineBank)
    monkeypatch.setattr(mit, "_ValBank", _OfflineBank)
    monkeypatch.setattr(ev, "YOLO_WEIGHTS", tmp_path / "yolo11n.pt")
    for name in ev.EVAL_MODELS:
        (tmp_path / name).write_bytes(b"offline")

    for suite in ("val", "test_id"):
        folder = tmp_path / suite
        folder.mkdir()
        records = []
        for i in range(3):
            positive = i == 2
            mask = np.zeros((64, 64), dtype=np.uint8)
            mask[15:35, 12:24] = 255
            Image.fromarray(mask).save(folder / "m.png")
            Image.fromarray(mask if positive else mask * 0).save(folder / f"{i}.png")
            records.append(
                V3SampleRecord(
                    sample_id=str(i),
                    suite=suite,
                    domain="v1_render",
                    label=1 if positive else 0,
                    kind="patch" if positive else "benign",
                    image_path=f"{i}.png",
                    mask_path="m.png",
                    background_id="b",
                    reference_id="0" if positive else None,
                    texture_id=None if positive else "test:print:0",
                    is_unseen_benign=i == 1,
                    attack_mode="fni" if positive else None,
                    target_class_id=0 if positive else None,
                )
            )
        write_v3_index(records, folder)

    model = tmp_path / "seg.pt"
    save_v3_checkpoint(model, PatchSegNetV3("lraspp_mnv3", False))
    cfg = V3InferenceConfig(checkpoints=(model,))
    ev.freeze_v3(cfg, tmp_path, tmp_path, "cpu", weights_dir=tmp_path, audit=lambda _: [])
    ev.evaluate_v3_suite("test_id", tmp_path, tmp_path, "cpu", audit=lambda _: [])

    return tmp_path


def test_frozen_reports_refuse_reselection_and_rescoring(evaluated: Path) -> None:
    report = ev.read_report(evaluated, "test_id")
    assert report.metrics["negatives"] == report.metrics["unseen_benign_count"] == 1
    assert report.metrics["groups"]["benign:print"]["count"] == 2
    assert report.frames[0].result.fp_pixels_outside_gt == report.frames[0].result.pred_pixels
    assert report.frames[0].maps(evaluated)[1].dtype == np.bool_
    assert report.ms_per_image > 0

    with pytest.raises(PermissionError, match="re-freeze"):
        ev.freeze_v3(V3InferenceConfig(), defense_dir=evaluated)
    with pytest.raises(PermissionError, match="rescore"):
        ev.evaluate_v3_suite("test_id", defense_dir=evaluated)
    with pytest.raises(ValueError, match="held-out"):
        ev.evaluate_v3_suite("val", defense_dir=evaluated)

    data = ev.mitigate_v3_suite("test_id", evaluated, evaluated, "cpu")
    assert [r["recipe"]["oracle"] for r in data["results"]] == [False, True]
    assert data["results"][0]["fni"][0]["positives"] == 1
    with pytest.raises(PermissionError, match="rescore"):
        ev.mitigate_v3_suite("test_id", evaluated, evaluated)

    (evaluated / "seg.pt").write_bytes(b"changed")
    with pytest.raises(ValueError, match="restore"):
        ev.load_frozen_v3(evaluated)


def test_heatmap_renders_five_panels_without_rescoring(
    evaluated: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from yolo_patch_forge.defense import v3_heatmaps

    monkeypatch.setattr(v3_heatmaps, "YoloBank", _OfflineBank)
    paths = v3_heatmaps.generate_heatmaps(evaluated, evaluated, "cpu")
    assert paths == [evaluated / "figures" / "test_id.png"]

    with Image.open(paths[0]) as sheet:
        assert sheet.format == "PNG"
        pixels = np.asarray(sheet.convert("RGB"))
        width = sheet.width
        for i in range(5):
            left = int((0.02 + i * 0.193) * width)
            assert pixels[275:680, left : left + 440].std() > 0


def test_report_compares_versions_and_oracle_without_rescoring(evaluated: Path) -> None:
    import json

    from yolo_patch_forge.defense.v3_report import write_report

    old = evaluated / "previous"
    old.mkdir()
    metrics = ev.read_report(evaluated, "test_id").metrics
    prior = {
        "frozen": {"primary_detector": "segnet"},
        "detection": {"test_id": [{"detector": "segnet", **metrics}]},
    }
    (old / "report.json").write_text(json.dumps(prior))
    ev.mitigate_v3_suite("test_id", evaluated, evaluated, "cpu")
    path = write_report(evaluated, old, old)
    markdown = path.read_text()
    assert all(
        f"| test_id | {version} |" in markdown for version in ("v1", "v2", "v3", "v3 oracle")
    )
    assert json.loads((evaluated / "report.json").read_text())["detection"]["test_id"] == metrics


def test_freeze_rejects_audit_findings_before_opening_checkpoints(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(ev, "_clean_head", lambda root: "abc")
    cfg = V3InferenceConfig(checkpoints=(tmp_path / "missing.pt",))

    with pytest.raises(ValueError, match="lineage overlap"):
        ev.freeze_v3(cfg, tmp_path, tmp_path, audit=lambda _: ["lineage overlap"])

    assert not (tmp_path / "frozen_operating_points.json").exists()
