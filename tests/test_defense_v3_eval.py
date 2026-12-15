"""Offline checks for the reconstruction signal and final evaluation."""

from pathlib import Path

import pytest
import torch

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
