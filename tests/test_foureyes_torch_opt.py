"""CPU checks for the TorchScript cascade, input transfer and capture lifecycle."""

import zipfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch

from yolo_patch_forge.defense.detectors.v11_evidence import SafeForensicBranch
from yolo_patch_forge.defense.foureyes_pkg import Guard, _torch, export
from yolo_patch_forge.defense.foureyes_pkg import _ops as ops

BUNDLE = Path("runs/defense_v13/v13_fable.pt")
if not BUNDLE.is_file():
    BUNDLE = BUNDLE.parent / "exports" / BUNDLE.name


@pytest.fixture(scope="module", autouse=True)
def limit_threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(min(4, previous))
    try:
        yield
    finally:
        torch.set_num_threads(previous)


def _compare(label, actual, expected, tolerance=2e-4):
    assert actual.shape == expected.shape and actual.dtype == expected.dtype == torch.float32
    diff = (actual - expected).abs().max().item()
    print(f"{label} max_abs_diff={diff!r}")
    assert diff < tolerance


@torch.no_grad()
def test_frozen_torch_export(tmp_path):
    if not BUNDLE.is_file() or not export.YOLO_WEIGHTS.is_file():
        pytest.skip("Frozen v13 Fable and YOLO11n weights required")
    assert export._digest(BUNDLE) == export.SHA256["v13_fable"]
    assert export._digest(export.YOLO_WEIGHTS) == export.SHA256["yolo11n"]
    models = export.load_v3_models([BUNDLE], "cpu")
    detector = export._load_v11_yolo_detector(export.YOLO_WEIGHTS).eval()
    spec = export.MODEL_SPECS["v13_fable"]
    rgb = torch.rand(1, 3, 576, 576, generator=torch.Generator().manual_seed(13))
    crop = torch.rand(1, 3, 320, 320, generator=torch.Generator().manual_seed(13))
    primary = None
    expected_shared = ()
    total = 0
    for name, source in zip(("primary", "secondary"), models, strict=True):
        model = export.collapse_fpn_eval(source)
        share = name == "primary"
        det = detector if share else None
        mean = model.mean.clone()
        meta = export._compile_torch(model, det, name, spec, tmp_path)
        assert meta["functions"] == ["full", "roi"]
        assert meta["shared_outputs"] == (list(export.EVIDENCE) if share else [])
        assert torch.equal(mean, model.mean) and model.fusion.conv[0].in_channels == 51
        assert next(detector.parameters()).dtype == torch.float32
        path = tmp_path / f"{name}.ts"
        total += path.stat().st_size
        print(f"{path.name} {path.stat().st_size} bytes")
        with zipfile.ZipFile(path) as archive:
            for entry in archive.namelist():
                assert not entry.endswith(".debug_pkl")
                assert "/home/" not in entry and b"/home/" not in archive.read(entry)

        module = _torch.load_module(path, "cpu")
        full_net = module.full_stage.model
        roi_net = module.roi_stage.model
        assert full_net.fusion.conv._modules["0"].weight.shape[1] == 51
        assert roi_net.fusion.conv._modules["0"].weight.shape[1] == 18
        full_weights = dict(full_net.net.backbone.named_parameters())
        for key, parameter in roi_net.net.backbone.named_parameters():
            assert parameter.data_ptr() == full_weights[key].data_ptr()
        full = _torch.Model(module, device="cpu", shared=primary, shares_evidence=share)
        assert set(full.inputs) == {"rgb"} and not hasattr(full, "feed_u8")
        if share:
            np.copyto(full.inputs["rgb"], rgb.numpy())
        expected = export._Stage(model, det, share, False).eval()(rgb, *expected_shared)
        actual = torch.from_numpy(full.forward()["logits_s4"])
        if share:
            primary = full
            expected, *expected_shared = expected
            for key, out, ref in zip(
                export.EVIDENCE, full._evidence[1:], expected_shared, strict=True
            ):
                _compare(key, out, ref)
        _compare(f"{name} full", actual, expected)
        zoom = _torch.Model(module, "roi", 320, device="cpu")
        np.copyto(zoom.inputs["rgb"], crop.numpy())
        actual = torch.from_numpy(zoom.forward()["logits_s4"])
        expected = export._Stage(model, None, False, True, 320).eval()(crop)
        _compare(f"{name} roi", actual, expected)
        zoom.close()
    assert 110 * 2**20 < total < 160 * 2**20


def test_byte_feed_switches_graph_and_shared_evidence(monkeypatch):
    # Use CPU storage for pinned/device buffers. Exercise the actual preprocessing
    # and forward dispatch, replacing only CUDA allocation and graph capture.
    empty = torch.empty

    def allocate(shape, *, dtype, **kwargs):
        return empty(shape, dtype=dtype)

    def capture(self, args, use_u8):
        self._graph = Mock()
        self._graph_out = self._run(args, use_u8)
        return self._graph_out

    monkeypatch.setattr(torch, "empty", allocate)
    monkeypatch.setattr(_torch.Model, "_capture_graph", capture)
    primary = _torch.Model(SimpleNamespace(full=lambda x: (x, x + 1)), shares_evidence=True)
    secondary = _torch.Model(SimpleNamespace(full=lambda x, ev: x + ev), shared=primary)
    assert "rgb_u8" not in secondary.inputs and not hasattr(secondary, "feed_u8")
    address = primary._gpu_rgb.data_ptr()
    canvas = np.random.default_rng(13).integers(0, 256, (640, 640, 3), dtype=np.uint8)
    expected = np.empty((3, 576, 576), np.float32)
    ops.prepare_feed(canvas, 576, expected)
    primary.feed_u8(canvas)
    canvas.fill(0)
    actual = primary.forward()["logits_s4"][0]
    _compare("feed_u8", torch.from_numpy(actual), torch.from_numpy(expected), 2e-5)
    secondary.forward()
    graphs = primary._graph, secondary._graph
    primary.feed_u8(canvas)
    primary.forward()
    secondary.forward()
    for graph in graphs:
        graph.replay.assert_called_once()
    primary.inputs["rgb"].fill(0.25)
    assert (primary.forward()["logits_s4"] == 0.25).all()
    assert (secondary.forward()["logits_s4"] == 1.5).all()
    assert primary._gpu_rgb.data_ptr() == address
    assert primary._graph is not graphs[0] and secondary._graph is not graphs[1]
    primary.feed_u8(canvas)
    assert (primary.forward()["logits_s4"] == 0).all()
    assert (secondary.forward()["logits_s4"] == 1).all()


@pytest.mark.parametrize("fast", [True, False])
@torch.no_grad()
def test_forensics_stay_fp32_under_autocast(fast):
    class Probe(torch.nn.Module):
        def full(self, rgb):
            return self.safe(rgb)

    rgb = torch.rand(1, 3, 64, 64, generator=torch.Generator().manual_seed(13))
    rgb[:, :, :16] = 114 / 255
    extractor = SafeForensicBranch().eval()
    safe = export._MultiStage._FP32()
    safe.extractor = torch.jit.trace(extractor, rgb, check_trace=False)
    probe = Probe()
    probe.safe = torch.jit.script(safe)
    traced = torch.jit.trace_module(probe.eval(), {"full": (rgb,)}, check_trace=False)
    module = _torch._prepare_cuda(traced, fast)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        actual = module.full(rgb)
    _compare("autocast forensic", actual, extractor(rgb))


def test_guard_bypasses_host_resize_for_byte_feed(monkeypatch):
    stage = SimpleNamespace(
        inputs={"rgb": np.empty((1, 3, 576, 576), np.float32)},
        feed_u8=Mock(),
        forward=lambda: {"logits_s4": np.zeros((1, 1, 144, 144), np.float32)},
    )
    guard = Guard.__new__(Guard)
    guard.meta = {"input_size": 576}
    guard.models = {(0, "full"): stage}
    guard.lookup = guard._pool = guard.roi = None
    guard._scratch = {}
    canvas = np.zeros((640, 640, 3), np.uint8)
    monkeypatch.setattr(ops, "prepare_feed", Mock(side_effect=AssertionError))
    guard._stage(0, canvas, None)
    stage.feed_u8.assert_called_once_with(canvas)
