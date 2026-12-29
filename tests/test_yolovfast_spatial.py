"""Singleton spatial dispatch, including selection and fallback."""

import pytest
import torch
from torch import nn

from yolo_patch_forge.fourspeed.yolovfast_pkg import _layout, _raw, capture_cuda


@pytest.fixture
def device(monkeypatch):
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (8, 6):
        pytest.skip("requires SM86")
    if torch.backends.cudnn.version() != 91900:
        pytest.skip("requires cuDNN 9.19.0")
    pytest.importorskip("cuda.bindings")
    monkeypatch.setattr(torch.backends.cudnn, "benchmark", False)
    return torch.cuda.current_device()


@pytest.mark.parametrize(
    "case", ["rect", "stride", "padding", "group", "dilation", "bias", "shape"]
)
def test_unsupported_spatial_descriptors(case):
    x = torch.empty(1, 32, 80, 40 if case == "rect" else 80, device="meta")
    w = torch.empty(
        32, 16 if case == "group" else 32, 3, 5 if case == "shape" else 3, device="meta"
    )
    args = [w if case == "bias" else None, [2, 1] if case == "stride" else [1, 1], [1, 1]]
    if case == "padding":
        args[2] = [0, 1]
    if case == "dilation":
        args.append([2, 2])
    assert _layout._axis(x, w, args) is None


def same(a, b):
    assert a.stride() == b.stride()
    assert torch.equal(a.view(torch.int16), b.view(torch.int16))


@torch.inference_mode()
@pytest.mark.parametrize(
    "n,k,c,s,axis,pixels",
    [
        (80, 32, 32, 1, 2, False),
        (80, 16, 16, 1, 3, False),
        (80, 80, 80, 1, 3, True),
        (80, 160, 160, 1, 3, False),
        (160, 64, 64, 1, 3, True),
        (160, 64, 64, 1, 2, False),
        (160, 64, 64, 2, 2, True),
        (80, 256, 512, 2, 3, False),
    ],
)
def test_singleton_replay(device, n, k, c, s, axis, pixels):
    model = nn.Conv2d(k, c, 3, stride=s, padding=1, bias=False).eval().to(device).half()
    x = torch.zeros(1, k, n, n, device=device, dtype=torch.half)
    if pixels:
        x = x.contiguous(memory_format=torch.channels_last)
    original = model.weight.clone()
    state = torch.cuda.get_rng_state()
    cap = capture_cuda(model, x)
    assert torch.equal(state, torch.cuda.get_rng_state())
    same(original, model.weight)
    weight, direct = cap._packed[model.weight]
    assert weight.ndim == 5 and weight.size(axis) == 1
    assert direct == (pixels or k == 160)
    assert (weight.data_ptr() == model.weight.data_ptr()) == (k == 160)
    for scale in (0.0, 1e-4, 1.0, 16.0):
        x.normal_(std=scale)
        same(cap(x), model(x))


@torch.inference_mode()
@pytest.mark.parametrize("fault", ["probe", "exception", "benchmark", "arch", "version"])
def test_singleton_fallback(device, monkeypatch, fault):
    model = nn.Conv2d(32, 32, 3, padding=1, bias=False).eval().to(device).half()
    x = torch.zeros(1, 32, 80, 80, device=device, dtype=torch.half)
    called = []

    def broken(image, weight, stride):
        called.append(True)
        if fault == "exception":
            raise RuntimeError("unsupported")
        return torch.zeros_like(image)

    monkeypatch.setattr(_layout, "_spatial", broken)
    if fault == "benchmark":
        monkeypatch.setattr(torch.backends.cudnn, "benchmark", True)
    if fault == "arch":
        monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: (8, 9))
    if fault == "version":
        monkeypatch.setattr(torch.backends.cudnn, "version", lambda: 91800)
    args = x, model.weight, None, [1, 1], [1, 1]
    plan = _layout._pack(args, model(x), torch.Generator(device=device))
    assert len(called) == {"probe": 2, "exception": 1}.get(fault, 0)
    if fault != "benchmark":
        assert plan[0].ndim == 4
    if plan is not None:
        x.normal_()
        same(_layout._convolve(args, plan), model(x))


@torch.inference_mode()
@pytest.mark.parametrize("pool,fault", [(False, False), (True, False), (True, True)])
def test_tiny_spatial_fusion(device, monkeypatch, pool, fault):
    side, k, c = (56, 64, 128) if pool else (52, 32, 32)
    layers = [nn.Conv2d(k, c, 3, padding=1), nn.LeakyReLU(0.1)]
    if pool:
        layers.append(nn.MaxPool2d(2))
    model = (
        nn.Sequential(*layers)
        .eval()
        .to(device=device, dtype=torch.half, memory_format=torch.channels_last)
    )
    x = torch.randn(1, k, side, side, device=device, dtype=torch.half).contiguous(
        memory_format=torch.channels_last
    )
    if fault:
        original = _layout._spatial
        monkeypatch.setattr(_layout, "_spatial", lambda *args: original(*args).zero_())
    mode = _raw.RawMode(model, x)
    key = model[0].weight, model[0].bias
    assert mode.leaky[key] == (0 if fault else 3 if pool else 2)
    assert (key in mode.pooled) == pool
    cap = capture_cuda(model, x)
    for _ in range(4):
        x.normal_()
        same(cap(x), model(x))
