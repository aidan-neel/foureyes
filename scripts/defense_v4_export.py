"""Export pure-PyTorch v3/v4 defense checkpoints and benchmark latency."""

from __future__ import annotations

import argparse
import copy
import importlib.util
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import Tensor, nn

from yolo_patch_forge.defense.detectors.segnet_v3 import (
    PatchSegNetV3,
    V3DetectorEngine,
    V3InferenceConfig,
    load_v3_checkpoint,
    pool_peaks,
)
from yolo_patch_forge.defense.detectors.v3_roi_refine import RoiRefineConfig


class FusedPatchGuardModule(nn.Module):
    """Single-input pure-PyTorch guard returning (probabilities, pool12 score)."""

    def __init__(self, model: PatchSegNetV3) -> None:
        super().__init__()
        if model.use_yolo_anomaly:
            raise ValueError("FusedPatchGuardModule requires use_yolo_anomaly=False")

        self.model = model

    def forward(self, images: Tensor) -> tuple[Tensor, Tensor]:
        logits = self.model(images)
        probs = logits.sigmoid()
        pool12 = pool_peaks(logits, (12,))[:, 0]

        return probs, pool12


def _max_abs_diff(a: object, b: object) -> float:
    if isinstance(a, tuple) or isinstance(b, tuple):
        assert isinstance(a, tuple) and isinstance(b, tuple)
        return max(_max_abs_diff(x, y) for x, y in zip(a, b, strict=True))

    assert isinstance(a, Tensor) and isinstance(b, Tensor)
    return float((a.float() - b.float()).abs().max().item())


def _load_guard(checkpoint: Path, device: str) -> FusedPatchGuardModule:
    model = load_v3_checkpoint(checkpoint, device)
    if not isinstance(model, PatchSegNetV3):
        raise ValueError("export requires a PatchSegNetV3 checkpoint")
    if model.use_yolo_anomaly:
        raise ValueError("export requires a checkpoint trained with use_yolo_anomaly=False")

    return FusedPatchGuardModule(model.eval()).eval()


def _export_torchscript(module: FusedPatchGuardModule, images: Tensor, path: Path) -> float:
    traced = torch.jit.trace(module, images)
    traced.save(str(path))
    loaded = torch.jit.load(str(path), map_location="cpu")
    with torch.inference_mode():
        diff = _max_abs_diff(loaded(images), module(images))

    return diff


def _export_onnx(module: FusedPatchGuardModule, images: Tensor, path: Path) -> float | None:
    if importlib.util.find_spec("onnx") is None:
        print("ONNX export skipped: onnx is not installed (run `uv add onnx` to enable).")
        return None

    try:
        torch.onnx.export(
            module,
            (images,),
            str(path),
            input_names=["images"],
            output_names=["probs", "pool12_score"],
            opset_version=17,
            dynamo=False,
        )
    except Exception as exc:
        print(f"ONNX export failed: {exc}")
        return None

    if importlib.util.find_spec("onnxruntime") is None:
        print("ONNX exported; install onnxruntime to verify numeric parity.")
        return None

    import onnxruntime as ort

    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    outputs = session.run(None, {"images": images.cpu().numpy()})
    with torch.inference_mode():
        default = module(images.cpu())
    converted = tuple(torch.from_numpy(value) for value in outputs)

    return _max_abs_diff(converted, default)


def _print_coreml_snippet(torchscript_path: Path, input_size: int) -> None:
    mlpackage = torchscript_path.with_suffix(".mlpackage")
    snippet = [
        "import torch, coremltools as ct",
        f'traced = torch.jit.load("{torchscript_path}")',
        "model = ct.convert(traced, inputs=[ct.ImageType(name='images', "
        f"shape=(1, 3, {input_size}, {input_size}), scale=1/255.0)], "
        "compute_units=ct.ComputeUnit.ALL)",
        f'model.save("{mlpackage}")',
        f'# then: xcrun coremlcompiler compile "{mlpackage}" .  # Apple Silicon M5 Pro ANE',
    ]
    print("macOS coremltools snippet for .mlpackage / ANE:")
    for line in snippet:
        print(line)


def _run_export(args: argparse.Namespace) -> None:
    if args.input_size < 14:
        raise ValueError("input_size must be an integer >= 14")
    out_dir = args.output_dir or Path("runs/defense_v4/exports")
    out_dir.mkdir(parents=True, exist_ok=True)
    module = _load_guard(args.checkpoint, args.device)
    torch.manual_seed(0)
    images = torch.rand(1, 3, args.input_size, args.input_size, device=args.device)
    stem = f"{args.checkpoint.stem}_{args.input_size}"
    results: dict[str, object] = {
        "checkpoint": str(args.checkpoint),
        "input_size": args.input_size,
        "formats": {},
    }
    formats = results["formats"]
    assert isinstance(formats, dict)

    if "torchscript" in args.formats:
        ts_path = out_dir / f"{stem}.pt"
        diff = _export_torchscript(module, images, ts_path)
        formats["torchscript"] = {"path": str(ts_path), "max_abs_diff": diff}
        if diff >= 1e-3:
            raise RuntimeError(f"TorchScript parity failed: max abs diff {diff:.6g}")
        _print_coreml_snippet(ts_path, args.input_size)

    if "onnx" in args.formats:
        onnx_path = out_dir / f"{stem}.onnx"
        diff = _export_onnx(module, images, onnx_path)
        formats["onnx"] = {
            "path": str(onnx_path),
            "max_abs_diff": diff,
            "exported": diff is not None,
        }

    print(json.dumps(results, indent=2))


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


def _peak_vram_mb(device: torch.device) -> float:
    if device.type == "cuda":
        return float(torch.cuda.max_memory_allocated(device) / 2**20)
    if device.type == "mps":
        try:
            return float(torch.mps.current_allocated_memory() / 2**20)
        except Exception:
            return 0.0

    return 0.0


@torch.inference_mode()
def _measure(
    engine: V3DetectorEngine, images: Tensor, device: torch.device, warmup: int, iters: int
) -> dict[str, float]:
    for _ in range(warmup):
        engine(images)
    _sync(device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    times: list[float] = []
    for _ in range(iters):
        started = time.perf_counter()
        engine(images)
        _sync(device)
        times.append((time.perf_counter() - started) * 1000.0)
    samples = np.asarray(times, dtype=np.float64)
    p50 = float(np.percentile(samples, 50))
    p95 = float(np.percentile(samples, 95))

    return {
        "p50_ms": p50,
        "p95_ms": p95,
        "fps": 1000.0 / max(float(samples.mean()), 1e-9),
        "peak_vram_mb": _peak_vram_mb(device),
    }


def _run_bench(args: argparse.Namespace) -> None:
    device = torch.device(args.device)
    if args.compile and device.type != "cuda":
        print("torch.compile comparison requires CUDA; benchmarking eager only.")
    compile_modes = [False, True] if args.compile and device.type == "cuda" else [False]
    roi_modes = [False, True] if args.roi == "both" else [args.roi == "on"]
    for checkpoint in args.checkpoints:
        base = load_v3_checkpoint(checkpoint, device)
        if not isinstance(base, PatchSegNetV3):
            raise ValueError(f"benchmark requires a PatchSegNetV3 checkpoint: {checkpoint}")
        for input_size in args.input_size:
            shapes = (1, 3, input_size, input_size)
            images = torch.rand(*shapes, device=device)
            for roi in roi_modes:
                roi_cfg = RoiRefineConfig(trigger_prob=args.roi_trigger_prob) if roi else None
                for compiled in compile_modes:
                    config = V3InferenceConfig(
                        input_size=input_size,
                        compile_models=compiled,
                        roi_refine=roi_cfg,
                    )
                    model = copy.deepcopy(base)
                    engine = V3DetectorEngine(config, str(device), models=[model])
                    timing = _measure(engine, images, device, warmup=10, iters=50)
                    row = {
                        "checkpoint": str(checkpoint),
                        "input_size": input_size,
                        "roi": roi,
                        "compile": compiled,
                        "device": str(device),
                        **timing,
                    }
                    print(json.dumps(row), flush=True)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    export = commands.add_parser("export", help="export TorchScript/ONNX and verify parity")
    export.add_argument("checkpoint", type=Path)
    export.add_argument("--output-dir", type=Path)
    export.add_argument("--input-size", type=int, default=512)
    export.add_argument("--device", default="cpu")
    export.add_argument(
        "--formats",
        nargs="+",
        choices=["torchscript", "onnx"],
        default=["torchscript", "onnx"],
    )
    bench = commands.add_parser("bench", help="benchmark latency with warmup/repeats")
    bench.add_argument("checkpoints", type=Path, nargs="+")
    bench.add_argument("--input-size", type=int, nargs="+", default=[640, 512])
    bench.add_argument(
        "--device",
        default="cuda"
        if torch.cuda.is_available()
        else ("mps" if torch.backends.mps.is_available() else "cpu"),
    )
    bench.add_argument("--roi", choices=["off", "on", "both"], default="both")
    bench.add_argument("--roi-trigger-prob", type=float, default=0.06)
    bench.add_argument("--compile", action="store_true", help="compare eager against torch.compile")

    return parser


def main() -> None:
    parser = _parser()
    args = parser.parse_args()
    try:
        if args.command == "export":
            _run_export(args)
        else:
            _run_bench(args)
    except (ValueError, OSError, RuntimeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
