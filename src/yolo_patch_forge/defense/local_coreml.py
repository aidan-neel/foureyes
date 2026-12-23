"""Optional macOS CoreML FP16 ANE export and benchmarking for Haiku models."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import torch

from yolo_patch_forge.defense.detectors.segnet_v3 import PatchSegNetV3, load_v3_checkpoint
from yolo_patch_forge.defense.detectors.v6_haiku import FusedHaikuGuard, fold_bn_eval
from yolo_patch_forge.defense.local_catalog import DEFAULT_CACHE_DIR, LocalModelSpec


def bench_coreml_haiku(
    spec: LocalModelSpec,
    ckpt: Path,
    *,
    cache_dir: Path = DEFAULT_CACHE_DIR,
    warmup: int = 20,
    iters: int = 100,
) -> dict[str, float | str]:
    """Export folded Haiku to FP16 CoreML (.mlpackage) and benchmark on Apple Neural Engine."""
    try:
        import coremltools as ct
    except ImportError as exc:
        raise RuntimeError(
            "coremltools is not installed. Run on macOS with:\n"
            "  uv run --script --with coremltools scripts/foureyes_local.py "
            f"--model {spec.name} --bench --coreml"
        ) from exc

    if not spec.is_haiku:
        raise RuntimeError("--coreml FP16 ANE export is supported for Haiku (v6_haiku / v5_haiku).")
    size = spec.input_size or 512
    pkg_path = cache_dir / f"{spec.label}_fp16.mlpackage"
    if not pkg_path.exists():
        print(f"[foureyes] converting {spec.label} -> CoreML FP16 ANE ({pkg_path}) ...")
        model = load_v3_checkpoint(ckpt, "cpu")
        assert isinstance(model, PatchSegNetV3)
        guard = FusedHaikuGuard(fold_bn_eval(model).eval()).eval()
        sample = torch.rand(1, 3, size, size)
        traced = torch.jit.trace(guard, sample)
        mlmodel = ct.convert(
            traced,
            inputs=[ct.TensorType(name="images", shape=sample.shape)],
            compute_precision=ct.precision.FLOAT16,
            compute_units=ct.ComputeUnit.ALL,
        )
        mlmodel.save(str(pkg_path))
    else:
        mlmodel = ct.models.MLModel(str(pkg_path), compute_units=ct.ComputeUnit.ALL)

    feed = {"images": np.random.rand(1, 3, size, size).astype(np.float32)}
    for _ in range(warmup):
        mlmodel.predict(feed)
    times_ms: list[float] = []
    for _ in range(iters):
        t0 = time.perf_counter()
        mlmodel.predict(feed)
        times_ms.append((time.perf_counter() - t0) * 1000.0)
    arr = np.asarray(times_ms, dtype=np.float64)
    p50 = float(np.percentile(arr, 50))
    return {
        "model": spec.name,
        "label": spec.label,
        "backend": "CoreML FP16 (ANE/ALL)",
        "p50_ms": round(p50, 3),
        "p95_ms": round(float(np.percentile(arr, 95)), 3),
        "mean_ms": round(float(arr.mean()), 3),
        "fps": round(1000.0 / max(p50, 1e-6), 1),
        "peak_vram_mb": 0.0,
    }
