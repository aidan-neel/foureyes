"""Compare vendored yolovfast runtimes on the same compiled bundles and images."""

import argparse
import gc
import importlib.util
import json
import sys
from contextlib import ExitStack
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np


def load_package(folder, index):
    name = f"_variant_{index}"
    spec = importlib.util.spec_from_file_location(name, folder / "__init__.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def forward_ms(det, count):
    if det.backend == "cuda":
        import torch

        start, stop = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(count):
            det._ctx._graph.replay()
        stop.record()
        stop.synchronize()
        return start.elapsed_time(stop) / count
    with ExitStack() as stack:
        if det.backend == "coreml":
            bridge = sys.modules[det.__class__.__module__]._coreml
            stack.callback(bridge.pop, bridge.push())
        start = perf_counter()
        for _ in range(count):
            det._ctx.forward()
        return (perf_counter() - start) * 1000 / count


def measure(bundle, packages, images, args):
    with ExitStack() as stack:
        detectors = [
            stack.enter_context(pkg.speedup(bundle, backend=args.backend, conf=args.conf))
            for pkg in packages
        ]
        for det in detectors:
            for img in images[:3]:
                det.detect_bgr(img)
        forward = forward_ms(detectors[0], args.frames)
        for resolution in args.sizes:
            width, height = map(int, resolution.split("x"))
            if not (0 < width <= 16384 and 0 < height <= 16384):
                raise ValueError("Sizes must be in [1, 16384]")
            frames = [cv2.resize(img, (width, height)) for img in images[: args.frames]]
            boxes = 0
            mismatches = [0] * len(detectors)
            for img in frames + images:
                ref = detectors[0].detect_bgr(img)
                boxes += len(ref)
                for i, det in enumerate(detectors[1:], 1):
                    out = det.detect_bgr(img)
                    if not np.array_equal(ref, out):
                        mismatches[i] += 1
            timings = [[] for _ in detectors]
            stages = [[] for _ in detectors]
            for iteration in range(args.repeats):
                order = np.arange(len(detectors))
                if iteration % 2:
                    order = order[::-1]
                for index in np.roll(order, iteration // 2):
                    det = detectors[index]
                    for img in frames[:2]:
                        det.detect_bgr(img)
                    start = perf_counter()
                    for img in frames:
                        det.detect_bgr(img)
                        stages[index].append(det._ms)
                    timings[index].append(1000 * (perf_counter() - start) / len(frames))
            yield dict(
                name=bundle.stem,
                images=len(images) + len(frames),
                boxes=boxes,
                mismatches=mismatches,
                baseline_forward_ms=forward,
                resolution=f"{width}x{height}",
                ms=np.median(timings, axis=1).tolist(),
                stages_ms=(1000 * np.median(stages, axis=1)).tolist(),
                samples_ms=timings,
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--packages",
        type=Path,
        nargs="+",
        required=True,
        help="Baseline package folder followed by candidates",
    )
    parser.add_argument("--bundles", type=Path, nargs="+", required=True)
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--backend", choices=("cuda", "cpu", "coreml"), required=True)
    parser.add_argument("--frames", type=int, default=16)
    parser.add_argument("--check", type=int, default=32)
    parser.add_argument("--repeats", type=int, default=6)
    parser.add_argument("--sizes", nargs="+", default=["640x480"])
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if len(args.packages) < 2:
        parser.error("include a baseline and at least one candidate package")
    if min(args.check, args.frames, args.repeats) < 1 or args.frames > args.check:
        parser.error("positive sizes and check >= frames required")
    paths = sorted(args.images.glob("*.jpg"))[: args.check]
    if len(paths) != args.check:
        parser.error("insufficient JPEG inputs")
    images = [cv2.imread(str(path)) for path in paths]
    if any(img is None for img in images):
        parser.error("failed to decode an input JPEG")
    packages = [load_package(folder, i) for i, folder in enumerate(args.packages)]
    failed = False
    with args.out.open("w") as log:
        for path in args.bundles:
            for stats in measure(path, packages, images, args):
                print(json.dumps(stats), file=log, flush=True)
                print(
                    path.stem,
                    stats["resolution"],
                    np.round(stats["ms"], 3),
                    stats["mismatches"],
                    flush=True,
                )
                failed |= any(stats["mismatches"])
            gc.collect()
    if failed:
        raise SystemExit("Output mismatches detected")


if __name__ == "__main__":
    main()
