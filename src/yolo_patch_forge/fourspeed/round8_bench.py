"""Time synchronous native B1/B8 and independent concurrent B1 contexts on M2."""

import json
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from threading import Barrier

import numpy as np
import torch

from .coreml_engine import CoreML
from .coreml_rounds import dense, placement, setup
from .coreml_rounds import standalone as coreml_memory
from .metal_bench import measure, parity, stats
from .metal_engine import MetalEngine
from .metal_rounds import standalone
from .round8_eval import METAL


def engine(version, batch=1):
    if version is None:
        return MetalEngine(**METAL, batch=batch)
    return CoreML(version, "ALL", batch)


def stream(frames, version, depth):
    start = []
    barrier = Barrier(depth + 1, action=lambda: start.append(time.perf_counter()), timeout=60)
    with ExitStack() as stack, ThreadPoolExecutor(depth) as pool:
        engines = [stack.enter_context(engine(version)) for _ in range(depth)]
        expected = [engines[0].run_e2e_rgb(x).copy() for x in frames]

        def worker(index):
            e = engines[index]
            for i in range(30):
                j = i % len(frames)
                np.testing.assert_array_equal(e.run_e2e_rgb(frames[j]), expected[j])
            barrier.wait()
            count = 0
            for i in range(index, 1024, depth):
                count += len(e.run_e2e_rgb(frames[i % len(frames)]))
            return count

        jobs = [pool.submit(worker, i) for i in range(depth)]
        barrier.wait()
        count = sum(job.result() for job in jobs)
        seconds = time.perf_counter() - start[0]
        if count != sum(map(len, expected)) * 64:
            raise ValueError("Stream detection count changed")
        return dict(
            contexts=depth, frames=1024, seconds=seconds, fps=1024 / seconds, detections=count
        )


def profile(version, frames, ref):
    row = dict(
        standalone=standalone(METAL) if version is None else coreml_memory(version, "ALL", "neon")
    )
    with engine(version) as e:
        if version is not None:
            row["compute_plan"] = placement(e.path, "ALL")

        def predict(rgb):
            d = e.run_e2e_rgb(rgb)
            return dense(e.output), d

        row["parity"] = parity(ref, predict, frames)
        batch = []
        for rgb in frames[:8]:
            e.run_e2e_rgb(rgb)
            batch.append(e.input.copy())
        batch = np.concatenate(batch)
        row["model_b1"] = measure(e, lambda _: e.run_fp16(batch[:1]))
        row["static_b1"] = measure(e, lambda _: e.run_static())
        stages = []

        def step(i):
            e.run_e2e_rgb(frames[i % len(frames)])
            stages.append(e.ms.copy())

        row["e2e_b1"] = measure(e, step)
        labels = (
            ("letterbox", "forward", "post")
            if version is None
            else ("letterbox", "forward", "decode", "nms")
        )
        row["cpu_wall_stages"] = {
            k: stats(v) for k, v in zip(labels, np.array(stages[-100:]).T, strict=True)
        }
    with engine(version, 8) as e:
        row["model_b8"] = measure(e, lambda _: e.run_fp16(batch), 20, 60)
        row["b8_cosine"] = float(
            torch.nn.functional.cosine_similarity(
                ref[0][:8].flatten().double(),
                torch.from_numpy(dense(e.output)).flatten().double(),
                dim=0,
            )
        )
        if not row["b8_cosine"] > 0.999:
            raise ValueError("B8 output mismatch")
    return row


@torch.inference_mode()
def main():
    _, frames, ref, _ = setup()
    for version in (None, 7, 8):
        print(version, json.dumps(profile(version, frames, ref), allow_nan=False), flush=True)
    for version in (7, 8):
        for depth in (2, 4):
            print("stream", version, json.dumps(stream(frames, version, depth)), flush=True)


if __name__ == "__main__":
    main()
