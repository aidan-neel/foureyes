"""Benchmark compiled CoreML packages against the frozen MPS R0 reference."""

import hashlib
import json
import subprocess
import sys
import time
from collections import Counter
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from .coreml_engine import UNITS, CoreML
from .metal_bench import (
    ROUNDS,
    WEIGHTS,
    CocoDataset,
    evaluate_coco_predictions,
    letterbox_rgb,
    measure,
    parity,
    reference,
    save_round_result,
    stats,
    timings,
)


def dense(output):
    if isinstance(output, np.ndarray):
        return output

    def join(heads):
        return torch.cat([torch.from_numpy(x).flatten(2).float() for x in heads], 2)

    batch = output[0].shape[0]
    probs = join(output[:3]).reshape(batch, 4, 16, -1).softmax(2)
    d = (probs * torch.arange(16).view(1, 1, 16, 1)).sum(2)
    grids = []
    scales = []
    for size in (80, 40, 20):
        y, x = torch.meshgrid(torch.arange(size), torch.arange(size), indexing="ij")
        grids.append(torch.stack((x, y)).flatten(1) + 0.5)
        scales.append(torch.full((size * size,), 640 / size))
    grid = torch.cat(grids, 1)
    lo, hi = grid - d[:, :2], grid + d[:, 2:]
    box = torch.cat(((lo + hi) * 0.5, hi - lo), 1) * torch.cat(scales)
    return torch.cat((box, join(output[3:]).sigmoid()), 1).numpy()


def pixel_check(ds):
    counts = {"metal": 0, "neon": 0}
    with CoreML(6, "ALL") as e:
        for i in ds.image_ids:
            rgb = ds.load_rgb(i)
            expected = letterbox_rgb(rgb)[0]
            for e.metal in (False, True):
                actual = e.letterbox(rgb)[0].transpose(1, 2, 0)
                counts["metal" if e.metal else "neon"] += int(
                    np.count_nonzero(np.rint(actual.astype(np.float32) * 255) != expected)
                )
    print("sorted500 RGB channel mismatches", counts, flush=True)
    return counts


def resize_test(e, frames, counts):
    result = {}
    for e.metal in (False, True):
        key = "metal" if e.metal else "neon"
        ms = stats(timings(lambda i: e.letterbox(frames[i % len(frames)])))
        result[key] = dict(**ms, sorted500_mismatches=counts[key])
    valid = [k for k, v in result.items() if v["sorted500_mismatches"] == 0]
    if not valid:
        raise ValueError(f"No pixel-exact letterbox on sorted500: {counts}")
    print(result, flush=True)
    result["selected"] = min(valid, key=lambda k: result[k]["p50_ms"])
    e.metal = result["selected"] == "metal"
    return result


def benchmark_units(ds, frames, ref, base, v, units, counts):
    with CoreML(v, units) as e:
        resize = resize_test(e, frames, counts)
        x = e.letterbox(frames[0]).copy()
        b1 = measure(e, lambda _: e.run_fp16(x))

        def predict(rgb):
            dets = e.run_e2e_rgb(rgb)
            return dense(e.output), dets

        p = parity(ref, predict, frames)
        print(v, units, b1["p50_ms"], p, flush=True)
        start = time.perf_counter()
        preds = {i: e.run_e2e_rgb(ds.load_rgb(i), 0.001, 0.70).copy() for i in ds.image_ids}
        if any(not np.isfinite(d).all() for d in preds.values()):
            raise ValueError("Nonfinite detections")
        score = asdict(
            evaluate_coco_predictions(ds, preds, eval_time_s=time.perf_counter() - start)
        )
        delta = {k: score[k] - base["coco_val500"][k] for k in ("map50_95", "map50")}
        ok = min(delta.values()) >= 0
        print(v, units, delta, flush=True)
        return dict(
            units=units,
            model_b1=b1,
            letterbox=resize,
            parity=p,
            coco_val500=score,
            accuracy_delta=delta,
            passes_zero_degradation=ok,
            locked=ok
            and p["det_matched_rate"] == 1
            and p["cand_total_boxes"] == p["ref_total_boxes"] == 87,
        )


def setup():
    root = Path("/tmp/fourspeed-coco")
    ds = CocoDataset("sorted500", root / "val2017", root / "annotations/instances_val2017.json")
    base = json.loads(ROUNDS.read_text())["R0"]
    if (
        len(ds.image_ids) != 500
        or ds.image_ids[:16] != base["frame_ids"]
        or hashlib.sha256(WEIGHTS.read_bytes()).hexdigest() != base["weights_sha256"]
    ):
        raise ValueError("R0 input mismatch")
    frames = [ds.load_rgb(i) for i in base["frame_ids"]]
    ref = reference(frames)
    torch.mps.empty_cache()
    return ds, frames, ref, base


def placement(path, units):
    from coremltools import ComputeUnit
    from coremltools.models.compute_plan import MLComputePlan

    plan = MLComputePlan.load_from_path(str(path.resolve()), ComputeUnit[units])
    counts = Counter()

    def visit(block):
        for op in block.operations:
            usage = plan.get_compute_device_usage_for_mlprogram_operation(op)
            if usage:
                counts[type(usage.preferred_compute_device).__name__] += 1
            else:
                counts["unassigned"] += 1
            for nested in op.blocks:
                visit(nested)

    for fn in plan.model_structure.program.functions.values():
        visit(fn.block)
    return dict(counts)


def standalone(version, units, metal):
    script = """
import json, sys, numpy as np, psutil
from coreml_engine import CoreML
with CoreML(int(sys.argv[1]),sys.argv[2]) as e:
    e.metal=sys.argv[3]=="metal"
    rgb=np.full((427,640,3),114,np.uint8)
    for _ in range(30):
        e.run_e2e_rgb(rgb)
    assert "torch" not in sys.modules and "coremltools" not in sys.modules
    print(json.dumps(dict(metal_mb=e.memory(),rss_mb=psutil.Process().memory_info().rss/1e6)))
"""
    return json.loads(
        subprocess.check_output(
            [
                sys.executable,
                "-c",
                f"import sys;sys.path.insert(0,{str(Path(__file__).parent)!r})\n" + script,
                str(version),
                units,
                metal,
            ]
        )
    )


def profile(v, row, frames, ref):
    units = row["units"]
    selected = row["letterbox"]["selected"]
    row["standalone"] = standalone(v, units, selected)
    with CoreML(v, units) as e:
        e.metal = selected == "metal"
        batch = np.concatenate([e.letterbox(rgb).copy() for rgb in frames[:8]])
        e.run_fp16(batch[:1])
        row["static_b1"] = measure(e, lambda _: e.run_static())
        stages = []

        def step(i):
            e.run_e2e_rgb(frames[i % len(frames)])
            stages.append(e.ms.copy())

        row["e2e_b1"] = measure(e, step)
        row["cpu_wall_stages"] = {
            k: stats(a)
            for k, a in zip(
                ("letterbox", "forward", "decode", "nms"), np.array(stages[-100:]).T, strict=True
            )
        }
    with CoreML(v, units, 8) as e:
        row["model_b8"] = measure(e, lambda _: e.run_fp16(batch), 20, 60)
        row["b8_method"] = "static MLProgram B8"
        row["b8_cosine"] = float(
            torch.nn.functional.cosine_similarity(
                ref[0][:8].flatten().double(),
                torch.from_numpy(dense(e.output)).flatten().double(),
                dim=0,
            )
        )
        if not row["b8_cosine"] > 0.999:
            raise ValueError("B8 output mismatch")


@torch.inference_mode()
def main():
    ds, frames, ref, base = setup()
    counts = pixel_check(ds)
    for v in (6, 7):
        rows = {u: benchmark_units(ds, frames, ref, base, v, u, counts) for u in UNITS}
        for u, row in rows.items():
            with CoreML(v, u) as e:
                row["compute_plan"] = placement(e.path, u)

        def latency(row):
            return row["model_b1"]["p50_ms"]

        fastest = min(rows.values(), key=latency)
        winner = min((r for r in rows.values() if r["locked"]), key=latency, default=fastest)
        profile(v, winner, frames, ref)
        if winner is not fastest:
            profile(v, fastest, frames, ref)
        payload = {
            k: base[k] for k in ("weights_sha256", "image_size", "frame_ids", "subset", "cpu_nms")
        }
        name = f"R{v}"
        payload.update(
            **winner,
            round=name,
            title="CoreML " + ("graph decode" if v == 6 else "4D attention + sparse NEON DFL"),
            device="Apple M2",
            precision="FP16 with FP32 graph decode"
            if v == 6
            else "FP16 with sparse FP32 host decode",
            ablation={u: r for u, r in rows.items() if r is not winner},
        )
        print(name, json.dumps(payload, allow_nan=False), flush=True)
        save_round_result(ROUNDS, name, payload)


if __name__ == "__main__":
    main()
