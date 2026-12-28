"""Run python -m yolo_patch_forge.fourspeed.metal_rounds after metal_bench R3."""

import argparse
import hashlib
import json
import subprocess
import sys
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from .metal_bench import (
    IR,
    ROUNDS,
    WEIGHTS,
    CocoDataset,
    MetalEngine,
    evaluate_coco_predictions,
    measure,
    parity,
    reference,
    save_round_result,
    stats,
    verify_resize,
)

# m8.cv2, m10.cv2, m16.cv2, m22.cv2 in the v2 manifest.
PROMOTE = (43, 56, 72, 95)


def standalone(options):
    script = """
import json, sys, numpy as np, psutil
from metal_engine import MetalEngine
with MetalEngine(**json.loads(sys.argv[1])) as e:
    rgb=np.full((427,640,3),114,np.uint8)
    for _ in range(30):
        e.run_e2e_rgb(rgb)
    assert "torch" not in sys.modules
    print(json.dumps(dict(metal_mb=e.memory(), rss_mb=psutil.Process().memory_info().rss/1e6)))
"""
    return json.loads(
        subprocess.check_output(
            [
                sys.executable,
                "-c",
                f"import sys; sys.path.insert(0,{str(Path(__file__).parent)!r})\n" + script,
                json.dumps(options),
            ]
        )
    )


def gpu(e, fn):
    values = []
    for i in range(70):
        fn(i)
        values.append(e.profile()[0])
    return stats(values[10:])


def profile(rgb, options):
    # Separately compiled prefixes can change fusion. Durations are cumulative.
    result = {}
    for tap, key in ((43, "backbone"), (46, "sppf"), (56, "c2psa"), (95, "neck"), (0, "decode")):
        with MetalEngine(**options, tap=tap) as e:
            e.letterbox(rgb)
            result[key] = gpu(e, lambda _: e.run_static())
    return result


def run(ds, frames, ref, base, name):
    sparse = name == "R5"
    options = dict(optimization=1, promote=PROMOTE, raw_heads=sparse)
    payload = {
        k: base[k] for k in ("weights_sha256", "image_size", "frame_ids", "subset", "cpu_nms")
    }
    payload.update(
        round=name,
        device="Apple Metal",
        letterbox="Metal 3 INTER_LINEAR",
        title="NCHW Level 1 + " + ("Metal sparse DFL" if sparse else "graph decode"),
        options=options,
        standalone=standalone(options),
    )
    with MetalEngine(**options) as e:
        batch = np.concatenate([e.letterbox(rgb).copy() for rgb in frames[:8]])
        x = batch[:1].copy()
        payload["model_b1"] = measure(e, lambda _: e.run_fp16(x))
        payload["static_b1"] = measure(e, lambda _: e.run_static())
        stages = []

        def step(i):
            e.run_e2e_rgb(frames[i % len(frames)])
            stages.append(e.ms.copy())

        payload["e2e_b1"] = measure(e, step)
        payload["mpsgraph_split"] = e.profile()[1]
        payload["cpu_wall_stages"] = {
            k: stats(v)
            for k, v in zip(
                ("copy_and_encode_letterbox", "graph_encode_and_wait", "post"),
                np.array(stages[-100:]).T,
                strict=True,
            )
        }
        payload["letterbox_gpu"] = gpu(e, lambda i: e.letterbox(frames[i % len(frames)]))
        if sparse:
            hw = frames[0].shape[:2]
            e.letterbox(frames[0])
            payload["raw_heads_gpu"] = gpu(e, lambda _: e.stage(False, hw))
            payload["sparse_gpu"] = gpu(e, lambda _: e.stage(True, hw))

        def predict(rgb):
            d = e.run_e2e_rgb(rgb).copy()
            if sparse:
                e.run_static()
                np.testing.assert_allclose(e.post(e.output, rgb.shape[:2]), d, atol=2e-4, rtol=1e-5)
            return e.output, d

        payload["parity"] = parity(ref, predict, frames)
        print(name, payload["parity"], flush=True)
        start = time.perf_counter()
        preds = {i: e.run_e2e_rgb(ds.load_rgb(i), 0.001, 0.70).copy() for i in ds.image_ids}
        if any(not np.isfinite(d).all() for d in preds.values()):
            raise ValueError("Nonfinite detection")
        payload["coco_val500"] = asdict(
            evaluate_coco_predictions(ds, preds, eval_time_s=time.perf_counter() - start)
        )
    with MetalEngine(batch=8, **options) as e:
        payload["model_b8"] = measure(e, lambda _: e.run_fp16(batch), 20, 60)
        payload["b8_cosine"] = float(
            torch.nn.functional.cosine_similarity(
                ref[0][:8].flatten().double(), torch.from_numpy(e.output).flatten().double(), dim=0
            )
        )
    if not sparse:
        payload["prefix_gpu_cumulative"] = profile(frames[0], options)
    payload["accuracy_delta"] = {
        k: payload["coco_val500"][k] - base["coco_val500"][k] for k in ("map50_95", "map50")
    }
    payload["passes_zero_degradation"] = min(payload["accuracy_delta"].values()) >= 0
    p = payload["parity"]
    payload["locked"] = (
        payload["passes_zero_degradation"]
        and p["det_matched_rate"] == 1
        and p["cand_total_boxes"] == p["ref_total_boxes"] == 87
    )
    print(json.dumps(payload, allow_nan=False), flush=True)
    return payload


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--coco", type=Path, default=Path("/tmp/fourspeed-coco"))
    args = parser.parse_args()
    ds = CocoDataset(
        "sorted500", args.coco / "val2017", args.coco / "annotations/instances_val2017.json"
    )
    rounds = json.loads(ROUNDS.read_text())
    base = rounds["R0"]
    if len(ds.image_ids) != 500 or ds.image_ids[:16] != base["frame_ids"]:
        raise ValueError("COCO subset mismatch")
    if hashlib.sha256(WEIGHTS.read_bytes()).hexdigest() != base["weights_sha256"]:
        raise ValueError("R0 checkpoint mismatch")
    binary = Path(json.loads(IR.read_text())["weights_file"])
    if not binary.is_absolute() or not binary.exists():
        binary = IR.parent / binary.name
    if hashlib.sha256(binary.read_bytes()).hexdigest() != rounds["R3"]["native_meta"]["ir_sha256"]:
        raise ValueError("R3 IR weights mismatch")
    frames = [ds.load_rgb(i) for i in base["frame_ids"]]
    verify_resize(frames)
    ref = reference(frames)
    torch.mps.empty_cache()
    for name in ("R4", "R5"):
        result = run(ds, frames, ref, base, name)
        save_round_result(ROUNDS, name, result)


if __name__ == "__main__":
    main()
