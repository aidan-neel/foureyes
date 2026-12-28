"""Run after native_metal/build.sh and mps_bench. Use --round R2 or R3."""

import argparse
import gc
import hashlib
import json
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import psutil
import torch
from ultralytics.utils.nms import non_max_suppression

from .bench import compute_parity, save_round_result
from .coco_eval import CocoDataset, evaluate_coco_predictions, letterbox_rgb, rescale_boxes_xyxy
from .metal_engine import IR, MetalEngine
from .mps_bench import OUT, _input, _models, benchmark_mps_model
from .py_opt import build_yolo11s_fp16

WEIGHTS = OUT / "yolo11s.pt"
ROUNDS = OUT / "mps_rounds.json"


def reference(frames):
    model, _ = _models(WEIGHTS, False, None)
    outputs = []
    dets = []
    for rgb in frames:
        x, r, pad = _input(rgb, False)
        raw = model(x).cpu().float()
        outputs.append(raw)
        det = non_max_suppression(raw.clone(), 0.25, 0.45, max_det=300)[0].numpy()
        det[:, :4] = rescale_boxes_xyxy(det[:, :4], rgb.shape[:2], r, pad)
        dets.append(det)
    return torch.cat(outputs), dets


def parity(ref, predict, frames):
    raw, dets = [], []
    for rgb in frames:
        y, d = predict(rgb)
        raw.append(y.copy())
        dets.append(d.copy())
    cand = torch.from_numpy(np.concatenate(raw))
    result = compute_parity(ref[0], cand, ref[1], dets).to_dict()
    a, b = ref[0].flatten().double(), cand.flatten().double()
    result["raw_cosine_sim"] = float(torch.nn.functional.cosine_similarity(a, b, dim=0))
    return result


def verify_resize(frames):
    checks = {}
    for last in (False, True):
        with MetalEngine(None, nhwc=last) as e:
            diffs = []
            for rgb in frames:
                x = e.letterbox(rgb)[0]
                x = x if last else x.transpose(1, 2, 0)
                diff = np.abs(np.rint(x.astype(np.float32) * 255) - letterbox_rgb(rgb)[0])
                diffs.append((float(diff.max()), float((diff == 0).mean())))
            worst = max(d[0] for d in diffs)
            exact = min(d[1] for d in diffs)
            if worst > 1 or exact < 0.98:
                raise ValueError(diffs)
            checks["nhwc" if last else "nchw"] = dict(max_u8_diff=worst, min_exact=exact)
    return checks


def timings(fn, warmup=30, iters=100):
    for i in range(warmup):
        fn(i)
    samples = []
    for i in range(iters):
        start = time.perf_counter_ns()
        fn(i)
        samples.append((time.perf_counter_ns() - start) / 1e6)
    return samples


def stats(samples):
    p50, p95 = np.percentile(samples, [50, 95])
    return dict(p50_ms=float(p50), p95_ms=float(p95), mean_ms=float(np.mean(samples)))


def measure(e, fn, warmup=30, iters=100):
    result = stats(timings(fn, warmup, iters))
    fps = 1000 / result["p50_ms"]
    return dict(
        **result,
        fps=fps,
        img_per_sec=e.batch * fps,
        batch_size=e.batch,
        warmup=warmup,
        iters=iters,
        metal_mb=e.memory(),
        rss_mb=psutil.Process().memory_info().rss / 1e6,
    )


def filters(e, raw, hw):
    results = {}
    for gpu in (False, True):
        e.gpu = gpu
        results["metal" if gpu else "neon"] = stats(timings(lambda i: e.post(raw, hw)))
        if not gpu:
            cpu = e.post(raw, hw).copy()
        else:
            np.testing.assert_array_equal(cpu, e.post(raw, hw))
    e.gpu = results["metal"]["p50_ms"] < results["neon"]["p50_ms"]
    results["selected"] = "metal" if e.gpu else "neon"
    return results


def evaluate(ds, predict):
    start = time.perf_counter()
    preds = {}
    for i in ds.image_ids:
        raw, d = predict(ds.load_rgb(i), 0.001, 0.70)
        if not np.isfinite(raw).all():
            raise ValueError(f"Nonfinite output for {i}")
        preds[i] = d.copy()
    return asdict(evaluate_coco_predictions(ds, preds, eval_time_s=time.perf_counter() - start))


def end_to_end(payload, e, predict, frames):
    stages = []

    def run(i):
        predict(frames[i % len(frames)])
        stages.append(e.ms.copy())

    result = measure(e, run)
    labels = (
        ("copy_and_encode_letterbox", "graph_encode_and_wait", "post")
        if payload["round"] == "R3"
        else ("letterbox", "model_including_decode", "post")
    )
    result["stages"] = {
        key: stats(values) for key, values in zip(labels, np.array(stages[-100:]).T, strict=True)
    }
    payload["e2e_b1"] = result


def round2(payload, ds, frames, ref):
    model = build_yolo11s_fp16(
        str(WEIGHTS), torch.device("mps"), channels_last=False, guarded=True, algebraic_fusion=True
    ).eval()
    with MetalEngine(None) as e:
        x = torch.from_numpy(e.letterbox(frames[0])).to("mps")
        traced = torch.jit.freeze(torch.jit.trace(model, x, check_trace=False).eval())
        torch.testing.assert_close(traced(x), model(x))

        def predict(rgb, conf=0.25, iou=0.45):
            start = time.perf_counter_ns()
            inp = torch.from_numpy(e.letterbox(rgb))
            pre = time.perf_counter_ns()
            raw = traced(inp.to("mps")).cpu().numpy()
            model_end = time.perf_counter_ns()
            d = e.post(raw, rgb.shape[:2], conf, iou)
            e.ms[:] = (
                (pre - start) / 1e6,
                (model_end - pre) / 1e6,
                (time.perf_counter_ns() - model_end) / 1e6,
            )
            return raw, d

        payload["title"] = "Metal letterbox + guarded FP16 NCHW TorchScript B1 / eager B8"
        payload["native_meta"]["filters"] = filters(e, predict(frames[0])[0], frames[0].shape[:2])
        payload["model_b1"] = benchmark_mps_model(lambda: traced(x)).to_dict()
        end_to_end(payload, e, predict, frames)
        batch = torch.from_numpy(
            np.concatenate([e.letterbox(rgb).copy() for rgb in frames[:8]])
        ).to("mps")
        payload["model_b8"] = benchmark_mps_model(lambda: model(batch), 8, 20, 60).to_dict()
        payload["parity"] = parity(ref, predict, frames)
        print(payload, flush=True)
        payload["coco_val500"] = evaluate(ds, predict)


def native_predict(e):
    def predict(rgb, conf=0.25, iou=0.45):
        det = e.run_e2e_rgb(rgb, conf, iou)
        return e.output, det

    return predict


def ablate(meta, frames, ref, ds, base):
    rows = []
    for last in (False, True):
        for level1 in (False, True):
            with MetalEngine(nhwc=last, optimization=1 if level1 else -1) as e:
                predict = native_predict(e)
                check = parity(ref, predict, frames)
                row = dict(
                    layout="nhwc" if last else "nchw",
                    optimization="level1" if level1 else "default",
                    parity=check,
                    static_b1=measure(e, lambda i: e.run_static()),
                )
                if not level1:
                    row["coco_val500"] = evaluate(ds, predict)
                print(row, flush=True)
                rows.append(row)
    meta["ablation"] = rows
    valid = [
        r
        for r in rows
        if r["parity"]["det_matched_rate"] == 1
        and r["parity"]["ref_total_boxes"] == r["parity"]["cand_total_boxes"]
    ]
    if not valid:
        raise ValueError("No graph matched all R0 detections")
    # Level 1 is also the SDK default. Compare layouts on the same full subset.
    scores = {r["layout"]: r["coco_val500"] for r in rows if "coco_val500" in r}

    def rank(row):
        score = scores[row["layout"]]
        delta = min(score[k] - base[k] for k in ("map50_95", "map50"))
        return max(0.0, -delta), row["static_b1"]["p50_ms"]

    best = min(valid, key=rank)
    meta["layout"] = best["layout"]
    meta["optimization"] = best["optimization"]
    return dict(
        nhwc=best["layout"] == "nhwc", optimization=1 if best["optimization"] == "level1" else -1
    )


def round3(payload, ds, frames, ref, base):
    meta = payload["native_meta"]
    payload["title"] = "Metal letterbox + MPSGraphExecutable + native NMS"
    options = ablate(meta, frames, ref, ds, base)
    with MetalEngine(**options) as e:
        predict = native_predict(e)
        x = e.letterbox(frames[0]).copy()
        e.run_fp16(x)
        meta["filters"] = filters(e, e.output, frames[0].shape[:2])
        payload["model_b1"] = measure(e, lambda i: e.run_fp16(x))
        payload["static_b1"] = measure(e, lambda i: e.run_static())
        end_to_end(payload, e, predict, frames)
        payload["parity"] = parity(ref, predict, frames)
        batch = np.concatenate([e.letterbox(rgb).copy() for rgb in frames[:8]])
        print("B1", payload["model_b1"], payload["e2e_b1"], flush=True)
        payload["coco_val500"] = evaluate(ds, predict)
    with MetalEngine(batch=8, **options) as e:
        payload["model_b8"] = measure(e, lambda i: e.run_fp16(batch), 20, 60)
        if not np.isfinite(e.output).all():
            raise ValueError("Nonfinite B8 prediction")
        meta["b8_cosine"] = float(
            torch.nn.functional.cosine_similarity(
                ref[0][:8].flatten().double(), torch.from_numpy(e.output).flatten().double(), dim=0
            )
        )


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--round", choices=["R2", "R3"], required=True)
    parser.add_argument("--coco", type=Path, default=Path("/tmp/fourspeed-coco"))
    args = parser.parse_args()
    ds = CocoDataset(
        "sorted500", args.coco / "val2017", args.coco / "annotations/instances_val2017.json"
    )
    base = json.loads(ROUNDS.read_text())["R0"]
    if len(ds.image_ids) != 500 or ds.image_ids[:16] != base["frame_ids"]:
        raise ValueError("COCO subset mismatch")
    if hashlib.sha256(WEIGHTS.read_bytes()).hexdigest() != base["weights_sha256"]:
        raise ValueError("R0 weights mismatch")
    frames = [ds.load_rgb(i) for i in ds.image_ids[:16]]
    payload = {
        k: base[k] for k in ("weights_sha256", "image_size", "frame_ids", "subset", "cpu_nms")
    }
    payload.update(
        round=args.round,
        device="Apple Metal",
        letterbox="Metal 3 INTER_LINEAR",
        native_meta={"resize": verify_resize(frames)},
    )
    ref = reference(frames)
    gc.collect()
    torch.mps.empty_cache()
    if args.round == "R2":
        round2(payload, ds, frames, ref)
    else:
        from tempfile import TemporaryDirectory

        from .graph_ir import export_yolo11s_ir

        with TemporaryDirectory() as folder:
            manifest, weights = export_yolo11s_ir(str(WEIGHTS), Path(folder), v2_opt=True)
            expected = json.loads(manifest.read_text())
            actual = json.loads(IR.read_text())
            expected.pop("weights_file")
            binary = Path(actual.pop("weights_file"))
            if not binary.is_absolute() or not binary.exists():
                binary = IR.parent / binary.name
            data = binary.read_bytes()
            if actual != expected or data != weights.read_bytes():
                raise ValueError("IR does not match R0 weights")
            payload["native_meta"]["ir_sha256"] = hashlib.sha256(data).hexdigest()
        round3(payload, ds, frames, ref, base["coco_val500"])
    payload["accuracy_delta"] = {
        key: payload["coco_val500"][key] - base["coco_val500"][key] for key in ("map50_95", "map50")
    }
    payload["passes_zero_degradation"] = min(payload["accuracy_delta"].values()) >= 0
    check = payload["parity"]
    payload["locked"] = (
        payload["passes_zero_degradation"]
        and check["det_matched_rate"] == 1
        and check["ref_total_boxes"] == check["cand_total_boxes"]
    )
    print(json.dumps(payload, indent=2, allow_nan=False), flush=True)
    save_round_result(ROUNDS, args.round, payload)


if __name__ == "__main__":
    main()
