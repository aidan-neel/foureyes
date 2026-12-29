"""Reproduce vendor parity and timings on a Mac. Run with the Forge source on PYTHONPATH."""

import argparse
import hashlib
import json
import os
import resource
import sys
from collections import Counter
from pathlib import Path
from time import perf_counter

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "runs/fourspeed"
MODELS = RUN / "foureyes_models"
CACHE = RUN / "foureyes_eval"
sys.path.insert(0, str(ROOT / "src/yolo_patch_forge/defense"))
from foureyes_pkg._names import MODEL_NAMES, SOURCE_TIERS, source_tier  # noqa: E402


def bundle_path(tier, precision):
    name = MODEL_NAMES[tier]
    return MODELS / (name if precision == "fp16" else f"{name}_{precision}")


def samples(coco):
    import cv2

    from yolo_patch_forge.defense.v3_letterbox import letterbox_rgb

    paths = sorted(coco.glob("*.jpg"))
    if len(paths) < 240:
        raise ValueError("Need at least 240 COCO val2017 images")
    for path in paths[:200]:
        yield path.stem, letterbox_rgb(cv2.imread(str(path))[:, :, ::-1].copy())[0]
    rng = np.random.default_rng(12345)
    for index, path in enumerate(paths[200:240]):
        scene = cv2.resize(cv2.imread(str(path)), (640, 640))[:, :, ::-1].copy()
        size = (12, 20, 32, 48, 64, 96, 136, 190, 232, 280)[index % 10]
        patch = rng.integers(0, 256, (size, size, 3), dtype=np.uint8)
        if index >= 10:
            patch = cv2.GaussianBlur(patch, (0, 0), (0.6, 2, 5)[index // 10 - 1])
        if index >= 30:
            patch = cv2.addWeighted(patch, 0.3, np.full_like(patch, 125), 0.7, 0)
        top, left = rng.integers(20, 620 - size, 2)
        scene[top : top + size, left : left + size] = patch
        yield f"patch{index}", scene
    yield "noise", rng.integers(0, 256, (640, 640, 3), dtype=np.uint8)
    for shade in (114, 0, 255):
        yield f"solid{shade}", np.full((640, 640, 3), shade, np.uint8)
    for height, width in ((1080, 1920), (480, 640), (1080, 810)):
        yield (
            f"size{width}x{height}",
            cv2.resize(cv2.imread(str(paths[0])), (width, height))[:, :, ::-1].copy(),
        )


def reference(tier, weights):
    from unittest.mock import patch

    from yolo_patch_forge.defense import local_runner

    spec = local_runner.MODEL_SPECS[tier]
    path = weights / spec.assets[0].release_asset
    # Collapse uses float64. Defer the MPS transfer to the engine's normal .to(device).
    load_models = local_runner.load_v3_models
    with patch.object(
        local_runner, "load_v3_models", lambda paths, device: load_models(paths, "cpu")
    ):
        return local_runner.LocalPatchDetector(spec, (path,), device="mps")


def prepare(tier, weights, coco):
    import cv2

    from yolo_patch_forge.defense.mitigate import dilate
    from yolo_patch_forge.defense.v3_letterbox import letterbox_rgb, unpad_prob_map

    model = reference(tier, weights)
    folder = CACHE / MODEL_NAMES[tier]
    folder.mkdir(parents=True, exist_ok=True)
    rows = {}
    for name, rgb in samples(coco):
        canvas, rect = letterbox_rgb(rgb)
        prob, score, _ = model.predict_canvas(canvas)
        if not np.isfinite(prob).all() or not np.isfinite(score):
            raise ValueError(f"Nonfinite Torch reference for {name}")
        original = unpad_prob_map(prob, rect, rgb.shape[:2])
        mask = np.zeros(original.shape, bool)
        if score >= model.spec.thr_at_5:
            left, top, width, height = rect
            crop = prob[top : top + height, left : left + width]
            grown = dilate(crop >= model.spec.flagged_pixel_threshold, 12)
            mask = cv2.resize(
                grown.astype(np.uint8), rgb.shape[1::-1], interpolation=cv2.INTER_NEAREST
            ).astype(bool)
        boxes = []
        count, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
        for label in range(1, count):
            left, top, width, height, area = stats[label].tolist()
            values = original[labels == label]
            boxes.append(
                [
                    left,
                    top,
                    left + width,
                    top + height,
                    float(values.max()),
                    float(values.mean()),
                    area,
                ]
            )
        if mask.any():
            np.save(folder / name, np.packbits(mask))
        rows[name] = {"score": score, "boxes": boxes}
        if len(rows) % 25 == 0 or name.startswith("patch"):
            print(MODEL_NAMES[tier], name, score, flush=True)
    (folder / "reference.json").write_text(json.dumps(rows, indent=2))


def fingerprints(root):
    result = {}
    for path in sorted(root.rglob("*")):
        if path.is_file() and path.suffix != ".ts":
            with path.open("rb") as stream:
                result[str(path.relative_to(root))] = hashlib.file_digest(
                    stream, "sha256"
                ).hexdigest()
    return result


def _group(key):
    if key.isdigit():
        return "clean"
    return "stress" if key.startswith(("patch", "noise")) else "edge"


def verify_fills(model, rgb, result):
    from yolo_patch_forge.defense.mitigate import fill

    differences = {}
    for mode in ("gray", "bleed", "svd80"):
        reference_image = fill(rgb, result.mask, mode, margin=12)
        image = model.mitigate(rgb, result, mode)
        error = np.abs(reference_image.astype(np.int16) - image)
        differences[mode] = dict(max=int(error.max()), changed=int(np.count_nonzero(error)))
    return differences


def compare(tier, precision, coco):
    from foureyes_pkg.guard import Guard

    folder = CACHE / MODEL_NAMES[tier]
    reference_rows = json.loads((folder / "reference.json").read_text())
    rows = {}
    bundle = bundle_path(tier, precision)
    with Guard(bundle) as model:
        for name, rgb in samples(coco):
            expected = reference_rows[name]
            result = model.scan(rgb)
            if not np.isfinite(result.prob_map).all() or not np.isfinite(result.score):
                raise ValueError(f"Nonfinite Core ML result for {name}")
            if result.flagged != (result.score >= model.meta["thr_at_5"]):
                raise ValueError(f"Unexpected recall gate for {name}")
            truth = np.zeros_like(result.mask)
            if expected["boxes"]:
                truth = (
                    np.unpackbits(np.load(folder / f"{name}.npy"), count=truth.size)
                    .reshape(truth.shape)
                    .astype(bool)
                )
            union = np.count_nonzero(truth | result.mask)
            iou = np.count_nonzero(truth & result.mask) / union if union else 1.0
            boxes = sorted(result.boxes.tolist())
            ref_boxes = sorted(expected["boxes"])
            same_count = len(boxes) == len(ref_boxes)
            difference = np.abs(np.asarray(boxes) - ref_boxes) if boxes and same_count else None
            rows[name] = dict(
                score=result.score,
                ref=expected["score"],
                stage=result.stage,
                delta=abs(result.score - expected["score"]),
                iou=iou,
                nonempty=bool(union),
                count_equal=same_count,
                box_max_px=float(difference[:, :4].max())
                if difference is not None
                else (0 if same_count else None),
                box_stats_max=float(difference[:, 4:6].max()) if difference is not None else None,
                area_max_px=float(difference[:, 6].max()) if difference is not None else None,
            )
            if result.flagged and tier == "v13_fable" and precision == "fp16":
                rows[name]["fills"] = verify_fills(model, rgb, result)
            if name in ("patch5", "patch21", "000000000285"):
                np.save(folder / f"{precision}_{name}_mask", result.mask)
            if len(rows) % 50 == 0 or name.startswith("patch"):
                print(
                    MODEL_NAMES[tier],
                    precision,
                    name,
                    rows[name]["delta"],
                    result.stage,
                    flush=True,
                )
        report = {
            "model": MODEL_NAMES[tier],
            "source_tier": tier,
            "sha256": fingerprints(bundle),
            "units": {f"{index}_{fn}": layer.units for (index, fn), layer in model.models.items()},
        }
        for group in ("clean", "stress", "edge", "all"):
            cases = {
                key: row for key, row in rows.items() if group == "all" or group == _group(key)
            }
            deltas = [row["delta"] for row in cases.values()]
            nonempty = [row["iou"] for row in cases.values() if row["nonempty"]]
            stats = dict(
                count=len(cases),
                max=max(deltas),
                mean=float(np.mean(deltas)),
                p95=float(np.percentile(deltas, 95)),
                min_iou=min(nonempty, default=1.0),
                mean_iou=float(np.mean(nonempty)) if nonempty else None,
                nonempty=len(nonempty),
                stages=dict(Counter(row["stage"] for row in cases.values())),
                box_count_errors=sum(not row["count_equal"] for row in cases.values()),
                max_box_px=max(row["box_max_px"] or 0 for row in cases.values()),
            )
            for gate in ("thr_at_5", "thr_at_1"):
                threshold = model.meta[gate]
                stats[gate] = [
                    key
                    for key, row in cases.items()
                    if (row["score"] >= threshold) != (row["ref"] >= threshold)
                ]
            report[group] = stats
        print(report, flush=True)
        report["rows"] = rows
        (folder / f"{precision}.json").write_text(json.dumps(report, indent=2))


def save_inputs(coco):
    import cv2

    selected = {"000000000285": "clean", "patch5": "hit", "patch21": "borderline"}
    for name, image in samples(coco):
        if name not in selected:
            continue
        label = selected[name]
        np.save(CACHE / label, image)
        if label != "borderline":
            bgr = cv2.resize(image, (1920, 1080))[:, :, ::-1].copy()
            np.save(CACHE / f"{label}_1080p_bgr", bgr)


def torch_scan(model, image, bgr):
    import cv2

    from yolo_patch_forge.defense.mitigate import dilate
    from yolo_patch_forge.defense.v3_letterbox import letterbox_rgb, unpad_prob_map

    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB) if bgr else image
    canvas, rect = letterbox_rgb(rgb)
    prob, score, _ = model.predict_canvas(canvas)
    original = unpad_prob_map(prob, rect, rgb.shape[:2])
    if score >= model.spec.thr_at_5:
        left, top, width, height = rect
        crop = prob[top : top + height, left : left + width]
        grown = dilate(crop >= model.spec.flagged_pixel_threshold, 12)
        mask = cv2.resize(grown.astype(np.uint8), rgb.shape[1::-1], interpolation=cv2.INTER_NEAREST)
        count, labels, _, _ = cv2.connectedComponentsWithStats(mask)
        for label in range(1, count):
            values = original[labels == label]
            values.max()
            values.mean()
    return score


def benchmark(tier, precision, weights):
    torch_run = precision == "mps"
    bundle = bundle_path(tier, precision)
    if torch_run:
        from yolo_patch_forge.defense.local_runner import MODEL_SPECS

        paths = [weights / MODEL_SPECS[tier].assets[0].release_asset]
        if tier.startswith("v13"):
            paths.append(weights / "yolo11n.pt")
    else:
        from foureyes_pkg.guard import Guard

        paths = [path for path in bundle.rglob("*") if path.is_file()]
    report = {"disk_bytes": sum(path.stat().st_size for path in paths)}
    start = perf_counter()
    model = reference(tier, weights) if torch_run else Guard(bundle)
    report["load_ms"] = (perf_counter() - start) * 1000
    report["load_peak_mib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20
    for label in ("clean", "hit", "borderline", "clean_1080p_bgr", "hit_1080p_bgr"):
        image = np.load(CACHE / f"{label}.npy")
        bgr = label.endswith("bgr")
        timings = []
        for iteration in range(120):
            start = perf_counter()
            if torch_run:
                score = torch_scan(model, image, bgr)
            else:
                result = model.scan_bgr(image) if bgr else model.scan(image)
                score = result.score
            elapsed = (perf_counter() - start) * 1000
            if iteration >= 20:
                timings.append(elapsed)
        median, tail = np.percentile(timings, [50, 95])
        report[label] = dict(
            p50_ms=median,
            p95_ms=tail,
            fps=1000 / median,
            score=score,
            stage=None if torch_run else result.stage,
        )
        print(MODEL_NAMES[tier], precision, label, report[label], flush=True)
    report["peak_mib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20
    if not torch_run:
        model.close()
        report["forbidden_imports"] = list(
            {
                "cv2",
                "torch",
                "coremltools",
                "pydantic",
                "ultralytics",
                "torchvision",
                "scipy",
                "timm",
            }
            & sys.modules.keys()
        )
    (CACHE / MODEL_NAMES[tier] / f"timing_{precision}.json").write_text(
        json.dumps(report, indent=2)
    )


def plans(tier, precision):
    from yolo_patch_forge.fourspeed.coreml_rounds import placement

    folder = CACHE / MODEL_NAMES[tier]
    units = json.loads((folder / f"{precision}.json").read_text())["units"]
    root = bundle_path(tier, precision)
    meta = json.loads((root / "foureyes_meta.json").read_text())
    cu_names = {0: "CPU_ONLY", 1: "CPU_AND_GPU", 2: "ALL", 3: "CPU_AND_NE"}
    program = {}
    for index, stage in enumerate(meta["stages"]):
        name = stage["name"]
        if stage.get("layout") == "standalone":
            entries = [
                *((fn, file) for fn, file in stage.get("split_files", {}).items()),
                *((fn, file) for fn, file in stage.get("files", {}).items()),
            ]
            for fn, file in entries:
                path = root / file
                if not path.exists():
                    continue
                config = cu_names[units[f"{index}_{fn}"]]
                program[path.stem] = dict(config=config, preferred=placement(path, config))
        else:
            path = root / f"{name}.mlmodelc"
            if not path.exists():
                continue
            config = cu_names[units[f"{index}_full"]]
            program[name] = dict(config=config, preferred=placement(path, config))
    (folder / f"plan_{precision}.json").write_text(json.dumps(program, indent=2))
    print(MODEL_NAMES[tier], precision, program, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["prepare", "compare", "plans", "benchmark", "inputs"])
    parser.add_argument(
        "--tier", "--model", choices=(*SOURCE_TIERS, *SOURCE_TIERS.values()), default="foureyes_v1"
    )
    parser.add_argument("--precision", choices=["fp16", "w8", "mps"], default="fp16")
    parser.add_argument("--weights", type=Path, default=Path("/tmp/foureyes_weights"))
    parser.add_argument("--coco", type=Path, default=Path("/tmp/fourspeed-coco/val2017"))
    args = parser.parse_args()
    args.tier = source_tier(args.tier)
    CACHE.mkdir(parents=True, exist_ok=True)
    weights_dir, coco_dir = args.weights.resolve(), args.coco.resolve()
    if args.action == "inputs":
        save_inputs(coco_dir)
    elif args.action == "compare":
        compare(args.tier, args.precision, coco_dir)
    elif args.action == "plans":
        plans(args.tier, args.precision)
    else:
        if args.action == "prepare" or args.precision == "mps":
            link = CACHE / "weights"
            if not link.exists():
                link.symlink_to(weights_dir, target_is_directory=True)
            if link.resolve() != weights_dir:
                raise ValueError("Evaluation cache points at different weights")
            os.chdir(CACHE)
        if args.action == "prepare":
            prepare(args.tier, weights_dir, coco_dir)
        else:
            benchmark(args.tier, args.precision, weights_dir)
