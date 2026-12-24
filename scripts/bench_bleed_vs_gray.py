"""Dev-only benchmark comparing Seamless `bleed` vs `gray` fill on real detector masks + visuals."""

from __future__ import annotations

import json
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image, ImageFile

from yolo_patch_forge.defense.detectors.segnet_v3 import (
    ScoreRule,
    V3DetectorEngine,
    V3InferenceConfig,
)
from yolo_patch_forge.defense.detectors.v3_roi_refine import RoiRefineConfig
from yolo_patch_forge.defense.mitigate import (
    dilate,
    fill,
    hallucinated,
    object_found,
    suppress_inside,
)
from yolo_patch_forge.defense.v3_schema import V3_CACHE_DIR, load_v3_sample, read_v3_fit_index
from yolo_patch_forge.defense.v13_viz import render_heatmap
from yolo_patch_forge.models.yolo_adapter import DifferentiableYOLO

ImageFile.LOAD_TRUNCATED_IMAGES = True
OUT_DIR = Path("runs/defense_v14/visuals")


def _bench_fill_latency() -> dict:
    rng = np.random.default_rng(7)
    img = rng.integers(0, 256, size=(640, 640, 3), dtype=np.uint8)
    out: dict[str, dict] = {}
    for side in (100, 200, 320):
        mask = np.zeros((640, 640), dtype=bool)
        y0, x0 = (640 - side) // 2, (640 - side) // 2
        mask[y0 : y0 + side, x0 : x0 + side] = True
        for method in ("gray", "bleed"):
            fill(img, mask, method)  # warmup
            times = []
            for _ in range(40):
                t0 = time.perf_counter()
                fill(img, mask, method)
                times.append((time.perf_counter() - t0) * 1000.0)
            out[f"{method}_{side}px"] = {
                "p50_ms": round(float(np.median(times)), 3),
                "p95_ms": round(float(np.quantile(times, 0.95)), 3),
            }
    return out


def _render_showcase(engine: V3DetectorEngine, thr5: float) -> Path:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    # Use 2 real val positives (poster + shirt) for zero held-out leakage showcase
    recs = read_v3_fit_index("val", V3_CACHE_DIR)
    picks = [
        next(r for r in recs if r.label == 1 and r.domain == "dust2_poster"),
        next(r for r in recs if r.label == 1 and r.domain == "dust2_shirt"),
    ]
    rows_img = []
    for rec in picks:
        sample = load_v3_sample(rec, V3_CACHE_DIR)
        img = sample.image
        t = torch.from_numpy(img).permute(2, 0, 1)[None].float() / 255.0
        _, probs, sc = engine(t.to(engine.device))
        pmap = probs[0, 0].detach().cpu().numpy()
        flagged = float(sc.item()) >= thr5
        raw = pmap >= (0.15 if flagged else 0.30)
        dmask = dilate(raw, 12) if flagged else np.zeros_like(raw)

        tiles = [
            ("Input", img),
            ("Ember", render_heatmap(img, pmap, style="ember", flagged=flagged, dilation_px=12)),
            (
                "Phosphor",
                render_heatmap(img, pmap, style="phosphor", flagged=flagged, dilation_px=12),
            ),
            ("Gray Fill", fill(img, dmask, "gray")),
            ("Bleed Fill", fill(img, dmask, "bleed")),
        ]
        labeled = []
        for title, tile in tiles:
            tile_s = cv2.resize(tile, (320, 320), interpolation=cv2.INTER_AREA)
            cv2.rectangle(tile_s, (0, 0), (320, 26), (12, 16, 24), -1)
            cv2.putText(
                tile_s,
                title,
                (8, 18),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (235, 242, 250),
                1,
                cv2.LINE_AA,
            )
            labeled.append(tile_s)
        rows_img.append(np.concatenate(labeled, axis=1))

    grid = np.concatenate(rows_img, axis=0)
    out_p = OUT_DIR / "bleed_and_phosphor_showcase.png"
    Image.fromarray(grid).save(out_p)
    return out_p


def _score_fills(eng: V3DetectorEngine, yolo: DifferentiableYOLO, thr5: float) -> dict:
    """Count fake objects left on posters and real objects found on shirts, over all of `val`."""
    configs = [("none", False)] + [(m, s) for m in ("gray", "bleed") for s in (False, True)]
    counts = {c: {"dust2_poster": [0, 0], "dust2_shirt": [0, 0]} for c in configs}
    flagged_n = {"dust2_poster": 0, "dust2_shirt": 0}
    for rec in read_v3_fit_index("val", V3_CACHE_DIR):
        if not rec.label or rec.domain not in flagged_n or rec.target_class_id is None:
            continue
        if rec.domain == "dust2_poster" and rec.target_box_xyxy is None:
            continue
        image = load_v3_sample(rec, V3_CACHE_DIR).image
        t = torch.from_numpy(image).permute(2, 0, 1)[None].float().to("cuda") / 255.0
        _, probs, score = eng(t)
        flagged = float(score.item()) >= thr5
        flagged_n[rec.domain] += flagged
        mask = dilate(probs[0, 0].cpu().numpy() >= 0.15, 12) if flagged else None
        dets_by_fill = {}
        for method in ("none", "gray", "bleed"):
            use = image if mask is None or method == "none" else fill(image, mask, method)
            t_in = torch.from_numpy(use).permute(2, 0, 1)[None].float().to("cuda") / 255.0
            dets_by_fill[method] = yolo.predict_nms(t_in)[0]
        check = hallucinated if rec.domain == "dust2_poster" else object_found
        for method, suppress in configs:
            dets = dets_by_fill[method]
            if suppress and mask is not None:
                dets = suppress_inside(dets, mask)
            tally = counts[method, suppress][rec.domain]
            tally[0] += bool(check(dets, rec.target_class_id, rec.target_box_xyxy))
            tally[1] += 1
    return {"flagged": flagged_n} | {
        f"{method}_sup{int(suppress)}": {
            "poster_hallucinations": "/".join(map(str, c["dust2_poster"])),
            "shirt_recovered": "/".join(map(str, c["dust2_shirt"])),
            "shirt_recovery_rate": round(c["dust2_shirt"][0] / max(1, c["dust2_shirt"][1]), 4),
        }
        for (method, suppress), c in counts.items()
    }


def main() -> None:
    op = json.loads(Path("runs/defense_v13/frozen_operating_points.json").read_text())
    thr5 = float(op["val"]["thr_at_5"])
    inf = op["inference"]
    eng = V3DetectorEngine(
        V3InferenceConfig(
            checkpoints=(Path(inf["checkpoints"][0]),),
            weights=tuple(inf["weights"]),
            scales=tuple(inf["scales"]),
            hflip=bool(inf["hflip"]),
            roi_refine=RoiRefineConfig(**inf["roi_refine"]),
            score_rule=ScoreRule(**inf["score_rule"]),
            fusion_mode=inf["fusion_mode"],
            cascade_gray_zone=tuple(inf["cascade_gray_zone"]),
            cascade_fade_width=float(inf["cascade_fade_width"]),
            input_size=int(inf["input_size"]),
            native_fp16=True,
            cuda_graph=True,
            collapse_fpn=True,
        ),
        device="cuda",
    )
    yolo = DifferentiableYOLO(model_name="yolo11n.pt", device="cuda")

    stats = _score_fills(eng, yolo, thr5)
    showcase_p = _render_showcase(eng, thr5)
    report = {
        "latency": _bench_fill_latency(),
        "val_detector_masks": stats,
        "showcase": str(showcase_p),
    }
    out_json = Path("runs/defense_v14/bleed_vs_gray_val.json")
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
