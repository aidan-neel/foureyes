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

    recs = read_v3_fit_index("val", V3_CACHE_DIR)
    poster_recs = [r for r in recs if r.label == 1 and r.domain == "dust2_poster"][:60]
    shirt_recs = [r for r in recs if r.label == 1 and r.domain == "dust2_shirt"][:60]

    def _detect_np(arr: np.ndarray):
        t_in = torch.from_numpy(arr).permute(2, 0, 1)[None].float().to("cuda") / 255.0
        return yolo.predict_nms(t_in)[0]

    stats: dict[str, dict] = {}
    for method in ("none", "gray", "bleed"):
        for sup in (False,) if method == "none" else (False, True):
            fpi_rem = fpi_tot = fni_rec = fni_tot = 0
            for rec in poster_recs:
                s = load_v3_sample(rec, V3_CACHE_DIR)
                if rec.target_class_id is None or rec.target_box_xyxy is None:
                    continue
                t = torch.from_numpy(s.image).permute(2, 0, 1)[None].float() / 255.0
                _, probs, sc = eng(t.to("cuda"))
                flagged = float(sc.item()) >= thr5
                dmask = (
                    dilate(probs[0, 0].cpu().numpy() >= 0.15, 12)
                    if flagged
                    else np.zeros_like(s.mask)
                )
                filled = fill(s.image, dmask, method) if flagged and method != "none" else s.image
                dets = _detect_np(filled)
                if sup and flagged:
                    dets = suppress_inside(dets, dmask)
                fpi_tot += 1
                if hallucinated(dets, rec.target_class_id, rec.target_box_xyxy):
                    fpi_rem += 1
            for rec in shirt_recs:
                s = load_v3_sample(rec, V3_CACHE_DIR)
                if rec.target_class_id is None:
                    continue
                t = torch.from_numpy(s.image).permute(2, 0, 1)[None].float() / 255.0
                _, probs, sc = eng(t.to("cuda"))
                flagged = float(sc.item()) >= thr5
                dmask = (
                    dilate(probs[0, 0].cpu().numpy() >= 0.15, 12)
                    if flagged
                    else np.zeros_like(s.mask)
                )
                filled = fill(s.image, dmask, method) if flagged and method != "none" else s.image
                dets = _detect_np(filled)
                if sup and flagged:
                    dets = suppress_inside(dets, dmask)
                fni_tot += 1
                if object_found(dets, rec.target_class_id, rec.target_box_xyxy):
                    fni_rec += 1
            stats[f"{method}_sup{int(sup)}"] = {
                "poster_hallucinations": f"{fpi_rem}/{fpi_tot}",
                "shirt_recovered": f"{fni_rec}/{fni_tot}",
                "shirt_recovery_rate": round(fni_rec / max(1, fni_tot), 4),
            }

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
