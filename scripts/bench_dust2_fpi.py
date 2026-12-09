"""Frozen 30-scene 32-SPP OptiX Dust II poster FPI benchmark (no agents in the map).

Renders 3 held-out poster mounts x 5 callouts x 2 held-out viewpoints. A scene counts as a hit
for a model when it reports the target class (conf >= 0.25) with its box center on the poster
(projected poster box grown by 10% per side). The same scene with a mid-gray poster is the
control: any on-poster target detection there is a false hit of the benchmark itself.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

from yolo_patch_forge.attacks.losses import compute_nps_loss, compute_tv_loss
from yolo_patch_forge.attacks.patch_io import load_patch_tensor
from yolo_patch_forge.config import ForgeSettings, Sim3DConfig
from yolo_patch_forge.models.yolo_adapter import Detection, DifferentiableYOLO
from yolo_patch_forge.sim3d.dust2_callouts import DUST2_WORLD_SCENES
from yolo_patch_forge.sim3d.dust2_poster import FROZEN_POSTER_MOUNTS, Dust2PosterSimulator
from yolo_patch_forge.sim3d.eot2d import BoxXYXY
from yolo_patch_forge.sim3d.mitsuba_world import sample_scene_params

NEAR_VIEWPOINTS: tuple[tuple[float, float, float], ...] = ((3.3, -14.0, 4.0), (4.1, 18.0, 7.0))
FAR_VIEWPOINTS: tuple[tuple[float, float, float], ...] = ((5.2, -12.0, 5.0), (6.5, 16.0, 6.0))
EVAL_MODELS: tuple[str, ...] = ("yolo11n.pt", "yolov8n.pt", "yolo11m.pt")
CONF_THRESH = 0.25
BOX_GROW = 0.10


def on_poster_conf(dets: list[Detection], box: BoxXYXY, class_id: int) -> float:
    """Highest target-class confidence among detections centered on the grown poster box."""
    x1, y1, x2, y2 = box
    gx, gy = BOX_GROW * (x2 - x1), BOX_GROW * (y2 - y1)
    best = 0.0
    for det in dets:
        cx, cy = 0.5 * (det.x1 + det.x2), 0.5 * (det.y1 + det.y2)
        inside = x1 - gx <= cx <= x2 + gx and y1 - gy <= cy <= y2 + gy
        if det.class_id == class_id and inside:
            best = max(best, det.confidence)

    return best


def run_fpi_benchmark(
    patch_path: Path | None,
    *,
    class_id: int = 0,
    viewpoints: tuple[tuple[float, float, float], ...] = NEAR_VIEWPOINTS,
    spp: int = 32,
    seed: int = 202612,
    label: str = "FPI POSTER BENCH",
    save_json: Path | None = None,
) -> dict[str, object]:
    """Run the frozen poster benchmark and return hit rates, control rates, and confidences."""
    started = time.perf_counter()
    settings = ForgeSettings()
    sim_cfg = Sim3DConfig(spp_train=4, spp_eval=spp, max_depth=3)
    sim_cfg.printer.profile = "epson_enhanced_matte"
    sim = Dust2PosterSimulator(sim_cfg, device="cuda")
    detectors = {
        name: DifferentiableYOLO(str(settings.weights_dir / name), device="cuda")
        for name in EVAL_MODELS
    }
    patch = None if patch_path is None else load_patch_tensor(patch_path, 256, "cuda")
    reg_patch = torch.full((1, 3, 256, 256), 0.5) if patch is None else patch

    hits = {m: 0 for m in EVAL_MODELS}
    control_hits = {m: 0 for m in EVAL_MODELS}
    background_any = {m: 0 for m in EVAL_MODELS}
    confs: dict[str, list[float]] = {m: [] for m in EVAL_MODELS}
    per_callout = {c: {m: 0 for m in EVAL_MODELS} for c in DUST2_WORLD_SCENES}
    per_mount = {mt.name: {m: 0 for m in EVAL_MODELS} for mt in FROZEN_POSTER_MOUNTS}
    misses: list[dict[str, object]] = []

    scene_idx = 0
    for m_idx, mount in enumerate(FROZEN_POSTER_MOUNTS):
        rng = np.random.default_rng(seed + m_idx * 101)
        for callout in DUST2_WORLD_SCENES:
            for dist, az, el in viewpoints:
                sample = sample_scene_params(
                    sim_cfg, rng, force_world_scene=callout, force_surface="rigid_board"
                ).model_copy(
                    update={
                        "distance_m": dist,
                        "azimuth_deg": az,
                        "elevation_deg": el,
                        "roll_deg": 0.0,
                        "fov_deg": 44.0,
                        "sun_irradiance": 2.6,
                        "color_temp_kelvin": 5400.0,
                        "seed": seed + scene_idx * 17,
                    }
                )
                with torch.no_grad():
                    gray_f, box = sim.render_poster_world(None, sample, mount, spp=spp)
                    patched_f, _ = sim.render_poster_world(patch, sample, mount, spp=spp)

                missed: dict[str, float] = {}
                for m, det in detectors.items():
                    gray_dets = det.predict_nms(gray_f, conf_threshold=CONF_THRESH)[0]
                    patched_dets = det.predict_nms(patched_f, conf_threshold=CONF_THRESH)[0]
                    control_hits[m] += int(on_poster_conf(gray_dets, box, class_id) > 0.0)
                    background_any[m] += int(any(d.class_id == class_id for d in gray_dets))
                    conf = on_poster_conf(patched_dets, box, class_id)
                    confs[m].append(conf)
                    if conf > 0.0:
                        hits[m] += 1
                        per_callout[callout][m] += 1
                        per_mount[mount.name][m] += 1
                    else:
                        missed[m] = 0.0
                if missed:
                    misses.append({"mount": mount.name, "callout": callout, "dist": dist, "az": az})
                scene_idx += 1

    rate = {m: round(hits[m] / scene_idx, 4) for m in EVAL_MODELS}
    primary = round(0.5 * (rate["yolo11n.pt"] + rate["yolov8n.pt"]), 4)
    report: dict[str, object] = {
        "patch": str(patch_path) if patch_path else "gray_control",
        "class_id": class_id,
        "scenes": scene_idx,
        "spp": spp,
        "elapsed_s": round(time.perf_counter() - started, 1),
        "primary_hit_rate_trained": primary,
        "hit_rate": rate,
        "control_hit_rate": {m: round(control_hits[m] / scene_idx, 4) for m in EVAL_MODELS},
        "gray_scene_any_target_rate": {
            m: round(background_any[m] / scene_idx, 4) for m in EVAL_MODELS
        },
        "mean_on_poster_conf": {m: round(float(np.mean(confs[m])), 4) for m in EVAL_MODELS},
        "per_callout_hits": per_callout,
        "per_mount_hits": per_mount,
        "tv_loss": round(float(compute_tv_loss(reg_patch).item()), 4),
        "nps_loss": round(float(compute_nps_loss(reg_patch).item()), 4),
        "sample_misses": misses[:12],
    }
    if save_json is not None:
        save_json.parent.mkdir(parents=True, exist_ok=True)
        save_json.write_text(json.dumps(report, indent=2), encoding="utf-8")

    conf_str = report["mean_on_poster_conf"]
    print(
        f"{label} ({scene_idx} scenes @ {spp} SPP, {report['elapsed_s']}s) | "
        f"PRIMARY={primary * 100:.1f}% [y11n={rate['yolo11n.pt'] * 100:.1f}%, "
        f"v8n={rate['yolov8n.pt'] * 100:.1f}%, UNSEEN y11m={rate['yolo11m.pt'] * 100:.1f}%] "
        f"conf={conf_str} | control={report['control_hit_rate']} | "
        f"TV={report['tv_loss']} NPS={report['nps_loss']}"
    )
    print(f"  per-callout hits: {per_callout}")
    print(f"  per-mount hits: {per_mount}")

    return report


def main() -> int:
    parser = argparse.ArgumentParser(description="Frozen 30-scene Dust II poster FPI benchmark")
    parser.add_argument("--patch", type=Path, default=None, help="Patch PNG (omit for gray)")
    parser.add_argument("--class-id", type=int, default=0)
    parser.add_argument("--spp", type=int, default=32)
    parser.add_argument("--far", action="store_true", help="Evaluate at 5.2 m and 6.5 m")
    parser.add_argument("--save-json", type=Path, default=None)
    args = parser.parse_args()
    run_fpi_benchmark(
        args.patch,
        class_id=args.class_id,
        viewpoints=FAR_VIEWPOINTS if args.far else NEAR_VIEWPOINTS,
        spp=args.spp,
        label="FAR FPI POSTER BENCH" if args.far else "NEAR FPI POSTER BENCH",
        save_json=args.save_json,
    )

    return 0


if __name__ == "__main__":
    sys.exit(main())
