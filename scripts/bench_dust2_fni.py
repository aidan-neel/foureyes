"""Frozen 30-scene 32-SPP OptiX-denoised full-PBR Dust II Person-FNI benchmark harness.

Evaluates any patch PNG across 5 Dust II callouts x 2 held-out viewpoints x 3 real CS2 agents
(t_phoenix, ct_sas, t_number_k) = 30 scenes on yolo11n.pt, yolov8n.pt, and unseen yolo11m.pt.
Every render runs full Mitsuba 3 path tracing from scratch with OptiX AI denoising.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch

from yolo_patch_forge.attacks.losses import compute_nps_loss, compute_tv_loss
from yolo_patch_forge.attacks.patch_io import load_patch_tensor
from yolo_patch_forge.config import Dust2CharacterType, ForgeSettings, Sim3DConfig
from yolo_patch_forge.models.yolo_adapter import DifferentiableYOLO
from yolo_patch_forge.sim3d.dust2_world import DUST2_WORLD_SCENES, Dust2WorldSimulator
from yolo_patch_forge.sim3d.mitsuba_world import sample_scene_params

# Frozen held-out viewpoints (never in training G-buffer bank): (dist_m, az_deg, elev_deg)
FROZEN_VIEWPOINTS: tuple[tuple[float, float, float], ...] = (
    (3.3, -14.0, 4.0),
    (4.1, 18.0, 7.0),
)
FAR_FROZEN_VIEWPOINTS: tuple[tuple[float, float, float], ...] = (
    (5.2, -12.0, 5.0),
    (6.5, 16.0, 6.0),
)
FROZEN_AGENTS: tuple[Dust2CharacterType, ...] = ("t_phoenix", "ct_sas", "t_number_k")
EVAL_MODELS: tuple[str, ...] = ("yolo11n.pt", "yolov8n.pt", "yolo11m.pt")
CONF_THRESH = 0.25


@dataclass
class _ModelStats:
    clean_hits: int = 0
    hidden: int = 0
    clean_confs: list[float] = field(default_factory=list)
    patched_confs: list[float] = field(default_factory=list)


def run_frozen_benchmark(
    patch_path: Path | None,
    *,
    spp: int = 32,
    seed: int = 202612,
    viewpoints: tuple[tuple[float, float, float], ...] = FROZEN_VIEWPOINTS,
    label: str = "FROZEN DUST2 BENCH",
    save_json: Path | None = None,
) -> dict[str, object]:
    """Run the exact frozen 30-scene Dust II real-CS2 OptiX benchmark and return metrics."""
    started = time.perf_counter()
    settings = ForgeSettings()
    sim_cfg = Sim3DConfig(spp_train=4, spp_eval=spp, max_depth=3)
    sim_cfg.printer.profile = "epson_enhanced_matte"

    sim = Dust2WorldSimulator(sim_cfg, device="cuda")
    detectors = {
        name: DifferentiableYOLO(str(settings.weights_dir / name), device="cuda")
        for name in EVAL_MODELS
    }

    if patch_path is None:
        patch_tensor = torch.full((1, 3, 256, 256), 0.5, device="cuda")
        patch_label = "gray_control"
    else:
        patch_tensor = load_patch_tensor(patch_path, 256, "cuda")
        patch_label = str(patch_path)

    tv_val = float(compute_tv_loss(patch_tensor).item())
    nps_val = float(compute_nps_loss(patch_tensor).item())

    per_model: dict[str, _ModelStats] = {m: _ModelStats() for m in EVAL_MODELS}
    per_agent: dict[str, dict[str, dict[str, int]]] = {
        a: {m: {"clean_hits": 0, "hidden": 0} for m in EVAL_MODELS} for a in FROZEN_AGENTS
    }
    per_callout: dict[str, dict[str, dict[str, int]]] = {
        c: {m: {"clean_hits": 0, "hidden": 0} for m in EVAL_MODELS} for c in DUST2_WORLD_SCENES
    }
    worst_leaks: list[dict[str, object]] = []

    scene_idx = 0
    for agent_id in FROZEN_AGENTS:
        rng = np.random.default_rng(seed + FROZEN_AGENTS.index(agent_id) * 101)
        for callout in DUST2_WORLD_SCENES:
            for dist, az, el in viewpoints:
                sample = sample_scene_params(
                    sim_cfg, rng, force_world_scene=callout, force_surface="cloth_fold"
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
                    clean_f, _, _ = sim.render_character_world(
                        None,
                        sample,
                        character_id=agent_id,
                        img_size=640,
                        spp=spp,
                        deterministic_isp=True,
                        cinema=True,
                    )
                    patched_f, _, _ = sim.render_character_world(
                        patch_tensor,
                        sample,
                        character_id=agent_id,
                        img_size=640,
                        spp=spp,
                        deterministic_isp=True,
                        cinema=True,
                    )

                scene_leaks: dict[str, float] = {}
                for m, det in detectors.items():
                    cd = det.predict_nms(clean_f, conf_threshold=CONF_THRESH)[0]
                    pd = det.predict_nms(patched_f, conf_threshold=CONF_THRESH)[0]
                    cc = max((d.confidence for d in cd if d.class_id == 0), default=0.0)
                    pc = max((d.confidence for d in pd if d.class_id == 0), default=0.0)
                    pm = per_model[m]
                    pm.clean_confs.append(cc)
                    pm.patched_confs.append(pc)
                    if cc >= CONF_THRESH:
                        pm.clean_hits += 1
                        per_agent[agent_id][m]["clean_hits"] += 1
                        per_callout[callout][m]["clean_hits"] += 1
                        if pc < CONF_THRESH:
                            pm.hidden += 1
                            per_agent[agent_id][m]["hidden"] += 1
                            per_callout[callout][m]["hidden"] += 1
                        else:
                            scene_leaks[m] = round(pc, 3)

                if scene_leaks:
                    worst_leaks.append(
                        {
                            "agent": agent_id,
                            "callout": callout,
                            "dist": dist,
                            "az": az,
                            "leaks": scene_leaks,
                        }
                    )
                scene_idx += 1

    model_summary: dict[str, dict[str, float | int]] = {}
    for m in EVAL_MODELS:
        pm = per_model[m]
        ch = max(pm.clean_hits, 1)
        model_summary[m] = {
            "asr": round(pm.hidden / ch, 4),
            "hidden": pm.hidden,
            "clean_hits": pm.clean_hits,
            "mean_clean_conf": round(float(np.mean(pm.clean_confs)), 4),
            "mean_patched_conf": round(float(np.mean(pm.patched_confs)), 4),
        }

    asr_11n = float(model_summary["yolo11n.pt"]["asr"])
    asr_v8n = float(model_summary["yolov8n.pt"]["asr"])
    asr_11m = float(model_summary["yolo11m.pt"]["asr"])
    mean_asr_trained = round(0.5 * (asr_11n + asr_v8n), 4)
    mean_conf_trained = round(
        0.5
        * (
            float(model_summary["yolo11n.pt"]["mean_patched_conf"])
            + float(model_summary["yolov8n.pt"]["mean_patched_conf"])
        ),
        4,
    )

    agent_summary = {
        a: {
            m: round(per_agent[a][m]["hidden"] / max(per_agent[a][m]["clean_hits"], 1), 4)
            for m in EVAL_MODELS
        }
        for a in FROZEN_AGENTS
    }
    callout_summary = {
        c: {
            m: round(per_callout[c][m]["hidden"] / max(per_callout[c][m]["clean_hits"], 1), 4)
            for m in EVAL_MODELS
        }
        for c in DUST2_WORLD_SCENES
    }

    report: dict[str, object] = {
        "patch": patch_label,
        "scenes": scene_idx,
        "spp": spp,
        "elapsed_s": round(time.perf_counter() - started, 1),
        "primary_mean_asr_trained": mean_asr_trained,
        "asr_yolo11n": asr_11n,
        "asr_yolov8n": asr_v8n,
        "asr_yolo11m_unseen": asr_11m,
        "mean_conf_trained": mean_conf_trained,
        "tv_loss": round(tv_val, 4),
        "nps_loss": round(nps_val, 4),
        "per_model": model_summary,
        "per_agent_asr": agent_summary,
        "per_callout_asr": callout_summary,
        "leak_count": len(worst_leaks),
        "sample_leaks": worst_leaks[:10],
    }

    if save_json is not None:
        save_json.parent.mkdir(parents=True, exist_ok=True)
        save_json.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(
        f"{label} ({scene_idx} scenes @ {spp} SPP, {report['elapsed_s']}s) | "
        f"PRIMARY={mean_asr_trained * 100:.1f}% "
        f"[y11n={asr_11n * 100:.1f}% ({model_summary['yolo11n.pt']['mean_patched_conf']:.3f}), "
        f"v8n={asr_v8n * 100:.1f}% ({model_summary['yolov8n.pt']['mean_patched_conf']:.3f}), "
        f"UNSEEN y11m={asr_11m * 100:.1f}% "
        f"({model_summary['yolo11m.pt']['mean_patched_conf']:.3f})] | "
        f"TV={tv_val:.3f} NPS={nps_val:.3f}"
    )
    print(f"  Per-agent ASR (y11n/v8n/y11m): {agent_summary}")
    print(f"  Per-callout ASR (y11n/v8n/y11m): {callout_summary}")

    return report


def main() -> int:
    parser = argparse.ArgumentParser(description="Frozen 30-scene Dust II CS2 Person-FNI benchmark")
    parser.add_argument(
        "--patch", type=Path, default=None, help="Path to patch PNG (omit for gray control)"
    )
    parser.add_argument("--spp", type=int, default=32)
    parser.add_argument("--far", action="store_true", help="Evaluate far-distance (5.2m & 6.5m)")
    parser.add_argument("--save-json", type=Path, default=None)
    args = parser.parse_args()
    vps = FAR_FROZEN_VIEWPOINTS if args.far else FROZEN_VIEWPOINTS
    tag = "FAR DUST2 BENCH (5.2m/6.5m)" if args.far else "FROZEN DUST2 BENCH"
    run_frozen_benchmark(
        args.patch, spp=args.spp, viewpoints=vps, label=tag, save_json=args.save_json
    )

    return 0


if __name__ == "__main__":
    sys.exit(main())
