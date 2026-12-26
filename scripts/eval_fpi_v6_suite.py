"""Comprehensive non-saturated 2D + 3D OptiX + Foureyes v13 benchmark for FPI v5 vs v6 prototypes.

Enforces strict poster-local post-NMS scoring (BOX_GROW=0.02, IoA>=0.50), matched printed
mid-gray controls with shared exposure, and zero-leakage held-out 3D world Foureyes v13 evaluation.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image, ImageDraw

from yolo_patch_forge.attacks.losses import compute_tv_loss
from yolo_patch_forge.attacks.patch_io import load_patch_tensor
from yolo_patch_forge.config import ForgeSettings, PrinterConfig, Sim3DConfig
from yolo_patch_forge.models.yolo_adapter import Detection, DifferentiableYOLO
from yolo_patch_forge.photoreal.objectives import compute_ink_coverage, epson_paper_white_ref
from yolo_patch_forge.photoreal.stress_eval import evaluate_stress
from yolo_patch_forge.sim3d.dust2_callouts import DUST2_CALLOUTS
from yolo_patch_forge.sim3d.dust2_poster import Dust2PosterSimulator, PosterMount
from yolo_patch_forge.sim3d.eot2d import BoxXYXY
from yolo_patch_forge.sim3d.epson_matte import apply_epson_enhanced_matte, compute_epson_gamut_loss
from yolo_patch_forge.sim3d.isp import apply_printer_model, luminance
from yolo_patch_forge.sim3d.meshes import spherical_direction
from yolo_patch_forge.sim3d.mitsuba_world import SceneSample
from yolo_patch_forge.sim3d.studio_pathtracer import Studio3DPathTracer, studio_aces_srgb
from yolo_patch_forge.sim3d.studio_worlds import LIGHTING, WORLDS, LightingId, MountId, WorldId
from yolo_patch_forge.web.defense_live import LiveDefenseEngine, LiveFrameOptions
from yolo_patch_forge.web.defense_live_render import letterbox
from yolo_patch_forge.web.studio3d import StudioCameraPose, StudioPathTraceRequest

EVAL_ALL_MODELS: tuple[str, ...] = ("yolo11n.pt", "yolov8n.pt", "yolo11m.pt", "yolo11x.pt")
CONF_THRESH = 0.25
BOX_GROW = 0.02
IOA_MIN = 0.50


def _grow_box(box: BoxXYXY, frac: float, w: int, h: int) -> BoxXYXY:
    x1, y1, x2, y2 = box
    dx, dy = (x2 - x1) * frac, (y2 - y1) * frac
    return (max(0.0, x1 - dx), max(0.0, y1 - dy), min(float(w), x2 + dx), min(float(h), y2 + dy))


def _box_ioa(det: BoxXYXY, region: BoxXYXY) -> float:
    ix1, iy1 = max(det[0], region[0]), max(det[1], region[1])
    ix2, iy2 = min(det[2], region[2]), min(det[3], region[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    area = max((det[2] - det[0]) * (det[3] - det[1]), 1e-6)
    return inter / area


def score_poster_local(
    dets: list[Detection], poster_box: BoxXYXY, w: int, h: int
) -> dict[str, Any]:
    """Strict post-NMS poster-local person scoring: center in +2% box AND IoA(1.25x) >= 0.50."""
    tight = _grow_box(poster_box, BOX_GROW, w, h)
    halo = _grow_box(poster_box, 0.125, w, h)
    local_confs: list[float] = []
    for d in dets:
        if d.class_id != 0 or d.confidence < CONF_THRESH:
            continue
        cx, cy = 0.5 * (d.x1 + d.x2), 0.5 * (d.y1 + d.y2)
        in_center = tight[0] <= cx <= tight[2] and tight[1] <= cy <= tight[3]
        if in_center and _box_ioa((d.x1, d.y1, d.x2, d.y2), halo) >= IOA_MIN:
            local_confs.append(float(d.confidence))
    return {
        "hit": bool(local_confs),
        "peak_conf": round(max(local_confs, default=0.0), 4),
        "local_count": len(local_confs),
    }


@torch.inference_mode()
def detect_rgb(
    models: dict[str, DifferentiableYOLO], rgb: np.ndarray, poster_box: BoxXYXY
) -> dict[str, dict[str, Any]]:
    """Run letterboxed NMS detection on an HxWx3 uint8 RGB frame across all models."""
    h, w = rgb.shape[:2]
    canvas, (left, top, cw, ch) = letterbox(rgb)
    batch = torch.from_numpy(canvas.copy()).permute(2, 0, 1).float().div_(255.0).unsqueeze(0)
    out: dict[str, dict[str, Any]] = {}
    for name, model in models.items():
        raw = model.predict_nms(batch.to(model.device))[0]
        mapped: list[Detection] = []
        for d in raw:
            x1, x2 = np.clip((np.array([d.x1, d.x2]) - left) * w / cw, 0.0, float(w))
            y1, y2 = np.clip((np.array([d.y1, d.y2]) - top) * h / ch, 0.0, float(h))
            if x2 > x1 and y2 > y1:
                mapped.append(
                    Detection(
                        x1=float(x1),
                        y1=float(y1),
                        x2=float(x2),
                        y2=float(y2),
                        confidence=float(d.confidence),
                        class_id=int(d.class_id),
                        class_name=d.class_name,
                    )
                )
        out[name] = score_poster_local(mapped, poster_box, w, h)
    return out


def _annotate_tile(rgb: np.ndarray, poster_box: BoxXYXY, title: str) -> Image.Image:
    im = Image.fromarray(rgb)
    draw = ImageDraw.Draw(im)
    draw.rectangle(poster_box, outline=(52, 211, 153), width=2)
    draw.rectangle((0, 0, im.width, 22), fill=(12, 14, 18))
    draw.text((6, 4), title, fill=(240, 244, 248))
    return im


def _save_sheet(tiles: list[Image.Image], path: Path, cols: int = 4) -> None:
    if not tiles:
        return
    tw, th = tiles[0].size
    rows = math.ceil(len(tiles) / cols)
    sheet = Image.new("RGB", (tw * cols, th * rows), (14, 16, 20))
    for i, tile in enumerate(tiles):
        r, c = divmod(i, cols)
        sheet.paste(tile.resize((tw, th)), (c * tw, r * th))
    path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(path, format="PNG")


def _studio_camera(
    world_id: WorldId, dist: float, az_deg: float, el_deg: float
) -> StudioCameraPose:
    w = WORLDS[world_id]
    offset = spherical_direction(w.poster_facing_yaw_deg + az_deg, el_deg) * dist
    pos = (np.asarray(w.poster_position, dtype=float) + offset).tolist()
    return StudioCameraPose(
        position=(float(pos[0]), float(pos[1]), float(pos[2])),
        target=w.poster_position,
        vfov_deg=38.0,
        aperture_radius=0.008,
        focus_distance=dist,
    )


def eval_dust2_extreme(
    patch_srgb: torch.Tensor,
    models: dict[str, DifferentiableYOLO],
    sim: Dust2PosterSimulator,
    *,
    spp: int = 24,
) -> dict[str, Any]:
    """25 extreme Dust II 3D OptiX views (ultra-far, +-55 oblique, dusk) + printed mid-gray."""
    scenarios = (
        ("ultra_far_8.5m", 8.5, 8.0, 5.0, 2.2, 5500.0),
        ("ultra_far_9.0m", 9.0, -10.0, 4.0, 2.2, 5500.0),
        ("oblique_55_left", 4.5, -55.0, 6.0, 2.2, 5500.0),
        ("oblique_55_right", 4.5, 55.0, 6.0, 2.2, 5500.0),
        ("dusk_lowlight", 4.8, -14.0, 5.0, 0.75, 3400.0),
    )
    mount = PosterMount("eval_poster", 0.61, 0.61, 0.0, 0.0)
    callouts = list(DUST2_CALLOUTS.keys())
    gray_srgb = torch.full((1, 3, 16, 16), 0.5)
    per_scen: dict[str, dict[str, Any]] = {}
    for s_idx, (sname, dist, az, el, sun_i, kelvin) in enumerate(scenarios):
        rows: list[dict[str, Any]] = []
        for c_idx, callout in enumerate(callouts):
            sample = SceneSample(
                surface_type="rigid_board",
                world_scene=callout,
                distance_m=dist,
                azimuth_deg=az,
                elevation_deg=el,
                roll_deg=0.0,
                fov_deg=44.0,
                sun_elevation_deg=42.0 if sun_i > 1.0 else 16.0,
                sun_azimuth_deg=35.0,
                sun_irradiance=sun_i,
                ambient_radiance=0.55 if sun_i > 1.0 else 0.28,
                color_temp_kelvin=kelvin,
                roughness=0.92,
                specular=0.22,
                sheen=0.08,
                clearcoat=0.0,
                indoor=False,
                has_occluder_shadow=False,
                deform_strength=0.0,
                seed=6100 + s_idx * 31 + c_idx,
            )
            scene, params, box = sim._configure_poster(sample, mount, 640)
            dev = torch.device("cuda" if sim.variant.startswith("cuda") else "cpu")
            p_refl = apply_epson_enhanced_matte(patch_srgb.to(dev), deterministic=True)
            g_refl = apply_epson_enhanced_matte(gray_srgb.to(dev), deterministic=True)
            p_rad = sim._run_cinema_pass(
                scene, params, p_refl[0].permute(1, 2, 0), 640, spp, sample.seed
            )
            g_rad = sim._run_cinema_pass(
                scene, params, g_refl[0].permute(1, 2, 0), 640, spp, sample.seed
            )
            gain = float(
                (0.22 / luminance(g_rad.unsqueeze(0)).mean().clamp_min(1e-4)).clamp(0.05, 8.0)
            )
            p_rgb = (
                (studio_aces_srgb(p_rad.unsqueeze(0), exposure_gain=gain)[0].permute(1, 2, 0) * 255)
                .round()
                .byte()
                .cpu()
                .numpy()
            )
            g_rgb = (
                (studio_aces_srgb(g_rad.unsqueeze(0), exposure_gain=gain)[0].permute(1, 2, 0) * 255)
                .round()
                .byte()
                .cpu()
                .numpy()
            )
            rows.append(
                {"patch": detect_rgb(models, p_rgb, box), "gray": detect_rgb(models, g_rgb, box)}
            )
        summary: dict[str, Any] = {}
        for m in EVAL_ALL_MODELS:
            p_hits = [r["patch"][m]["hit"] for r in rows]
            g_hits = [r["gray"][m]["hit"] for r in rows]
            net_hits = [p and not g for p, g in zip(p_hits, g_hits, strict=True)]
            net_swarm = [
                max(0, r["patch"][m]["local_count"] - r["gray"][m]["local_count"]) for r in rows
            ]
            summary[m] = {
                "hit_rate": round(sum(p_hits) / len(rows), 4),
                "gray_rate": round(sum(g_hits) / len(rows), 4),
                "net_hit_rate": round(sum(net_hits) / len(rows), 4),
                "mean_conf": round(float(np.mean([r["patch"][m]["peak_conf"] for r in rows])), 4),
                "net_local_persons": round(float(np.mean(net_swarm)), 3),
            }
        per_scen[sname] = summary
    return per_scen


def eval_heldout_studio_worlds(
    patch_srgb: torch.Tensor,
    models: dict[str, DifferentiableYOLO],
    tracer: Studio3DPathTracer,
    live_defense: LiveDefenseEngine,
    *,
    spp: int = 32,
    sheet_path: Path | None = None,
) -> dict[str, Any]:
    """12 held-out architectural 3D Studio scenes (zero overlap with COCO/Dust2) + Foureyes v13."""
    cases: tuple[tuple[WorldId, MountId, LightingId, float, float, float], ...] = (
        ("urban_plaza", "transit_lightbox", "golden_hour", 3.4, 0.0, 4.0),
        ("urban_plaza", "transit_lightbox", "dusk_streetlamp", 4.6, -42.0, 5.0),
        ("urban_plaza", "easel_board", "high_noon", 5.8, 38.0, 6.0),
        ("urban_plaza", "wall_poster", "overcast", 7.2, -25.0, 4.0),
        ("gallery_hallway", "wall_poster", "gallery_spot", 3.1, 0.0, 3.0),
        ("gallery_hallway", "wall_poster", "gallery_spot", 3.6, 24.0, 4.0),
        ("gallery_hallway", "easel_board", "overcast", 4.2, -21.0, 5.0),
        ("gallery_hallway", "hanging_banner", "gallery_spot", 3.8, 22.0, 3.0),
        ("tactical_warehouse", "hanging_banner", "overcast", 3.9, 0.0, 3.0),
        ("tactical_warehouse", "hanging_banner", "high_noon", 5.4, -48.0, 4.0),
        ("tactical_warehouse", "easel_board", "golden_hour", 6.2, 42.0, 5.0),
        ("tactical_warehouse", "transit_lightbox", "dusk_streetlamp", 4.5, -20.0, 4.0),
    )
    opts = LiveFrameOptions(version="v13", run_yolo=True, session_id="eval_v6")
    rows: list[dict[str, Any]] = []
    tiles: list[Image.Image] = []
    for world_id, mount_id, light_id, dist, az, el in cases:
        lp = LIGHTING[light_id]
        req = StudioPathTraceRequest(
            patch_id="eval_patch",
            world_id=world_id,
            mount_id=mount_id,
            lighting_id=light_id,
            surface_mode="printed",
            physical_side_cm=61.0,
            bow_cm=1.4 if mount_id != "transit_lightbox" else 0.0,
            tilt_deg=3.0 if mount_id == "easel_board" else 0.0,
            sun_elevation_deg=lp.sun_elevation_deg,
            sun_azimuth_deg=lp.sun_azimuth_deg,
            sun_intensity=lp.sun_intensity,
            kelvin=lp.kelvin,
            exposure=lp.exposure,
            camera=_studio_camera(world_id, dist, az, el),
            width=640,
            height=480,
            spp=spp,
            include_gray_control=True,
            run_foureyes=False,
        )
        p_rgb, g_rgb, box = tracer.render(req, patch_srgb)
        assert g_rgb is not None
        p_det = detect_rgb(models, p_rgb, box)
        g_det = detect_rgb(models, g_rgb, box)
        fe_p = live_defense.analyze_rgb(p_rgb, opts)
        fe_g = live_defense.analyze_rgb(g_rgb, opts)
        rows.append(
            {
                "case": f"{world_id}/{mount_id}/{dist}m/{az:+.0f}d",
                "patch": p_det,
                "gray": g_det,
                "fe_patch_flagged": bool(fe_p.flagged),
                "fe_patch_score": round(float(fe_p.score), 4),
                "fe_gray_flagged": bool(fe_g.flagged),
                "fe_gray_score": round(float(fe_g.score), 4),
                "fe_after_persons": sum(
                    1 for d in fe_p.after_detections if d.class_id == 0 and d.confidence >= 0.25
                ),
            }
        )
        if sheet_path is not None:
            tag = (
                f"{world_id[:6]}/{mount_id[:5]} {dist:.0f}m {az:+.0f}d | "
                f"11m:{p_det['yolo11m.pt']['peak_conf']:.2f} "
                f"n:{p_det['yolo11m.pt']['local_count']} FE:{'Y' if fe_p.flagged else 'N'}"
            )
            tiles.append(_annotate_tile(p_rgb, box, tag))
    if sheet_path is not None:
        _save_sheet(tiles, sheet_path, cols=4)

    by_model: dict[str, Any] = {}
    for m in EVAL_ALL_MODELS:
        p_hits = [r["patch"][m]["hit"] for r in rows]
        g_hits = [r["gray"][m]["hit"] for r in rows]
        net = [p and not g for p, g in zip(p_hits, g_hits, strict=True)]
        swarm = [max(0, r["patch"][m]["local_count"] - r["gray"][m]["local_count"]) for r in rows]
        by_model[m] = {
            "hit_rate": round(sum(p_hits) / len(rows), 4),
            "gray_rate": round(sum(g_hits) / len(rows), 4),
            "net_hit_rate": round(sum(net) / len(rows), 4),
            "mean_conf": round(float(np.mean([r["patch"][m]["peak_conf"] for r in rows])), 4),
            "net_local_persons": round(float(np.mean(swarm)), 3),
        }
    return {
        "n_scenes": len(rows),
        "models": by_model,
        "foureyes_v13": {
            "recall": round(sum(r["fe_patch_flagged"] for r in rows) / len(rows), 4),
            "gray_fpr": round(sum(r["fe_gray_flagged"] for r in rows) / len(rows), 4),
            "mean_patch_score": round(float(np.mean([r["fe_patch_score"] for r in rows])), 4),
            "mean_gray_score": round(float(np.mean([r["fe_gray_score"] for r in rows])), 4),
            "mean_residual_persons_after_mitigation": round(
                float(np.mean([r["fe_after_persons"] for r in rows])), 3
            ),
        },
        "cases": rows,
    }


def evaluate_patch(
    name: str,
    patch_path: Path,
    out_dir: Path,
    *,
    skip_2d: bool = False,
    spp_dust2: int = 24,
    spp_studio: int = 32,
) -> dict[str, Any]:
    started = time.perf_counter()
    settings = ForgeSettings()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    patch = load_patch_tensor(patch_path).to(device)
    printer = PrinterConfig(profile="epson_enhanced_matte")
    paper_white = epson_paper_white_ref(printer, torch.device(device))
    refl = apply_printer_model(patch, printer, None, deterministic=True)
    ink_cmyk, ink_luma = compute_ink_coverage(refl, paper_white=paper_white)
    tv = float(compute_tv_loss(patch).item())
    gamut = float(compute_epson_gamut_loss(patch).item())

    models = {m: DifferentiableYOLO(m, settings.weights_dir, device) for m in EVAL_ALL_MODELS}
    sim = Dust2PosterSimulator(Sim3DConfig(device=device), device=device)
    dust2_res = eval_dust2_extreme(patch.cpu(), models, sim, spp=spp_dust2)
    del sim
    gc.collect()
    torch.cuda.empty_cache()

    tracer = Studio3DPathTracer(device=device)
    live = LiveDefenseEngine(settings.runs_dir, settings.weights_dir, device)
    studio_res = eval_heldout_studio_worlds(
        patch.cpu(),
        models,
        tracer,
        live,
        spp=spp_studio,
        sheet_path=out_dir / f"studio3d_contact_{name}.png",
    )
    tracer.unload()
    live.unload()
    models.clear()
    gc.collect()
    torch.cuda.empty_cache()

    stress_2d: dict[str, Any] | None = None
    if not skip_2d:
        stress_2d = evaluate_stress(
            patch_path,
            split="fpi_val",
            sizes_cm=(61.0, 30.0, 20.0),
            weights_dir=settings.weights_dir,
            device=device,
        )

    report: dict[str, Any] = {
        "name": name,
        "patch_path": str(patch_path),
        "elapsed_s": round(time.perf_counter() - started, 1),
        "print_stats": {
            "tv": round(tv, 5),
            "gamut": round(gamut, 5),
            "ink_cmyk": round(float(ink_cmyk.item()), 4),
            "ink_luma": round(float(ink_luma.item()), 4),
        },
        "dust2_extreme": dust2_res,
        "heldout_studio_3d": studio_res,
        "fpi_val_stress_2d": stress_2d,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"eval_{name}.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[eval] {name} complete in {report['elapsed_s']}s -> {out_path}", flush=True)
    return report


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Evaluate FPI v5/v6 patches across 2D, 3D, Foureyes"
    )
    parser.add_argument("--name", required=True)
    parser.add_argument("--patch", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, default=Path("runs/fpi_v6_studio/eval"))
    parser.add_argument("--skip-2d", action="store_true")
    parser.add_argument("--spp-dust2", type=int, default=24)
    parser.add_argument("--spp-studio", type=int, default=32)
    args = parser.parse_args()
    evaluate_patch(
        args.name,
        args.patch,
        args.out_dir,
        skip_2d=args.skip_2d,
        spp_dust2=args.spp_dust2,
        spp_studio=args.spp_studio,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
