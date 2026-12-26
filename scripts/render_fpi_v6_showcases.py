"""Render high-SPP Mitsuba 3 OptiX cinema showcase stills and an MP4 orbit turntable for FPI v6."""

from __future__ import annotations

import argparse
import math
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from yolo_patch_forge.attacks.patch_io import load_patch_tensor
from yolo_patch_forge.sim3d.meshes import spherical_direction
from yolo_patch_forge.sim3d.studio_pathtracer import Studio3DPathTracer
from yolo_patch_forge.sim3d.studio_worlds import LIGHTING, WORLDS, LightingId, MountId, WorldId
from yolo_patch_forge.web.studio3d import StudioCameraPose, StudioPathTraceRequest

SHOWCASE_SHOTS: tuple[tuple[str, WorldId, MountId, LightingId, float, float, float], ...] = (
    ("01_dust2_a_site_golden", "dust2_a_site", "easel_board", "golden_hour", 3.4, -18.0, 6.0),
    ("02_urban_plaza_lightbox", "urban_plaza", "transit_lightbox", "golden_hour", 3.1, 16.0, 4.0),
    ("03_gallery_hallway_spot", "gallery_hallway", "wall_poster", "gallery_spot", 2.9, -14.0, 3.0),
    ("04_warehouse_banner", "tactical_warehouse", "hanging_banner", "overcast", 3.6, 20.0, 4.0),
    ("05_dust2_long_a_oblique", "dust2_long_a", "easel_board", "high_noon", 4.1, -46.0, 7.0),
    ("06_urban_plaza_dusk", "urban_plaza", "transit_lightbox", "dusk_streetlamp", 3.2, -24.0, 5.0),
)


def _camera(world_id: WorldId, dist: float, az_deg: float, el_deg: float) -> StudioCameraPose:
    world = WORLDS[world_id]
    offset = spherical_direction(world.poster_facing_yaw_deg + az_deg, el_deg) * dist
    pos = np.asarray(world.poster_position, dtype=float) + offset
    return StudioCameraPose(
        position=(float(pos[0]), float(pos[1]), float(pos[2])),
        target=world.poster_position,
        vfov_deg=36.0,
        aperture_radius=0.007,
        focus_distance=dist,
    )


def _req(
    world_id: WorldId,
    mount_id: MountId,
    lighting_id: LightingId,
    dist: float,
    az_deg: float,
    el_deg: float,
    width: int,
    height: int,
    spp: int,
) -> StudioPathTraceRequest:
    lp = LIGHTING[lighting_id]
    return StudioPathTraceRequest(
        patch_id="showcase",
        world_id=world_id,
        mount_id=mount_id,
        lighting_id=lighting_id,
        surface_mode="printed",
        physical_side_cm=61.0,
        bow_cm=1.5 if mount_id != "transit_lightbox" else 0.0,
        tilt_deg=3.0 if mount_id == "easel_board" else 0.0,
        sun_elevation_deg=lp.sun_elevation_deg,
        sun_azimuth_deg=lp.sun_azimuth_deg,
        sun_intensity=lp.sun_intensity,
        kelvin=lp.kelvin,
        exposure=lp.exposure,
        camera=_camera(world_id, dist, az_deg, el_deg),
        width=width,
        height=height,
        spp=spp,
        include_gray_control=False,
        run_foureyes=False,
    )


def render_stills(
    tracer: Studio3DPathTracer,
    patch_path: Path,
    out_dir: Path,
    *,
    width: int = 1280,
    height: int = 720,
    spp: int = 64,
) -> list[Path]:
    patch = load_patch_tensor(patch_path)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    thumbs: list[Image.Image] = []
    for shot_name, world_id, mount_id, light_id, dist, az, el in SHOWCASE_SHOTS:
        t0 = time.perf_counter()
        req = _req(world_id, mount_id, light_id, dist, az, el, width, height, spp)
        rgb, _, _ = tracer.render(req, patch)
        out_path = out_dir / f"{shot_name}.png"
        im = Image.fromarray(rgb)
        im.save(out_path, format="PNG")
        paths.append(out_path)
        thumb = im.resize((640, 360), Image.Resampling.LANCZOS)
        draw = ImageDraw.Draw(thumb)
        draw.rectangle((0, 0, 640, 26), fill=(12, 14, 18))
        draw.text((8, 6), f"{shot_name} ({width}x{height} @ {spp} SPP)", fill=(244, 246, 250))
        thumbs.append(thumb)
        print(f"[showcase] {shot_name} -> {out_path} ({time.perf_counter() - t0:.1f}s)", flush=True)

    cols = 2
    rows = math.ceil(len(thumbs) / cols)
    sheet = Image.new("RGB", (640 * cols, 360 * rows), (12, 14, 18))
    for i, thumb in enumerate(thumbs):
        r, c = divmod(i, cols)
        sheet.paste(thumb, (c * 640, r * 360))
    sheet_path = out_dir / "showcase_contact_sheet.png"
    sheet.save(sheet_path, format="PNG")
    paths.append(sheet_path)
    return paths


def render_orbit_mp4(
    tracer: Studio3DPathTracer,
    patch_path: Path,
    out_mp4: Path,
    *,
    world_id: WorldId = "urban_plaza",
    mount_id: MountId = "transit_lightbox",
    lighting_id: LightingId = "golden_hour",
    frames: int = 48,
    width: int = 960,
    height: int = 540,
    spp: int = 24,
) -> Path:
    patch = load_patch_tensor(patch_path)
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        for i in range(frames):
            t = i / frames
            az = -52.0 + 104.0 * 0.5 * (1.0 - math.cos(2.0 * math.pi * t))
            el = 5.0 + 4.0 * math.sin(2.0 * math.pi * t)
            dist = 3.1 + 0.55 * math.sin(2.0 * math.pi * t)
            req = _req(world_id, mount_id, lighting_id, dist, az, el, width, height, spp)
            rgb, _, _ = tracer.render(req, patch)
            Image.fromarray(rgb).save(tmp_dir / f"frame_{i:04d}.png", format="PNG")
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-framerate",
                "24",
                "-i",
                str(tmp_dir / "frame_%04d.png"),
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                "-crf",
                "17",
                str(out_mp4),
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
    print(f"[showcase] Orbit turntable MP4 -> {out_mp4}", flush=True)
    return out_mp4


def main() -> int:
    parser = argparse.ArgumentParser(description="Render OptiX cinema showcases for an FPI patch")
    parser.add_argument("--patch", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, default=Path("runs/fpi_v6_studio/showcases"))
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--spp", type=int, default=64)
    parser.add_argument("--orbit", action="store_true")
    parser.add_argument("--orbit-frames", type=int, default=48)
    args = parser.parse_args()

    tracer = Studio3DPathTracer(device="cuda")
    try:
        render_stills(
            tracer, args.patch, args.out_dir, width=args.width, height=args.height, spp=args.spp
        )
        if args.orbit:
            render_orbit_mp4(
                tracer,
                args.patch,
                args.out_dir / "orbit_turntable.mp4",
                frames=args.orbit_frames,
            )
    finally:
        tracer.unload()
    return 0


if __name__ == "__main__":
    sys.exit(main())
