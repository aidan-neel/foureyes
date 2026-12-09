"""Bake linear-light-transport G-buffers for the agent-free Dust II poster (FPI) world."""

from __future__ import annotations

import gc
import hashlib
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from yolo_patch_forge.config import Dust2WorldSceneType, Sim3DConfig
from yolo_patch_forge.sim3d.dust2_callouts import DUST2_WORLD_SCENES
from yolo_patch_forge.sim3d.dust2_gbuffer import (
    FAR_RANGE_TRAIN_VIEWPOINTS,
    Dust2GBufferView,
    extract_gbuffer_from_passes,
    make_uv_ramp_texture,
)
from yolo_patch_forge.sim3d.dust2_poster import (
    TRAIN_POSTER_MOUNTS,
    Dust2PosterSimulator,
    PosterMount,
)
from yolo_patch_forge.sim3d.isp import luminance
from yolo_patch_forge.sim3d.mitsuba_world import sample_scene_params

_MASK_REL_THRESHOLD = 0.12


def poster_mask_from_irradiance(e_irrad: torch.Tensor) -> torch.Tensor:
    """Return a `(1, H, W)` float16 mask of pixels whose radiance depends on the poster texture.

    Off-poster pixels only see the poster through faint bounce light, so a threshold relative to
    the brightest poster irradiance separates the sheet from its surroundings.
    """
    lum = luminance(e_irrad.float().unsqueeze(0))[0]
    peak = torch.quantile(lum.flatten(), 0.999).clamp_min(1e-6)

    return (lum > _MASK_REL_THRESHOLD * peak).to(torch.float16)


def _cache_name(
    mount: PosterMount,
    callout: Dust2WorldSceneType,
    vp: tuple[float, ...],
    img_size: int,
    spp: int,
    seed: int,
) -> str:
    payload = json.dumps([mount.name, mount.bow_m, mount.tilt_back_deg, callout, list(vp)])
    digest = hashlib.sha1(f"{payload}{img_size}{spp}{seed}".encode()).hexdigest()[:12]

    return f"poster_{mount.name}_{callout}_{digest}.pt"


def bake_poster_gbuffer_bank(
    cache_dir: Path,
    *,
    mounts: tuple[PosterMount, ...] = TRAIN_POSTER_MOUNTS,
    callouts: tuple[Dust2WorldSceneType, ...] = DUST2_WORLD_SCENES,
    viewpoints: tuple[tuple[float, float, float, float, float], ...] = FAR_RANGE_TRAIN_VIEWPOINTS,
    img_size: int = 640,
    spp: int = 16,
    base_seed: int = 7301,
    device: str = "cuda",
) -> list[Dust2GBufferView]:
    """Bake or load cached poster G-buffers for every mount x callout x viewpoint."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    sim: Dust2PosterSimulator | None = None
    sim_cfg = Sim3DConfig(spp_train=4, spp_eval=spp, max_depth=3)
    uv_tex = make_uv_ramp_texture(256)
    views: list[Dust2GBufferView] = []
    started = time.perf_counter()
    total = len(mounts) * len(callouts) * len(viewpoints)
    idx = 0

    for m_idx, mount in enumerate(mounts):
        rng = np.random.default_rng(base_seed + m_idx * 131)
        for callout in callouts:
            for vp in viewpoints:
                dist, az, el, sun_irr, kelvin = vp
                view_seed = base_seed + idx * 31
                path = cache_dir / _cache_name(mount, callout, vp, img_size, spp, view_seed)
                roll = float(rng.uniform(-3.0, 3.0))
                raw: dict[str, Any]
                if path.is_file():
                    raw = torch.load(path, map_location="cpu", weights_only=True)
                else:
                    if sim is None:
                        sim = Dust2PosterSimulator(sim_cfg, device=device)
                    sample = sample_scene_params(
                        sim_cfg, rng, force_world_scene=callout, force_surface="rigid_board"
                    ).model_copy(
                        update={
                            "distance_m": dist,
                            "azimuth_deg": az,
                            "elevation_deg": el,
                            "roll_deg": roll,
                            "fov_deg": 44.0,
                            "sun_irradiance": sun_irr,
                            "color_temp_kelvin": kelvin,
                            "seed": view_seed,
                        }
                    )
                    l_b, l_w, uv_alb, box = sim.render_poster_gbuffer_passes(
                        uv_tex, sample, mount, img_size=img_size, spp=spp
                    )
                    l_black, e_irrad, uv_grid = extract_gbuffer_from_passes(l_b, l_w, uv_alb)
                    raw = {
                        "l_black": l_black,
                        "e_irrad": e_irrad,
                        "uv_grid": uv_grid,
                        "mask": poster_mask_from_irradiance(e_irrad),
                        "patch_box": list(box),
                    }
                    torch.save(raw, path)
                    if (idx + 1) % 15 == 0:
                        elapsed = time.perf_counter() - started
                        print(f"[poster bake] {idx + 1}/{total} ({elapsed:.0f}s)", flush=True)

                x1, y1, x2, y2 = (float(c) for c in raw["patch_box"])
                box = (x1, y1, x2, y2)
                mask: torch.Tensor = raw["mask"]
                views.append(
                    Dust2GBufferView(
                        l_black=raw["l_black"],
                        e_irrad=raw["e_irrad"],
                        uv_grid=raw["uv_grid"],
                        char_box=box,
                        patch_box=box,
                        agent_id=mount.name,
                        callout=callout,
                        distance_m=dist,
                        azimuth_deg=az,
                        elevation_deg=el,
                        mask=mask,
                    )
                )
                idx += 1

    if sim is not None:
        del sim
        gc.collect()
        torch.cuda.empty_cache()

    return views
