"""Frozen model catalog and automatic checkpoint caching for the local Foureyes runner."""

from __future__ import annotations

import shutil
import subprocess
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

DEFAULT_CACHE_DIR = Path.home() / ".cache" / "foureyes"
DEFAULT_FORGE_URL = "https://forge.aneel.dev"
GITHUB_REPO = "aidan-neel/foureyes"


@dataclass(frozen=True)
class CheckpointAsset:
    local_rel: str
    cache_name: str
    forge_id: str
    release_tag: str
    release_asset: str


@dataclass(frozen=True)
class LocalModelSpec:
    name: str
    tier: Literal["haiku", "sonnet", "fable"]
    label: str
    assets: tuple[CheckpointAsset, ...]
    thr_at_1: float
    thr_at_5: float
    pixel_threshold: float
    flagged_pixel_threshold: float
    input_size: int | None
    scales: tuple[float, ...]
    fusion_mode: Literal["logit", "prob", "soft_or"]
    scale_fusion: Literal["mean", "max"]
    cascade_gray_zone: tuple[float | None, float | None] | None
    use_roi: bool
    is_haiku: bool = False


MODEL_SPECS: dict[str, LocalModelSpec] = {
    "v6_haiku": LocalModelSpec(
        name="v6_haiku",
        tier="haiku",
        label="v6_haiku_64_571fps",
        assets=(
            CheckpointAsset(
                local_rel="runs/defense_v6_haiku/exports/last_ema_512_folded.pt",
                cache_name="v6_haiku_64_571fps.pt",
                forge_id="foureyes_v6_haiku",
                release_tag="foureyes-haiku-v1.0",
                release_asset="v6_haiku_64_571fps.pt",
            ),
        ),
        thr_at_1=5.01512,
        thr_at_5=1.30727,
        pixel_threshold=0.30,
        flagged_pixel_threshold=0.15,
        input_size=512,
        scales=(1.0,),
        fusion_mode="prob",
        scale_fusion="mean",
        cascade_gray_zone=None,
        use_roi=False,
        is_haiku=True,
    ),
    "v5_haiku": LocalModelSpec(
        name="v5_haiku",
        tier="haiku",
        label="v5_haiku_66_574fps",
        assets=(
            CheckpointAsset(
                local_rel="runs/defense_v5_haiku/exports/last_ema_512_folded.pt",
                cache_name="v5_haiku_66_574fps.pt",
                forge_id="foureyes_v5_haiku",
                release_tag="foureyes-haiku-v1.0",
                release_asset="v5_haiku_66_574fps.pt",
            ),
        ),
        thr_at_1=4.85659,
        thr_at_5=1.17820,
        pixel_threshold=0.30,
        flagged_pixel_threshold=0.15,
        input_size=512,
        scales=(1.0,),
        fusion_mode="prob",
        scale_fusion="mean",
        cascade_gray_zone=None,
        use_roi=False,
        is_haiku=True,
    ),
    "v6_sonnet": LocalModelSpec(
        name="v6_sonnet",
        tier="sonnet",
        label="v6_sonnet_89_142fps",
        assets=(
            CheckpointAsset(
                local_rel="runs/defense_v6/train_runs/r11c_convnext_t_v6_distilled/last_ema.pt",
                cache_name="v6_sonnet_89_142fps.pt",
                forge_id="foureyes_v6_fast",
                release_tag="foureyes-v6.0",
                release_asset="v6_sonnet_89_142fps.pt",
            ),
        ),
        thr_at_1=5.18289,
        thr_at_5=-0.0705179,
        pixel_threshold=0.30,
        flagged_pixel_threshold=0.15,
        input_size=512,
        scales=(1.0,),
        fusion_mode="prob",
        scale_fusion="mean",
        cascade_gray_zone=None,
        use_roi=True,
    ),
    "v5_sonnet": LocalModelSpec(
        name="v5_sonnet",
        tier="sonnet",
        label="v5_sonnet_90_142fps",
        assets=(
            CheckpointAsset(
                local_rel="runs/defense_v5/train_runs/r10d_convnext_t_v5_distilled/last_ema.pt",
                cache_name="v5_sonnet_90_142fps.pt",
                forge_id="foureyes_v5_fast",
                release_tag="foureyes-v5.0",
                release_asset="foureyes_v5_fast.pt",
            ),
        ),
        thr_at_1=4.892929,
        thr_at_5=-0.49337,
        pixel_threshold=0.30,
        flagged_pixel_threshold=0.15,
        input_size=512,
        scales=(1.0,),
        fusion_mode="prob",
        scale_fusion="mean",
        cascade_gray_zone=None,
        use_roi=True,
    ),
    "v6_fable": LocalModelSpec(
        name="v6_fable",
        tier="fable",
        label="v6_fable_91_30fps",
        assets=(
            CheckpointAsset(
                local_rel="runs/defense_v6/soups/r11a_soup_a50.pt",
                cache_name="v6_fable_91_30fps_p1.pt",
                forge_id="foureyes_v6_cascade_primary",
                release_tag="foureyes-v6.0",
                release_asset="v6_fable_91_30fps_p1.pt",
            ),
            CheckpointAsset(
                local_rel="runs/defense_v6/soups/r11b_soup_a50.pt",
                cache_name="v6_fable_91_30fps_p2.pt",
                forge_id="foureyes_v6_cascade_secondary",
                release_tag="foureyes-v6.0",
                release_asset="v6_fable_91_30fps_p2.pt",
            ),
        ),
        thr_at_1=7.533321,
        thr_at_5=2.543852,
        pixel_threshold=0.30,
        flagged_pixel_threshold=0.15,
        input_size=None,
        scales=(0.8, 1.0),
        fusion_mode="soft_or",
        scale_fusion="max",
        cascade_gray_zone=(None, 4.0),
        use_roi=True,
    ),
    "v5_fable": LocalModelSpec(
        name="v5_fable",
        tier="fable",
        label="v5_fable_94_30fps",
        assets=(
            CheckpointAsset(
                local_rel="runs/defense_v5/train_runs/r10b_convnext_s_v5_comp/last_ema.pt",
                cache_name="v5_fable_94_30fps_p1.pt",
                forge_id="foureyes_v5_cascade_primary",
                release_tag="foureyes-v5.0",
                release_asset="foureyes_v5_cascade_primary.pt",
            ),
            CheckpointAsset(
                local_rel="runs/defense_v5/train_runs/r10c_swinv2_t_v5_comp/last_ema.pt",
                cache_name="v5_fable_94_30fps_p2.pt",
                forge_id="foureyes_v5_cascade_secondary",
                release_tag="foureyes-v5.0",
                release_asset="foureyes_v5_cascade_secondary.pt",
            ),
        ),
        thr_at_1=6.935096,
        thr_at_5=2.057185,
        pixel_threshold=0.30,
        flagged_pixel_threshold=0.15,
        input_size=None,
        scales=(0.8, 1.0),
        fusion_mode="soft_or",
        scale_fusion="max",
        cascade_gray_zone=(None, 4.0),
        use_roi=True,
    ),
}

MODEL_ALIASES: dict[str, str] = {
    "haiku": "v6_haiku",
    "sonnet": "v6_sonnet",
    "fable": "v6_fable",
}


def resolve_model_spec(name: str) -> LocalModelSpec:
    key = MODEL_ALIASES.get(name.strip().lower(), name.strip().lower())
    if key not in MODEL_SPECS:
        valid = ", ".join(MODEL_SPECS)
        raise ValueError(f"unknown model '{name}'; choose one of: {valid}")
    return MODEL_SPECS[key]


def _download_from_url(url: str, dest: Path) -> bool:
    tmp = dest.with_suffix(dest.suffix + ".part")
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "foureyes-local/1.0"})
        with urllib.request.urlopen(req, timeout=30) as resp, tmp.open("wb") as out:
            shutil.copyfileobj(resp, out, length=1024 * 1024)
        tmp.replace(dest)
        return True
    except (OSError, urllib.error.URLError):
        tmp.unlink(missing_ok=True)
        return False


def _download_from_gh(tag: str, pattern: str, dest: Path) -> bool:
    if shutil.which("gh") is None:
        return False
    tmp_dir = dest.parent / f".gh_{dest.stem}"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    try:
        proc = subprocess.run(
            [
                "gh",
                "release",
                "download",
                tag,
                "--repo",
                GITHUB_REPO,
                "--pattern",
                pattern,
                "--dir",
                str(tmp_dir),
                "--clobber",
            ],
            check=False,
            capture_output=True,
            text=True,
        )
        downloaded = tmp_dir / pattern
        if proc.returncode == 0 and downloaded.is_file():
            downloaded.replace(dest)
            return True
        return False
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def resolve_checkpoints(
    spec: LocalModelSpec,
    *,
    repo_root: Path | None = None,
    cache_dir: Path = DEFAULT_CACHE_DIR,
    base_url: str | None = DEFAULT_FORGE_URL,
    auto_download: bool = True,
) -> tuple[Path, ...]:
    root = repo_root or Path.cwd()
    cache_dir.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    for asset in spec.assets:
        local_candidate = root / asset.local_rel
        if local_candidate.is_file():
            paths.append(local_candidate)
            continue
        cached = cache_dir / asset.cache_name
        if cached.is_file():
            paths.append(cached)
            continue
        if not auto_download:
            raise FileNotFoundError(
                f"checkpoint not found at {local_candidate} or {cached} (remove --no-download)"
            )
        print(f"[foureyes] downloading {asset.cache_name} -> {cached} ...")
        ok = False
        if base_url:
            url = f"{base_url.rstrip('/')}/api/defense/live/downloads/{asset.forge_id}"
            ok = _download_from_url(url, cached)
        if not ok:
            ok = _download_from_gh(asset.release_tag, asset.release_asset, cached)
        if not ok:
            raise RuntimeError(
                f"failed to download {asset.cache_name} from {base_url or 'Forge'} or GitHub "
                f"release {asset.release_tag}. Download it manually into {cached}."
            )
        paths.append(cached)
    return tuple(paths)
