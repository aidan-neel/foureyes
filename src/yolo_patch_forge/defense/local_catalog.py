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
    tier: Literal["haiku", "opus", "fable"]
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
    collapse_fpn: bool = False
    native_fp16: bool = False
    cuda_graph: bool = False
    roi_alpha: float = 0.65
    weights: tuple[float, ...] | None = None
    cascade_fade_width: float = 0.0


MODEL_SPECS: dict[str, LocalModelSpec] = {
    "v13_fable": LocalModelSpec(
        name="v13_fable",
        tier="fable",
        label="v13_fable",
        assets=(
            CheckpointAsset(
                local_rel="runs/defense_v13/exports/v13_fable.pt",
                cache_name="v13_fable.pt",
                forge_id="foureyes_v13_fable",
                release_tag="foureyes-v13.0",
                release_asset="v13_fable.pt",
            ),
        ),
        thr_at_1=6.488404,
        thr_at_5=-0.839151,
        pixel_threshold=0.30,
        flagged_pixel_threshold=0.15,
        input_size=576,
        scales=(1.0,),
        fusion_mode="prob",
        scale_fusion="mean",
        cascade_gray_zone=(None, 4.0),
        use_roi=True,
        collapse_fpn=True,
        native_fp16=True,
        cuda_graph=True,
        roi_alpha=0.30,
        weights=(0.55, 0.45),
        cascade_fade_width=1.5,
    ),
    "v13_opus": LocalModelSpec(
        name="v13_opus",
        tier="opus",
        label="v13_opus",
        assets=(
            CheckpointAsset(
                local_rel="runs/defense_v13/exports/v13_opus.pt",
                cache_name="v13_opus.pt",
                forge_id="foureyes_v13_fast",
                release_tag="foureyes-v13.0",
                release_asset="v13_opus.pt",
            ),
        ),
        thr_at_1=6.252740,
        thr_at_5=-1.213415,
        pixel_threshold=0.30,
        flagged_pixel_threshold=0.15,
        input_size=512,
        scales=(1.0,),
        fusion_mode="prob",
        scale_fusion="mean",
        cascade_gray_zone=None,
        use_roi=True,
        collapse_fpn=True,
        native_fp16=True,
        cuda_graph=True,
        roi_alpha=0.30,
        weights=(1.0,),
    ),
    "v12_fable": LocalModelSpec(
        name="v12_fable",
        tier="fable",
        label="v12_fable",
        assets=(
            CheckpointAsset(
                local_rel="runs/defense_v12/exports/v12_fable.pt",
                cache_name="v12_fable.pt",
                forge_id="foureyes_v12_fable",
                release_tag="foureyes-v12.0",
                release_asset="v12_fable.pt",
            ),
        ),
        thr_at_1=7.618869,
        thr_at_5=-0.222939,
        pixel_threshold=0.30,
        flagged_pixel_threshold=0.15,
        input_size=None,
        scales=(0.8, 1.0),
        fusion_mode="prob",
        scale_fusion="max",
        cascade_gray_zone=(None, 6.5),
        use_roi=True,
        roi_alpha=0.30,
        weights=(0.55, 0.45),
        cascade_fade_width=2.0,
    ),
    "v12_opus": LocalModelSpec(
        name="v12_opus",
        tier="opus",
        label="v12_opus",
        assets=(
            CheckpointAsset(
                local_rel="runs/defense_v12/exports/v12_opus.pt",
                cache_name="v12_opus.pt",
                forge_id="foureyes_v12_fast",
                release_tag="foureyes-v12.0",
                release_asset="v12_opus.pt",
            ),
        ),
        thr_at_1=6.319680,
        thr_at_5=-1.237369,
        pixel_threshold=0.30,
        flagged_pixel_threshold=0.15,
        input_size=512,
        scales=(1.0,),
        fusion_mode="prob",
        scale_fusion="mean",
        cascade_gray_zone=None,
        use_roi=True,
        roi_alpha=0.30,
        weights=(1.0,),
    ),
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
    "v6_opus": LocalModelSpec(
        name="v6_opus",
        tier="opus",
        label="v6_opus_89_142fps",
        assets=(
            CheckpointAsset(
                local_rel="runs/defense_v6/train_runs/r11c_convnext_t_v6_distilled/last_ema.pt",
                cache_name="v6_opus_89_142fps.pt",
                forge_id="foureyes_v6_fast",
                release_tag="foureyes-v6.0",
                release_asset="v6_opus_89_142fps.pt",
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
    "v5_opus": LocalModelSpec(
        name="v5_opus",
        tier="opus",
        label="v5_opus_90_142fps",
        assets=(
            CheckpointAsset(
                local_rel="runs/defense_v5/train_runs/r10d_convnext_t_v5_distilled/last_ema.pt",
                cache_name="v5_opus_90_142fps.pt",
                forge_id="foureyes_v5_fast",
                release_tag="foureyes-v5.0",
                release_asset="v5_opus_90_142fps.pt",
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
    "v8_fable": LocalModelSpec(
        name="v8_fable",
        tier="fable",
        label="v8_fable_91_25fps",
        assets=(
            CheckpointAsset(
                local_rel="runs/defense_v8/exports/v8_fable_91_25fps.pt",
                cache_name="v8_fable_91_25fps.pt",
                forge_id="foureyes_v8_fable",
                release_tag="foureyes-v8.0",
                release_asset="v8_fable_91_25fps.pt",
            ),
        ),
        thr_at_1=6.759398,
        thr_at_5=1.749117,
        pixel_threshold=0.30,
        flagged_pixel_threshold=0.15,
        input_size=576,
        scales=(1.0,),
        fusion_mode="soft_or",
        scale_fusion="mean",
        cascade_gray_zone=(None, 4.0),
        use_roi=False,
        collapse_fpn=True,
    ),
    "v7_fable": LocalModelSpec(
        name="v7_fable",
        tier="fable",
        label="v7_fable",
        assets=(
            CheckpointAsset(
                local_rel="runs/defense_v7/exports/v7_fable.pt",
                cache_name="v7_fable.pt",
                forge_id="foureyes_v7_fable",
                release_tag="foureyes-v7.0",
                release_asset="v7_fable.pt",
            ),
        ),
        # Placeholder thresholds until v7 is frozen; replace with the frozen `val` values.
        thr_at_1=7.5,
        thr_at_5=2.5,
        pixel_threshold=0.30,
        flagged_pixel_threshold=0.15,
        input_size=512,
        scales=(1.0,),
        fusion_mode="logit",
        scale_fusion="mean",
        cascade_gray_zone=None,
        use_roi=False,
        collapse_fpn=True,
    ),
    "v6_fable": LocalModelSpec(
        name="v6_fable",
        tier="fable",
        label="v6_fable_91_30fps",
        assets=(
            CheckpointAsset(
                local_rel="runs/defense_v6/exports/v6_fable_91_30fps.pt",
                cache_name="v6_fable_91_30fps.pt",
                forge_id="foureyes_v6_fable",
                release_tag="foureyes-v6.0",
                release_asset="v6_fable_91_30fps.pt",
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
                local_rel="runs/defense_v5/exports/v5_fable_94_30fps.pt",
                cache_name="v5_fable_94_30fps.pt",
                forge_id="foureyes_v5_fable",
                release_tag="foureyes-v5.0",
                release_asset="v5_fable_94_30fps.pt",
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
    "opus": "v13_opus",
    "sonnet": "v13_opus",
    "v6_sonnet": "v6_opus",
    "v5_sonnet": "v5_opus",
    "fable": "v13_fable",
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
