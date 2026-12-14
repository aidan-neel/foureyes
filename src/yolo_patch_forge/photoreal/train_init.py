"""Starting patch and its provenance for a photoreal training run."""

from __future__ import annotations

from pathlib import Path

import torch

from yolo_patch_forge.attacks.patch_io import load_patch_tensor
from yolo_patch_forge.attacks.pyramid import init_patch
from yolo_patch_forge.photoreal.config import PhotorealTrainConfig
from yolo_patch_forge.photoreal.frozen import sha256_file

REPO_ROOT = Path(__file__).resolve().parents[3]


def init_patch_provenance(init_patch_path: Path | None, root: Path) -> dict[str, str] | None:
    """Path and sha256 of the image a run starts from, so a freeze can name its parent."""
    if init_patch_path is None:
        return None
    resolved = init_patch_path.resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"--init-patch {init_patch_path} is not a file")
    repo = root.resolve()
    inside = resolved.is_relative_to(repo)
    path = resolved.relative_to(repo).as_posix() if inside else resolved.as_posix()

    return {"path": path, "sha256": sha256_file(resolved)}


def initial_patch(
    cfg: PhotorealTrainConfig, device: torch.device, init_patch_path: Path | None
) -> torch.Tensor:
    """The patch a run starts from: an image, a spectral pyramid, or white noise."""
    if init_patch_path is not None:
        return load_patch_tensor(init_patch_path, cfg.patch_resolution, device)
    if cfg.init_mode == "pyramid_random":
        return init_patch(cfg.patch_resolution, "spectral_noise", cfg.seed, device)

    rng = torch.Generator().manual_seed(cfg.seed)
    size = (1, 3, cfg.patch_resolution, cfg.patch_resolution)
    noise = torch.randn(size, generator=rng)

    return (cfg.init_white_level + cfg.init_noise_std * noise).clamp(0.80, 0.995).to(device)
