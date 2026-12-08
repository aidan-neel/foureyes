"""Estimate a camera's color, dynamic range, noise, and sharpness from recorded PNG frames."""

from __future__ import annotations

from pathlib import Path
from typing import NamedTuple

import cv2
import numpy as np
from PIL import Image
from pydantic import BaseModel

from yolo_patch_forge.config import CameraCalibrationProfile

_LUMA_WEIGHTS = np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)
_MAD_TO_STD = 1.4826
# Root sum of squares of the 4-neighbour Laplacian kernel: white noise is amplified by this much.
_LAPLACIAN_NOISE_GAIN = float(np.sqrt(20.0))


class _SessionManifest(BaseModel):
    session_id: str


class _FrameStats(NamedTuple):
    mean_luma: float
    black_p02: float
    white_p98: float
    noise_std: float
    sharpness: float
    mean_r: float
    mean_g: float
    mean_b: float


def calibrate_from_recorded_sessions(
    recorded_dir: Path,
    max_frames_per_session: int = 12,
) -> CameraCalibrationProfile:
    """Average per-frame statistics over evenly spaced frames from every recorded session.

    All measurements are on pixel values scaled to `[0, 1]`.
    """
    if max_frames_per_session < 1:
        raise ValueError(f"max_frames_per_session must be >= 1, got {max_frames_per_session}")

    session_ids: list[str] = []
    stats: list[_FrameStats] = []
    for manifest_path in sorted(recorded_dir.glob("*/manifest.json")):
        frames = sorted((manifest_path.parent / "frames").glob("*.png"))
        if not frames:
            continue

        manifest = _SessionManifest.model_validate_json(manifest_path.read_bytes())
        session_ids.append(manifest.session_id)
        stats.extend(_measure_frame(path) for path in _spread(frames, max_frames_per_session))

    if not stats:
        raise FileNotFoundError(
            f"No PNG frames under {recorded_dir}/*/frames next to a manifest.json; "
            "record a session or point recorded_dir at one"
        )

    mean = _FrameStats(*(float(value) for value in np.mean(stats, axis=0)))
    green = max(mean.mean_g, 1e-6)

    return CameraCalibrationProfile(
        session_ids=session_ids,
        frame_count=len(stats),
        mean_luma=mean.mean_luma,
        black_p02=mean.black_p02,
        white_p98=mean.white_p98,
        estimated_noise_std=mean.noise_std,
        laplacian_sharpness=mean.sharpness,
        rgb_channel_gains=(mean.mean_r / green, 1.0, mean.mean_b / green),
    )


def _spread(frames: list[Path], limit: int) -> list[Path]:
    if len(frames) <= limit:
        return frames

    indices = np.linspace(0, len(frames) - 1, limit).round().astype(int)

    return [frames[index] for index in indices]


def _measure_frame(path: Path) -> _FrameStats:
    with Image.open(path) as source:
        rgb = np.asarray(source.convert("RGB"), dtype=np.float32) / 255.0

    luma = rgb @ _LUMA_WEIGHTS
    black, white = np.percentile(luma, (2, 98))
    laplacian = cv2.Laplacian(luma, cv2.CV_32F, ksize=1)
    mad = np.median(np.abs(laplacian - np.median(laplacian)))
    channel_means = rgb.mean(axis=(0, 1), dtype=np.float64)

    return _FrameStats(
        mean_luma=float(luma.mean(dtype=np.float64)),
        black_p02=float(black),
        white_p98=float(white),
        noise_std=float(_MAD_TO_STD * mad / _LAPLACIAN_NOISE_GAIN),
        sharpness=float(laplacian.var(dtype=np.float64)),
        mean_r=float(channel_means[0]),
        mean_g=float(channel_means[1]),
        mean_b=float(channel_means[2]),
    )
