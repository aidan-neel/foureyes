"""Differentiable printer gamut model and camera image signal processor (ISP)."""

from __future__ import annotations

import io
import math

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from yolo_patch_forge.config import CameraCalibrationProfile, ISPConfig, PrinterConfig

_LUMA = (0.2126, 0.7152, 0.0722)


def sample_uniform(rng: torch.Generator | None, low: float, high: float) -> float:
    """Draw one float from U(low, high) using an optional torch generator."""
    draw = torch.rand(1, generator=rng).item()

    return low + (high - low) * draw


def randn_like(img: torch.Tensor, rng: torch.Generator | None) -> torch.Tensor:
    """Standard normal noise shaped like ``img``, drawn on the generator's device."""
    if rng is None:
        return torch.randn_like(img)

    noise = torch.randn(img.shape, generator=rng, device=rng.device, dtype=img.dtype)

    return noise.to(img.device)


def luminance(img: torch.Tensor) -> torch.Tensor:
    """Rec.709 luminance of a ``(B, 3, H, W)`` tensor as ``(B, 1, H, W)``."""
    weights = img.new_tensor(_LUMA).view(1, 3, 1, 1)

    return (img * weights).sum(dim=1, keepdim=True)


def srgb_to_linear(img: torch.Tensor) -> torch.Tensor:
    """IEC 61966-2-1 sRGB decoding with gradients that stay finite near zero."""
    low = img / 12.92
    high = ((img.clamp_min(0.04045) + 0.055) / 1.055) ** 2.4

    return torch.where(img <= 0.04045, low, high)


def linear_to_srgb(img: torch.Tensor) -> torch.Tensor:
    """IEC 61966-2-1 sRGB encoding with the power branch clamped away from zero."""
    low = img * 12.92
    high = 1.055 * img.clamp_min(0.0031308) ** (1.0 / 2.4) - 0.055

    return torch.where(img <= 0.0031308, low, high)


def kelvin_to_rgb_gains(kelvin: float) -> tuple[float, float, float]:
    """Linear RGB illuminant gains for a color temperature (Tanner Helland fit), green = 1."""
    temp = min(max(kelvin, 1000.0), 40000.0) / 100.0
    if temp <= 66.0:
        red = 255.0
        green = 99.4708025861 * math.log(temp) - 161.1195681661
    else:
        red = 329.698727446 * (temp - 60.0) ** -0.1332047592
        green = 288.1221695283 * (temp - 60.0) ** -0.0755148492

    if temp >= 66.0:
        blue = 255.0
    elif temp <= 19.0:
        blue = 0.0
    else:
        blue = 138.5177312231 * math.log(temp - 10.0) - 305.0447927307

    encoded = torch.tensor([red, green, blue], dtype=torch.float64).clamp(1.0, 255.0) / 255.0
    linear = srgb_to_linear(encoded)
    gains = linear / linear[1]

    return float(gains[0]), float(gains[1]), float(gains[2])


def apply_printer_model(
    patch_srgb: torch.Tensor,
    cfg: PrinterConfig,
    rng: torch.Generator | None = None,
    deterministic: bool = False,
) -> torch.Tensor:
    """Map digital sRGB patch pixels to the linear reflectance a physical print achieves."""
    if cfg.profile == "epson_enhanced_matte":
        # Deferred: epson_matte imports the sRGB transfer functions from this module.
        from yolo_patch_forge.sim3d.epson_matte import apply_epson_enhanced_matte

        return apply_epson_enhanced_matte(patch_srgb, rng, deterministic, return_linear=True)

    x = patch_srgb.clamp(0.0, 1.0)
    luma = luminance(x)

    chroma = x.amax(dim=1, keepdim=True) - x.amin(dim=1, keepdim=True)
    x = x + cfg.gamut_compression * chroma * (luma - x)

    batch = x.shape[0]
    low, high = cfg.saturation_scale_range
    if deterministic:
        saturation = torch.full((batch, 1, 1, 1), (low + high) / 2.0)
    else:
        device = rng.device if rng is not None else None
        draw = torch.rand((batch, 1, 1, 1), generator=rng, device=device)
        saturation = low + (high - low) * draw

    saturation = saturation.to(device=x.device, dtype=x.dtype)
    x = (luma + saturation * (x - luma)).clamp(0.0, 1.0)

    x = cfg.black_floor + (cfg.white_ceil - cfg.black_floor) * x
    x = x.clamp_min(1e-6) ** (cfg.gamma / 2.2)

    return srgb_to_linear(x).clamp(0.0, 1.0)


def _gaussian_blur(img: torch.Tensor, sigma: float) -> torch.Tensor:
    if sigma < 0.3:
        return img

    radius = max(1, math.ceil(3.0 * sigma))
    radius = min(radius, img.shape[-1] - 1, img.shape[-2] - 1)
    offsets = torch.arange(-radius, radius + 1, device=img.device, dtype=img.dtype)
    kernel = torch.exp(-(offsets**2) / (2.0 * sigma**2))
    kernel = kernel / kernel.sum()

    channels = img.shape[1]
    horizontal = kernel.view(1, 1, 1, -1).repeat(channels, 1, 1, 1)
    vertical = kernel.view(1, 1, -1, 1).repeat(channels, 1, 1, 1)
    padded = F.pad(img, (radius, radius, radius, radius), mode="reflect")
    blurred = F.conv2d(padded, horizontal, groups=channels)

    return F.conv2d(blurred, vertical, groups=channels)


def _motion_kernel(length: int, angle_rad: float) -> np.ndarray:
    size = length if length % 2 == 1 else length + 1
    center = size // 2
    kernel = np.zeros((size, size), dtype=np.float64)
    half = (length - 1) / 2.0

    for t in np.linspace(-half, half, 4 * length):
        x = center + t * math.cos(angle_rad)
        y = center + t * math.sin(angle_rad)
        x0, y0 = math.floor(x), math.floor(y)
        fx, fy = x - x0, y - y0
        splats = (
            (0, 0, (1 - fx) * (1 - fy)),
            (1, 0, fx * (1 - fy)),
            (0, 1, (1 - fx) * fy),
            (1, 1, fx * fy),
        )
        for dx, dy, weight in splats:
            if 0 <= x0 + dx < size and 0 <= y0 + dy < size:
                kernel[y0 + dy, x0 + dx] += weight

    return kernel / kernel.sum()


def _motion_blur(img: torch.Tensor, length: int, angle_rad: float) -> torch.Tensor:
    kernel_np = _motion_kernel(length, angle_rad)
    size = kernel_np.shape[0]
    pad = size // 2
    if pad >= min(img.shape[-2:]):
        return img

    channels = img.shape[1]
    kernel = torch.from_numpy(kernel_np).to(device=img.device, dtype=img.dtype)
    weight = kernel.view(1, 1, size, size).repeat(channels, 1, 1, 1)
    padded = F.pad(img, (pad, pad, pad, pad), mode="reflect")

    return F.conv2d(padded, weight, groups=channels)


def tonemap(img: torch.Tensor, mode: str) -> torch.Tensor:
    """Compress linear HDR radiance to [0, 1] with the ACES or Reinhard curve, or clamp."""
    x = img.clamp_min(0.0)
    if mode == "aces":
        mapped = (x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14)
    elif mode == "reinhard":
        mapped = x * (1.0 + x / 16.0) / (1.0 + x)
    else:
        mapped = x

    return mapped.clamp(0.0, 1.0)


def _white_balance_gains(
    cfg: ISPConfig,
    calibration: CameraCalibrationProfile | None,
    rng: torch.Generator | None,
    deterministic: bool,
) -> list[float]:
    gains = [1.0, 1.0, 1.0]
    if calibration is not None:
        green = max(calibration.rgb_channel_gains[1], 1e-6)
        gains = [g / green for g in calibration.rgb_channel_gains]

    if deterministic:
        return gains

    return [g * (1.0 + sample_uniform(rng, -cfg.wb_gain_jitter, cfg.wb_gain_jitter)) for g in gains]


def _sensor_noise(
    img: torch.Tensor,
    cfg: ISPConfig,
    calibration: CameraCalibrationProfile | None,
    rng: torch.Generator | None,
) -> torch.Tensor:
    shot_std = sample_uniform(rng, *cfg.shot_noise_std_range)
    read_std = sample_uniform(rng, *cfg.read_noise_std_range)

    if calibration is not None:
        nominal = math.sqrt(0.5 * shot_std**2 + read_std**2)
        target = calibration.estimated_noise_std
        scale = min(max(0.5 + 0.5 * target / max(nominal, 1e-6), 0.25), 4.0)
        shot_std *= scale
        read_std *= scale

    shot = img.clamp_min(1e-6).sqrt() * shot_std * randn_like(img, rng)
    read = read_std * randn_like(img, rng)

    return img + shot + read


def _jpeg_roundtrip(img: torch.Tensor, quality: int) -> torch.Tensor:
    encoded = (img.detach().clamp(0.0, 1.0) * 255.0).round().to(torch.uint8).cpu()
    decoded = []
    for item in encoded:
        buffer = io.BytesIO()
        Image.fromarray(item.permute(1, 2, 0).numpy()).save(buffer, format="JPEG", quality=quality)
        buffer.seek(0)
        array = np.asarray(Image.open(buffer).convert("RGB"), dtype=np.float32) / 255.0
        decoded.append(torch.from_numpy(array).permute(2, 0, 1))

    jpeg = torch.stack(decoded).to(device=img.device, dtype=img.dtype)

    return img + (jpeg - img).detach()


def apply_camera_isp(
    linear_rgb: torch.Tensor,
    cfg: ISPConfig,
    calibration: CameraCalibrationProfile | None = None,
    rng: torch.Generator | None = None,
    deterministic: bool = False,
) -> torch.Tensor:
    """Turn linear HDR scene radiance into a degraded 8-bit-like sRGB camera frame in [0, 1]."""
    x = linear_rgb.clamp_min(0.0)

    exposure_ev = 0.0 if deterministic else sample_uniform(rng, *cfg.exposure_ev_range)
    gains = _white_balance_gains(cfg, calibration, rng, deterministic)
    gain_tensor = x.new_tensor(gains).view(1, 3, 1, 1)
    x = x * (2.0**exposure_ev) * gain_tensor

    low_sigma, high_sigma = cfg.defocus_sigma_range
    sigma = low_sigma if deterministic else sample_uniform(rng, low_sigma, high_sigma)
    x = _gaussian_blur(x, sigma)

    if not deterministic and sample_uniform(rng, 0.0, 1.0) < cfg.motion_blur_prob:
        low_len, high_len = cfg.motion_blur_len_range
        length = round(sample_uniform(rng, low_len - 0.49, high_len + 0.49))
        angle = sample_uniform(rng, 0.0, math.pi)
        x = _motion_blur(x, max(length, 2), angle)

    x = linear_to_srgb(tonemap(x, cfg.tonemap_mode))

    if deterministic:
        return x.clamp(0.0, 1.0)

    x = _sensor_noise(x, cfg, calibration, rng).clamp(0.0, 1.0)

    if sample_uniform(rng, 0.0, 1.0) < cfg.jpeg_prob:
        low_q, high_q = cfg.jpeg_quality_range
        quality = round(sample_uniform(rng, low_q - 0.49, high_q + 0.49))
        x = _jpeg_roundtrip(x, quality)

    return x
