"""Batched GPU light transport, camera optics, and ISP for the physical print-to-camera EoT.

Every stage takes per-sample parameter tensors, so a whole batch runs without Python loops:
the mixed key and fill lighting rig with an Oren-Nayar matte BRDF, lens distortion with lateral
chromatic aberration, FFT defocus and motion blur, exposure and white balance, ACES tonemapping,
Poisson-Gaussian sensor noise, and a differentiable 8x8 DCT JPEG with straight-through rounding.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache

import torch
import torch.nn.functional as F

from yolo_patch_forge.config import CameraCalibrationProfile, Phys3DEoTConfig
from yolo_patch_forge.data.datasets import Box
from yolo_patch_forge.sim3d.isp import kelvin_to_rgb_gains, linear_to_srgb, tonemap

SHOT_NOISE_STD_RANGE = (0.004, 0.022)
READ_NOISE_STD_RANGE = (0.002, 0.014)
ROUGHNESS_RANGE = (0.45, 0.85)

_KELVIN_LUT_RANGE = (1500.0, 12000.0)
_KELVIN_LUT_STEPS = 211
_BLUR_PAD = 24
_EPS = 1e-6
_JPEG_LUMA_TABLE = (
    (16, 11, 10, 16, 24, 40, 51, 61),
    (12, 12, 14, 19, 26, 58, 60, 55),
    (14, 13, 16, 24, 40, 57, 69, 56),
    (14, 17, 22, 29, 51, 87, 80, 62),
    (18, 22, 37, 56, 68, 109, 103, 77),
    (24, 35, 55, 64, 81, 104, 113, 92),
    (49, 64, 78, 87, 103, 121, 120, 101),
    (72, 92, 95, 98, 112, 100, 103, 99),
)
_JPEG_CHROMA_TABLE = (
    (17, 18, 24, 47, 99, 99, 99, 99),
    (18, 21, 26, 66, 99, 99, 99, 99),
    (24, 26, 56, 99, 99, 99, 99, 99),
    (47, 66, 99, 99, 99, 99, 99, 99),
    *((99,) * 8 for _ in range(4)),
)
_RGB_TO_YCBCR = (
    (0.299, 0.587, 0.114),
    (-0.168736, -0.331264, 0.5),
    (0.5, -0.418688, -0.081312),
)


class BatchSampler:
    """Draws per-sample random tensors on one device from one generator."""

    def __init__(self, device: torch.device, generator: torch.Generator | None) -> None:
        self.device = device
        if generator is not None and generator.device.type == device.type:
            self.generator = generator
            return

        seed = int(torch.randint(0, 2**62, (1,), generator=generator).item())
        self.generator = torch.Generator(device=device).manual_seed(seed)

    def uniform(self, shape: tuple[int, ...], low: float, high: float) -> torch.Tensor:
        draw = torch.rand(shape, generator=self.generator, device=self.device)

        return low + (high - low) * draw

    def chance(self, shape: tuple[int, ...], prob: float) -> torch.Tensor:
        return (self.uniform(shape, 0.0, 1.0) < prob).float()

    def normal(self, shape: tuple[int, ...]) -> torch.Tensor:
        return torch.randn(shape, generator=self.generator, device=self.device)

    def integers(self, shape: tuple[int, ...], high: int) -> torch.Tensor:
        return torch.randint(0, high, shape, generator=self.generator, device=self.device)


@lru_cache(maxsize=1)
def _kelvin_lut() -> torch.Tensor:
    kelvins = torch.linspace(*_KELVIN_LUT_RANGE, _KELVIN_LUT_STEPS, dtype=torch.float64)

    return torch.tensor([kelvin_to_rgb_gains(float(k)) for k in kelvins], dtype=torch.float32)


def kelvin_gains(kelvin: torch.Tensor) -> torch.Tensor:
    """Linear RGB illuminant gains ``(..., 3)`` for a tensor of color temperatures in kelvin."""
    lut = _kelvin_lut().to(kelvin.device)
    low, high = _KELVIN_LUT_RANGE
    position = ((kelvin - low) / (high - low)).clamp(0.0, 1.0) * (_KELVIN_LUT_STEPS - 1)
    index = position.floor().long().clamp(max=_KELVIN_LUT_STEPS - 2)
    frac = (position - index).unsqueeze(-1)

    return lut[index] * (1.0 - frac) + lut[index + 1] * frac


@dataclass(frozen=True)
class Lighting:
    """Per-sample key and fill lights, ambient, BRDF roughness, glare, and shadow band."""

    key_dir: torch.Tensor
    key_rgb: torch.Tensor
    fill_dir: torch.Tensor
    fill_rgb: torch.Tensor
    ambient_rgb: torch.Tensor
    roughness: torch.Tensor
    glare: torch.Tensor
    shininess: torch.Tensor
    shadow: torch.Tensor


def sample_lighting(cfg: Phys3DEoTConfig, batch: int, k: float, sampler: BatchSampler) -> Lighting:
    shape = (batch,)
    rad = math.pi / 180.0

    def direction(azimuth: torch.Tensor, elevation: torch.Tensor) -> torch.Tensor:
        sin_el = elevation.sin()

        return torch.stack([sin_el * azimuth.cos(), sin_el * azimuth.sin(), -elevation.cos()], 1)

    key_az = sampler.uniform(shape, -math.pi, math.pi)
    key_dir = direction(key_az, sampler.uniform(shape, 0.0, 65.0 * rad))
    fill_az = key_az + math.pi + sampler.uniform(shape, -0.5, 0.5)
    fill_dir = direction(fill_az, sampler.uniform(shape, 15.0 * rad, 70.0 * rad))

    key_kelvin = sampler.uniform(shape, 2700.0, 7800.0)
    contrast = torch.where(
        key_kelvin < 5000.0,
        sampler.uniform(shape, 5600.0, 7800.0),
        sampler.uniform(shape, 2700.0, 4000.0),
    )
    mixed = sampler.chance(shape, cfg.mixed_lighting_prob).bool()
    fill_kelvin = torch.where(mixed, contrast, key_kelvin)

    key_int = sampler.uniform(shape, 0.7, 1.5)
    fill_int = key_int * torch.where(
        mixed, sampler.uniform(shape, 0.25, 0.7), sampler.uniform(shape, 0.08, 0.25)
    )
    magenta_tint = torch.ones(batch, 3, device=sampler.device)
    magenta_tint[:, 1] = sampler.uniform(shape, 0.86, 1.02)
    key_rgb = kelvin_gains(key_kelvin) * magenta_tint * key_int.unsqueeze(1)
    fill_rgb = kelvin_gains(fill_kelvin) * fill_int.unsqueeze(1)
    ambient = kelvin_gains(fill_kelvin) * sampler.uniform((batch, 1), 0.06, 0.18)

    shadow = torch.stack(
        [
            sampler.chance(shape, cfg.shadow_band_prob),
            sampler.uniform(shape, 0.0, math.pi),
            sampler.uniform(shape, -0.4, 0.4),
            sampler.uniform(shape, 0.15, 0.55),
            sampler.uniform(shape, 0.004, 0.12),
            sampler.uniform(shape, 0.35, 0.85) * k,
        ],
        1,
    )

    return Lighting(
        key_dir=key_dir,
        key_rgb=key_rgb,
        fill_dir=fill_dir,
        fill_rgb=fill_rgb,
        ambient_rgb=ambient,
        roughness=sampler.uniform(shape, *ROUGHNESS_RANGE),
        glare=sampler.chance(shape, cfg.specular_glare_prob) * sampler.uniform(shape, 0.04, 0.22),
        shininess=sampler.uniform(shape, 4.0, 24.0),
        shadow=shadow,
    )


def normalize(t: torch.Tensor) -> torch.Tensor:
    return t / t.square().sum(dim=1, keepdim=True).clamp_min(_EPS).sqrt()


def dot(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return (a * b).sum(dim=1, keepdim=True)


def oren_nayar(
    normal: torch.Tensor, light: torch.Tensor, view: torch.Tensor, sigma: torch.Tensor
) -> torch.Tensor:
    """Oren-Nayar irradiance factor ``cos_i * (A + B max(0, cos dphi) sin(alpha) tan(beta))``."""
    sigma_sq = sigma.view(-1, 1, 1, 1).square()
    a = 1.0 - 0.5 * sigma_sq / (sigma_sq + 0.33)
    b = 0.45 * sigma_sq / (sigma_sq + 0.09)

    cos_i = dot(normal, light).clamp(0.0, 1.0)
    cos_r = dot(normal, view).clamp(_EPS, 1.0)
    light_t = light - normal * cos_i
    view_t = view - normal * cos_r
    cos_phi = dot(normalize(light_t), normalize(view_t)).clamp_min(0.0)

    small = torch.minimum(cos_i, cos_r)
    large = torch.maximum(cos_i, cos_r).clamp_min(_EPS)
    sin_alpha = (1.0 - small.square()).clamp_min(_EPS).sqrt()
    tan_beta = (1.0 - large.square()).clamp_min(_EPS).sqrt() / large

    return cos_i * (a + b * cos_phi * sin_alpha * tan_beta)


@dataclass(frozen=True)
class CameraParams:
    """Per-sample camera optics and ISP parameters, each a tensor with leading batch dim."""

    lens_k1: torch.Tensor
    aberration_px: torch.Tensor
    defocus_sigma: torch.Tensor
    motion_len: torch.Tensor
    motion_angle: torch.Tensor
    flare: torch.Tensor
    gains: torch.Tensor
    shot_std: torch.Tensor
    read_std: torch.Tensor
    jpeg_quality: torch.Tensor
    jpeg_on: torch.Tensor


def _calibration_gains(calibration: CameraCalibrationProfile | None) -> tuple[float, ...]:
    if calibration is None:
        return (1.0, 1.0, 1.0)

    green = max(calibration.rgb_channel_gains[1], 1e-6)

    return tuple(g / green for g in calibration.rgb_channel_gains)


def _calibration_noise_scale(calibration: CameraCalibrationProfile | None) -> float:
    if calibration is None:
        return 1.0

    shot = sum(SHOT_NOISE_STD_RANGE) / 2.0
    read = sum(READ_NOISE_STD_RANGE) / 2.0
    nominal = math.sqrt(0.5 * shot**2 + read**2)
    scale = 0.5 + 0.5 * calibration.estimated_noise_std / nominal

    return min(max(scale, 0.25), 4.0)


def sample_camera_params(
    cfg: Phys3DEoTConfig,
    calibration: CameraCalibrationProfile | None,
    batch: int,
    difficulty: float,
    sampler: BatchSampler,
) -> CameraParams:
    """Draw camera parameters; ``difficulty`` in (0, 1] scales the extreme optics."""
    k1_low, k1_high = cfg.lens_k1_range
    sigma_low, sigma_high = cfg.defocus_sigma_range
    len_low, len_high = cfg.motion_blur_len_range
    q_low, q_high = cfg.jpeg_quality_range
    shape = (batch,)

    motion_on = sampler.chance(shape, cfg.motion_blur_prob)
    motion_len = sampler.uniform(shape, len_low, len_low + (len_high - len_low) * difficulty)

    cast = sampler.uniform(shape, -cfg.wb_cast_strength, cfg.wb_cast_strength)
    tint = sampler.uniform(shape, -cfg.wb_cast_strength, cfg.wb_cast_strength) / 3.0
    cast_gains = torch.stack([cast.exp(), tint.exp(), (-cast).exp()], dim=1)
    calibrated = torch.tensor(_calibration_gains(calibration), device=sampler.device)
    exposure = 2.0 ** sampler.uniform(shape, *cfg.exposure_ev_range)
    noise_scale = _calibration_noise_scale(calibration)

    return CameraParams(
        lens_k1=sampler.uniform(shape, k1_low, k1_high) * difficulty,
        aberration_px=sampler.uniform(shape, *cfg.chromatic_aberration_px_range) * difficulty,
        defocus_sigma=sampler.uniform(
            shape, sigma_low, sigma_low + (sigma_high - sigma_low) * difficulty
        ),
        motion_len=motion_len * motion_on,
        motion_angle=sampler.uniform(shape, 0.0, math.pi),
        flare=sampler.uniform(shape, *cfg.veiling_flare_range),
        gains=cast_gains * calibrated * exposure.unsqueeze(1),
        shot_std=sampler.uniform(shape, *SHOT_NOISE_STD_RANGE) * noise_scale,
        read_std=sampler.uniform(shape, *READ_NOISE_STD_RANGE) * noise_scale,
        jpeg_quality=sampler.uniform(shape, q_low, q_high),
        jpeg_on=sampler.chance(shape, cfg.jpeg_prob),
    )


def _pixel_grid(height: int, width: int, device: torch.device) -> torch.Tensor:
    ys = (torch.arange(height, device=device) + 0.5) / height * 2.0 - 1.0
    xs = (torch.arange(width, device=device) + 0.5) / width * 2.0 - 1.0
    grid_y, grid_x = torch.meshgrid(ys, xs, indexing="ij")

    return torch.stack([grid_x, grid_y], dim=-1)


def lens_distort(
    image: torch.Tensor, k1: torch.Tensor, aberration_px: torch.Tensor
) -> torch.Tensor:
    """Brown-Conrady radial distortion plus lateral chromatic aberration on ``(B, C, H, W)``.

    Channel 0 is red and channel 2 is blue; every other channel follows green.
    """
    batch, channels, height, width = image.shape
    grid = _pixel_grid(height, width, image.device)
    aspect = torch.tensor([width / max(height, width), height / max(height, width)])
    radius_sq = (grid * aspect.to(image.device)).pow(2).sum(dim=-1)

    half_diag = 0.5 * math.hypot(height, width)
    shift = aberration_px / half_diag
    channel_sign = torch.zeros(channels, device=image.device)
    channel_sign[0], channel_sign[2] = 1.0, -1.0
    channel_scale = 1.0 + channel_sign.view(1, -1) * shift.view(-1, 1)

    radial = 1.0 + k1.view(-1, 1, 1) * radius_sq
    factor = radial.view(batch, 1, height, width, 1) * channel_scale.view(batch, channels, 1, 1, 1)
    sample_grid = (grid * factor).view(batch * channels, height, width, 2)
    flat = image.reshape(batch * channels, 1, height, width)
    warped = F.grid_sample(
        flat, sample_grid, mode="bilinear", padding_mode="reflection", align_corners=False
    )

    return warped.view(batch, channels, height, width)


def defocus_motion_blur(
    image: torch.Tensor, sigma: torch.Tensor, length: torch.Tensor, angle: torch.Tensor
) -> torch.Tensor:
    """Per-sample Gaussian defocus and linear motion blur as one FFT filter."""
    height, width = image.shape[-2:]
    padded = F.pad(image, (_BLUR_PAD,) * 4, mode="reflect")
    pad_h, pad_w = padded.shape[-2:]

    fy = torch.fft.fftfreq(pad_h, device=image.device).view(1, -1, 1)
    fx = torch.fft.rfftfreq(pad_w, device=image.device).view(1, 1, -1)
    sigma = sigma.view(-1, 1, 1)
    gaussian = torch.exp(-2.0 * math.pi**2 * sigma**2 * (fx**2 + fy**2))
    along = fx * angle.cos().view(-1, 1, 1) + fy * angle.sin().view(-1, 1, 1)
    response = gaussian * torch.sinc(length.view(-1, 1, 1) * along)

    spectrum = torch.fft.rfft2(padded) * response.unsqueeze(1)
    blurred = torch.fft.irfft2(spectrum, s=(pad_h, pad_w))

    return blurred[..., _BLUR_PAD : _BLUR_PAD + height, _BLUR_PAD : _BLUR_PAD + width]


@lru_cache(maxsize=4)
def _dct_filters(device: torch.device) -> torch.Tensor:
    index = torch.arange(8, dtype=torch.float64)
    basis = torch.cos((2.0 * index.view(1, -1) + 1.0) * index.view(-1, 1) * math.pi / 16.0)
    basis[0] *= 1.0 / math.sqrt(2.0)
    basis = basis * 0.5
    filters = basis.view(8, 1, 8, 1) * basis.view(1, 8, 1, 8)

    return filters.reshape(64, 1, 8, 8).to(device=device, dtype=torch.float32)


def _quant_tables(quality: torch.Tensor) -> torch.Tensor:
    tables = torch.tensor(
        [_JPEG_LUMA_TABLE, _JPEG_CHROMA_TABLE, _JPEG_CHROMA_TABLE],
        device=quality.device,
        dtype=torch.float32,
    )
    q = quality.clamp(1.0, 100.0).view(-1, 1, 1, 1)
    scale = torch.where(q < 50.0, 5000.0 / q, 200.0 - 2.0 * q)

    return ((tables * scale + 50.0) / 100.0).floor().clamp(1.0, 255.0)


def _block_dct_quantize(planes: torch.Tensor, tables: torch.Tensor) -> torch.Tensor:
    batch, channels, height, width = planes.shape
    filters = _dct_filters(planes.device)
    flat = planes.reshape(batch * channels, 1, height, width)
    coeffs = F.conv2d(flat, filters, stride=8)

    table = tables.reshape(batch * channels, 64, 1, 1)
    scaled = coeffs / table
    rounded = scaled + (scaled.round() - scaled).detach()
    restored = F.conv_transpose2d(rounded * table, filters, stride=8)

    return restored.view(batch, channels, height, width)


def jpeg_compress(image_srgb: torch.Tensor, quality: torch.Tensor) -> torch.Tensor:
    """Differentiable 4:2:0 JPEG on ``(B, 3, H, W)`` sRGB with straight-through rounding."""
    height, width = image_srgb.shape[-2:]
    pad_h, pad_w = (-height) % 16, (-width) % 16
    padded = F.pad(image_srgb, (0, pad_w, 0, pad_h), mode="replicate") * 255.0

    to_ycbcr = torch.tensor(_RGB_TO_YCBCR, device=image_srgb.device)
    ycbcr = F.conv2d(padded, to_ycbcr.view(3, 3, 1, 1))
    luma = ycbcr[:, :1] - 128.0
    chroma = F.avg_pool2d(ycbcr[:, 1:], 2)

    tables = _quant_tables(quality)
    luma = _block_dct_quantize(luma, tables[:, :1]) + 128.0
    chroma = _block_dct_quantize(chroma, tables[:, 1:])
    chroma = F.interpolate(chroma, scale_factor=2.0, mode="bilinear", align_corners=False)

    to_rgb = torch.linalg.inv(to_ycbcr).view(3, 3, 1, 1)
    rgb = F.conv2d(torch.cat([luma, chroma], 1), to_rgb)

    return rgb[..., :height, :width] / 255.0


def apply_camera(
    linear: torch.Tensor,
    inner_mask: torch.Tensor,
    params: CameraParams,
    sampler: BatchSampler,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run optics and ISP on scene radiance; returns ``(srgb, distorted_inner_mask)``."""
    stacked = torch.cat([linear, inner_mask], dim=1)
    distorted = lens_distort(stacked, params.lens_k1, params.aberration_px)
    radiance, mask = distorted[:, :3], distorted[:, 3:]

    mean_level = radiance.mean(dim=(1, 2, 3), keepdim=True)
    radiance = radiance + params.flare.view(-1, 1, 1, 1) * mean_level
    radiance = defocus_motion_blur(
        radiance, params.defocus_sigma, params.motion_len, params.motion_angle
    )
    radiance = radiance * params.gains.view(-1, 3, 1, 1)
    srgb = linear_to_srgb(tonemap(radiance, "aces"))

    shot = params.shot_std.view(-1, 1, 1, 1)
    read = params.read_std.view(-1, 1, 1, 1)
    noise_std = (srgb.clamp_min(1e-6) * shot**2 + read**2).sqrt()
    srgb = (srgb + noise_std * sampler.normal(tuple(srgb.shape))).clamp(0.0, 1.0)

    chosen = params.jpeg_on.nonzero().squeeze(1)
    compressed = jpeg_compress(srgb[chosen], params.jpeg_quality[chosen])
    srgb = srgb.index_copy(0, chosen, compressed)

    return srgb.clamp(0.0, 1.0), mask


def mask_boxes(mask: torch.Tensor, threshold: float = 0.5) -> list[Box]:
    """Tight pixel-edge ``xyxy`` boxes around ``mask > threshold`` for each ``(1, H, W)`` mask."""
    height, width = mask.shape[-2:]
    occupied = mask[:, 0] > threshold
    cols = occupied.any(dim=1).float()
    rows = occupied.any(dim=2).float()

    x0 = cols.argmax(dim=1)
    x1 = width - cols.flip(1).argmax(dim=1)
    y0 = rows.argmax(dim=1)
    y1 = height - rows.flip(1).argmax(dim=1)
    present = cols.amax(dim=1) > 0
    boxes = torch.stack([x0, y0, x1, y1], dim=1).float() * present.unsqueeze(1)

    return [(b[0], b[1], b[2], b[3]) for b in boxes.cpu().tolist()]
