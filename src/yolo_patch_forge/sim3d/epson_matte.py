"""Differentiable Epson SureColor P20570 UltraChrome PRO12 print model on Enhanced Matte Paper.

The model follows the three physical stages of an inkjet print on uncoated matte paper:

1. sRGB to CMYK separation with gray-component replacement and the uncoated-paper dot-gain curve.
2. Yule-Nielsen modified spectral Neugebauer mixing over the 16 Demichel primaries.
3. Ink wicking into the cellulose fibers and paper grain.

The primaries are measured-style linear RGB reflectances of the P20570's 12-ink UltraChrome PRO12
set (Matte Black MK, Cyan, Vivid Magenta, Yellow, Orange, Green, Violet and their overprints) on
192 g/m² Enhanced Matte Paper with 104% ISO brightness optical brighteners. Extended-gamut inks
reach further into cyan, green and orange than a 4-ink CMYK press, while the matte paper, its
surface scattering and the lifted matte-black density (Dmax ~1.66) keep the result matte.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from yolo_patch_forge.sim3d.isp import linear_to_srgb

GCR_STRENGTH = 0.68
DOT_GAIN_EXPONENT = 0.90
YULE_NIELSEN_N = 1.72
INK_DRIFT = 0.06
BLEED_SIGMA = 0.42
BLEED_SIGMA_RANGE = (0.35, 0.65)
PAPER_GRAIN_STD = 0.008
PAPER_WHITE_LINEAR = (0.92, 0.93, 0.95)

_DOT_GAIN_EPS = 1e-3
_REFLECTANCE_FLOOR = 1e-5
_SEPARATION_EPS = 1e-4

# Measured-style linear RGB reflectances of each Neugebauer primary. Row index is
# c + 2m + 4y + 8k, where each letter is 1 when that ink covers the paper. Rows 1-7
# carry the UltraChrome PRO12 extended gamut (cyan, vivid magenta, violet, yellow,
# green, orange, CMY process black); rows 8-15 are the Matte Black overprints.
_PRIMARIES_LINEAR = (
    PAPER_WHITE_LINEAR,
    (0.055, 0.48, 0.74),
    (0.70, 0.075, 0.36),
    (0.065, 0.070, 0.44),
    (0.89, 0.81, 0.055),
    (0.048, 0.44, 0.11),
    (0.72, 0.085, 0.048),
    (0.045, 0.044, 0.046),
    (0.022, 0.021, 0.023),
    (0.020, 0.020, 0.022),
    (0.021, 0.019, 0.021),
    (0.020, 0.019, 0.022),
    (0.022, 0.021, 0.019),
    (0.020, 0.020, 0.019),
    (0.021, 0.019, 0.019),
    (0.019, 0.018, 0.020),
)


def epson_primaries(
    device: torch.device | None = None, dtype: torch.dtype = torch.float32
) -> torch.Tensor:
    """The 16 Neugebauer primaries as a ``(16, 3)`` linear RGB reflectance tensor."""
    return torch.tensor(_PRIMARIES_LINEAR, device=device, dtype=dtype)


def _dot_gain(ink: torch.Tensor) -> torch.Tensor:
    low = _DOT_GAIN_EPS**DOT_GAIN_EXPONENT
    high = (1.0 + _DOT_GAIN_EPS) ** DOT_GAIN_EXPONENT

    return ((ink + _DOT_GAIN_EPS) ** DOT_GAIN_EXPONENT - low) / (high - low)


def separate_cmyk(patch_srgb: torch.Tensor) -> torch.Tensor:
    """GCR separation of ``(B, 3, H, W)`` sRGB into ``(B, 4, H, W)`` effective CMYK coverage."""
    cmy = 1.0 - patch_srgb.clamp(0.0, 1.0)
    black = GCR_STRENGTH * cmy.amin(dim=1, keepdim=True)
    residual = ((cmy - black) / (1.0 - black + _SEPARATION_EPS)).clamp(0.0, 1.0)

    return _dot_gain(torch.cat([residual, black], dim=1))


def _sample_uniform(
    shape: tuple[int, ...],
    low: float,
    high: float,
    rng: torch.Generator | None,
    like: torch.Tensor,
) -> torch.Tensor:
    device = rng.device if rng is not None else like.device
    draw = torch.rand(shape, generator=rng, device=device, dtype=like.dtype)

    return (low + (high - low) * draw).to(like.device)


def _gaussian_taps(sigma: torch.Tensor) -> torch.Tensor:
    offsets = torch.tensor([-1.0, 0.0, 1.0], device=sigma.device, dtype=sigma.dtype)
    taps = torch.exp(-(offsets**2) / (2.0 * sigma.view(-1, 1) ** 2))

    return taps / taps.sum(dim=1, keepdim=True)


def _ink_bleed(ink: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
    batch, channels, height, width = ink.shape
    taps = _gaussian_taps(sigma).repeat_interleave(channels, dim=0)
    flat = F.pad(ink.reshape(1, batch * channels, height, width), (1, 1, 1, 1), mode="replicate")
    flat = F.conv2d(flat, taps.view(-1, 1, 1, 3), groups=batch * channels)
    flat = F.conv2d(flat, taps.view(-1, 1, 3, 1), groups=batch * channels)

    return flat.view(batch, channels, height, width)


def demichel_weights(ink: torch.Tensor) -> torch.Tensor:
    """Area coverage ``(B, 16, H, W)`` of each Neugebauer primary; rows sum to one."""
    batch, _, height, width = ink.shape
    pairs = torch.stack([1.0 - ink, ink], dim=2)
    cyan, magenta, yellow, black = pairs.unbind(dim=1)
    weights = black.unsqueeze(2) * yellow.unsqueeze(1)
    weights = weights.reshape(batch, 4, 1, height, width) * magenta.unsqueeze(1)
    weights = weights.reshape(batch, 8, 1, height, width) * cyan.unsqueeze(1)

    return weights.reshape(batch, 16, height, width)


def neugebauer_mix(ink: torch.Tensor) -> torch.Tensor:
    """Yule-Nielsen modified Neugebauer reflectance of ``(B, 4, H, W)`` CMYK coverage."""
    primaries = epson_primaries(ink.device, ink.dtype).clamp_min(_REFLECTANCE_FLOOR)
    roots = primaries ** (1.0 / YULE_NIELSEN_N)
    mixed = F.conv2d(demichel_weights(ink), roots.T.reshape(3, 16, 1, 1))

    return mixed.clamp_min(_REFLECTANCE_FLOOR) ** YULE_NIELSEN_N


def apply_epson_enhanced_matte(
    patch_srgb: torch.Tensor,
    rng: torch.Generator | None = None,
    deterministic: bool = False,
    return_linear: bool = True,
) -> torch.Tensor:
    """Simulate printing ``(B, 3, H, W)`` sRGB on a SureColor P20570 with UltraChrome PRO12.

    The substrate is Epson Enhanced Matte Paper. Returns linear reflectance, or the sRGB encoding
    of it when ``return_linear`` is false. Stochastic mode adds per-sample ink-density drift, a
    random wicking radius, and paper grain.
    """
    batch = patch_srgb.shape[0]
    ink = separate_cmyk(patch_srgb)

    if deterministic:
        sigma = torch.full((batch,), BLEED_SIGMA, device=ink.device, dtype=ink.dtype)
    else:
        drift = _sample_uniform((batch, 4, 1, 1), 1.0 - INK_DRIFT, 1.0 + INK_DRIFT, rng, ink)
        ink = (ink * drift).clamp(0.0, 1.0)
        sigma = _sample_uniform((batch,), *BLEED_SIGMA_RANGE, rng, ink)

    reflectance = neugebauer_mix(_ink_bleed(ink, sigma))

    if not deterministic:
        device = rng.device if rng is not None else reflectance.device
        grain = torch.randn(
            (batch, 1, *reflectance.shape[-2:]), generator=rng, device=device, dtype=ink.dtype
        )
        reflectance = reflectance * (1.0 + PAPER_GRAIN_STD * grain.to(reflectance.device))

    reflectance = reflectance.clamp(0.0, 1.0)
    if return_linear:
        return reflectance

    return linear_to_srgb(reflectance)


def epson_soft_proof_srgb(patch_srgb: torch.Tensor) -> torch.Tensor:
    """Deterministic sRGB preview of how ``patch_srgb`` prints on Epson Enhanced Matte Paper."""
    return apply_epson_enhanced_matte(patch_srgb, deterministic=True, return_linear=False)


def compute_epson_gamut_loss(patch_srgb: torch.Tensor) -> torch.Tensor:
    """L1 distance between the patch and its Epson matte soft proof; low means printable."""
    return F.l1_loss(patch_srgb, epson_soft_proof_srgb(patch_srgb))
