"""Shared Dust II writer: G-buffer composite with the Epson matte print model, post-process, save.

Every Dust II suite, fit or test, positive or negative, goes through this one path, so only the
printed texture differs between a patch and a benign shirt or poster.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from yolo_patch_forge.config import PrinterConfig
from yolo_patch_forge.defense.postprocess import postprocess, seed_for
from yolo_patch_forge.defense.records import SampleRecord, Suite, save_mask, save_rgb, suite_dir
from yolo_patch_forge.sim3d.dust2_gbuffer import Dust2GBufferEoT, composite_gbuffer_batch_masked

DETERMINISTIC_EOT = Dust2GBufferEoT(deterministic=True)
TRAIN_EOT = Dust2GBufferEoT(
    uv_shift_max=0.02,
    uv_scale_jitter=0.04,
    color_gain_jitter=0.08,
    scale_crop_range=(1.0, 1.0),
    scale_out_range=(1.0, 1.0),
    far_blur_sigma_max=1.2,
    sensor_noise_std=0.01,
)


def texture_batch(pixels: np.ndarray) -> torch.Tensor:
    """`(1, 3, R, R)` tensor of an `(R, R, 3)` float texture."""
    return torch.from_numpy(np.ascontiguousarray(pixels)).permute(2, 0, 1)[None].float()


def augment_texture(texture: torch.Tensor, seed: int) -> torch.Tensor:
    """A seeded quarter-turn and mirror of a `(1, 3, R, R)` texture, as a print could be worn."""
    rng = np.random.default_rng(seed)
    turned = torch.rot90(texture, int(rng.integers(4)), dims=(2, 3))

    return turned.flip(3) if rng.uniform() < 0.5 else turned


class Dust2Writer:
    """Composites textures onto views and writes images, masks, and records for one suite."""

    def __init__(
        self,
        suite: Suite,
        cache_dir: Path,
        device: str,
        eot: Dust2GBufferEoT = DETERMINISTIC_EOT,
    ) -> None:
        self.suite = suite
        self.folder = suite_dir(suite, cache_dir)
        self.device = device
        self.eot = eot
        self.printer = PrinterConfig(profile="epson_enhanced_matte")
        self.records: list[SampleRecord] = []

    def composite(
        self, texture: torch.Tensor, view: dict[str, torch.Tensor], seed: int = 0
    ) -> np.ndarray:
        """`(H, W, 3)` uint8 frame of a `(1, 3, R, R)` texture printed onto one view.

        `seed` drives the photometric EoT when the writer's EoT is not deterministic.
        """
        rng = torch.Generator().manual_seed(seed)
        with torch.no_grad():
            frames, _ = composite_gbuffer_batch_masked(
                texture.to(self.device),
                view["l_black"][None],
                view["e_irrad"][None],
                view["uv_grid"][None],
                None,
                self.printer,
                self.eot,
                rng,
            )

        scaled = frames[0].clamp(0.0, 1.0).mul(255.0).round()
        pixels = scaled.byte().permute(1, 2, 0)

        return pixels.cpu().numpy()

    def write(self, sample_id: str, image: np.ndarray, mask: np.ndarray, **fields: object) -> None:
        """Post-process and save one composite with its mask, and keep its record."""
        image_path, mask_path = f"images/{sample_id}.png", f"masks/{sample_id}.png"
        save_rgb(postprocess(image, seed_for(self.suite, sample_id)), self.folder / image_path)
        save_mask(mask, self.folder / mask_path)
        record = SampleRecord.model_validate(
            {
                "sample_id": sample_id,
                "suite": self.suite,
                "image_path": image_path,
                "mask_path": mask_path,
                **fields,
            }
        )
        self.records.append(record)
