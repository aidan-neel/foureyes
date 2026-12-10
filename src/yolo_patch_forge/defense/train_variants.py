"""Named segmenter training variants; every one tried is logged in `iterations.md` with its val
numbers, and only val decides between them."""

from __future__ import annotations

from pydantic import BaseModel

from yolo_patch_forge.defense.detectors.segnet import SegArch


class TrainVariant(BaseModel):
    """One training configuration compared on val."""

    name: str
    arch: SegArch
    lr: float
    epochs: int = 14
    batch_size: int = 8
    crop: int = 512
    zoom: tuple[float, float] = (0.7, 1.6)
    samples_per_epoch: int = 6000
    shares: dict[str, float] | None = None
    hard_weight: float = 1.5
    photometric: float = 0.0
    pos_weight: float = 4.0
    dice_weight: float = 1.0
    weight_decay: float = 1e-4
    seed: int = 7
    init_from: str | None = None


_ALL: tuple[TrainVariant, ...] = (
    TrainVariant(name="lraspp_mix_a", arch="lraspp_mnv3", lr=1e-3),
    TrainVariant(name="deeplab_mnv3_mix_a", arch="deeplabv3_mnv3", lr=1e-3),
    TrainVariant(name="deeplab_r50_mix_a", arch="deeplabv3_r50", lr=3e-4, epochs=12),
    TrainVariant(name="fcn_r50_mix_a", arch="fcn_r50", lr=3e-4, epochs=12),
    TrainVariant(
        name="lraspp_aug_b",
        arch="lraspp_mnv3",
        lr=3e-4,
        epochs=8,
        photometric=0.8,
        hard_weight=2.5,
        weight_decay=1e-3,
    ),
    TrainVariant(
        name="deeplab_r50_aug_b",
        arch="deeplabv3_r50",
        lr=1e-4,
        epochs=8,
        photometric=0.8,
        hard_weight=2.5,
        weight_decay=1e-3,
    ),
)
VARIANTS: dict[str, TrainVariant] = {variant.name: variant for variant in _ALL}
