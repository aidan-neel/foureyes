"""Foureyes inference on Apple Silicon Core ML, NVIDIA CUDA and CPU."""

from ._ops import mitigate
from .guard import Guard, ScanResult
from .stabilizer import Stabilizer

__all__ = ["Guard", "ScanResult", "Stabilizer", "mitigate", "export_model"]


def export_model(
    checkpoint,
    out_dir,
    *,
    tier="auto",
    yolo_weights=None,
    compress="fp16",
    target="auto",
    add_to=False,
):
    """Build on a Forge export host. No conversion dependencies are needed to scan."""
    from .export import export_model as convert

    return convert(
        checkpoint,
        out_dir,
        tier=tier,
        yolo_weights=yolo_weights,
        compress=compress,
        target=target,
        add_to=add_to,
    )
