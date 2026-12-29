from .detector import COCO_NAMES, YOLO, Detector, speedup

__version__ = "1.11.0"
__all__ = [
    "COCO_NAMES",
    "YOLO",
    "Detector",
    "__version__",
    "capture_cuda",
    "export_weights",
    "speedup",
]


def capture_cuda(model, example):
    """Capture an eval-mode, static PyTorch detector and preserve its raw tensor outputs."""
    from ._torch import Captured

    return Captured(model, example)


def export_weights(model_or_pt, out_dir=None, **options):
    from .export import export_weights as compile_model

    return compile_model(model_or_pt, out_dir, **options)
