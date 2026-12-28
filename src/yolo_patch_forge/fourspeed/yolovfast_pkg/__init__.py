"""YOLO11s inference for Apple Silicon."""

from .detector import COCO_NAMES, YOLO, Detector

__version__ = "1.0.0"
__all__ = ["COCO_NAMES", "YOLO", "Detector", "__version__", "export_weights"]


def export_weights(weights_pt, out_dir=None):
    """Compile a trusted 80-class YOLO11s checkpoint to a Core ML model directory."""
    from .export import export_weights as compile_model

    return compile_model(weights_pt, out_dir)
