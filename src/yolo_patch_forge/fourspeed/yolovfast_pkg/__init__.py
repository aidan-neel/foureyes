"""Ultralytics Detect inference for Apple Silicon."""

from .detector import COCO_NAMES, YOLO, Detector

__version__ = "1.0.0"
__all__ = ["COCO_NAMES", "YOLO", "Detector", "__version__", "export_weights"]


def export_weights(weights_pt, out_dir=None, *, imgsz=640, tanh_modules="auto", end2end=None):
    """Compile a trusted Ultralytics checkpoint to a Core ML model directory."""
    from .export import export_weights as compile_model

    return compile_model(
        weights_pt, out_dir, imgsz=imgsz, tanh_modules=tanh_modules, end2end=end2end
    )
