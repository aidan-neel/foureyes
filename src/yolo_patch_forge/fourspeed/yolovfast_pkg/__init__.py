from .detector import COCO_NAMES, YOLO, Detector, speedup

__version__ = "1.2.0"
__all__ = ["COCO_NAMES", "YOLO", "Detector", "__version__", "export_weights", "speedup"]


def export_weights(model_or_pt, out_dir=None, **options):
    from .export import export_weights as compile_model

    return compile_model(model_or_pt, out_dir, **options)
