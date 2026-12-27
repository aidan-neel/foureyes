"""FourSpeed: Bare-metal GPU inference optimization suite for YOLO11s."""

from yolo_patch_forge.fourspeed.bench import (
    BenchMetrics,
    ParityMetrics,
    benchmark_e2e_b1,
    benchmark_model,
    compute_parity,
    save_round_result,
)
from yolo_patch_forge.fourspeed.coco_eval import (
    COCO_ANN_PATH,
    COCO_IMG_DIR,
    COCO_SUBSET500_PATH,
    CocoDataset,
    CocoMetrics,
    evaluate_coco_predictions,
    letterbox_rgb,
    rescale_boxes_xyxy,
)

__all__ = [
    "BenchMetrics",
    "COCO_ANN_PATH",
    "COCO_IMG_DIR",
    "COCO_SUBSET500_PATH",
    "CocoDataset",
    "CocoMetrics",
    "ParityMetrics",
    "benchmark_e2e_b1",
    "benchmark_model",
    "compute_parity",
    "evaluate_coco_predictions",
    "letterbox_rgb",
    "rescale_boxes_xyxy",
    "save_round_result",
]
