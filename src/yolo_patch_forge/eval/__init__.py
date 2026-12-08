"""Independent 3D physical benchmark and proof-pack visualizations."""

from yolo_patch_forge.eval.bench3d import (
    BenchRenderSample,
    ComparisonReport,
    ModelBenchMetrics,
    PatchBenchReport,
    Physical3DBenchmark,
    matches_region,
)
from yolo_patch_forge.eval.conditions import LIGHTING_REGIMES, distance_bucket
from yolo_patch_forge.eval.visualize import (
    draw_detections_rgb,
    save_2d_vs_3d_chart,
    save_arena_leaderboard,
    save_condition_dumbbell,
    save_hillclimb_chart,
    save_multi_view_grid,
    save_pareto_frontier,
    save_patch_gallery,
    save_side_by_side,
    wilson_ci,
)

__all__ = [
    "LIGHTING_REGIMES",
    "BenchRenderSample",
    "ComparisonReport",
    "ModelBenchMetrics",
    "PatchBenchReport",
    "Physical3DBenchmark",
    "distance_bucket",
    "draw_detections_rgb",
    "matches_region",
    "save_2d_vs_3d_chart",
    "save_arena_leaderboard",
    "save_condition_dumbbell",
    "save_hillclimb_chart",
    "save_multi_view_grid",
    "save_pareto_frontier",
    "save_patch_gallery",
    "save_side_by_side",
    "wilson_ci",
]
