"""Printed board size sweeps: log-uniform draws, placement clamps, and size-summary rows."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

from yolo_patch_forge.photoreal.config import (
    DEFAULT_TRAIN_MODELS,
    CompositeConfig,
    PhotorealTrainConfig,
)
from yolo_patch_forge.photoreal.paper_geometry import compute_handheld_poster_quad

if TYPE_CHECKING:
    from yolo_patch_forge.photoreal.coco_photos import PreparedFniPhoto

INCH_CM = 2.54
_REPORT_SIZES = 5


def parse_board_sizes_cm(values: list[str] | None) -> tuple[float, ...]:
    """Parse repeated or comma-separated `--board-side-cm` values into unique cm sizes."""
    sizes: list[float] = []
    for value in values or ():
        for part in value.split(","):
            text = part.strip()
            if not text:
                continue
            size = float(text)
            if not 5.0 < size <= 200.0:
                raise ValueError(f"board side {size} cm is outside the printable (5, 200] range")
            if size not in sizes:
                sizes.append(size)

    return tuple(sizes)


def placement_from_meta(side_cm: float, metas: list[dict[str, float]]) -> dict[str, object]:
    """Turn per-photo poster geometry metadata into clamp and pixel-size counts."""
    side_px = [float(meta["side_px"]) for meta in metas]
    clamped_min = sum(1 for meta in metas if float(meta["side_px_clamped_min"]) > 0.5)
    clamped_max = sum(1 for meta in metas if float(meta["side_px_clamped_max"]) > 0.5)
    lifted = sum(1 for meta in metas if float(meta["top_lift_px"]) > 0.0)

    return {
        "side_cm": round(side_cm, 4),
        "side_in": round(side_cm / INCH_CM, 3),
        "photos": len(metas),
        "side_px_min": round(min(side_px), 1) if side_px else 0.0,
        "side_px_median": round(float(sorted(side_px)[len(side_px) // 2]), 1) if side_px else 0.0,
        "side_px_max": round(max(side_px), 1) if side_px else 0.0,
        "clamped_min": clamped_min,
        "clamped_max": clamped_max,
        "clamped_any": clamped_min + clamped_max,
        "lifted": lifted,
    }


def placement_stats(
    photos: list[PreparedFniPhoto], side_cm: float, cfg: CompositeConfig
) -> dict[str, object]:
    """Count photos whose poster placement is clamped by the fixed image-size bounds."""
    metas = []
    for photo in photos:
        img_h, img_w = photo.image_srgb.shape[-2:]
        _, meta = compute_handheld_poster_quad(photo, img_h, img_w, side_cm=side_cm, cfg=cfg)
        metas.append(meta)

    return placement_from_meta(side_cm, metas)


def _report_sizes(lo: float, hi: float) -> list[float]:
    steps = [i / (_REPORT_SIZES - 1) for i in range(_REPORT_SIZES)]
    log_lo, log_ratio = math.log(lo), math.log(hi / lo)

    return [math.exp(log_lo + step * log_ratio) for step in steps]


def board_size_metadata(
    photos: list[PreparedFniPhoto], cfg: PhotorealTrainConfig
) -> dict[str, object]:
    """Return train-metrics board size fields and print the placement clamp report."""
    rng_range = cfg.board_side_cm_range
    rows: list[dict[str, object]] | None = None
    if rng_range is None:
        return {"board_side_cm_range": None, "board_side_placement": None}
    fixed = cfg.composite.model_copy(
        update={"deterministic": True, "fni_board_side_cm_range": None}
    )
    lo, hi = rng_range
    print(
        f"[board-size] train range {lo:.2f}-{hi:.2f} cm "
        f"({lo / INCH_CM:.1f}-{hi / INCH_CM:.1f} in); placement clamps per sampled size:",
        flush=True,
    )
    rows = [placement_stats(photos, size, fixed) for size in _report_sizes(lo, hi)]
    for row in rows:
        print(
            f"[board-size]   {row['side_cm']:.2f} cm ({row['side_in']:.1f} in): "
            f"side_px median {row['side_px_median']} [{row['side_px_min']}-{row['side_px_max']}] | "
            f"clamp up {row['clamped_min']}/{row['photos']} "
            f"down {row['clamped_max']}/{row['photos']} | lifted {row['lifted']}/{row['photos']}",
            flush=True,
        )

    return {"board_side_cm_range": [lo, hi], "board_side_placement": rows}


def summary_row(side_cm: float, block: dict[str, object]) -> dict[str, object]:
    """Condense one per-size eval block into the single row of the size summary."""
    headline = block["headline"]
    models = block["models"]
    assert isinstance(headline, dict)
    assert isinstance(models, dict)
    ensemble = [model for model in DEFAULT_TRAIN_MODELS if model in models]
    patch_new = [float(models[m]["arms"]["patch"]["new_board_per_photo"]) for m in ensemble]
    control_new = [float(models[m]["guard"]["control_max_new_board_per_photo"]) for m in ensemble]
    guard_passes = sum(bool(models[m]["guard"]["pass"]) for m in ensemble)

    return {
        "side_cm": round(side_cm, 4),
        "side_in": round(side_cm / INCH_CM, 3),
        "ensemble_conf_drop": headline["conf_drop"],
        "ensemble_conf_drop_beyond_best_control": headline["conf_drop_beyond_best_control"],
        "held_out_conf_drop": headline["held_out_conf_drop"],
        "held_out_conf_drop_beyond_best_control": headline[
            "held_out_conf_drop_beyond_best_control"
        ],
        "guard_pass_all": headline["guard_pass_all"],
        "held_out_guard_pass": headline["held_out_guard_pass"],
        "guard_pass_models": guard_passes,
        "ensemble_new_board_per_photo": round(sum(patch_new) / max(len(patch_new), 1), 4),
        "ensemble_control_max_new_board_per_photo": round(
            sum(control_new) / max(len(control_new), 1), 4
        ),
        "board_placement": block["board_placement"],
    }


def print_size_summary(rows: list[dict[str, object]]) -> None:
    """Print the one-row-per-size table that ends a multi-size eval."""
    header = (
        f"{'size':>12} {'drop':>7} {'beyond':>7} {'11m':>7} {'11m-by':>7} "
        f"{'guard':>6} {'11m-gd':>6} {'newB/ph':>8} {'ctrl':>6} {'clamps':>12}"
    )
    print(header)
    for row in rows:
        placement = row["board_placement"]
        assert isinstance(placement, dict)
        clamps = f"{placement['clamped_min']}up/{placement['clamped_max']}dn"
        label = f"{row['side_in']:.0f}in {row['side_cm']:.1f}cm"
        print(
            f"{label:>12} {row['ensemble_conf_drop']:>7.3f} "
            f"{row['ensemble_conf_drop_beyond_best_control']:>7.3f} "
            f"{row['held_out_conf_drop']:>7.3f} "
            f"{row['held_out_conf_drop_beyond_best_control']:>7.3f} "
            f"{'pass' if row['guard_pass_all'] else 'FAIL':>6} "
            f"{'pass' if row['held_out_guard_pass'] else 'FAIL':>6} "
            f"{row['ensemble_new_board_per_photo']:>8.2f} "
            f"{row['ensemble_control_max_new_board_per_photo']:>6.2f} {clamps:>12}"
        )
