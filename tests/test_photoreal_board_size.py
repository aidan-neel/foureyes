"""CPU-only tests for printed board size draws, placement clamps, and size-sweep summaries."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
import torch

from yolo_patch_forge.photoreal import fni_hill_ruler
from yolo_patch_forge.photoreal.board_size import (
    board_size_metadata,
    parse_board_sizes_cm,
    placement_from_meta,
    print_size_summary,
    summary_row,
)
from yolo_patch_forge.photoreal.coco_photos import PreparedFniPhoto
from yolo_patch_forge.photoreal.config import (
    CompositeConfig,
    PhotorealTrainConfig,
)
from yolo_patch_forge.photoreal.frozen import FrozenCandidate, freeze_candidate
from yolo_patch_forge.photoreal.paper_geometry import (
    compute_handheld_poster_quad,
    draw_board_side_cm,
)
from yolo_patch_forge.photoreal.photo_analysis import PhotoLightingStats

SIZE = 96
LIGHTING = PhotoLightingStats(
    light_rgb=(1.0, 1.0, 1.0),
    light_dir_xy=(-0.3, -0.8),
    exposure_scale=1.0,
    black_floor=0.0,
    blur_sigma=0.3,
    noise_std=0.0,
)


def _keypoints() -> tuple[float, ...]:
    kp = np.zeros((17, 3), dtype=np.float32)
    points = {
        0: (48.0, 12.0),
        1: (44.0, 10.0),
        2: (52.0, 10.0),
        5: (36.0, 25.0),
        6: (60.0, 25.0),
        11: (38.0, 58.0),
        12: (58.0, 58.0),
    }
    for index, (x, y) in points.items():
        kp[index] = (x, y, 2.0)

    return tuple(float(v) for v in kp.reshape(-1))


def _photo(torso_depth_m: float = 2.0) -> PreparedFniPhoto:
    zeros_chw = torch.zeros((1, SIZE, SIZE), dtype=torch.float16)
    zeros_hw2 = torch.zeros((SIZE, SIZE, 2), dtype=torch.float16)
    image = torch.full((3, SIZE, SIZE), 0.35, dtype=torch.float16)

    return PreparedFniPhoto(
        image_id=7,
        image_srgb=image,
        person_mask=torch.ones((1, SIZE, SIZE), dtype=torch.float16),
        limb_mask=zeros_chw.clone(),
        shirt_shading=torch.ones((1, SIZE, SIZE), dtype=torch.float16),
        shirt_flow=zeros_hw2.clone(),
        homography_grid=zeros_hw2.clone(),
        quad_mask=torch.ones((1, SIZE, SIZE), dtype=torch.float16),
        gt_person_box=(20.0, 4.0, 76.0, 94.0),
        lighting=LIGHTING,
        torso_depth_m=torso_depth_m,
        keypoints_lb=_keypoints(),
        arm_mask=zeros_chw.clone(),
    )


def _train_cfg(board_range: tuple[float, float] | None) -> PhotorealTrainConfig:
    return PhotorealTrainConfig(
        name="board-size-test",
        board_side_cm_range=board_range,
        composite=CompositeConfig(fni_mode="poster_handheld"),
    )


def test_unset_range_keeps_the_fixed_side_exactly() -> None:
    rng = torch.Generator().manual_seed(11)

    assert draw_board_side_cm(None, 101.6, rng) == 101.6


def test_sampled_sides_stay_in_range_and_are_log_uniform() -> None:
    lo, hi = 30.48, 101.6
    rng = torch.Generator().manual_seed(7)
    sides = [draw_board_side_cm((lo, hi), 101.6, rng) for _ in range(20000)]

    assert min(sides) >= lo
    assert max(sides) <= hi
    logs = np.log(np.array(sides))
    midpoint = 0.5 * (math.log(lo) + math.log(hi))
    assert abs(float(logs.mean()) - midpoint) < 0.01
    assert abs(float(np.median(sides)) - math.sqrt(lo * hi)) < 1.0
    lower_half = float(np.mean(logs < midpoint))
    assert 0.46 < lower_half < 0.54


def test_quad_draws_a_side_in_range_and_refuses_it_in_deterministic_mode() -> None:
    photo = _photo()
    rng = torch.Generator().manual_seed(5)
    cfg = CompositeConfig(
        fni_mode="poster_handheld",
        fni_board_side_cm_range=(45.72, 101.6),
        scale_jitter_range=(1.0, 1.0),
    )
    drawn = [
        compute_handheld_poster_quad(photo, SIZE, SIZE, cfg=cfg, rng=rng)[1]["side_cm"]
        for _ in range(20)
    ]

    assert all(45.72 <= side <= 101.6 for side in drawn)
    assert len(set(round(side, 4) for side in drawn)) > 1

    fixed = CompositeConfig(
        deterministic=True,
        fni_mode="poster_handheld",
        fni_board_side_cm_range=(45.72, 101.6),
    )
    _, meta = compute_handheld_poster_quad(photo, SIZE, SIZE, side_cm=61.0, cfg=fixed)
    assert meta["side_cm"] == 61.0


def test_poster_pixel_floor_preserves_small_far_footprints() -> None:
    photo = _photo(torso_depth_m=9.0)
    deterministic = CompositeConfig(deterministic=True, fni_mode="poster_handheld")

    _, small = compute_handheld_poster_quad(photo, 640, 640, side_cm=30.48, cfg=deterministic)
    _, large = compute_handheld_poster_quad(photo, 640, 640, side_cm=101.6, cfg=deterministic)

    assert small["side_px_clamped_min"] == 1.0
    assert small["side_px"] == pytest.approx(max(12.0, 0.04 * 640))
    assert large["side_px_clamped_min"] == 0.0
    assert large["side_px"] > small["side_px"]
    assert large["side_px"] < 0.30 * 640


def test_placement_from_meta_counts_clamps_and_lifts() -> None:
    metas = [
        {
            "side_px": 60.0,
            "side_px_clamped_min": 0.0,
            "side_px_clamped_max": 0.0,
            "top_lift_px": 0.0,
        },
        {
            "side_px": 50.0,
            "side_px_clamped_min": 1.0,
            "side_px_clamped_max": 0.0,
            "top_lift_px": 3.0,
        },
        {
            "side_px": 70.0,
            "side_px_clamped_min": 0.0,
            "side_px_clamped_max": 1.0,
            "top_lift_px": 1.0,
        },
    ]

    stats = placement_from_meta(60.96, metas)

    assert stats["side_cm"] == 60.96
    assert stats["side_in"] == pytest.approx(24.0)
    assert stats["clamped_min"] == 1
    assert stats["clamped_max"] == 1
    assert stats["clamped_any"] == 2
    assert stats["lifted"] == 2
    assert stats["side_px_min"] == 50.0
    assert stats["side_px_max"] == 70.0


def test_board_size_metadata_is_none_without_a_range() -> None:
    assert board_size_metadata([_photo()], _train_cfg(None)) == {
        "board_side_cm_range": None,
        "board_side_placement": None,
    }


def test_board_size_metadata_reports_clamp_fractions_per_size(capsys) -> None:
    metadata = board_size_metadata([_photo()], _train_cfg((30.48, 101.6)))

    assert metadata["board_side_cm_range"] == [30.48, 101.6]
    rows = metadata["board_side_placement"]
    assert isinstance(rows, list)
    assert len(rows) == 5
    assert [round(row["side_cm"], 2) for row in rows][0] == 30.48
    assert [round(row["side_cm"], 2) for row in rows][-1] == 101.6
    assert "clamp up" in capsys.readouterr().out


def test_board_side_range_is_validated_on_both_configs() -> None:
    with pytest.raises(ValueError, match="fni_board_side_cm_range"):
        CompositeConfig(fni_board_side_cm_range=(80.0, 30.0))
    with pytest.raises(ValueError, match="board_side_cm_range"):
        PhotorealTrainConfig(name="x", board_side_cm_range=(101.6, 101.6))


def test_parse_board_sizes_accepts_repeats_and_comma_lists() -> None:
    assert parse_board_sizes_cm(None) == ()
    assert parse_board_sizes_cm(["30.48"]) == (30.48,)
    assert parse_board_sizes_cm(["30.48, 45.72", "101.6"]) == (30.48, 45.72, 101.6)
    assert parse_board_sizes_cm(["40,40", " 60 "]) == (40.0, 60.0)
    with pytest.raises(ValueError, match="printable"):
        parse_board_sizes_cm(["4"])


def _block(side_cm: float) -> dict[str, object]:
    arms = {"patch": {"new_board_per_photo": 1.1}, "clean": {}}
    models = {
        model: {
            "arms": arms,
            "guard": {"control_max_new_board_per_photo": 0.3, "pass": False},
            "conf_drop": 0.5,
            "conf_drop_beyond_best_control": 0.2,
        }
        for model in ("yolo11n.pt", "yolov8n.pt", "yolo11s.pt", "yolov8s.pt", "yolo11m.pt")
    }

    return {
        "physical_side_cm": side_cm,
        "board_placement": placement_from_meta(
            side_cm,
            [
                {
                    "side_px": 70.0,
                    "side_px_clamped_min": 0.0,
                    "side_px_clamped_max": 0.0,
                    "top_lift_px": 0.0,
                }
            ],
        ),
        "models": models,
        "headline": {
            "conf_drop": 0.5,
            "conf_drop_beyond_best_control": 0.2,
            "held_out_conf_drop": 0.4,
            "held_out_conf_drop_beyond_best_control": 0.1,
            "guard_pass_all": False,
            "held_out_guard_pass": False,
        },
        "prepared_s": 1.0,
        "model_s": {model: 2.0 for model in models},
        "elapsed_s": 3.0,
    }


def test_summary_row_carries_every_headline_number() -> None:
    row = summary_row(30.48, _block(30.48))

    assert row["side_in"] == pytest.approx(12.0)
    assert row["ensemble_conf_drop"] == 0.5
    assert row["held_out_conf_drop"] == 0.4
    assert row["guard_pass_all"] is False
    assert row["guard_pass_models"] == 0
    assert row["ensemble_new_board_per_photo"] == 1.1
    assert row["ensemble_control_max_new_board_per_photo"] == 0.3


def test_print_size_summary_has_one_row_per_size(capsys) -> None:
    print_size_summary([summary_row(30.48, _block(30.48)), summary_row(101.6, _block(101.6))])

    lines = capsys.readouterr().out.strip().splitlines()
    assert len(lines) == 3
    assert "12in" in lines[1]
    assert "40in" in lines[2]


def test_multi_size_report_keeps_one_block_and_summary_row_per_size(monkeypatch) -> None:
    monkeypatch.setattr(fni_hill_ruler, "print_block", lambda *args: None)
    monkeypatch.setattr(fni_hill_ruler, "print_size_summary", lambda rows: None)
    monkeypatch.setattr(fni_hill_ruler, "score_size", lambda *a, **k: _block(a[3]))
    cfg = CompositeConfig(deterministic=True, fni_mode="poster_handheld")

    report = fni_hill_ruler.score_size_sweep(
        {"patch": "p.png"},
        (30.48, 101.6),
        [],
        torch.zeros((1, 3, 8, 8)),
        cfg,
        coco_dir=Path("."),
        weights_dir=Path("."),
        device="cpu",
        sheet_out=None,
        started=0.0,
    )

    assert list(report["sizes"]) == ["30.48", "101.6"]
    assert report["sizes"]["30.48"]["physical_side_cm"] == 30.48
    assert [row["side_in"] for row in report["summary"]] == [12.0, 40.0]
    assert report["board_side_cm"] == [30.48, 101.6]
    assert report["board_side_in"] == [12.0, 40.0]
    assert report["patch"] == "p.png"


def test_frozen_candidate_records_the_trained_size_range(tmp_path: Path) -> None:
    patch_path, split_path = tmp_path / "patch.png", tmp_path / "splits.json"
    patch_path.write_bytes(b"patch")
    split_path.write_text("{}", encoding="utf-8")
    composite = CompositeConfig(fni_board_side_cm_range=(45.72, 101.6))
    from yolo_patch_forge.photoreal.config import PhotorealBenchConfig

    cfg = PhotorealBenchConfig(composite=composite, fni_physical_side_cm=101.6)
    frozen = freeze_candidate(patch_path, split_path, cfg, {})

    assert frozen.board_side_cm_range == (45.72, 101.6)
    assert FrozenCandidate.model_validate_json(frozen.model_dump_json()).board_side_cm_range == (
        45.72,
        101.6,
    )
