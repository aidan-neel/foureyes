"""Offline v3 segmentation, validation and training checks."""

from typing import Literal

import torch

from yolo_patch_forge.defense.v3_metrics import V3SampleResult, v3_val_report
from yolo_patch_forge.defense.v3_schema import V3SampleRecord


def _record(key: str, label: Literal[0, 1], **fields: object) -> V3SampleRecord:
    return V3SampleRecord.model_validate(
        {
            "sample_id": key,
            "suite": "val",
            "domain": "synth_2d",
            "label": label,
            "kind": "patch" if label else "benign",
            "image_path": "x.png",
            "mask_path": "m.png",
            "background_id": "b",
            **fields,
        }
    )


def _result(key: str, score: float, iou: float | None = None, pixels: int = 0) -> V3SampleResult:
    return V3SampleResult(
        sample_id=key, score=score, iou=iou, pred_pixels=pixels, fp_pixels_outside_gt=pixels
    )


def test_threshold_excludes_tied_negatives_on_float32_detector_outputs() -> None:
    records = [_record("p", 1), _record("a", 0), _record("b", 0)]
    results = [_result("p", 2, 1), _result("a", 1), _result("b", 1)]
    report = v3_val_report(records, results)
    decisions = torch.ones(2, dtype=torch.float32) >= report.thr_at_1

    assert decisions.float().mean().item() == report.pooled.fpr_at_1 == 0
