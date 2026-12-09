"""Qualitative figures: image, predicted mask, and yolo11n detections before and after defense."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.patches import Rectangle

from yolo_patch_forge.defense.calibrate import FrozenCalibration
from yolo_patch_forge.defense.mitigate import defend_batch, suppress_inside
from yolo_patch_forge.defense.mitigation_eval import YoloBank
from yolo_patch_forge.defense.mitigation_select import GATE_FPR
from yolo_patch_forge.defense.records import DEFENSE_DIR, Suite, load_sample, read_index
from yolo_patch_forge.defense.scoring import Detector
from yolo_patch_forge.models.yolo_adapter import Detection

FIGURE_SUITES: tuple[Suite, ...] = ("dust2_fni", "dust2_fpi", "test_id", "apricot")
PER_SUITE = 3
FIGURE_MODEL = "yolo11n.pt"
_CONF = 0.25


def _draw(axis: Axes, image: np.ndarray, detections: list[Detection], title: str) -> None:
    axis.imshow(image)
    for det in detections:
        if det.confidence < _CONF:
            continue
        axis.add_patch(
            Rectangle(
                (det.x1, det.y1),
                det.x2 - det.x1,
                det.y2 - det.y1,
                fill=False,
                edgecolor="lime",
                linewidth=1.2,
            )
        )
        axis.text(
            det.x1, det.y1, f"{det.class_name} {det.confidence:.2f}", color="lime", fontsize=6
        )

    axis.set_title(title, fontsize=8)
    axis.axis("off")


def draw_figures(
    frozen: FrozenCalibration, root: Path, cache_dir: Path, weights_dir: Path, device: str
) -> list[Path]:
    """One PNG per suite: the first positives by sample id, with mask and detections."""
    primary = frozen.detectors[frozen.primary_detector]
    detector = Detector(frozen.primary_detector, device, root / next(iter(frozen.checkpoints)))
    yolo = YoloBank((FIGURE_MODEL,), weights_dir, device)
    out_dir = DEFENSE_DIR / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    for suite in FIGURE_SUITES:
        positives = [r for r in read_index(suite, cache_dir) if r.label == 1]
        picks = positives[:: max(1, len(positives) // PER_SUITE)][:PER_SUITE]
        samples = [load_sample(record, cache_dir) for record in picks]
        images = [sample.image for sample in samples]
        defended = defend_batch(
            detector, images, primary.threshold(GATE_FPR), primary.pixel_rule, frozen.mitigation
        )
        before = yolo.detect(FIGURE_MODEL, images)
        after = yolo.detect(FIGURE_MODEL, defended.filled)
        figure, axes = plt.subplots(len(samples), 3, figsize=(9, 3 * len(samples)), squeeze=False)
        for row, sample in enumerate(samples):
            kept = suppress_inside(after[row], defended.masks[row])
            overlay = sample.image.copy()
            overlay[defended.masks[row]] = (
                0.5 * overlay[defended.masks[row]] + [127, 0, 0]
            ).astype(np.uint8)
            flag = "flagged" if defended.flagged[row] else "not flagged"
            _draw(axes[row][0], sample.image, before[row], f"{sample.record.sample_id[:40]}")
            _draw(axes[row][1], overlay, [], f"defense mask ({flag})")
            _draw(axes[row][2], defended.filled[row], kept, "defended + re-detected")

        figure.tight_layout()
        path = out_dir / f"{suite}.png"
        figure.savefig(path, dpi=110)
        plt.close(figure)
        paths.append(path)

    return paths
