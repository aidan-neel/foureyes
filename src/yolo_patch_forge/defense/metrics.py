"""Detection metrics: AUROC, thresholds at a target FPR, pixel IoU, recovery, and AP50."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from pydantic import BaseModel


def auroc(scores: Sequence[float], labels: Sequence[int]) -> float | None:
    """Area under the ROC curve with ties counted half; `None` when one class is missing."""
    values = np.asarray(scores, dtype=np.float64)
    truth = np.asarray(labels, dtype=bool)
    positives, negatives = values[truth], values[~truth]
    if not len(positives) or not len(negatives):
        return None

    ordered = np.sort(negatives)
    below = np.searchsorted(ordered, positives, side="left")
    at_or_below = np.searchsorted(ordered, positives, side="right")
    wins = below + 0.5 * (at_or_below - below)

    return float(wins.sum() / (len(positives) * len(negatives)))


def threshold_at_fpr(negative_scores: Sequence[float], fpr: float) -> float:
    """Smallest threshold `t` with at most `fpr` of negatives scoring `>= t`.

    A score is flagged when it is `>= t`. With `n` negatives, `floor(fpr * n)` of them may be
    flagged, so the threshold sits just above the next-highest negative score.
    """
    if not 0.0 <= fpr < 1.0:
        raise ValueError(f"fpr must be in [0, 1), got {fpr}")

    ordered = np.sort(np.asarray(negative_scores, dtype=np.float64))[::-1]
    if not len(ordered):
        raise ValueError("threshold_at_fpr needs at least one negative score")

    allowed = int(np.floor(fpr * len(ordered)))

    return float(np.nextafter(ordered[allowed], np.inf))


def rate_at_threshold(scores: Sequence[float], threshold: float) -> float | None:
    """Share of scores flagged (`>= threshold`); `None` for an empty list."""
    values = np.asarray(scores, dtype=np.float64)
    if not len(values):
        return None

    return float((values >= threshold).mean())


def mask_iou(predicted: np.ndarray, truth: np.ndarray) -> float:
    """Intersection over union of two bool masks; 1.0 when both are empty."""
    union = np.logical_or(predicted, truth).sum()
    if union == 0:
        return 1.0

    return float(np.logical_and(predicted, truth).sum() / union)


def recovery(clean: float, attacked: float, defended: float) -> float | None:
    """`(defended - attacked) / (clean - attacked)`; `None` when the attack changed nothing."""
    gap = clean - attacked
    if gap <= 0.0:
        return None

    return (defended - attacked) / gap


def removal(clean: float, attacked: float, defended: float) -> float | None:
    """FPI: `(attacked - defended) / (attacked - clean)` of hallucination rates; `None` when the
    attack added no hallucinations."""
    gap = attacked - clean
    if gap <= 0.0:
        return None

    return (attacked - defended) / gap


def box_iou(a: Sequence[float], b: Sequence[float]) -> float:
    """IoU of two `xyxy` boxes."""
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter

    return inter / union if union > 0 else 0.0


class ScoredBox(BaseModel):
    """A detection or ground-truth box with its class (and confidence for detections)."""

    xyxy: tuple[float, float, float, float]
    class_id: int
    confidence: float = 1.0


def _average_precision(recall: np.ndarray, precision: np.ndarray) -> float:
    padded_recall = np.concatenate(([0.0], recall, [1.0]))
    envelope = np.concatenate(([1.0], precision, [0.0]))
    envelope = np.maximum.accumulate(envelope[::-1])[::-1]
    steps = np.nonzero(padded_recall[1:] != padded_recall[:-1])[0]

    return float(((padded_recall[steps + 1] - padded_recall[steps]) * envelope[steps + 1]).sum())


def map50(
    detections: Sequence[Sequence[ScoredBox]],
    truths: Sequence[Sequence[ScoredBox]],
    class_ids: Sequence[int] | None = None,
) -> float | None:
    """Mean over classes of all-point AP at IoU 0.5 (greedy, confidence-ordered matching).

    Only classes with at least one ground-truth box count; `None` when no class has any.
    """
    present = sorted({box.class_id for image in truths for box in image})
    classes = [c for c in present if class_ids is None or c in class_ids]
    precisions: list[float] = []
    for class_id in classes:
        candidates = [
            (box.confidence, image_index, box.xyxy)
            for image_index, image in enumerate(detections)
            for box in image
            if box.class_id == class_id
        ]
        candidates.sort(key=lambda item: -item[0])
        targets = [[b.xyxy for b in image if b.class_id == class_id] for image in truths]
        total = sum(len(t) for t in targets)
        used = [np.zeros(len(t), dtype=bool) for t in targets]
        hits = np.zeros(len(candidates))
        for rank, (_, image_index, xyxy) in enumerate(candidates):
            ious = [box_iou(xyxy, target) for target in targets[image_index]]
            best = int(np.argmax(ious)) if ious else -1
            if best >= 0 and ious[best] >= 0.5 and not used[image_index][best]:
                used[image_index][best] = True
                hits[rank] = 1.0

        true_positives = np.cumsum(hits)
        recall = true_positives / total
        precision = true_positives / np.arange(1, len(candidates) + 1)
        precisions.append(_average_precision(recall, precision) if len(candidates) else 0.0)

    return float(np.mean(precisions)) if precisions else None
