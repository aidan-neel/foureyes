"""Sparse FP32 box decoding, class-aware NMS and NMS-free top-k."""

from functools import lru_cache

import numpy as np

SIGNS = np.array([-1, -1, 1, 1], np.float32)


@lru_cache(16)
def _grids(imgsz, strides):
    grids = []
    for stride in strides:
        side = imgsz // stride
        y, x = np.indices((side, side), dtype=np.float32).reshape(2, -1)
        grids.append(np.stack((x, y, x, y), axis=1) + 0.5)
    return grids


@lru_cache(16)
def _bins(reg_max):
    return np.arange(reg_max, dtype=np.float32)


def _distances(d, reg_max):
    if reg_max == 1:
        return d
    d = d.reshape(-1, 4, reg_max)
    d -= d.max(axis=2, keepdims=True)
    # Round exponentials once and accumulate in bin order like R8's scalar decoder.
    np.exp(d, dtype=np.float64, out=d)
    return np.cumsum(d * _bins(reg_max), axis=2)[:, :, -1] / np.cumsum(d, axis=2)[:, :, -1]


def _sigmoid(logits):
    with np.errstate(over="ignore"):
        return 1 / (1 + np.exp(-logits, dtype=np.float64).astype(np.float32))


def _topk(coords, logits, gate, conf, limit, agnostic, out):
    if agnostic:
        labels = logits.argmax(axis=1)
        local = np.arange(len(labels))
    else:
        local, labels = np.nonzero(logits > gate)
    scores = _sigmoid(logits[local, labels])
    order = np.argsort(-scores, kind="stable")[:limit]
    order = order[scores[order] > conf]
    rows = out[: len(order)]
    rows[:, :4] = coords[local[order]]
    rows[:, 4] = scores[order]
    rows[:, 5] = labels[order]
    return rows


def _nms(coords, logits, conf, iou, agnostic, out):
    labels = logits.argmax(axis=1)
    scores = _sigmoid(logits[np.arange(len(labels)), labels])
    rows = np.column_stack((coords, scores, labels.astype(np.float32)))
    order = np.argsort(-rows[:, 4], kind="stable")
    order = order[rows[order, 4] > conf]
    x, y, r, b, _, label = rows.T
    areas = (r - x) * (b - y)
    count = 0
    while order.size and count < len(out):
        j = order[0]
        out[count] = rows[j]
        count += 1
        rest = order[1:]
        dx = np.minimum(r[j], r[rest]) - np.maximum(x[j], x[rest])
        dy = np.minimum(b[j], b[rest]) - np.maximum(y[j], y[rest])
        inter = np.maximum(dx, 0) * np.maximum(dy, 0)
        keep = inter / np.maximum(areas[j] + areas[rest] - inter, 1e-30) <= iou
        if not agnostic:
            keep |= label[rest] != label[j]
        order = rest[keep]
    return out[:count]


def decode(
    heads,
    conf,
    iou,
    out,
    w,
    h,
    *,
    imgsz=640,
    strides=(8, 16, 32),
    reg_max=16,
    end2end=False,
    agnostic_nms=False,
):
    gate = np.log(conf / (1 - conf)) if 0 < conf < 1 else (-np.inf if conf == 0 else np.inf)
    nl = len(strides)
    grids = _grids(imgsz, strides)
    maxima = np.concatenate([m[0].ravel() for m in heads[2 * nl :]]).astype(np.float32)
    ids = np.flatnonzero(maxima > gate)
    if not len(ids):
        return out[:0]
    limit = min(len(out), len(maxima))
    if end2end:
        # Rank the anchors first, then rank all classes of the surviving anchors.
        ids = ids[np.argsort(-_sigmoid(maxima[ids]), kind="stable")[:limit]]
    logits = np.empty((len(ids), heads[nl].shape[0]), np.float32)
    boxes = np.empty((len(ids), 4 * reg_max), np.float32)
    origins = np.empty((len(ids), 4), np.float32)
    scales = np.empty((len(ids), 1), np.float32)
    start = 0
    for i, grid in enumerate(grids):
        end = start + len(grid)
        rows = np.flatnonzero((ids >= start) & (ids < end))
        if len(rows):
            local = ids[rows] - start
            y, x = divmod(local, imgsz // strides[i])
            logits[rows] = heads[i + nl][:, y, x].T
            boxes[rows] = heads[i][:, y, x].T
            origins[rows] = grid[local]
            scales[rows] = strides[i]
        start = end
    coords = (origins + SIGNS * _distances(boxes, reg_max)) * scales
    if end2end:
        result = _topk(coords, logits, gate, conf, limit, agnostic_nms, out)
    else:
        result = _nms(coords, logits, conf, iou, agnostic_nms, out)
    ratio = imgsz / max(w, h)
    limits = np.array([w, h, w, h])
    result[:, :4] = np.clip(
        (result[:, :4] - (imgsz - np.rint(limits * ratio)) * 0.5) * (max(w, h) / imgsz), 0, limits
    )
    return result
