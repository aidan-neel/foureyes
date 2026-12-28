"""Sparse FP32 distribution focal loss decoding and class-aware NMS."""

import numpy as np

BINS = np.arange(16, dtype=np.float32)
SIGNS = np.array([-1, -1, 1, 1], np.float32)
GRIDS = []
for side in (80, 40, 20):
    y, x = np.indices((side, side), dtype=np.float32).reshape(2, -1)
    GRIDS.append(np.stack((x, y, x, y), axis=1) + 0.5)


def decode(heads, conf, iou, out, w, h):
    gate = np.log(conf / (1 - conf)) if 0 < conf < 1 else (-np.inf if conf == 0 else np.inf)
    grids, strides, boxes, classes = [], [], [], []
    for i, grid in enumerate(GRIDS):
        ids = np.flatnonzero(heads[i + 6][0].astype(np.float32) > gate)
        if not len(ids):
            continue
        y, x = divmod(ids, 80 >> i)
        classes.append(heads[i + 3][:, y, x].T)
        boxes.append(heads[i][:, y, x].T)
        grids.append(grid[ids])
        strides.append(np.full((len(ids), 1), 8 << i, np.float32))
    if not grids:
        return out[:0]
    logits = np.concatenate(classes).astype(np.float32)
    d = np.concatenate(boxes).astype(np.float32).reshape(-1, 4, 16)
    d -= d.max(axis=2, keepdims=True)
    # Round exponentials once and accumulate in bin order like R8's scalar decoder.
    np.exp(d, dtype=np.float64, out=d)
    dist = np.cumsum(d * BINS, axis=2)[:, :, -1] / np.cumsum(d, axis=2)[:, :, -1]
    coords = (np.concatenate(grids) + SIGNS * dist) * np.concatenate(strides)
    labels = logits.argmax(axis=1)
    best = logits[np.arange(len(labels)), labels]
    scores = 1 / (1 + np.exp(-best, dtype=np.float64).astype(np.float32))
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
        order = rest[
            (label[rest] != label[j])
            | (inter / np.maximum(areas[j] + areas[rest] - inter, 1e-30) <= iou)
        ]
    result = out[:count]
    ratio = 640 / max(w, h)
    limits = np.array([w, h, w, h])
    result[:, :4] = np.clip(
        (result[:, :4] - (640 - np.rint(limits * ratio)) * 0.5) * (max(w, h) / 640), 0, limits
    )
    return result
