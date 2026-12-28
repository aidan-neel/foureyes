"""Separable Q15 bilinear resize matching the R8 OpenCV 5.1 arm64 path."""

from functools import lru_cache

import numpy as np


@lru_cache(32)
def _axis(src, dst, horizontal):
    i = np.arange(dst, dtype=np.int64)
    lane = 0
    if horizontal:
        i = np.repeat(i, 3)
        # KleidiCV rounds each vector origin and lane offset independently.
        end = 3 * dst // 32 * 32
        if end < 3 * dst:
            end = min(end, 3 * dst - 8)
        lane = np.where(np.arange(3 * dst) < end, i % 16, 0)

    def fixed(k):
        return (k * 32768 * src + dst // 2) // dst

    q = fixed(2 * (i - lane) + 1) + fixed(2 * lane) - 32767
    a = (q >> 16).clip(0, src - 1)
    b = ((q >> 16) + 1).clip(0, src - 1)
    frac = (q & 65534).astype(np.int32)
    if horizontal:
        channel = np.arange(dst * 3) % 3
        return a * 3 + channel, b * 3 + channel, frac
    return a, b, frac[:, None]


def _mix(a, b, frac):
    delta = np.subtract(b, a, dtype=np.int32)
    delta *= frac
    delta += 32768
    delta >>= 16
    delta += a
    return delta.astype(np.uint8)


def resize(arr, nw, nh):
    h, w, _ = arr.shape
    if w == 3 * nw and h == 3 * nh:
        out = np.empty((nh, nw, 3), np.uint8)
        for i in range(3):
            out[:, :, i] = arr[1::3, 1::3, i]
        return out
    if w == 2 * nw and h == 2 * nh:
        x = np.add(arr[:, ::2], arr[:, 1::2], dtype=np.uint16)
        x += 1
        x >>= 1
        return ((x[::2] + x[1::2] + 1) >> 1).astype(np.uint8)
    a, b, frac = _axis(w, nw, True)
    y, z, t = _axis(h, nh, False)
    rows = arr.reshape(h, -1)
    if h > 2 * nh:
        rows = np.take(rows, np.concatenate((y, z)), axis=0)
        y, z = slice(None, nh), slice(nh, None)
    x = np.ascontiguousarray(_mix(rows[:, a], rows[:, b], frac))
    return _mix(x[y], x[z], t).reshape(nh, nw, 3)
