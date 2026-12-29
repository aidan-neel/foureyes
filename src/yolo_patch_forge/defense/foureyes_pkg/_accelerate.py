"""Reusable NumPy kernels with optional macOS Accelerate implementations."""

import ctypes as ct
import os
import sys
from functools import lru_cache
from math import prod

import numpy as np

LEVEL = int(os.getenv("FOUREYES_HOST_OPT_LEVEL", "5"))
if not 0 <= LEVEL <= 5:
    raise ValueError("FOUREYES_HOST_OPT_LEVEL must be 0 through 5")


def buffer(scratch, key, shape, dtype=np.float32):
    """Keep one growing allocation per role, even with variable-size RoIs."""
    if scratch is None:
        return np.empty(shape, dtype)
    count = prod(shape)
    array = scratch.get(key)
    if array is None or array.size < count or array.dtype != dtype:
        scratch[key] = array = np.empty(count, dtype)
    return array[:count].reshape(shape)


class _Image(ct.Structure):
    _fields_ = [
        ("data", ct.c_void_p),
        ("height", ct.c_ulong),
        ("width", ct.c_ulong),
        ("rowBytes", ct.c_size_t),
    ]


def _load():
    if sys.platform != "darwin" or LEVEL < 5 or os.getenv("FOUREYES_OPT_ACCEL") == "0":
        return None
    ptr, stride, length = ct.c_void_p, ct.c_long, ct.c_ulong
    image = ct.POINTER(_Image)
    signatures = {
        "vImageConvert_RGB888toPlanar8": [image, image, image, image, ct.c_uint32],
        "vDSP_vfltu8": [ptr, stride, ptr, stride, length],
        "vDSP_vswsumD": [ptr, stride, ptr, stride, length, length],
        "vDSP_mtransD": [ptr, stride, ptr, stride, length, length],
        "vDSP_vsmul": [ptr, stride, ptr, ptr, stride, length],
        "vDSP_vclip": [ptr, stride, ptr, ptr, ptr, stride, length],
        "vvexpf": [ptr, ptr, ct.POINTER(ct.c_int)],
        "vvlogf": [ptr, ptr, ct.POINTER(ct.c_int)],
    }
    for name in ("vDSP_vsub", "vDSP_vmul", "vDSP_vadd"):
        signatures[name] = [ptr, stride, ptr, stride, ptr, stride, length]
    try:
        lib = ct.CDLL("/System/Library/Frameworks/Accelerate.framework/Accelerate")
        for name, args in signatures.items():
            fn = getattr(lib, name)
            fn.argtypes = args
            fn.restype = ct.c_long if name.startswith("vImage") else None
        return lib
    except (AttributeError, OSError):
        return None


_lib = _load()
AVAILABLE = _lib is not None


def reduce_rgb(arr, height, width, k):
    rows = np.add(arr[::k], arr[1::k], dtype=np.uint16)
    if k == 3:
        rows += arr[2::3]
    total = np.empty((height, width, 3), np.uint16)
    for c in range(3):
        plane = total[:, :, c]
        np.add(rows[:, ::k, c], rows[:, 1::k, c], out=plane)
        if k == 3:
            plane += rows[:, 2::3, c]
    total += k * k // 2
    total //= k * k
    return total.astype(np.uint8)


def planes(image, scratch):
    if (
        AVAILABLE
        and image.dtype == np.uint8
        and image.shape[2:] == (3,)
        and image.strides[1:] == (3, 1)
    ):
        h, w, _ = image.shape
        if image.strides[0] >= 3 * w:
            out = buffer(scratch, "planes", (3, h, w), np.uint8)
            src = _Image(image.ctypes.data, h, w, image.strides[0])
            dest = [_Image(channel.ctypes.data, h, w, w) for channel in out]
            if not _lib.vImageConvert_RGB888toPlanar8(src, *dest, 0):
                return out
    return np.moveaxis(image, 2, 0)


def copy_raw_chw(canvas, dst, scratch):
    """Copy unscaled RGB bytes into a possibly row-padded model input."""
    src = planes(canvas, scratch)
    if not (AVAILABLE and src.dtype == np.uint8 and src.flags.c_contiguous):
        dst[:] = src
        return
    direct = dst.dtype == np.float32 and dst.flags.c_contiguous and dst.flags.aligned
    out = dst if direct else buffer(scratch, "raw_rgb", src.shape)
    _lib.vDSP_vfltu8(src.ctypes.data, 1, out.ctypes.data, 1, src.size)
    if not direct:
        dst[:] = out


def _pool_native(logits, scratch):
    # One long sliding sum per pass. Windows crossing a row boundary fall
    # in the last eleven columns, which are excluded from the final max.
    a = buffer(scratch, "pool_a", (640, 640), np.float64)
    b = buffer(scratch, "pool_b", (640, 640), np.float64)
    a[:] = logits
    b[-1, -11:] = 0
    _lib.vDSP_vswsumD(a.ctypes.data, 1, b.ctypes.data, 1, a.size - 11, 12)
    _lib.vDSP_mtransD(b.ctypes.data, 1, a.ctypes.data, 1, 640, 640)
    _lib.vDSP_vswsumD(a.ctypes.data, 1, b.ctypes.data, 1, 629 * 640 - 11, 12)
    return float(b[:629, :629].max() / 144)


def pool12(logits, scratch):
    if AVAILABLE and logits.shape == (640, 640):
        return _pool_native(logits, scratch)
    a, b, c = (
        buffer(scratch, key, logits.shape, np.float64) for key in ("pool_a", "pool_b", "pool_c")
    )
    for _ in range(2):
        n = logits.shape[0]
        triples = a[: n - 2, : logits.shape[1]]
        sixes = b[: n - 5, : logits.shape[1]]
        sums = c[: n - 11, : logits.shape[1]]
        np.add(logits[:-2], logits[1:-1], dtype=np.float64, out=triples)
        triples += logits[2:]
        np.add(triples[:-3], triples[3:], out=sixes)
        np.add(sixes[:-6], sixes[6:], out=sums)
        logits = sums.T
        a, b, c = a.T, b.T, c.T
    return float(logits.max() / 144)


def _native(*arrays):
    return AVAILABLE and all(
        x.shape in ((640, 640), (360, 640))
        and x.dtype == np.float32
        and x.flags.c_contiguous
        and x.flags.aligned
        for x in arrays
    )


def _clip(src, dst, lo, hi):
    _lib.vDSP_vclip(
        src.ctypes.data,
        1,
        ct.byref(ct.c_float(lo)),
        ct.byref(ct.c_float(hi)),
        dst.ctypes.data,
        1,
        dst.size,
    )


def _scale(x, value):
    _lib.vDSP_vsmul(x.ctypes.data, 1, ct.byref(ct.c_float(value)), x.ctypes.data, 1, x.size)


def sigmoid(logits, out):
    if out.flags.writeable and logits.shape == out.shape and _native(logits, out):
        _clip(logits, out, -80, 80)
        _scale(out, -1)
        _lib.vvexpf(out.ctypes.data, out.ctypes.data, ct.byref(ct.c_int(out.size)))
    else:
        np.clip(logits, -80, 80, out=out)
        np.negative(out, out=out)
        np.exp(out, out=out)
    out += 1
    np.reciprocal(out, out=out)
    return out


def fuse(first, second, weights, mode, scratch):
    out = buffer(scratch, "fused", first.shape)
    tmp = buffer(scratch, "prob", first.shape)
    if mode == "logit":
        np.multiply(first, weights[0], out=out)
        np.multiply(second, weights[1], out=tmp)
        out += tmp
        return out
    sigmoid(first, out)
    sigmoid(second, tmp)
    if first.shape == second.shape and _native(first, second, out, tmp):
        _scale(out, weights[0])
        _scale(tmp, weights[1])
        _lib.vDSP_vadd(out.ctypes.data, 1, tmp.ctypes.data, 1, out.ctypes.data, 1, out.size)
        # Logit magnifies a one-ulp difference in exp near saturation.
        tail = out > 0.95
        if tail.any():
            x, y = first[tail], second[tail]
            out[tail] = weights[0] * sigmoid(x, x) + weights[1] * sigmoid(y, y)
        _clip(out, out, 1e-6, 1 - 1e-6)
        np.subtract(1, out, out=tmp)
        out /= tmp
        _lib.vvlogf(out.ctypes.data, out.ctypes.data, ct.byref(ct.c_int(out.size)))
    else:
        out *= weights[0]
        tmp *= weights[1]
        out += tmp
        np.clip(out, 1e-6, 1 - 1e-6, out=out)
        np.subtract(1, out, out=tmp)
        out /= tmp
        np.log(out, out=out)
    return out


@lru_cache(32)
def _bilinear_mat(src, dst, scale=1.0, row_start=0, row_end=None, src_offset=0, src_len=None):
    pts = (np.arange(dst, dtype=np.float32) + 0.5) * np.float32(src / dst) - 0.5
    lo = np.floor(pts).astype(np.int32)
    i0, i1 = lo.clip(0, src - 1), (lo + 1).clip(0, src - 1)
    frac = pts - lo.astype(np.float32)
    end = dst if row_end is None else row_end
    i0, i1, frac = (
        i0[row_start:end] - src_offset,
        i1[row_start:end] - src_offset,
        frac[row_start:end],
    )
    cols = src if src_len is None else src_len
    mat = np.zeros((end - row_start, cols), np.float32)
    rows = np.arange(end - row_start)
    np.add.at(mat, (rows, i0), (1.0 - frac) * np.float32(scale))
    np.add.at(mat, (rows, i1), frac * np.float32(scale))
    return np.ascontiguousarray(mat)


@lru_cache(32)
def _bilinear_mat_t(src, dst):
    return np.ascontiguousarray(_bilinear_mat(src, dst).T)


_COMPOSED_CACHE = {}


def _composed_mat(src, mid, dst, taps):
    key = (src, mid, dst)
    cached = _COMPOSED_CACHE.get(key)
    if cached is not None:
        return cached
    mat = np.zeros((dst, src), np.float32)
    rows = np.arange(dst)
    for idx, w in taps:
        np.add.at(mat, (rows, idx), w)
    cached = (np.ascontiguousarray(mat), np.ascontiguousarray(mat.T))
    _COMPOSED_CACHE[key] = cached
    return cached


@lru_cache(1)
def _pool12_transform():
    from ._ops import _composed_axis

    matrix, _ = _composed_mat(144, 576, 640, _composed_axis(144, 576, 640))
    windows = np.lib.stride_tricks.sliding_window_view(matrix, 12, axis=0)
    transform = windows.sum(axis=-1, dtype=np.float64).astype(np.float32)
    return transform, np.ascontiguousarray(transform.T)


def pool12_composed_amx(grid, scratch):
    """Sum all 12×12 windows directly from the unrefined stride-four grid."""
    transform, transpose = _pool12_transform()
    tmp = buffer(scratch, "pool_rows", (629, 144))
    sums = buffer(scratch, "pool_sums", (629, 629))
    np.matmul(transform, np.asarray(grid, np.float32), out=tmp)
    np.matmul(tmp, transpose, out=sums)
    return float(sums.max()) / 144.0


def feed_amx(canvas, target_size, dst_chw, active_rect, scratch):
    """AMX-accelerated exact bilinear resize + /255 feed via Accelerate BLAS."""
    if not AVAILABLE:
        return False
    h, w = canvas.shape[:2]
    scale = 1.0 / 255.0
    if (h, w, target_size) == (640, 640, 576) and active_rect == (0, 140, 640, 360):
        dst_chw[:, :126] = dst_chw[:, 450:] = np.float32(114) * np.float32(scale)
        dst_chw = dst_chw[:, 126:450]
        canvas = canvas[140:500]
        my = _bilinear_mat(640, 576, scale, 126, 450, 140, 360)
    else:
        my = _bilinear_mat(h, target_size, scale)
    mxt = _bilinear_mat_t(w, target_size)
    src_f = buffer(scratch, "amx_src", (3, len(canvas), w))
    copy_raw_chw(canvas, src_f, scratch)
    tmp = buffer(scratch, "amx_tmp", (len(canvas), target_size))
    res = None if dst_chw.dtype == np.float32 else buffer(scratch, "amx_res", dst_chw.shape[1:])
    for c in range(3):
        np.matmul(src_f[c], mxt, out=tmp)
        if res is None:
            np.matmul(my, tmp, out=dst_chw[c])
        else:
            np.matmul(my, tmp, out=res)
            dst_chw[c] = res
    return True


def upsample_amx(grid, mid, dst, taps, scratch, key):
    if not AVAILABLE:
        return None
    n = len(grid)
    c_mat, ct_mat = _composed_mat(n, mid, dst, taps)
    tmp = buffer(scratch, "horizontal", (n, dst))
    out = buffer(scratch, key, (dst, dst))
    src = np.ascontiguousarray(grid, np.float32)
    np.matmul(src, ct_mat, out=tmp)
    np.matmul(c_mat, tmp, out=out)
    return out


def restore_amx(prob, height, width, scratch):
    if not AVAILABLE or prob.shape != (360, 640) or (height, width) != (1080, 1920):
        return None
    my = _bilinear_mat(360, 1080)
    mxt = _bilinear_mat_t(640, 1920)
    tmp = buffer(scratch, "expanded", (360, 1920))
    out = np.empty((height, width), np.float32)
    np.matmul(np.ascontiguousarray(prob, np.float32), mxt, out=tmp)
    np.matmul(my, tmp, out=out)
    return out


def expand_and_extract_boxes_3x(mask_360, prob_1080):
    """Tripling pixels preserves 8-connectivity and the first-seen order of components."""
    from ._ops import _bounds

    mask = np.zeros(prob_1080.shape, bool)
    region = _bounds(mask_360, 0)
    active = mask_360[region]
    if not active.size:
        return mask, np.empty((0, 7), np.float32)
    rows, edges = np.nonzero(np.diff(active, axis=1, prepend=False, append=False))
    rows += region[0].start
    edges += region[1].start
    runs = list(zip(rows[::2].tolist(), edges[::2].tolist(), edges[1::2].tolist(), strict=True))
    parents = list(range(len(runs)))

    def root(i):
        while parents[i] != i:
            parents[i] = parents[parents[i]]
            i = parents[i]
        return i

    previous = 0
    for i, (row, left, right) in enumerate(runs):
        while runs[previous][0] < row - 1 or (
            runs[previous][0] == row - 1 and runs[previous][2] < left
        ):
            previous += 1
        j = previous
        while runs[j][0] == row - 1 and runs[j][1] <= right:
            parents[root(i)] = root(j)
            j += 1

    groups = {}
    i = 0
    while i < len(runs):
        row = runs[i][0]
        y = 3 * row
        totals = []
        while i < len(runs) and runs[i][0] == row:
            _, left, right = runs[i]
            x0, x1 = 3 * left, 3 * right
            mask[y : y + 3, x0:x1] = True
            values = prob_1080[y : y + 3, x0:x1]
            box = groups.setdefault(root(i), [x0, y, x1, y + 3, 0.0, 0.0, 0])
            box[0], box[2], box[3] = min(box[0], x0), max(box[2], x1), y + 3
            box[4] = max(box[4], float(values.max()))
            box[6] += 9 * (right - left)
            totals.append((box, values.sum(axis=1, dtype=np.float64).tolist()))
            i += 1
        # Preserve extract_boxes' exact FP64 addition order, even for runs joined later.
        for lane in range(3):
            for box, sums in totals:
                box[5] += sums[lane]
    boxes = np.array(list(groups.values()), np.float32)
    boxes[:, 5] /= boxes[:, 6]
    return mask, boxes
