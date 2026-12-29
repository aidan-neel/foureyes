"""Array operations on H×W logits and H×W×3 RGB images."""

from functools import lru_cache
from math import sqrt

import numpy as np


@lru_cache(64)
def _axis(source, target):
    points = (np.arange(target, dtype=np.float32) + 0.5) * np.float32(source / target) - 0.5
    lower = np.floor(points).astype(np.int32)
    return (
        lower.clip(0, source - 1),
        (lower + 1).clip(0, source - 1),
        points - lower.astype(np.float32),
    )


def resize_bilinear(arr, out_h, out_w):
    """Half-pixel bilinear interpolation, with edge replication."""
    result = arr.astype(np.float32, copy=False)
    for axis, size in ((1, out_w), (0, out_h)):
        if result.shape[axis] == size:
            continue
        lower, upper, frac = _axis(result.shape[axis], size)
        left = np.take(result, lower, axis)
        right = np.take(result, upper, axis)
        right -= left
        right *= frac.reshape((-1,) + (1,) * (result.ndim - axis - 1))
        left += right
        result = left
    return result


def _area(arr, height, width):
    """Sum exact pixel overlaps, including fractional end pixels."""
    if arr.dtype == np.uint8 and arr.shape[:2] == (2 * height, 2 * width):
        rows = np.add(arr[::2], arr[1::2], dtype=np.uint16)
        return ((rows[:, ::2] + rows[:, 1::2] + 2) // 4).astype(np.uint8)
    if arr.dtype == np.uint8 and arr.shape[:2] == (3 * height, 3 * width):
        rows = np.add(arr[::3], arr[1::3], dtype=np.uint16)
        rows += arr[2::3]
        return ((rows[:, ::3] + rows[:, 1::3] + rows[:, 2::3] + 4) // 9).astype(np.uint8)
    if arr.dtype == np.uint8 and arr.shape[:2] == (640, 640) and (height, width) == (512, 512):
        # Each group of five source pixels contributes four area-weighted samples.
        data = arr.astype(np.uint16)
        for axis in (0, 1):
            groups = np.ascontiguousarray(data.swapaxes(axis, 0))
            data = np.empty((512, *groups.shape[1:]), np.uint16)
            for lane in range(4):
                data[lane::4] = (4 - lane) * groups[lane::5] + (lane + 1) * groups[lane + 1 :: 5]
            data = data.swapaxes(0, axis)
        return ((data + 12) // 25).astype(np.uint8)
    result = arr.astype(np.float32, copy=False)
    for axis, size in ((1, width), (0, height)):
        length = result.shape[axis]
        if length == size:
            continue
        start = np.arange(size) * length
        shape = list(result.shape)
        shape[axis] = size
        out = np.zeros(shape, np.float32)
        for offset in range((length + size - 1) // size + 1):
            index = start // size + offset
            overlap = np.minimum(start + length, (index + 1) * size) - np.maximum(
                start, index * size
            )
            weights = (overlap.clip(0) / length).astype(np.float32)
            out += np.take(result, index.clip(max=length - 1), axis) * weights.reshape(
                (-1,) + (1,) * (arr.ndim - axis - 1)
            )
        result = out
    return result


def _linear_u8(image, height, width):
    # Match OpenCV's arm64 Q15 vector origins and rounding after each pass.
    rows = image.reshape(len(image), -1)
    for axis, source, target in ((1, image.shape[1], width), (0, len(image), height)):
        index = np.arange(target)
        lane = 0
        if axis:
            index = np.repeat(index, 3)
            end = len(index) // 32 * 32
            if end < len(index):
                end = min(end, len(index) - 8)
            lane = np.where(np.arange(len(index)) < end, index % 16, 0)

        def fixed(value, source=source, target=target):
            return (value * 32768 * source + target // 2) // target

        position = fixed(2 * (index - lane) + 1) + fixed(2 * lane) - 32767
        lower = (position >> 16).clip(0, source - 1)
        upper = ((position >> 16) + 1).clip(0, source - 1)
        frac = (position & 65534).astype(np.int32)
        if axis:
            channel = np.arange(len(index)) % 3
            lower, upper = lower * 3 + channel, upper * 3 + channel
        else:
            frac = frac[:, None]
        first = np.take(rows, lower, axis)
        delta = np.subtract(np.take(rows, upper, axis), first, dtype=np.int32)
        rows = (first + ((delta * frac + 32768) >> 16)).astype(np.uint8)
    return rows.reshape(height, width, 3)


def letterbox_rgb(image, size=640, bgr=False):
    if image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8 or not image.size:
        raise ValueError("Expected a nonempty H×W×3 uint8 image")
    rgb = image[:, :, ::-1] if bgr else image
    height, width = rgb.shape[:2]
    if height == width == size:
        return rgb, (0, 0, size, size)
    scale = size / max(height, width)
    new_h, new_w = max(1, round(height * scale)), max(1, round(width * scale))
    top, left = (size - new_h) // 2, (size - new_w) // 2
    if scale > 1:
        rgb = _linear_u8(rgb, new_h, new_w)
    elif scale < 1:
        rgb = np.rint(_area(rgb, new_h, new_w))
    canvas = np.full((size, size, 3), 114, np.uint8)
    canvas[top : top + new_h, left : left + new_w] = rgb
    return canvas, (left, top, new_w, new_h)


def pool12_score(logits):
    width = min(12, *logits.shape)
    integral = np.pad(logits.astype(np.float64), ((1, 0), (1, 0)))
    integral.cumsum(1, out=integral)
    integral.cumsum(0, out=integral)
    rows = integral[width:] - integral[:-width]
    return float((rows[:, width:] - rows[:, :-width]).max() / (width * width))


def sigmoid(logits):
    return 1 / (1 + np.exp(-np.clip(logits, -80, 80)))


def logit(prob):
    clipped = np.clip(prob, 1e-6, 1 - 1e-6)
    return np.log(clipped / (1 - clipped))


def fuse_logits(logits0, logits1, weights, mode):
    primary, secondary = weights
    if mode == "logit":
        return primary * logits0 + secondary * logits1
    first, second = sigmoid(logits0), sigmoid(logits1)
    if mode == "prob":
        return logit(primary * first + secondary * second)
    if mode != "soft_or":
        raise ValueError(f"Unknown fusion {mode}")
    miss0, miss1 = (1 - np.clip(prob, 1e-6, 1 - 1e-6) for prob in (first, second))
    return logit(1 - miss0 ** (2 * primary) * miss1 ** (2 * secondary))


def apply_cascade_fade(logits0, fused, score0, hi, fade_width):
    if not fade_width or hi is None or score0 <= hi - fade_width:
        return fused
    fraction = max(0, (hi - score0) / fade_width)
    return logits0 + fraction**2 * (3 - 2 * fraction) * (fused - logits0)


def extract_boxes(mask, prob_map):
    """Union touching horizontal runs on adjacent rows (8-connectivity)."""
    rows, edges = np.nonzero(np.diff(mask, axis=1, prepend=False, append=False))
    runs = list(zip(rows[::2].tolist(), edges[::2].tolist(), edges[1::2].tolist(), strict=True))
    parents = list(range(len(runs)))

    def root(index):
        while parents[index] != index:
            parents[index] = parents[parents[index]]
            index = parents[index]
        return index

    previous = 0
    for index, (row, left, right) in enumerate(runs):
        while runs[previous][0] < row - 1 or (
            runs[previous][0] == row - 1 and runs[previous][2] < left
        ):
            previous += 1
        other = previous
        while runs[other][0] == row - 1 and runs[other][1] <= right:
            parents[root(index)] = root(other)
            other += 1
    groups = {}
    for index, (row, left, right) in enumerate(runs):
        values = prob_map[row, left:right]
        box = groups.setdefault(root(index), [left, row, right, row + 1, 0.0, 0.0, 0])
        box[0], box[2], box[3] = min(box[0], left), max(box[2], right), row + 1
        box[4] = max(box[4], float(values.max()))
        box[5] += float(values.sum(dtype=np.float64))
        box[6] += right - left
    boxes = np.array(list(groups.values()), np.float32).reshape(-1, 7)
    boxes[:, 5] /= boxes[:, 6]
    return boxes


def roi_proposals(logits_640, trigger_prob=0.06, max_rois=2, crop_size=160):
    height, width = logits_640.shape
    pooled = sigmoid(logits_640).reshape(height // 4, 4, width // 4, 4).mean((1, 3))
    boxes = extract_boxes(pooled > trigger_prob, pooled)
    windows = []
    for box in boxes[np.argsort(-boxes[:, 4])]:
        left, top, right, bottom = (int(value) * 4 for value in box[:4])
        span = max(right - left, bottom - top)
        size = min(height, width, max(crop_size, span + span // 4))
        top = min(height - size, max(0, (top + bottom - size) // 2))
        left = min(width - size, max(0, (left + right - size) // 2))
        if any(
            left < x + side and x < left + size and top < y + side and y < top + size
            for y, x, side in windows
        ):
            continue
        windows.append((top, left, size))
        if len(windows) == max_rois:
            break
    return windows


@lru_cache(16)
def flat_top_window(size):
    position = np.linspace(0, 1, size, dtype=np.float32)
    ramp = np.minimum(1, np.minimum(position, 1 - position) / 0.15)
    axis = np.sin(0.5 * np.pi * ramp) ** 2
    return np.outer(axis, axis)


def blend_roi(logits, refined, window, blend_alpha):
    top, left, size = window
    region = logits[top : top + size, left : left + size]
    region += (resize_bilinear(refined, size, size) - region) * (
        flat_top_window(size) * blend_alpha
    )


def dilate_ellipse(mask, radius):
    if radius <= 0 or not mask.any():
        return mask.copy()
    padded = np.pad(mask, radius)
    prefix = np.pad(padded, ((0, 0), (1, 0))).cumsum(1, dtype=np.int32)
    result = np.zeros_like(mask)
    for offset in range(-radius, radius + 1):
        reach = round(sqrt(radius**2 - offset**2))
        rows = prefix[radius + offset : radius + offset + len(mask)]
        start, end = radius - reach, radius + reach + 1
        result |= rows[:, end : end + mask.shape[1]] != rows[:, start : start + mask.shape[1]]
    return result


def _pull_push(color, weight):
    height, width = weight.shape
    if min(height, width) <= 2:
        restored = color.sum((0, 1)) / max(weight.sum(), 1e-6)
    else:
        small = ((height + 1) // 2, (width + 1) // 2)
        mass = 4 * _area(weight, *small)
        norm = np.maximum(1, mass)
        reduced = 4 * _area(color, *small) / norm[..., None]
        restored = resize_bilinear(_pull_push(reduced, mass / norm), height, width)
    return color + (1 - weight[..., None]) * restored


def _filter(image, kernel, border):
    result = image
    for axis in (0, 1):
        padding = [(0, 0)] * image.ndim
        padding[axis] = (len(kernel) // 2,) * 2
        padded = np.pad(result, padding, mode=border)
        windows = np.lib.stride_tricks.sliding_window_view(padded, len(kernel), axis)
        result = windows @ kernel
    return result


def _bleed_field(rgb, hole, valid, area):
    height, width = hole.shape
    known = valid & ~_filter(hole, np.ones(7, bool), "edge")
    if known.sum() < 64:
        known = valid
    if known.sum() < 64 or area > 0.85:
        return 114, 1.5
    scale = min(1, 64 / max(hole.shape))
    small = tuple(max(3, round(side * scale)) for side in hole.shape)
    weight = np.rint(_area(known.astype(np.float32) * 255, *small)) / 255
    usable = (weight >= 0.25).astype(np.float32)
    if not usable.any():
        return 114, 1.5
    color = (
        _area(rgb.astype(np.float32) * known[..., None], *small)
        * (usable / np.maximum(weight, 0.25))[..., None]
    )
    gaussian = np.exp(-0.5 * (np.arange(-6, 7, dtype=np.float32) / 1.5) ** 2)
    field = _filter(_pull_push(color, usable), gaussian / gaussian.sum(), "edge")
    blend = 0.5 * min(1, max(0, (area - 0.4) / 0.2))
    if blend:
        field += blend * (np.median(color[usable > 0], axis=0) - field)
    gray = (rgb @ np.array([9798, 19235, 3735], np.int32) + 16384) >> 15
    detail = np.abs(gray - (_filter(gray, np.ones(5, np.int32), "reflect") + 12) // 25)
    histogram = np.bincount(detail[known], minlength=32)[:32].cumsum()
    deviation = np.searchsorted(histogram, histogram[-1] * 0.5)
    return resize_bilinear(field, height, width), np.clip(1.4826 * deviation, 1.5, 4.0)


def _bounds(mask, pad):
    bounds = []
    for axis, length in enumerate(mask.shape):
        indices = np.flatnonzero(mask.any(1 - axis))
        if not len(indices):
            return np.s_[:0, :0]
        bounds.append(slice(max(0, indices[0] - pad), min(length, indices[-1] + pad + 1)))
    return tuple(bounds)


def mitigate(rgb, mask, mode="gray", dilation_margin=12):
    """Fill an already dilated mask. Margin controls feathering, never a second dilation."""
    if mode not in ("gray", "bleed", "svd80") or mask.shape != rgb.shape[:2]:
        raise ValueError("Expected a matching mask and gray, bleed or svd80")
    output = rgb.copy()
    mask = mask.astype(bool, copy=False)
    if not mask.any() or mode == "gray":
        output[mask] = 114
        return output
    region = _bounds(mask, 24 if mode == "bleed" else 0)
    crop, hole = rgb[region], mask[region]
    if mode == "svd80":
        channels = crop.transpose(2, 0, 1).astype(np.float32)
        left, values, right = np.linalg.svd(channels, full_matrices=False)
        rank = max(1, round(min(hole.shape) * 0.2))
        reduced = (left[:, :, :rank] * values[:, None, :rank]) @ right[:, :rank]
        replacement = reduced.transpose(1, 2, 0)
    else:
        scene = ~mask & ((rgb < 113) | (rgb > 115)).any(2)
        active = _bounds(scene, 0)
        valid = np.zeros_like(mask)
        valid[active] = ~mask[active]
        field, grain = _bleed_field(crop, hole, valid[region], mask.mean())
        noise = np.random.default_rng(42).standard_normal(mask.shape, dtype=np.float32)
        replacement = np.rint(field + grain * noise[region][..., None]).clip(0, 255)
        if dilation_margin >= 4 and mask.mean() <= 0.85 and not np.isscalar(field):
            alpha = hole.astype(np.float32) * 0.04
            for radius, step in enumerate((0.22, 0.48, 0.22, 0.04), 1):
                alpha += step * (~dilate_ellipse(~hole, radius))
            replacement = (crop + alpha[..., None] * (replacement - crop)) / 1.00001
    output[region][hole] = np.rint(replacement[hole]).clip(0, 255).astype(np.uint8)
    return output
