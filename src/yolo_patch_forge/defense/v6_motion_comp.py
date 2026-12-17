"""Physics-exact motion compositor for Defense v6 video robustness."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any

import cv2
import numpy as np

from yolo_patch_forge.defense import v5_webcam_comp as v5c
from yolo_patch_forge.defense.v3_letterbox import MODEL_INPUT, PAD_GRAY

V6_MOTION_CELLS = ("obj_motion_mild", "obj_motion_fast", "rot_motion")
V6_MOTION_CELLS += ("rolling_shutter", "webcam_motion_combo")
PAD = 72
_GAMMA = 2.2


@dataclass(frozen=True)
class MotionSceneSpec:
    cell: str
    viewport: tuple[int, int]
    bg_crop: tuple[int, int, int, int]
    board_pts: tuple[tuple[float, float], ...]
    patch_pts: tuple[tuple[float, float], ...]
    hand_spec: tuple[tuple[float, ...], ...]
    exposure: float
    shadow_angle: float
    motion_params: Mapping[str, Any]
    optics_params: Mapping[str, Any]
    jpeg_q: int | None
    irregular_crop: bool = False
    silhouette_pts: tuple[tuple[float, float], ...] = ()


def _freeze(value: Any) -> Any:
    if isinstance(value, Mapping):
        return MappingProxyType({str(k): _freeze(v) for k, v in value.items()})
    if isinstance(value, (list, tuple)):
        return tuple(_freeze(v) for v in value)
    return value


def subpixel_motion_kernel(length: float, angle: float) -> np.ndarray:
    """Normalized odd-sized linear PSF built from bilinearly splatted subpixel samples."""
    length = max(float(length), 1.0)
    size = int(math.ceil(length)) + 3
    size += int(size % 2 == 0)
    count = max(5, int(math.ceil(length * 2.0)))
    kernel = np.zeros((size, size), dtype=np.float32)
    center, ca, sa = (size - 1) / 2.0, math.cos(angle), math.sin(angle)
    offsets = ((0, 0), (1, 0), (0, 1), (1, 1))
    for t in np.linspace(-0.5 * length, 0.5 * length, count):
        x, y = center + float(t) * ca, center + float(t) * sa
        x0, y0 = int(math.floor(x)), int(math.floor(y))
        fx, fy = x - x0, y - y0
        weights = ((1 - fx) * (1 - fy), fx * (1 - fy), (1 - fx) * fy, fx * fy)
        for (dx, dy), weight in zip(offsets, weights, strict=True):
            if 0 <= x0 + dx < size and 0 <= y0 + dy < size:
                kernel[y0 + dy, x0 + dx] += weight / count
    total = float(kernel.sum())
    if total > 0.0:
        kernel /= total
    else:
        kernel[size // 2, size // 2] = 1.0
    return kernel


def _sample_board(rng: np.random.Generator, aw: int, ah: int) -> tuple[np.ndarray, np.ndarray]:
    width = float(rng.uniform(125.0, 310.0))
    height = width * float(rng.uniform(0.65, 1.12))
    rot = float(rng.uniform(-38.0, 38.0))
    jitter = float(rng.uniform(0.03, 0.12))
    tx, ty = float(rng.uniform(-0.16, 0.16)), float(rng.uniform(-0.14, 0.14))
    if rng.uniform() < 0.45:
        edge = str(rng.choice(("bottom", "left", "right")))
        if edge == "bottom":
            cx = float(rng.uniform(aw * 0.20, aw * 0.80))
            cy = ah - float(rng.uniform(0.05, 0.32)) * height
        else:
            side = float(rng.uniform(0.05, 0.32)) * width
            cx = side if edge == "left" else aw - side
            cy = float(rng.uniform(ah * 0.24, ah * 0.82))
    else:
        mx, my = min(aw * 0.35, max(24.0, width * 0.40)), min(ah * 0.36, max(24.0, height * 0.40))
        cx = float(rng.uniform(mx, max(mx + 1.0, aw - mx)))
        cy = float(rng.uniform(my, max(my + 1.0, ah - my)))
    pl, pr = float(rng.uniform(0.06, 0.32)) * width, float(rng.uniform(0.06, 0.32)) * width
    pt, pb = float(rng.uniform(0.02, 0.16)) * height, float(rng.uniform(0.02, 0.16)) * height
    bw, bh = width + pl + pr, height + pt + pb
    board = v5c._quad_corners(rng, cx, cy, bw, bh, rot, jitter, tx, ty)
    src = np.array([[0, 0], [bw, 0], [bw, bh], [0, bh]], dtype=np.float32)
    homography = cv2.getPerspectiveTransform(src, board)
    inner = np.array([[pl, pt], [pl + width, pt], [pl + width, pt + height], [pl, pt + height]])
    patch = cv2.perspectiveTransform(inner.astype(np.float32)[None], homography)[0]
    return board, patch


def _sample_silhouette(rng: np.random.Generator, aw: int, ah: int):
    cx, cy = float(rng.uniform(aw * 0.25, aw * 0.75)), float(rng.uniform(ah * 0.25, ah * 0.75))
    rx, ry = float(rng.uniform(70.0, 185.0)), float(rng.uniform(60.0, 165.0))
    if rng.uniform() < 0.5:
        angle = np.linspace(0.0, 2.0 * math.pi, 24, endpoint=False)
        rot = float(rng.uniform(0.0, math.pi))
        x, y = rx * np.cos(angle), ry * np.sin(angle)
        px = cx + x * math.cos(rot) - y * math.sin(rot)
        py = cy + x * math.sin(rot) + y * math.cos(rot)
        return tuple(zip(px.tolist(), py.tolist(), strict=True))
    count = int(rng.integers(7, 11))
    angle = np.sort(rng.uniform(0.0, 2.0 * math.pi, count))
    radius = rng.uniform(0.72, 1.05, count)
    xs, ys = cx + rx * radius * np.cos(angle), cy + ry * radius * np.sin(angle)
    return tuple(zip(xs.tolist(), ys.tolist(), strict=True))


def _sample_hand(rng: np.random.Generator, patch: np.ndarray):
    if rng.uniform() >= 0.62:
        return ()
    span = float(np.linalg.norm(patch[1] - patch[0]))
    anchors = (0.5 * (patch[0] + patch[3]), 0.5 * (patch[1] + patch[2]))
    hands = []
    for anchor in anchors:
        if rng.uniform() <= 0.65:
            rx = max(7, int(round(span * rng.uniform(0.055, 0.13))))
            ry = max(9, int(round(span * rng.uniform(0.09, 0.20))))
            amp_x, amp_y = rx * 0.4, ry * 0.6
            cx = float(anchor[0]) + float(rng.uniform(-amp_x, amp_x))
            cy = float(anchor[1]) + float(rng.uniform(-amp_y, amp_y))
            hands.append((cx, cy, rx, ry, float(rng.uniform(-35.0, 35.0))))
    return tuple(hands)


def _rand_vec(rng: np.random.Generator, low: float, high: float):
    mag, angle = rng.uniform(low, high), rng.uniform(0.0, 2.0 * math.pi)
    return mag * math.cos(angle), mag * math.sin(angle), mag


def _sample_motion(cell: str, rng: np.random.Generator, board: np.ndarray):
    if cell in ("obj_motion_mild", "obj_motion_fast"):
        if cell == "obj_motion_mild":
            length = rng.uniform(7.0, 17.0)
            near = rng.uniform(-25.0, 25.0) * math.pi / 180.0
            angle = near if rng.uniform() < 0.60 else rng.uniform(0.0, 2.0 * math.pi)
        else:
            draw = rng.uniform()
            span = (17.0, 25.0) if draw < 0.45 else (25.0, 35.0) if draw < 0.80 else (35.0, 45.0)
            length, angle = rng.uniform(*span), rng.uniform(0.0, 2.0 * math.pi)
        return {"cell": cell, "len": length, "ang": angle, "steps": 0, "exposure_disp_px": length}
    if cell == "rolling_shutter":
        vx = rng.uniform(15.0, 35.0) * (1.0 if rng.uniform() < 0.5 else -1.0)
        vy = vx * rng.uniform(-0.35, 0.35)
        length, ratio = math.hypot(vx, vy), rng.uniform(0.35, 1.0)
        steps = max(7, min(31, int(math.ceil(length / 1.5))))
        params = {"cell": cell, "len": length, "ang": math.atan2(vy, vx), "steps": steps}
        params.update(vx=vx, vy=vy, ratio=ratio, shear=vx * ratio, exposure_disp_px=length)
        return params
    if rng.uniform() < 0.65:
        pivot = board.mean(axis=0)
    else:
        side = 0 if rng.uniform() < 0.5 else 1
        pivot = 0.5 * (board[side] + board[3 - side])
    pivot_xy = (float(pivot[0]), float(pivot[1]))
    radius = max(float(np.linalg.norm(corner - pivot)) for corner in board)
    lo, hi = (4.0, 9.0) if cell == "rot_motion" else (2.0, 8.0)
    twist = rng.uniform(lo, hi) * (1.0 if rng.uniform() < 0.5 else -1.0)
    tx, ty, magnitude = _rand_vec(rng, *((6.0, 22.0) if cell == "rot_motion" else (11.0, 35.0)))
    disp = 2.0 * radius * abs(math.radians(twist)) + magnitude
    params = {"cell": cell, "twist": twist, "shift": (tx, ty), "pivot": pivot_xy}
    extra = 0.0
    if cell == "webcam_motion_combo":
        ratio = rng.uniform(0.0, 0.75)
        cx, cy, extra = _rand_vec(rng, 3.0, 13.0)
        params.update(ratio=ratio, shear=tx * ratio, cam=(cx, cy), cam_mag=extra)
    params["steps"] = max(7, min(31, int(math.ceil((disp + extra) / 1.5))))
    params["exposure_disp_px"] = disp
    return params


def _sample_optics(cell: str, motion: Mapping[str, Any], rng: np.random.Generator, seed: int):
    fast_high = cell == "obj_motion_fast" and motion["len"] >= 27.0
    saturation = rng.uniform(0.80, 1.15) if fast_high else rng.uniform(0.45, 1.15)
    pblur = 0.0 if fast_high else (rng.uniform(0.25, 0.9) if rng.uniform() < 0.20 else 0.0)
    exposure = rng.uniform(0.62, 1.05) if fast_high else rng.uniform(0.50, 1.05)
    backlit = rng.uniform() < 0.40
    defocus = rng.uniform(0.25, 1.40) if rng.uniform() < 0.70 else 0.0
    if motion["exposure_disp_px"] >= 21.0:
        defocus = min(defocus, 1.4)
    cool = tuple(rng.uniform(a, b) for a, b in ((0.92, 1.04), (0.97, 1.04), (1.02, 1.13)))
    warm = tuple(rng.uniform(a, b) for a, b in ((1.02, 1.18), (0.90, 1.01), (0.84, 0.98)))
    optics = {"saturation": saturation, "print_blur": pblur, "exposure": exposure}
    optics["gamma"], optics["contrast"] = rng.uniform(0.78, 1.35), rng.uniform(0.72, 1.10)
    optics["gain"] = rng.uniform(1.12, 1.90) if backlit else 1.0
    optics["cool"] = cool if backlit else (1.0, 1.0, 1.0)
    optics["warm"], optics["shadow"] = warm, rng.uniform(0.10, 0.30)
    optics["tone"] = rng.uniform(0.34, 0.82) if backlit else rng.uniform(0.42, 0.88)
    optics["defocus"], optics["noise"] = defocus, rng.uniform(0.006, 0.025)
    optics["render_seed"] = int(seed) & 0x7FFFFFFFFFFFFFFF
    return optics


def sample_motion_scene_spec(
    cell: str, bg_shape: tuple[int, int], seed: int, *, irregular_crop: bool = False
) -> MotionSceneSpec:
    """Sample an immutable scene spec so matched twins differ only in print texture."""
    if cell not in V6_MOTION_CELLS:
        raise ValueError(f"unknown v6 motion cell {cell!r}")
    rng = np.random.default_rng(seed)
    aw, ah = v5c._sample_active_viewport(rng)
    ow, oh = aw + 2 * PAD, ah + 2 * PAD
    bh, bw = int(bg_shape[0]), int(bg_shape[1])
    scale = max(ow / bw, oh / bh)
    new_w, new_h = max(ow, int(round(bw * scale))), max(oh, int(round(bh * scale)))
    crop = (int(rng.integers(0, new_w - ow + 1)), int(rng.integers(0, new_h - oh + 1)), ow, oh)
    if irregular_crop:
        silhouette, hands = _sample_silhouette(rng, aw, ah), ()
        lo, hi = np.asarray(silhouette).min(0), np.asarray(silhouette).max(0)
        board = np.array([lo, (hi[0], lo[1]), hi, (lo[0], hi[1])], dtype=np.float32)
        patch = board
    else:
        board, patch = _sample_board(rng, aw, ah)
        silhouette, hands = (), _sample_hand(rng, patch)
    motion = _sample_motion(cell, rng, board)
    optics = _sample_optics(cell, motion, rng, seed)
    shadow, jpeg_q = rng.uniform(0.0, 2.0 * math.pi), None
    if rng.uniform() < 0.80:
        jpeg_q = int(rng.integers(45, 89))
    board_pts = tuple((float(x), float(y)) for x, y in board)
    patch_pts = tuple((float(x), float(y)) for x, y in patch)
    fields = [cell, (aw, ah), crop, board_pts, patch_pts, hands, optics["exposure"], shadow]
    fields += [_freeze(motion), _freeze(optics), jpeg_q, irregular_crop, silhouette]
    return MotionSceneSpec(*fields)


def _finalize(acc_f, acc_a, acc_p, count: int):
    inv = 1.0 / float(count)
    a_bar = np.clip(acc_a * inv, 0.0, 1.0)
    p_bar = np.clip(acc_p * inv, 0.0, a_bar)
    f_bar = np.power(np.clip(acc_f * inv, 0.0, 1.0), 1.0 / _GAMMA)
    layers = (np.clip(f_bar, 0.0, a_bar[..., None]), a_bar, p_bar)
    return tuple(x.astype(np.float32) for x in layers)


def _linear_smear(F, A, P, length: float, angle: float):
    kernel = subpixel_motion_kernel(length, angle)
    f_lin = np.power(np.clip(F, 0.0, 1.0), _GAMMA)
    acc = [cv2.filter2D(ch, -1, kernel, borderType=cv2.BORDER_CONSTANT) for ch in (f_lin, A, P)]
    return _finalize(*acc, 1)


def _row_skew(F, A, P, shear: float, cy: float, ah: int):
    if abs(shear) < 1e-6:
        return F, A, P
    gy, gx = np.mgrid[0 : A.shape[0], 0 : A.shape[1]].astype(np.float32)
    gx = gx - ((gy - cy) / max(1.0, float(ah))) * shear
    args = {"borderMode": cv2.BORDER_CONSTANT, "borderValue": 0}
    warped = [cv2.remap(ch, gx, gy, cv2.INTER_LINEAR, **args) for ch in (F, A, P)]
    a_bar = np.clip(warped[1], 0.0, 1.0)
    return np.clip(warped[0], 0.0, a_bar[..., None]), a_bar, np.clip(warped[2], 0.0, a_bar)


def _rigid_integrate(F, A, P, pivot, twist: float, shift, steps: int, cam=(0.0, 0.0)):
    height, width = A.shape[:2]
    f_lin = np.power(np.clip(F, 0.0, 1.0), _GAMMA)
    acc = [np.zeros_like(ch) for ch in (f_lin, A, P)]
    tx, ty = shift[0] + cam[0], shift[1] + cam[1]
    args = {"flags": cv2.INTER_LINEAR, "borderMode": cv2.BORDER_CONSTANT, "borderValue": 0}
    center = (float(pivot[0]), float(pivot[1]))
    for t in np.linspace(-0.5, 0.5, int(steps)):
        mat = cv2.getRotationMatrix2D(center, 2.0 * twist * float(t), 1.0)
        mat[0, 2] += tx * float(t)
        mat[1, 2] += ty * float(t)
        for i, ch in enumerate((f_lin, A, P)):
            acc[i] += cv2.warpAffine(ch, mat, (width, height), **args)
    return _finalize(*acc, int(steps))


def render_motion_scene(spec, background, texture, *, blank_board=False, twin_id=None):
    """Render one scene spec with the supplied print texture and exact motion physics."""
    aw, ah = spec.viewport
    ow, oh = aw + 2 * PAD, ah + 2 * PAD
    x0, y0, _, _ = spec.bg_crop
    arr = np.asarray(background)
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError(f"background must be HxWx3 RGB, got {arr.shape}")
    arr = arr.astype(np.uint8, copy=False)
    bh, bw = arr.shape[:2]
    scale = max(ow / bw, oh / bh)
    new_w, new_h = max(ow, int(round(bw * scale))), max(oh, int(round(bh * scale)))
    if (new_w, new_h) != (bw, bh):
        interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
        arr = cv2.resize(arr, (new_w, new_h), interpolation=interp)
    x0, y0 = min(max(0, int(x0)), new_w - ow), min(max(0, int(y0)), new_h - oh)
    bg = arr[y0 : y0 + oh, x0 : x0 + ow].astype(np.float32) / 255.0

    o = spec.optics_params
    if o["gain"] != 1.0:
        cool = np.array(o["cool"], dtype=np.float32)
        bg = np.clip(bg * o["gain"] * cool[None, None, :], 0.0, 1.0)
    res = int(texture.shape[0])
    ones = np.ones((res, res), dtype=np.float32)
    src = np.array([[0, 0], [res, 0], [res, res], [0, res]], dtype=np.float32)
    keys = ("saturation", "print_blur", "exposure", "gamma", "contrast")
    lit = v5c._apply_print_photometry(texture, *(o[k] for k in keys))
    if spec.irregular_crop:
        sil = np.asarray(spec.silhouette_pts, dtype=np.float32) + PAD
        sil_mask = np.zeros((oh, ow), dtype=np.float32)
        cv2.fillPoly(sil_mask, [np.round(sil).astype(np.int32)], 1.0, lineType=cv2.LINE_AA)
        a_p = np.clip(cv2.GaussianBlur(sil_mask, (0, 0), 0.8), 0.0, 1.0)
        a_b = np.zeros((oh, ow), dtype=np.float32)
        lo, hi = sil.min(axis=0), sil.max(axis=0)
        bbox = np.array([lo, (hi[0], lo[1]), hi, (lo[0], hi[1])], dtype=np.float32)
        warp_p = cv2.getPerspectiveTransform(src, bbox)
    else:
        patch_pts = np.asarray(spec.patch_pts, dtype=np.float32) + PAD
        board_pts = np.asarray(spec.board_pts, dtype=np.float32) + PAD
        warp_p = cv2.getPerspectiveTransform(src, patch_pts)
        warp_b = cv2.getPerspectiveTransform(src, board_pts)
        a_b = np.clip(cv2.warpPerspective(ones, warp_b, (ow, oh)), 0.0, 1.0)
        a_p = np.clip(cv2.warpPerspective(ones, warp_p, (ow, oh)), 0.0, 1.0)
    a_p = np.zeros_like(a_p) if blank_board else a_p
    args = {"flags": cv2.INTER_LINEAR, "borderMode": cv2.BORDER_REPLICATE}
    warped = cv2.warpPerspective(lit, warp_p, (ow, oh), **args)

    yy, xx = np.mgrid[0:oh, 0:ow].astype(np.float32)
    xx_n, yy_n = (xx - PAD) / max(1, aw - 1) - 0.5, (yy - PAD) / max(1, ah - 1) - 0.5
    ramp = xx_n * math.cos(spec.shadow_angle) + yy_n * math.sin(spec.shadow_angle)
    shadow = (1.0 + o["shadow"] * ramp)[..., None]
    tone = o["tone"]
    board_rgb = np.array([tone * 1.02, tone * 0.99, tone * 0.96], dtype=np.float32)

    grain = np.random.default_rng(int(o["render_seed"])).normal(0.0, 0.010, (oh, ow, 1))
    B = np.clip(board_rgb[None, None, :] * shadow + grain.astype(np.float32), 0.05, 1.0)
    T = np.clip(warped * shadow, 0.0, 1.0)

    a_h = np.zeros((oh, ow), dtype=np.float32)
    if spec.hand_spec:
        occ = np.zeros((oh, ow), dtype=np.float32)
        for hx, hy, rx, ry, angle in spec.hand_spec:
            center = (int(round(hx + PAD)), int(round(hy + PAD)))
            axes = (max(1, int(round(rx))), max(1, int(round(ry))))
            cv2.ellipse(occ, center, axes, angle, 0, 360, 1.0, -1, cv2.LINE_AA)
        a_h = np.clip(cv2.GaussianBlur(occ, (0, 0), 1.2), 0.0, 1.0)
    hrng = np.random.default_rng(int(o["render_seed"]) + 2)
    hue = (hrng.uniform(0.08, 0.26), hrng.uniform(0.06, 0.19), hrng.uniform(0.05, 0.17))
    H = np.broadcast_to(np.asarray(hue, dtype=np.float32), (oh, ow, 3))

    f0 = a_p[..., None] * T + ((1.0 - a_p) * a_b)[..., None] * B
    a0 = a_p + (1.0 - a_p) * a_b
    alpha = np.clip(a_h + (1.0 - a_h) * a0, 0.0, 1.0)
    F = np.clip(a_h[..., None] * H + (1.0 - a_h)[..., None] * f0, 0.0, alpha[..., None])
    A, P = alpha, np.clip((1.0 - a_h) * a_p, 0.0, alpha)

    m, cell = spec.motion_params, spec.cell
    if cell in ("obj_motion_mild", "obj_motion_fast"):
        F, A, P = _linear_smear(F, A, P, m["len"], m["ang"])
    elif cell == "rolling_shutter":
        F, A, P = _linear_smear(F, A, P, m["len"], m["ang"])
        F, A, P = _row_skew(F, A, P, m["shear"], PAD + ah / 2.0, ah)
    else:
        pivot = (m["pivot"][0] + PAD, m["pivot"][1] + PAD)
        cam = m["cam"] if cell == "webcam_motion_combo" else (0.0, 0.0)
        F, A, P = _rigid_integrate(F, A, P, pivot, m["twist"], m["shift"], m["steps"], cam)
        if abs(m.get("shear", 0.0)) > 1e-6:
            F, A, P = _row_skew(F, A, P, m["shear"], pivot[1], ah)
        if cell == "webcam_motion_combo":
            kernel = subpixel_motion_kernel(m["cam_mag"], math.atan2(cam[1], cam[0]))
            bg_lin = cv2.filter2D(np.power(bg, _GAMMA), -1, kernel, borderType=cv2.BORDER_REFLECT)
            bg = np.power(np.clip(bg_lin, 0.0, 1.0), 1.0 / _GAMMA).astype(np.float32)

    sl = (slice(PAD, PAD + ah), slice(PAD, PAD + aw))
    warm = np.array(o["warm"], dtype=np.float32)
    frame = np.clip((bg[sl] * (1.0 - A[sl][..., None]) + F[sl]) * warm[None, None, :], 0.0, 1.0)
    defocus = min(o["defocus"], 1.4) if m["exposure_disp_px"] >= 21.0 else o["defocus"]
    if defocus > 0.0:
        frame = cv2.GaussianBlur(frame, (0, 0), defocus)
    noise_rng = np.random.default_rng(int(o["render_seed"]) + 1)
    noise = noise_rng.normal(0.0, o["noise"], frame.shape).astype(np.float32)
    active_u8 = np.clip((frame + noise) * 255.0 + 0.5, 0, 255).astype(np.uint8)
    if spec.jpeg_q is not None:
        bgr = cv2.cvtColor(active_u8, cv2.COLOR_RGB2BGR)
        ok, enc = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, int(spec.jpeg_q)])
        dec = cv2.imdecode(enc, cv2.IMREAD_COLOR) if ok else None
        if dec is not None:
            active_u8 = cv2.cvtColor(dec, cv2.COLOR_BGR2RGB)

    p_active = P[sl]
    mask_active = np.zeros((ah, aw), dtype=bool) if blank_board else (p_active >= 0.35)
    if not blank_board and (int(mask_active.sum()) < 200 or float(p_active.max()) < 0.40):
        raise ValueError(f"v6 motion rejected placement for {cell}: {int(mask_active.sum())}px")
    top, left = (MODEL_INPUT - ah) // 2, (MODEL_INPUT - aw) // 2
    canvas = np.full((MODEL_INPUT, MODEL_INPUT, 3), PAD_GRAY, dtype=np.uint8)
    canvas[top : top + ah, left : left + aw] = active_u8
    full_mask = np.zeros((MODEL_INPUT, MODEL_INPUT), dtype=bool)
    full_mask[top : top + ah, left : left + aw] = mask_active
    meta = {"cell": cell, "exposure_disp_px": m["exposure_disp_px"], "twin_id": twin_id}
    meta.update(mask_pixels=int(full_mask.sum()), jpeg_q=spec.jpeg_q)
    return canvas, full_mask, (left, top, aw, ah), meta


def composite_motion_frame(
    background, texture, cell, seed, *, blank_board=False, irregular_crop=False, twin_id=None
):
    """Sample a scene spec for `cell`/`seed` and render it, rejecting degenerate placements."""
    for attempt in range(8):
        spec = sample_motion_scene_spec(
            cell, background.shape[:2], seed + attempt * 1_000_003, irregular_crop=irregular_crop
        )
        try:
            return render_motion_scene(
                spec, background, texture, blank_board=blank_board, twin_id=twin_id
            )
        except ValueError:
            continue
    raise ValueError(f"v6 motion compositor could not place >=200 visible pixels for {cell}")


def apply_active_online_motion_blur(image, mask, rng: np.random.Generator, max_length: int = 25):
    """Blur only the active viewport region (from constant-114 bars), preserving padding."""
    was_uint8 = image.dtype == np.uint8
    arr = image.astype(np.float32) / 255.0 if was_uint8 else image.astype(np.float32, copy=True)
    is_bar = np.all(np.abs(arr - PAD_GRAY / 255.0) <= 1e-4, axis=2)
    rows, cols = np.flatnonzero(~np.all(is_bar, axis=1)), np.flatnonzero(~np.all(is_bar, axis=0))
    if rows.size == 0 or cols.size == 0:
        return image.copy(), mask.astype(bool, copy=True)
    top, bottom, left, right = int(rows[0]), int(rows[-1]) + 1, int(cols[0]), int(cols[-1]) + 1
    draw = rng.uniform()
    low, high = (5.0, 11.0) if draw < 0.70 else (13.0, 19.0) if draw < 0.95 else (21.0, 25.0)
    length = min(rng.uniform(low, high), float(max_length))
    kernel = subpixel_motion_kernel(max(1.0, length), rng.uniform(0.0, math.pi))
    crop = arr[top:bottom, left:right]
    blurred = cv2.filter2D(crop, -1, kernel, borderType=cv2.BORDER_REFLECT)
    noise = rng.normal(0.0, 0.008, size=blurred.shape).astype(np.float32)
    new_crop = np.clip(blurred + noise, 0.0, 1.0)
    mask_crop = mask[top:bottom, left:right].astype(np.float32)
    blurred_mask = cv2.filter2D(mask_crop, -1, kernel, borderType=cv2.BORDER_REFLECT)
    new_mask = np.zeros(mask.shape, dtype=bool)
    new_mask[top:bottom, left:right] = blurred_mask >= 0.35
    if was_uint8:
        out = image.copy()
        out[top:bottom, left:right] = np.clip(new_crop * 255.0 + 0.5, 0, 255).astype(np.uint8)
        return out, new_mask
    out_f = image.astype(np.float32, copy=True)
    out_f[top:bottom, left:right] = new_crop
    return out_f, new_mask
