"""Physics-exact linear-light motion & close-up renderer for Defense v11."""

from __future__ import annotations

import math
from typing import Any

import cv2
import numpy as np

from yolo_patch_forge.defense import v5_webcam_comp as v5c
from yolo_patch_forge.defense.v3_letterbox import MODEL_INPUT, PAD_GRAY
from yolo_patch_forge.defense.v6_motion_comp import subpixel_motion_kernel
from yolo_patch_forge.defense.v11_motion_spec import (
    PAD,
    V11_MOTION_CELLS,  # noqa: F401
    V11MotionSpec,
    sample_v11_motion_spec,  # noqa: F401
)

_GAMMA = 2.2
_INV_GAMMA = 1.0 / _GAMMA
_LUT_N = 4096
_LIN_LUT = np.power(np.linspace(0.0, 1.0, _LUT_N, dtype=np.float32), _GAMMA)
_SRGB_LUT = np.power(np.linspace(0.0, 1.0, _LUT_N, dtype=np.float32), _INV_GAMMA)


def _srgb_to_lin(x: np.ndarray) -> np.ndarray:
    idx = np.clip((x * (_LUT_N - 1)).astype(np.int32), 0, _LUT_N - 1)
    return _LIN_LUT[idx]


def _lin_to_srgb(x: np.ndarray) -> np.ndarray:
    idx = np.clip((x * (_LUT_N - 1)).astype(np.int32), 0, _LUT_N - 1)
    return _SRGB_LUT[idx]


def _linear_smear_lin(
    f_lin: np.ndarray, a: np.ndarray, p: np.ndarray, length: float, angle: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if length < 0.75:
        return f_lin, a, p
    k = subpixel_motion_kernel(length, angle)
    f_out = cv2.filter2D(f_lin, -1, k, borderType=cv2.BORDER_CONSTANT)
    a_out = np.clip(cv2.filter2D(a, -1, k, borderType=cv2.BORDER_CONSTANT), 0.0, 1.0)
    p_out = np.clip(cv2.filter2D(p, -1, k, borderType=cv2.BORDER_CONSTANT), 0.0, a_out)
    return np.clip(f_out, 0.0, a_out[..., None]).astype(np.float32), a_out, p_out


def _row_skew_layer(
    arr: np.ndarray, shear: float, cy: float, ah: int, *, reflect: bool
) -> np.ndarray:
    if abs(shear) < 1e-6:
        return arr
    gy, gx = np.mgrid[0 : arr.shape[0], 0 : arr.shape[1]].astype(np.float32)
    gx = gx - ((gy - cy) / max(1.0, float(ah))) * shear
    bmode = cv2.BORDER_REFLECT if reflect else cv2.BORDER_CONSTANT
    return cv2.remap(arr, gx, gy, cv2.INTER_LINEAR, borderMode=bmode, borderValue=0)


def _curved_integrate_lin(f_lin, a, p, pivot, twist, shift, curve, steps, cam):
    h, w = a.shape[:2]
    acc_f, acc_a, acc_p = np.zeros_like(f_lin), np.zeros_like(a), np.zeros_like(p)
    tx, ty = shift[0] + cam[0], shift[1] + cam[1]
    norm = max(1e-6, math.hypot(tx, ty))
    px, py = -ty / norm, tx / norm
    args = {"flags": cv2.INTER_LINEAR, "borderMode": cv2.BORDER_CONSTANT, "borderValue": 0}
    center = (float(pivot[0]), float(pivot[1]))
    for t in np.linspace(-0.5, 0.5, int(steps)):
        ft = float(t)
        quad = (ft * ft - 1.0 / 12.0) * curve
        mat = cv2.getRotationMatrix2D(center, 2.0 * twist * ft, 1.0)
        mat[0, 2] += tx * ft + px * quad
        mat[1, 2] += ty * ft + py * quad
        acc_f += cv2.warpAffine(f_lin, mat, (w, h), **args)
        acc_a += cv2.warpAffine(a, mat, (w, h), **args)
        acc_p += cv2.warpAffine(p, mat, (w, h), **args)
    inv = 1.0 / float(steps)
    a_bar = np.clip(acc_a * inv, 0.0, 1.0).astype(np.float32)
    p_bar = np.clip(acc_p * inv, 0.0, a_bar).astype(np.float32)
    return np.clip(acc_f * inv, 0.0, a_bar[..., None]).astype(np.float32), a_bar, p_bar


def _apply_chroma_420(rgb_u8: np.ndarray) -> np.ndarray:
    h, w = rgb_u8.shape[:2]
    y, cr, cb = cv2.split(cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2YCrCb))
    sw, sh = max(1, w // 2), max(1, h // 2)
    cr = cv2.resize(cv2.resize(cr, (sw, sh), interpolation=cv2.INTER_AREA), (w, h))
    cb = cv2.resize(cv2.resize(cb, (sw, sh), interpolation=cv2.INTER_AREA), (w, h))
    return cv2.cvtColor(cv2.merge([y, cr, cb]), cv2.COLOR_YCrCb2RGB)


def _render_foreground_lin(
    spec: V11MotionSpec, texture: np.ndarray, ow: int, oh: int, blank_board: bool
):
    if spec.clean_scene:
        z3 = np.zeros((oh, ow, 3), np.float32)
        z1 = np.zeros((oh, ow), np.float32)
        return z3, z1, z1.copy()
    aw, ah = spec.viewport
    o, res = spec.optics_params, int(texture.shape[0])
    ones = np.ones((res, res), dtype=np.float32)
    src = np.array([[0, 0], [res, 0], [res, res], [0, res]], dtype=np.float32)
    lit = v5c._apply_print_photometry(
        texture, *(o[k] for k in ("saturation", "print_blur", "exposure", "gamma", "contrast"))
    )
    if spec.irregular_crop:
        sil = np.asarray(spec.silhouette_pts, dtype=np.float32) + PAD
        sm = np.zeros((oh, ow), dtype=np.float32)
        cv2.fillPoly(sm, [np.round(sil).astype(np.int32)], 1.0, lineType=cv2.LINE_AA)
        a_p = np.clip(cv2.GaussianBlur(sm, (0, 0), 0.8), 0.0, 1.0)
        a_b = np.zeros((oh, ow), np.float32)
        lo, hi = sil.min(axis=0), sil.max(axis=0)
        box = np.array([lo, (hi[0], lo[1]), hi, (lo[0], hi[1])], np.float32)
        warp_p = cv2.getPerspectiveTransform(src, box)
    else:
        warp_p = cv2.getPerspectiveTransform(
            src, np.asarray(spec.patch_pts, dtype=np.float32) + PAD
        )
        warp_b = cv2.getPerspectiveTransform(
            src, np.asarray(spec.board_pts, dtype=np.float32) + PAD
        )
        a_b = np.clip(cv2.warpPerspective(ones, warp_b, (ow, oh)), 0.0, 1.0)
        a_p = np.clip(cv2.warpPerspective(ones, warp_p, (ow, oh)), 0.0, 1.0)
    a_p = np.zeros_like(a_p) if blank_board else a_p
    warped = cv2.warpPerspective(
        lit, warp_p, (ow, oh), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
    )
    yy, xx = np.mgrid[0:oh, 0:ow].astype(np.float32)
    ramp = ((xx - PAD) / max(1, aw - 1) - 0.5) * math.cos(spec.shadow_angle) + (
        (yy - PAD) / max(1, ah - 1) - 0.5
    ) * math.sin(spec.shadow_angle)
    shadow = (1.0 + o["shadow"] * ramp)[..., None]
    tone = o["tone"]
    board_rgb = np.array([tone * 1.02, tone * 0.99, tone * 0.96], dtype=np.float32)
    grain = np.random.default_rng(int(o["render_seed"])).normal(0.0, 0.010, (oh, ow, 1))
    b_rgb = np.clip(board_rgb[None, None, :] * shadow + grain.astype(np.float32), 0.04, 1.0)
    t_rgb = np.clip(warped * shadow, 0.0, 1.0)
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
    h_rgb = np.broadcast_to(np.asarray(hue, np.float32), (oh, ow, 3))
    t_lin, b_lin, h_lin = _srgb_to_lin(t_rgb), _srgb_to_lin(b_rgb), _srgb_to_lin(h_rgb)
    f0 = a_p[..., None] * t_lin + ((1.0 - a_p) * a_b)[..., None] * b_lin
    a0 = a_p + (1.0 - a_p) * a_b
    alpha = np.clip(a_h + (1.0 - a_h) * a0, 0.0, 1.0).astype(np.float32)
    f_lin = np.clip(a_h[..., None] * h_lin + (1.0 - a_h)[..., None] * f0, 0.0, alpha[..., None])
    return f_lin, alpha, np.clip((1.0 - a_h) * a_p, 0.0, alpha).astype(np.float32)


def render_v11_motion_scene(
    spec: V11MotionSpec,
    background: np.ndarray,
    texture: np.ndarray,
    *,
    blank_board: bool = False,
    twin_id: str | None = None,
) -> tuple[np.ndarray, np.ndarray, tuple[int, int, int, int], dict[str, Any]]:
    """Render one v11 scene spec in linear light with exact motion & codec physics."""
    aw, ah = spec.viewport
    ow, oh = aw + 2 * PAD, ah + 2 * PAD
    x0, y0, _, _ = spec.bg_crop
    arr = np.asarray(background, dtype=np.uint8)
    bh, bw = arr.shape[:2]
    scale = max(ow / bw, oh / bh)
    nw, nh = max(ow, int(round(bw * scale))), max(oh, int(round(bh * scale)))
    if (nw, nh) != (bw, bh):
        interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
        arr = cv2.resize(arr, (nw, nh), interpolation=interp)
    x0, y0 = min(max(0, int(x0)), nw - ow), min(max(0, int(y0)), nh - oh)
    bg = arr[y0 : y0 + oh, x0 : x0 + ow].astype(np.float32) / 255.0
    o = spec.optics_params
    if o["gain"] != 1.0:
        cool = np.array(o["cool"], dtype=np.float32)[None, None, :]
        bg = np.clip(bg * o["gain"] * cool, 0.0, 1.0)
    bg_lin = _srgb_to_lin(bg)
    f_lin, alpha, p_map = _render_foreground_lin(spec, texture, ow, oh, blank_board)

    m, mode = spec.motion_params, str(spec.motion_params["mode"])
    if mode == "linear":
        if not spec.clean_scene:
            f_lin, alpha, p_map = _linear_smear_lin(
                f_lin, alpha, p_map, float(m["len"]), float(m["ang"])
            )
        if float(m.get("cam_len", 0.0)) >= 0.75:
            k_bg = subpixel_motion_kernel(float(m["cam_len"]), float(m["cam_ang"]))
            bg_lin = cv2.filter2D(bg_lin, -1, k_bg, borderType=cv2.BORDER_REFLECT)
    elif mode == "rolling":
        cy = PAD + ah / 2.0
        if not spec.clean_scene:
            f_lin, alpha, p_map = _linear_smear_lin(
                f_lin, alpha, p_map, float(m["len"]), float(m["ang"])
            )
            sh = float(m["shear"])
            f_lin = _row_skew_layer(f_lin, sh, cy, ah, reflect=False)
            alpha = np.clip(_row_skew_layer(alpha, sh, cy, ah, reflect=False), 0, 1)
            p_map = np.clip(_row_skew_layer(p_map, sh, cy, ah, reflect=False), 0, alpha)
            f_lin = np.clip(f_lin, 0.0, alpha[..., None])
        if m.get("cam_bg", False):
            k_bg = subpixel_motion_kernel(float(m["len"]), float(m["ang"]))
            bg_lin = cv2.filter2D(bg_lin, -1, k_bg, borderType=cv2.BORDER_REFLECT)
            bg_lin = _row_skew_layer(bg_lin, float(m["shear"]), cy, ah, reflect=True)
    else:
        pivot = (float(m["pivot"][0]) + PAD, float(m["pivot"][1]) + PAD)
        cam = (float(m["cam"][0]), float(m["cam"][1]))
        if not spec.clean_scene:
            f_lin, alpha, p_map = _curved_integrate_lin(
                f_lin,
                alpha,
                p_map,
                pivot,
                float(m["twist"]),
                m["shift"],
                float(m["curve"]),
                int(m["steps"]),
                cam,
            )
        if float(m.get("cam_mag", 0.0)) >= 0.75:
            k_bg = subpixel_motion_kernel(float(m["cam_mag"]), math.atan2(cam[1], cam[0]))
            bg_lin = cv2.filter2D(bg_lin, -1, k_bg, borderType=cv2.BORDER_REFLECT)

    sl = (slice(PAD, PAD + ah), slice(PAD, PAD + aw))
    frame_lin = bg_lin[sl] * (1.0 - alpha[sl][..., None]) + f_lin[sl]
    warm = np.array(o["warm"], dtype=np.float32)[None, None, :]
    frame = np.clip(_lin_to_srgb(frame_lin) * warm, 0.0, 1.0)
    defocus = (
        min(float(o["defocus"]), 1.2)
        if float(m["exposure_disp_px"]) >= 25.0
        else float(o["defocus"])
    )
    if defocus > 0.0:
        frame = cv2.GaussianBlur(frame, (0, 0), defocus)
    noise = np.random.default_rng(int(o["render_seed"]) + 1).normal(0.0, o["noise"], frame.shape)
    active_u8 = np.clip((frame + noise.astype(np.float32)) * 255.0 + 0.5, 0, 255).astype(np.uint8)
    if spec.chroma_420:
        active_u8 = _apply_chroma_420(active_u8)
    if spec.jpeg_q is not None:
        bgr = cv2.cvtColor(active_u8, cv2.COLOR_RGB2BGR)
        ok, enc = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, int(spec.jpeg_q)])
        dec = cv2.imdecode(enc, cv2.IMREAD_COLOR) if ok else None
        if dec is not None:
            active_u8 = cv2.cvtColor(dec, cv2.COLOR_BGR2RGB)

    p_active, no_mask = p_map[sl], blank_board or spec.clean_scene
    mask_active = np.zeros((ah, aw), dtype=bool) if no_mask else (p_active >= 0.30)
    if not no_mask and (int(mask_active.sum()) < 200 or float(p_active.max()) < 0.35):
        raise ValueError(
            f"v11 motion rejected placement for {spec.cell}: {int(mask_active.sum())}px"
        )
    top, left = (MODEL_INPUT - ah) // 2, (MODEL_INPUT - aw) // 2
    canvas = np.full((MODEL_INPUT, MODEL_INPUT, 3), PAD_GRAY, dtype=np.uint8)
    canvas[top : top + ah, left : left + aw] = active_u8
    full_mask = np.zeros((MODEL_INPUT, MODEL_INPUT), dtype=bool)
    full_mask[top : top + ah, left : left + aw] = mask_active
    meta = {
        "cell": spec.cell,
        "exposure_disp_px": float(m["exposure_disp_px"]),
        "twin_id": twin_id,
        "mask_pixels": int(full_mask.sum()),
        "jpeg_q": spec.jpeg_q,
        "chroma_420": spec.chroma_420,
    }
    return canvas, full_mask, (left, top, aw, ah), meta


def apply_v11_online_motion_blur(
    image: np.ndarray, mask: np.ndarray, rng: np.random.Generator, max_length: int = 45
) -> tuple[np.ndarray, np.ndarray]:
    """Linear-light online full-viewport motion blur preserving constant-114 letterbox bars."""
    was_u8 = image.dtype == np.uint8
    arr = image.astype(np.float32) / 255.0 if was_u8 else image.astype(np.float32, copy=True)
    is_bar = np.all(np.abs(arr - PAD_GRAY / 255.0) <= 1e-4, axis=2)
    rows, cols = np.flatnonzero(~np.all(is_bar, axis=1)), np.flatnonzero(~np.all(is_bar, axis=0))
    if rows.size == 0 or cols.size == 0:
        return image.copy(), mask.astype(bool, copy=True)
    top, bottom, left, right = int(rows[0]), int(rows[-1]) + 1, int(cols[0]), int(cols[-1]) + 1
    d = float(rng.uniform())
    lo, hi = (5.0, 15.0) if d < 0.45 else (15.0, 30.0) if d < 0.80 else (30.0, float(max_length))
    length = min(float(rng.uniform(lo, max(lo + 0.5, hi))), float(max_length))
    k = subpixel_motion_kernel(max(1.0, length), float(rng.uniform(0.0, math.pi)))
    crop_lin = _srgb_to_lin(arr[top:bottom, left:right])
    blurred = _lin_to_srgb(cv2.filter2D(crop_lin, -1, k, borderType=cv2.BORDER_REFLECT))
    noise = rng.normal(0.0, 0.008, size=blurred.shape).astype(np.float32)
    new_crop = np.clip(blurred + noise, 0.0, 1.0)
    bmask = cv2.filter2D(
        mask[top:bottom, left:right].astype(np.float32), -1, k, borderType=cv2.BORDER_REFLECT
    )
    new_mask = np.zeros(mask.shape, dtype=bool)
    new_mask[top:bottom, left:right] = bmask >= 0.30
    if was_u8:
        out = image.copy()
        out[top:bottom, left:right] = np.clip(new_crop * 255.0 + 0.5, 0, 255).astype(np.uint8)
        return out, new_mask
    out_f = image.astype(np.float32, copy=True)
    out_f[top:bottom, left:right] = new_crop
    return out_f, new_mask
