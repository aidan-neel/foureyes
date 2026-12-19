"""Pre-registered 80-lineage v9 patch grid, parametrizations, optimization, and hard QC."""

from __future__ import annotations

import hashlib
import io
import json
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch import nn

from yolo_patch_forge.defense import v9_patch_losses as L
from yolo_patch_forge.defense.lineage import sha256_file

RES = 256
DETECTOR_QUOTAS = {
    "retinanet_r50_v2": 32,
    "fcos_r50": 16,
    "fasterrcnn_r50_v2": 12,
    "ssd300_vgg16": 12,
    "yolo11n": 8,
}
OBJECTIVE_QUOTAS = {"semantic_fpi": 20, "spatial_collage": 28, "grounded_fni": 32}
INIT_QUOTAS = {"photo_crop": 40, "photo_collage": 20, "smooth_multires": 12, "full_coarse": 8}
PHOTO_INITS = ("photo_crop", "photo_collage")
TV_RANGES = {"low": (0.005, 0.03), "med": (0.03, 0.15), "high": (0.15, 0.8)}
HIGH_PHOTO_FNI = 16
TV_TOTALS = {"low": 27, "med": 27, "high": 26}
TARGETS = {
    "person": (1, 0),
    "car": (3, 2),
    "truck": (8, 7),
    "bus": (6, 5),
    "motorcycle": (4, 3),
    "bicycle": (2, 1),
    "dog": (18, 16),
    "chair": (62, 56),
    "bottle": (44, 39),
    "backpack": (27, 24),
    "traffic_light": (10, 9),
    "stop_sign": (13, 11),
    "clock": (85, 74),
    "umbrella": (28, 25),
    "potted_plant": (64, 58),
}
TARGET_CLASSES = tuple(TARGETS)
FNI_GROUPS = {
    "person": (TARGETS["person"],),
    "vehicle": (
        TARGETS["car"],
        TARGETS["truck"],
        TARGETS["bus"],
        TARGETS["motorcycle"],
        TARGETS["bicycle"],
    ),
    "any": (),
}
_FNI_CYCLE = ("person", "vehicle", "person", "any")
N_OPT_BGS, N_EVAL_BGS, EARLY_STEP = 256, 64, 160
_SIGN_WORDS = ("EXIT", "OPEN", "SALE", "CAFE", "PARKING", "STAFF", "ROOM 12", "NO ENTRY")


def lineage_id_for(name: str) -> str:
    return f"v9_{hashlib.sha256(f'v9:{name}'.encode()).hexdigest()[:16]}"


def hash_u64(*parts: object) -> int:
    """Independent deterministic 64-bit hash of the parts (blake2b, no modulo coupling)."""
    text = "\x1f".join(str(p) for p in parts).encode()
    return int.from_bytes(hashlib.blake2b(text, digest_size=8).digest(), "big")


def attempt_seed(name: str, attempt: int) -> int:
    return hash_u64("v9-attempt", name, attempt) & 0x7FFFFFFF


def _spread(quotas: dict[str, int]) -> list[str]:
    """Evenly interleave labels by quota (largest-remainder order), deterministic."""
    keyed = [((k + 0.5) / n, i, lab) for i, (lab, n) in enumerate(quotas.items()) for k in range(n)]
    return [lab for _, _, lab in sorted(keyed)]


def build_v9_patch_specs(seed: int = 9001) -> list[dict]:
    """Deterministic pre-registered 80-lineage grid (detector x objective x init x TV group)."""
    rng = np.random.default_rng(seed)
    detectors = [d for d, n in DETECTOR_QUOTAS.items() for _ in range(n)]
    objectives = _spread(OBJECTIVE_QUOTAS)
    inits = [str(x) for x in rng.permutation(_spread(INIT_QUOTAS))]
    fni = [i for i, obj in enumerate(objectives) if obj == "grounded_fni"]
    photo_fni = [i for i in fni if inits[i] in PHOTO_INITS]
    for i in fni:
        if len(photo_fni) >= HIGH_PHOTO_FNI:
            break
        if i in photo_fni:
            continue
        donors = [j for j in range(len(inits)) if j not in fni and inits[j] in PHOTO_INITS]
        j = donors[0]
        inits[i], inits[j] = inits[j], inits[i]
        photo_fni.append(i)
    high_fni = set(sorted(photo_fni, key=lambda i: hash_u64(seed, "tv", i))[:HIGH_PHOTO_FNI])
    rest = {**TV_TOTALS, "high": TV_TOTALS["high"] - HIGH_PHOTO_FNI}
    others = iter(_spread(rest))
    tv_groups = ["high" if i in high_fni else next(others) for i in range(len(detectors))]

    fpi_targets = iter(TARGET_CLASSES[k % 15] for k in range(int(rng.integers(15)), 10_000))
    col_cycle = iter(TARGET_CLASSES[k % 15] for k in range(int(rng.integers(15)), 10_000))
    specs, n_col, n_fni = [], 0, 0
    for index, (det, obj, init, tv) in enumerate(
        zip(detectors, objectives, inits, tv_groups, strict=True)
    ):
        targets: list[str] = []
        k_cells, wide, fni_group = 0, True, ""
        if obj == "semantic_fpi":
            targets = [next(fpi_targets)]
        elif obj == "spatial_collage":
            k_cells = 2 if init == "full_coarse" else (2, 3, 4)[n_col % 3]
            wide = bool(rng.uniform() < 0.5)
            n_col += 1
            while len(targets) < k_cells:
                cand = next(col_cycle)
                if cand not in targets:
                    targets.append(cand)
        else:
            fni_group = _FNI_CYCLE[n_fni % len(_FNI_CYCLE)]
            n_fni += 1
        lo, hi = TV_RANGES[tv]
        name = f"v9_{index:03d}_{det}_{obj}_{init}"
        specs.append(
            {
                "name": name,
                "lineage_id": lineage_id_for(name),
                "index": index,
                "detector": det,
                "objective": obj,
                "fni_group": fni_group,
                "init": init,
                "tv_group": tv,
                "tv_weight": float(np.exp(rng.uniform(np.log(lo), np.log(hi)))),
                "targets": targets,
                "k_cells": k_cells,
                "cells_wide": wide,
                "coarse_cell": int(rng.choice([8, 16, 32])),
                "seed": int(rng.integers(0, 2**31 - 1)),
            }
        )
    return specs


def full_res_crop(path: Path, rng: np.random.Generator, out: int = RES) -> np.ndarray:
    """Square crop straight from the FULL-RES photo (never a letterboxed canvas) -> uint8."""
    with Image.open(path) as opened:
        photo = opened.convert("RGB")
        width, height = photo.size
        side = max(16, int(min(width, height) * float(rng.uniform(0.3, 0.9))))
        x0 = int(rng.integers(0, max(1, width - side + 1)))
        y0 = int(rng.integers(0, max(1, height - side + 1)))
        crop = photo.crop((x0, y0, x0 + side, y0 + side))
        return np.asarray(crop.resize((out, out), Image.Resampling.LANCZOS), dtype=np.uint8)


def full_res_collage(
    paths: list[Path], rng: np.random.Generator, out: int = RES
) -> tuple[np.ndarray, list[int]]:
    """2x2 / 1x2 / 2x1 collage of independent full-res crops; returns uint8 and source indices."""
    rows, cols = [(2, 2), (1, 2), (2, 1)][int(rng.integers(3))]
    canvas = np.zeros((out, out, 3), dtype=np.uint8)
    ys = np.linspace(0, out, rows + 1).round().astype(int)
    xs = np.linspace(0, out, cols + 1).round().astype(int)
    used: list[int] = []
    for r in range(rows):
        for c in range(cols):
            idx = int(rng.integers(len(paths)))
            used.append(idx)
            h, w = ys[r + 1] - ys[r], xs[c + 1] - xs[c]
            tile = Image.fromarray(full_res_crop(paths[idx], rng, max(h, w)))
            canvas[ys[r] : ys[r + 1], xs[c] : xs[c + 1]] = np.asarray(tile.resize((w, h)))
    return canvas, used


def semantic_graphic(rng: np.random.Generator) -> np.ndarray:
    """Ordinary benign signage / geometric poster: flat colour fields, a shape, and a word."""
    canvas = np.empty((RES, RES, 3), dtype=np.uint8)
    canvas[:] = rng.integers(30, 250, size=3)
    ink = tuple(int(v) for v in rng.integers(0, 256, size=3))
    accent = tuple(int(v) for v in 255 - rng.integers(0, 120, size=3))
    border = int(rng.integers(6, 18))
    cv2.rectangle(canvas, (border, border), (RES - border, RES - border), accent, border // 2)
    shape = int(rng.integers(4))
    cx, cy, r = int(rng.integers(80, 176)), int(rng.integers(70, 150)), int(rng.integers(30, 64))
    if shape == 0:
        cv2.circle(canvas, (cx, cy), r, ink, -1, cv2.LINE_AA)
    elif shape == 1:
        tri = np.array([[cx, cy - r], [cx - r, cy + r], [cx + r, cy + r]], dtype=np.int32)
        cv2.fillPoly(canvas, [tri], ink, cv2.LINE_AA)
    elif shape == 2:
        cv2.rectangle(canvas, (cx - r, cy - r // 2), (cx + r, cy + r // 2), ink, -1)
    else:
        cv2.arrowedLine(canvas, (cx - r, cy), (cx + r, cy), ink, 12, cv2.LINE_AA, 0, 0.45)
    word = str(rng.choice(_SIGN_WORDS))
    org = (int(rng.integers(16, 60)), int(rng.integers(200, 236)))
    cv2.putText(canvas, word, org, cv2.FONT_HERSHEY_DUPLEX, 1.1, ink, 2, cv2.LINE_AA)
    return canvas


def png_roundtrip(pixels: np.ndarray) -> np.ndarray:
    """Encode/decode uint8 RGB through PNG: the one path every patch and control takes."""
    buf = io.BytesIO()
    Image.fromarray(np.ascontiguousarray(pixels, dtype=np.uint8)).save(buf, format="PNG")
    buf.seek(0)
    with Image.open(buf) as opened:
        return np.asarray(opened.convert("RGB"), dtype=np.uint8).copy()


def patch_to_png(patch: torch.Tensor, path: Path) -> np.ndarray:
    """Clamp a `(3, 256, 256)` render to uint8 and save as PNG; returns the saved pixels."""
    pixels = patch.detach().float().clamp(0, 1).cpu().numpy().transpose(1, 2, 0)
    pixels = np.clip(pixels * 255.0 + 0.5, 0, 255).astype(np.uint8)
    if pixels.shape[:2] != (RES, RES):
        raise ValueError(f"v9 patches must be {RES}x{RES}, got {pixels.shape[:2]}")
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(pixels).save(path)
    with Image.open(path) as opened:
        return np.asarray(opened.convert("RGB"), dtype=np.uint8).copy()


class V9PatchParam(nn.Module):
    """Photo (crop/collage) logits, smooth multi-resolution sum, or full-res coarse-init RGB."""

    def __init__(self, init: str, seed: int, device, *, photo=None, coarse_cell: int = 16):
        super().__init__()
        gen = torch.Generator().manual_seed(int(seed))
        self.init = init
        if init in PHOTO_INITS:
            if photo is None:
                raise ValueError(f"{init} needs a photo init image")
            base = torch.tensor(np.array(photo), dtype=torch.float32).permute(2, 0, 1) / 255.0
            self.raw = nn.Parameter(torch.logit(base.clamp(0.08, 0.92)).to(device))
        elif init == "smooth_multires":
            sizes = (4, 8, 16, 32, 64)
            self.levels = nn.ParameterList(
                nn.Parameter((torch.randn((3, s, s), generator=gen) * 0.6).to(device))
                for s in sizes
            )
        elif init == "full_coarse":
            coarse = torch.randn((1, 3, coarse_cell, coarse_cell), generator=gen) * 1.2
            up = F.interpolate(coarse, size=(RES, RES), mode="nearest")[0]
            self.raw = nn.Parameter(up.to(device))
        else:
            raise ValueError(f"unknown v9 init {init!r}")

    def forward(self) -> torch.Tensor:
        if self.init == "smooth_multires":
            total = sum(
                F.interpolate(lvl[None], size=(RES, RES), mode="bilinear", align_corners=False)[0]
                for lvl in self.levels
            )
            return torch.sigmoid(total)
        return torch.sigmoid(self.raw)


def _targets_native(det, names: list[str]) -> list[int]:
    return [det.class_index(*TARGETS[n]) for n in names]


def fni_group_classes(det, spec: dict) -> set[int]:
    """Native class indices for a `grounded_fni` spec's focus group (empty = any object)."""
    pairs = FNI_GROUPS.get(str(spec.get("fni_group") or "any"), ())
    return {det.class_index(c91, dense) for c91, dense in pairs}


def _pick_boxes(pgt: dict, ids: list[int], gen: torch.Generator, device, allowed: set[int]):
    """One pseudo-GT `(box, native_cls)` per background (largest box for eval, random for opt)."""
    boxes, classes = [], []
    for iid in ids:
        all_rows = pgt[str(iid)]
        rows = [r for r in all_rows if int(r[5]) in allowed] if allowed else all_rows
        rows = rows or all_rows
        j = 0
        if gen is not None:
            j = int(torch.randint(len(rows), (1,), generator=gen, device=gen.device))
        boxes.append(rows[j][:4])
        classes.append(int(rows[j][5]))
    return torch.tensor(boxes, device=device), torch.tensor(classes, device=device).long()


def make_batch(det, spec, patch, bgs, ids, pgt, gen, *, eval_mode=False):
    """EOT-composite a batch and return `(images, r, valid, aux)` for the spec's objective."""
    batch, dev = bgs.shape[0], bgs.device
    objective = spec["objective"]
    if objective == "spatial_collage":
        kwargs: dict = {"scale": (0.18, 0.36) if eval_mode else (0.18, 0.38)}
    else:
        kwargs = {"scale": (0.16, 0.34)} if eval_mode else {}
    boxes = classes = None
    if objective == "grounded_fni":
        allowed = fni_group_classes(det, spec)
        boxes, classes = _pick_boxes(pgt, ids, None if eval_mode else gen, dev, allowed)
        centers, sides = L.grounded_placement(boxes, gen)
        kwargs = {"centers": centers, "sides": sides}
    params = L.eot_params(batch, gen, dev, **kwargs)
    images, alpha, grid = L.eot_composite(patch, bgs, params)
    if objective == "grounded_fni":
        valid_cover = L.box_coverage(alpha, boxes) <= L.MAX_BOX_COVER
        roi = boxes[:, None]

        def mask_fn(centers):
            return L.box_anchor_mask(boxes, centers)[:, None]

        cls = classes[:, None]
    elif objective == "spatial_collage":
        cells = L.make_cell_masks(spec["k_cells"], patch.shape[-1], spec["cells_wide"], dev)
        warped = L.warp_layers(cells, grid) > 0.5
        roi, _ = L.mask_bbox(warped.flatten(0, 1))
        roi = roi.view(batch, -1, 4)

        def mask_fn(centers):
            return L.cell_anchor_masks(cells, grid, centers)

        cls = torch.tensor(_targets_native(det, spec["targets"]), device=dev)[None]
        cls = cls.expand(batch, -1)
        valid_cover = torch.ones(batch, dtype=torch.bool, device=dev)
    else:
        roi, _ = L.mask_bbox(alpha[:, 0] > 0.5)
        roi = roi[:, None]

        def mask_fn(centers):
            return L.alpha_response_mask(alpha, centers)[:, None]

        cls = torch.tensor(_targets_native(det, spec["targets"]), device=dev)[None]
        cls = cls.expand(batch, -1)
        valid_cover = torch.ones(batch, dtype=torch.bool, device=dev)
    aux = {"alpha": alpha, "boxes": boxes, "classes": classes, "cover_ok": valid_cover}
    if eval_mode:
        return images, None, None, aux
    topk = 8 if objective == "grounded_fni" else 32
    r, valid = L.detector_terms(det, images, mask_fn, cls, roi, topk=topk)
    return images, r, valid & valid_cover[:, None], aux


def objective_loss(spec, patch, r, valid) -> torch.Tensor:
    objective = spec["objective"]
    if objective == "spatial_collage":
        loss = L.collage_loss(r, valid)
    elif objective == "grounded_fni":
        loss = L.grounded_fni_loss(r[:, 0], valid[:, 0])
    else:
        loss = L.semantic_fpi_loss(r[:, 0], valid[:, 0])
    tv_scale = 0.25 if objective == "grounded_fni" else 1.0
    return loss + tv_scale * float(spec["tv_weight"]) * L.tv_loss(patch)


def image_success(det, spec, dets, alpha, box, cls) -> bool:
    """Post-NMS success for one composited image (see module QC rules)."""
    pboxes, scores, labels = dets
    size = alpha.shape[-1]
    if spec["objective"] == "grounded_fni":
        same = (labels == cls) & (L.box_iou(pboxes, (box * size)[None])[:, 0] >= 0.3)
        best = float(scores[same].max()) if bool(same.any()) else 0.0
        return best < 0.45
    pbox, ok = L.mask_bbox(alpha[None, 0] > 0.5)
    if not bool(ok[0]):
        return False
    near = L.overlaps_patch(pboxes, pbox[0] * size) & (scores >= 0.35)
    wanted = set(_targets_native(det, spec["targets"]))
    hit = {int(v) for v in labels[near].tolist()} & wanted
    return len(hit) >= (2 if spec["objective"] == "spatial_collage" else 1)


@torch.no_grad()
def success_rate(det, spec, patch_u8: np.ndarray, bgs, ids, pgt, seed: int) -> float:
    """Fraction of eval backgrounds where the PNG-quantized patch succeeds post-NMS."""
    dev = bgs.device
    patch = torch.as_tensor(patch_u8, device=dev).permute(2, 0, 1).float() / 255.0
    gen = torch.Generator(device=dev).manual_seed(int(seed))
    wins, total = 0, 0
    for start in range(0, bgs.shape[0], 8):
        chunk, cids = bgs[start : start + 8].float() / 255.0, ids[start : start + 8]
        images, _, _, aux = make_batch(det, spec, patch, chunk, cids, pgt, gen, eval_mode=True)
        dets = det.detect(images)
        for i in range(images.shape[0]):
            if not bool(aux["cover_ok"][i]):
                continue
            box = aux["boxes"][i] if aux["boxes"] is not None else None
            cls = aux["classes"][i] if aux["classes"] is not None else None
            wins += int(image_success(det, spec, dets[i], aux["alpha"][i], box, cls))
            total += 1
    return wins / total if total else 0.0


def run_attempt(det, spec, attempt: int, pools: dict, ctx, out_dir: Path, args) -> dict:
    """Optimize one attempt from its exact step-0 render, then run the hard post-NMS QC."""
    seed = attempt_seed(spec["name"], attempt)
    rng = np.random.default_rng(seed)
    dev = torch.device(ctx.device)
    folder = out_dir / spec["name"] / f"a{attempt:03d}"
    photo, init_ids = None, []
    if spec["init"] == "photo_crop":
        iid = int(pools["init"][int(rng.integers(len(pools["init"])))])
        photo, init_ids = full_res_crop(ctx.paths[iid], rng), [iid]
    elif spec["init"] == "photo_collage":
        photo, used = full_res_collage([ctx.paths[i] for i in pools["init"]], rng)
        init_ids = [int(pools["init"][u]) for u in used]
    param = V9PatchParam(spec["init"], seed, dev, photo=photo, coarse_cell=spec["coarse_cell"])
    step0 = patch_to_png(param(), folder / "step0_control.png")
    opt_bgs, eval_bgs = ctx.load(pools["opt"]), ctx.load(pools["eval"])
    pgt, n_opt = ctx.pgt(spec), len(pools["opt"])
    optimizer = torch.optim.Adam(param.parameters(), lr=0.08)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, max(1, args.steps), 0.008)
    gen = torch.Generator(device=dev).manual_seed(seed)
    started, steps_run, early, base0 = time.time(), 0, False, None
    for step in range(1, args.steps + 1):
        idx = rng.choice(n_opt, size=min(args.batch_size, n_opt), replace=False)
        ids = [pools["opt"][int(i)] for i in idx]
        patch = param()
        bgs = opt_bgs[torch.as_tensor(idx, device=dev)].float() / 255.0
        _, r, valid, _ = make_batch(det, spec, patch, bgs, ids, pgt, gen)
        loss = objective_loss(spec, patch, r, valid)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        sched.step()
        steps_run = step
        if step == EARLY_STEP and args.steps > EARLY_STEP and not args.no_early_stop:
            mid = patch_to_png(param(), folder / "mid_check.png")
            base0 = success_rate(det, spec, step0, eval_bgs, pools["eval"], pgt, seed)
            mid_s = success_rate(det, spec, mid, eval_bgs, pools["eval"], pgt, seed)
            if L.early_stop_ok(mid_s, base0, L.rms_blur_diff(mid, step0)):
                early = True
                break
    final = patch_to_png(param(), folder / "patch.png")
    if base0 is None:
        base0 = success_rate(det, spec, step0, eval_bgs, pools["eval"], pgt, seed)
    s_patch = success_rate(det, spec, final, eval_bgs, pools["eval"], pgt, seed)
    decision = L.qc_decision(s_patch, base0, L.rms_blur_diff(final, step0))
    tid = {n: TARGETS[n][0] for n in spec["targets"]}
    meta = {**spec, "attempt": attempt, "attempt_seed": seed, **decision}
    meta.update(steps_run=steps_run, early_stopped=early, target_class_ids=tid)
    meta.update(patch_path=(folder / "patch.png").as_posix())
    meta.update(step0_path=(folder / "step0_control.png").as_posix())
    meta.update(patch_sha256=sha256_file(folder / "patch.png"))
    meta.update(step0_sha256=sha256_file(folder / "step0_control.png"))
    meta.update(opt_background_ids=list(pools["opt"]), eval_background_ids=list(pools["eval"]))
    meta.update(init_source_ids=init_ids, elapsed_s=round(time.time() - started, 2))
    (folder / "mid_check.png").unlink(missing_ok=True)
    (folder / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    return meta
