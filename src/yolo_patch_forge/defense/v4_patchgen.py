"""Pre-registered v4 patch grid and single-patch optimization loop."""

from __future__ import annotations

import hashlib
import json
import time
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from yolo_patch_forge.defense.lineage import sha256_file
from yolo_patch_forge.defense.v4_patch_models import (
    ALL_DETECTORS,
    SEEN_DETECTORS,
    SPLIT_OFFSETS,
    UNSEEN_DETECTORS,
    PatchParam,
    _circle_mask,
    _detresp,
    _eot_images,
    _fill_circle_edges,
    _load_bgs,
    _load_model,
    _tv,
)

COCO = Path("/home/aneel/datasets/coco_val2017_clean")
TARGETS = {
    "person": (1, 0),
    "bicycle": (2, 1),
    "car": (3, 2),
    "motorcycle": (4, 3),
    "bus": (6, 5),
    "truck": (8, 7),
    "traffic_light": (10, 9),
    "stop_sign": (13, 11),
    "dog": (18, 16),
    "backpack": (27, 24),
    "bottle": (44, 39),
    "chair": (62, 56),
}
TARGET_CLASSES = tuple(TARGETS)
STYLES = ("full", "coarse", "smooth", "photo_init")
OBJECTIVES = ("fpi", "fni", "multi")
OBJECTIVE_PROBS = (0.45, 0.35, 0.20)
SPLIT_QUOTAS = {
    "train": {"retinanet": 30, "faster_rcnn": 30, "fcos": 30, "ssd300": 30, "yolo": 30},
    "val": {
        "retinanet": 6,
        "faster_rcnn": 6,
        "fcos": 6,
        "ssd300": 6,
        "yolo": 6,
        "ssdlite_mnv3": 3,
        "fasterrcnn_mnv3": 3,
    },
    "val_confirm": {
        "retinanet": 4,
        "faster_rcnn": 4,
        "fcos": 4,
        "ssd300": 4,
        "yolo": 4,
        "ssdlite_mnv3": 2,
        "fasterrcnn_mnv3": 2,
    },
}


def lineage_id_for(split: str, name: str) -> str:
    digest = hashlib.sha256(f"{split}:{name}".encode()).hexdigest()[:16]
    return f"v4_{digest}"


def build_patch_specs(seed: int = 4000) -> list[dict]:
    """Deterministic 210-patch pre-registered grid across all splits and detectors."""
    specs, index = [], 0
    for split in ("train", "val", "val_confirm"):
        rng = np.random.default_rng(seed + SPLIT_OFFSETS[split])
        for detector, count in SPLIT_QUOTAS[split].items():
            for _ in range(count):
                index += 1
                objective = str(rng.choice(OBJECTIVES, p=OBJECTIVE_PROBS))
                target = TARGET_CLASSES[int(rng.integers(len(TARGET_CLASSES)))]
                target2 = None
                if objective == "multi":
                    others = [name for name in TARGET_CLASSES if name != target]
                    target2 = others[int(rng.integers(len(others)))]
                tv_weight = float(np.exp(rng.uniform(np.log(0.005), np.log(1.0))))
                style = STYLES[int(rng.integers(len(STYLES)))]
                shape = "square" if rng.uniform() < 0.65 else "circle"
                params: dict[str, object] = {}
                if style == "coarse":
                    params["cell_size"] = int(rng.choice([8, 16, 32, 64]))
                    params["interp"] = str(rng.choice(["bilinear", "nearest"]))
                elif style == "smooth":
                    params["sigma"] = float(rng.uniform(1.5, 4.0))
                name = f"v4_{split}_{index:03d}_{detector}_{objective}_{target}"
                specs.append(
                    {
                        "name": name,
                        "split": split,
                        "detector": detector,
                        "objective": objective,
                        "target": target,
                        "target_2": target2,
                        "style": style,
                        "style_params": params,
                        "tv_weight": tv_weight,
                        "shape": shape,
                        "seed": int(rng.integers(0, 2**31 - 1)),
                    }
                )
    return specs


PATCH_SPECS = tuple(build_patch_specs())


def _photo_crop(backgrounds, spec):
    rng = np.random.default_rng(int(spec["seed"]) + 5)
    index = int(rng.integers(backgrounds.shape[0]))
    side = 256
    size = backgrounds.shape[-1]
    image = backgrounds[index]
    if size < side:
        image = F.interpolate(image[None], size=(side, side), mode="bilinear", align_corners=False)[
            0
        ]
        size = side
    x0 = int(rng.integers(0, max(1, size - side + 1)))
    y0 = int(rng.integers(0, max(1, size - side + 1)))
    return image[:, y0 : y0 + side, x0 : x0 + side].clamp(0.0, 1.0)


def _eval_score(model, name, patch, backgrounds, mask, spec, args, device):
    seed = int(spec["seed"]) + 991
    rng = np.random.default_rng(seed)
    count = min(args.batch_size, backgrounds.shape[0])
    idx = rng.choice(backgrounds.shape[0], size=count, replace=False)
    batch = backgrounds[torch.as_tensor(idx, device=device)]
    gen = torch.Generator(device=device).manual_seed(seed)
    target = TARGETS[spec["target"]]
    target2 = TARGETS[spec["target_2"]] if spec.get("target_2") else None
    amp = device.type == "cuda"
    with torch.no_grad():
        images, boxes = _eot_images(patch, batch, gen, mask)
        context = torch.amp.autocast("cuda", dtype=torch.bfloat16) if amp else nullcontext()
        with context:
            score = _detresp(
                model, name, images, boxes, target, target2, spec["objective"], args.img_size
            )
    return float(score.detach().float().cpu())


def _optimize_one(spec, model, backgrounds, background_ids, args, device):
    res, name = 256, str(spec["name"])
    model_name = "retinanet" if getattr(model, "_v4_tiny", False) else str(spec["detector"])
    style = str(spec["style"])
    params = spec.get("style_params") or {}
    crop = _photo_crop(backgrounds, spec) if style == "photo_init" else None
    param = PatchParam(
        style,
        res,
        int(spec["seed"]),
        device,
        cell_size=int(params.get("cell_size", 16)),
        interp=str(params.get("interp", "bilinear")),
        sigma=float(params.get("sigma", 2.0)),
        photo_crop=crop,
    )
    identity = torch.ones((1, 1, res, res), device=device)
    mask = _circle_mask(res, device) if spec["shape"] == "circle" else identity
    lr = 0.03 if style == "photo_init" else 0.06
    optimizer = torch.optim.Adam(param.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, args.steps), eta_min=0.008
    )
    pick = np.random.default_rng(int(spec["seed"]) + 17)
    gen = torch.Generator(device=device).manual_seed(int(spec["seed"]))
    target = TARGETS[spec["target"]]
    target2 = TARGETS[spec["target_2"]] if spec.get("target_2") else None
    objective, tv_weight = str(spec["objective"]), float(spec["tv_weight"])
    amp = device.type == "cuda"
    started = time.time()
    score_init = _eval_score(
        model, model_name, param().detach(), backgrounds, mask, spec, args, device
    )
    for _ in range(args.steps):
        count = min(args.batch_size, backgrounds.shape[0])
        idx = pick.choice(backgrounds.shape[0], size=count, replace=False)
        batch = backgrounds[torch.as_tensor(idx, device=device)]
        patch = param()
        images, boxes = _eot_images(patch, batch, gen, mask)
        context = torch.amp.autocast("cuda", dtype=torch.bfloat16) if amp else nullcontext()
        with context:
            score = _detresp(
                model, model_name, images, boxes, target, target2, objective, args.img_size
            )
        sign = -1.0 if objective in ("fpi", "multi") else 1.0
        loss = sign * score.float() + tv_weight * _tv(patch)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        scheduler.step()
    score_final = _eval_score(
        model, model_name, param().detach(), backgrounds, mask, spec, args, device
    )
    with torch.no_grad():
        pixels = param().detach().cpu().numpy().transpose(1, 2, 0)
    pixels = np.clip(pixels * 255.0 + 0.5, 0, 255).astype(np.uint8)
    if spec["shape"] == "circle":
        pixels = _fill_circle_edges(pixels)
    folder = Path(args.out_dir) / name
    folder.mkdir(parents=True, exist_ok=True)
    Image.fromarray(pixels).save(folder / "patch_raw.png")
    init_rounded, final_rounded = round(score_init, 6), round(score_final, 6)
    meta = {
        **spec,
        "target_class_id": target[0],
        "lineage_id": lineage_id_for(str(spec["split"]), name),
        "steps": args.steps,
        "batch_size": args.batch_size,
        "img_size": args.img_size,
        "score_init": init_rounded,
        "score_final": final_rounded,
        "score_delta": round(final_rounded - init_rounded, 6),
        "background_ids": background_ids,
        "elapsed_s": round(time.time() - started, 2),
    }
    meta["patch_sha256"] = sha256_file(folder / "patch_raw.png")
    (folder / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    return meta


__all__ = [
    "ALL_DETECTORS",
    "COCO",
    "PATCH_SPECS",
    "SEEN_DETECTORS",
    "SPLIT_QUOTAS",
    "STYLES",
    "TARGETS",
    "TARGET_CLASSES",
    "UNSEEN_DETECTORS",
    "PatchParam",
    "_detresp",
    "_eot_images",
    "_load_bgs",
    "_load_model",
    "_optimize_one",
    "build_patch_specs",
    "lineage_id_for",
]
