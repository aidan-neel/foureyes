"""Generate 28 non-YOLO adversarial patches for defense v3 cross-architecture evaluation."""

from __future__ import annotations

import argparse
import json
import time
from contextlib import nullcontext
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision.models import detection

from yolo_patch_forge.data.datasets import SceneDataset, load_image_tensor
from yolo_patch_forge.defense.lineage import sha256_file

COCO = Path("/home/aneel/datasets/coco_val2017_clean")

_NAMES = "person,car,stop_sign,bottle,chair,dog,clock,umbrella,backpack,potted_plant,teddy_bear"
_IDS = (1, 3, 13, 44, 62, 18, 85, 28, 27, 64, 88)
TARGET_LABELS = dict(zip(_NAMES.split(","), _IDS, strict=True))
DETS = {"frcnn50": "fasterrcnn_resnet50_fpn_v2", "frcnnmob": "fasterrcnn_mobilenet_v3_large_fpn"}
DETS.update(ssd300="ssd300_vgg16", ssdlite="ssdlite320_mobilenet_v3_large")
DETS.update(fcos="fcos_resnet50_fpn", retina="retinanet_resnet50_fpn_v2")
_ROWS = """
ca_train_01_frcnn50_fpi_person train frcnn50 fpi person circle raw 0.02 7001
ca_train_02_frcnn50_fpi_stop train frcnn50 fpi stop_sign square pyramid 0.04 7002
ca_train_03_frcnn50_fpi_bottle train frcnn50 fpi bottle circle pyramid 0.06 7003
ca_train_04_frcnn50_fni_person train frcnn50 fni person square raw 0.01 7004
ca_train_05_frcnn50_fni_car train frcnn50 fni car circle pyramid 0.03 7005
ca_train_06_frcnnmob_fpi_chair train frcnnmob fpi chair circle raw 0.02 7006
ca_train_07_frcnnmob_fpi_dog train frcnnmob fpi dog square pyramid 0.05 7007
ca_train_08_frcnnmob_fni_person train frcnnmob fni person square raw 0.008 7008
ca_train_09_frcnnmob_fni_backpack train frcnnmob fni backpack circle pyramid 0.03 7009
ca_train_10_ssd300_fpi_clock train ssd300 fpi clock circle raw 0.005 7010
ca_train_11_ssd300_fpi_umbrella train ssd300 fpi umbrella square pyramid 0.04 7011
ca_train_12_ssd300_fni_person train ssd300 fni person square raw 0.02 7012
ca_train_13_ssd300_fni_car train ssd300 fni car circle pyramid 0.06 7013
ca_train_14_ssdlite_fpi_teddy train ssdlite fpi teddy_bear square raw 0.01 7014
ca_train_15_ssdlite_fpi_plant train ssdlite fpi potted_plant circle pyramid 0.05 7015
ca_train_16_ssdlite_fni_person train ssdlite fni person circle raw 0.02 7016
ca_train_17_ssdlite_fni_chair train ssdlite fni chair square pyramid 0.08 7017
ca_train_18_fcos_fpi_dog train fcos fpi dog circle raw 0.03 7018
ca_train_19_fcos_fpi_stop train fcos fpi stop_sign square pyramid 0.06 7019
ca_train_20_fcos_fni_person train fcos fni person circle pyramid 0.01 7020
ca_val_01_retina_fpi_person val retina fpi person circle raw 0.02 8001
ca_val_02_retina_fni_car val retina fni car square pyramid 0.04 8002
ca_confirm_01_retina_fpi_bottle val_confirm retina fpi bottle square pyramid 0.03 8003
ca_confirm_02_retina_fni_person val_confirm retina fni person circle raw 0.015 8004
ca_val_03_frcnn50_fpi_chair val frcnn50 fpi chair circle pyramid 0.03 8005
ca_confirm_03_frcnn50_fni_dog val_confirm frcnn50 fni dog square raw 0.02 8006
ca_val_04_ssd300_fpi_umbrella val ssd300 fpi umbrella square raw 0.02 8007
ca_confirm_04_ssd300_fni_person val_confirm ssd300 fni person circle pyramid 0.04 8008
"""


def _parse(row):
    v = row.split()
    out = {"name": v[0], "split": v[1], "detector": DETS[v[2]]}
    out.update(objective=v[3], target=v[4], shape=v[5], param_style=v[6])
    out.update(tv_weight=float(v[7]), seed=int(v[8]))
    return out


PATCH_SPECS = tuple(_parse(row) for row in _ROWS.strip().splitlines())


class PatchParam(torch.nn.Module):
    def __init__(self, style, res, seed, device):
        super().__init__()
        gen = torch.Generator().manual_seed(seed)
        self.res, self.raw = res, None
        self.levels = torch.nn.ParameterList()
        if style == "raw":
            init = torch.rand((3, res, res), generator=gen).clamp(0.03, 0.97)
            self.raw = torch.nn.Parameter(torch.logit(init).to(device))
        else:
            for size in (8, 16, 32, 64):
                init = torch.randn((3, size, size), generator=gen) * 0.4
                self.levels.append(torch.nn.Parameter(init.to(device)))

    def forward(self):
        if self.raw is not None:
            return torch.sigmoid(self.raw)
        tot = torch.zeros((3, self.res, self.res), device=self.levels[0].device)
        for lv, wt in zip(self.levels, (0.45, 0.35, 0.25, 0.2), strict=True):
            tot = (
                tot
                + wt
                * F.interpolate(
                    lv[None], size=(self.res, self.res), mode="bicubic", align_corners=False
                )[0]
            )
        return torch.sigmoid(tot)


def _flist(features):
    if isinstance(features, dict):
        return list(features.values())
    return list(features) if isinstance(features, (list, tuple)) else [features]


def _rweights(feats, boxes):
    out = []
    for feat in feats:
        h, w = feat.shape[-2:]
        xs = torch.linspace(0, 1, w + 1, device=boxes.device)
        ys = torch.linspace(0, 1, h + 1, device=boxes.device)
        wx = (xs[1:][None, :] > boxes[:, 0:1]) & (xs[:-1][None, :] < boxes[:, 2:3])
        wy = (ys[1:][None, :] > boxes[:, 1:2]) & (ys[:-1][None, :] < boxes[:, 3:4])
        out.append((wy[:, :, None] & wx[:, None, :]).float())
    return out


def _response(logits, mask):
    masked = logits.float().masked_fill(mask <= 0, -1e4)
    count = mask.float().sum(dim=1).clamp_min(1.0)
    return (torch.logsumexp(masked, dim=1) - torch.log(count)).mean()


def _detresp(model, name, images, boxes, target, objective, size):
    dev = images.device
    mean = torch.as_tensor(model.transform.image_mean, device=dev)[None, :, None, None]
    std = torch.as_tensor(model.transform.image_std, device=dev)[None, :, None, None]
    raw = model.backbone((images - mean) / std)
    feats, weights = _flist(raw), _rweights(_flist(raw), boxes)
    if name.startswith("fasterrcnn"):
        rpn = model.rpn.head(feats)[0]
        logits = [lvl.permute(0, 2, 3, 1).reshape(lvl.shape[0], -1) for lvl in rpn]
        masks = []
        for lvl, wt in zip(rpn, weights, strict=True):
            b, a, h, w = lvl.shape
            masks.append(wt.unsqueeze(-1).expand(b, h, w, a).reshape(b, -1))
        rpn_score = _response(torch.cat(logits, 1), torch.cat(masks, 1))
        pb = boxes * size
        cx, cy = (pb[:, 0] + pb[:, 2]) / 2, (pb[:, 1] + pb[:, 3]) / 2
        hw, hh = (pb[:, 2] - pb[:, 0]).clamp_min(8) / 2, (pb[:, 3] - pb[:, 1]).clamp_min(8) / 2
        scales = torch.tensor([1.0, 1.25, 0.8], device=dev)
        w_s, h_s = hw[:, None] * scales[None], hh[:, None] * scales[None]
        x1, y1 = (cx[:, None] - w_s).clamp(0, size - 1), (cy[:, None] - h_s).clamp(0, size - 1)
        x2, y2 = (cx[:, None] + w_s).clamp(2, size), (cy[:, None] + h_s).clamp(2, size)
        prop_all = torch.stack([x1, y1, x2, y2], -1)
        props = [prop_all[i] for i in range(boxes.shape[0])]
        fmap = raw if isinstance(raw, dict) else {str(i): f for i, f in enumerate(feats)}
        pooled = model.roi_heads.box_roi_pool(fmap, props, [(size, size)] * boxes.shape[0])
        cls = model.roi_heads.box_predictor.cls_score(model.roi_heads.box_head(pooled))
        cls = cls.reshape(boxes.shape[0], -1, 91)
        logits = cls[..., target] if objective == "fpi" else cls[..., 1:].max(-1).values
        roi = (torch.logsumexp(logits, 1) - np.log(3)).mean()
        return 0.5 * (rpn_score + roi)
    cls = model.head(feats)["cls_logits"]
    anchors = model.anchor_generator.num_anchors_per_location()
    if len(anchors) != len(feats):
        anchors = [anchors[0]] * len(feats)
    masks = []
    for wt, feat, anchor in zip(weights, feats, anchors, strict=True):
        masks.append(
            wt.unsqueeze(-1)
            .expand(-1, feat.shape[-2], feat.shape[-1], anchor)
            .reshape(wt.shape[0], -1)
        )
    mask = torch.cat(masks, 1)
    if mask.shape[1] != cls.shape[1]:
        mask = torch.ones((boxes.shape[0], cls.shape[1]), device=dev)
    scores = cls[..., target] if objective == "fpi" else cls[..., 1:].max(dim=-1).values
    return _response(scores, mask)


def _eot_images(patch, backgrounds, gen, shape_mask):
    batch, _, size, _ = backgrounds.shape
    dev = patch.device

    def u(lo, hi):
        return torch.empty(batch, device=dev).uniform_(lo, hi, generator=gen)

    axis = torch.linspace(-1, 1, size, device=dev)
    gy, gx = torch.meshgrid(axis, axis, indexing="ij")
    gx, gy = gx[None].expand(batch, -1, -1), gy[None].expand(batch, -1, -1)
    scale, aspect = u(0.06, 0.35), u(0.8, 1.25)
    sx, sy = scale * torch.sqrt(aspect), scale / torch.sqrt(aspect)
    cx, cy = u(0.18, 0.82), u(0.18, 0.82)
    rot, shear = u(-180.0, 180.0) * np.pi / 180, u(-0.15, 0.15)
    kx, ky = u(-0.12, 0.12), u(-0.12, 0.12)
    px = (gx - (cx * 2 - 1)[:, None, None]) / sx[:, None, None]
    py = (gy - (cy * 2 - 1)[:, None, None]) / sy[:, None, None]
    ca, sa = torch.cos(rot), torch.sin(rot)
    qy = -px * sa[:, None, None] + py * ca[:, None, None]
    qx = px * ca[:, None, None] + py * sa[:, None, None] + shear[:, None, None] * qy
    denom = (1.0 + kx[:, None, None] * qx + ky[:, None, None] * qy).clamp_min(0.25)
    grid = torch.stack([qx / denom, qy / denom], dim=-1)
    src_p = (patch * shape_mask[0])[None].expand(batch, -1, -1, -1)
    sampled = F.grid_sample(src_p, grid, mode="bilinear", padding_mode="border", align_corners=True)
    alpha = F.grid_sample(
        shape_mask.expand(batch, -1, -1, -1),
        grid,
        mode="bilinear",
        padding_mode="zeros",
        align_corners=True,
    )
    contrast = torch.empty(batch, 1, 1, 1, device=dev).uniform_(0.7, 1.3, generator=gen)
    bright = torch.empty(batch, 1, 1, 1, device=dev).uniform_(0.75, 1.25, generator=gen)
    gain = torch.empty(batch, 3, 1, 1, device=dev).uniform_(0.85, 1.15, generator=gen)
    sampled = ((sampled - 0.5) * contrast + 0.5).clamp(0, 1) * bright * gain
    images = backgrounds * (1.0 - alpha) + sampled * alpha
    hw = sx * (ca.abs() + 0.35 * sa.abs()) + 0.03
    hh = sy * (sa.abs() + 0.35 * ca.abs()) + 0.03
    x1, y1 = (cx - hw).clamp(0, 1), (cy - hh).clamp(0, 1)
    x2, y2 = (cx + hw).clamp(0, 1), (cy + hh).clamp(0, 1)
    boxes = torch.stack([x1, y1, x2, y2], 1)
    return images, boxes


def _circle_mask(res, device):
    axis = torch.linspace(-1, 1, res, device=device)
    gy, gx = torch.meshgrid(axis, axis, indexing="ij")
    return ((gx * gx + gy * gy) <= 0.94).float()[None, None]


def _tv(patch):
    return (patch[:, 1:] - patch[:, :-1]).abs().mean() + (
        patch[:, :, 1:] - patch[:, :, :-1]
    ).abs().mean()


def _fill_circle_edges(patch):
    res = patch.shape[0]
    ys, xs = np.meshgrid(*[np.arange(res, dtype=np.float32)] * 2, indexing="ij")
    c = (res - 1) / 2.0
    dx, dy = xs - c, ys - c
    sc = np.minimum(1.0, (res / 2.0 - 1.5) / np.maximum(np.hypot(dx, dy), 1e-6))
    mx, my = c + dx * sc, c + dy * sc
    return cv2.remap(patch, mx.astype(np.float32), my.astype(np.float32), cv2.INTER_LINEAR)


def _load_bgs(paths, ids, split, args, device):
    rng = np.random.default_rng(7000 if split == "train" else 8000)
    picked = rng.choice(len(ids), size=min(32, len(ids)), replace=False)
    tensors = [load_image_tensor(paths[int(ids[i])], args.img_size)[0][0] for i in picked]
    return torch.stack(tensors).to(device)


def _load_model(name, device, dry_run):
    builder = getattr(detection, name)
    model = builder(weights=None, weights_backbone=None) if dry_run else builder(weights="DEFAULT")
    model.eval()
    model.requires_grad_(False)
    return model.to(device)


def _save_meta(folder, meta):
    (folder / "cross_arch_meta.json").write_text(json.dumps(meta, indent=2) + "\n")


def _optimize_one(spec, model, backgrounds, args, device):
    res, name = 256, str(spec["name"])
    param = PatchParam(str(spec["param_style"]), res, int(spec["seed"]), device)
    its = torch.ones((1, 1, res, res), device=device)
    mask = _circle_mask(res, device) if spec["shape"] == "circle" else its
    optimizer = torch.optim.Adam(param.parameters(), lr=0.04)
    pick = np.random.default_rng(int(spec["seed"]) + 17)
    gen = torch.Generator(device=device).manual_seed(int(spec["seed"]))
    target = TARGET_LABELS[str(spec["target"])]
    det, obj = str(spec["detector"]), str(spec["objective"])
    amp = device.type == "cuda"
    started = time.time()
    for _ in range(args.steps):
        idx = pick.choice(backgrounds.shape[0], size=args.batch_size, replace=False)
        batch = backgrounds[torch.as_tensor(idx, device=device)]
        patch = param()
        images, boxes = _eot_images(patch, batch, gen, mask)
        context = torch.amp.autocast("cuda", dtype=torch.bfloat16) if amp else nullcontext()
        with context:
            score = _detresp(model, det, images, boxes, target, obj, args.img_size)
        loss = (-score if obj == "fpi" else score).float() + float(spec["tv_weight"]) * _tv(patch)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    with torch.no_grad():
        pixels = param().detach().cpu().numpy().transpose(1, 2, 0)
    pixels = np.clip(pixels * 255.0 + 0.5, 0, 255).astype(np.uint8)
    if spec["shape"] == "circle":
        pixels = _fill_circle_edges(pixels)
    folder = Path(args.out_dir) / name
    folder.mkdir(parents=True, exist_ok=True)
    Image.fromarray(pixels).save(folder / "patch_raw.png")
    meta = {**spec, "target_class_id": target, "steps": args.steps}
    sha = sha256_file(folder / "patch_raw.png")
    meta.update(batch_size=args.batch_size, img_size=args.img_size, patch_sha256=sha)
    meta["elapsed_s"] = round(time.time() - started, 2)
    _save_meta(folder, meta)
    return meta


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--coco-dir", type=Path, default=COCO)
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--img-size", type=int, default=512)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--no-resume", dest="resume", action="store_false")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    args.steps = args.steps if args.steps is not None else (3 if args.dry_run else 120)
    args.out_dir = args.out_dir or (
        Path("/tmp/ca_dry") if args.dry_run else args.root / "runs/defense_v3/cross_arch_patches"
    )
    if args.limit is None and args.dry_run:
        args.limit = 1
    root, out = args.root.resolve(), Path(args.out_dir)
    part_path = root / "runs/defense_v2/cache/coco_partition.json"
    partition = json.loads(Path(part_path).read_text())
    manifest_path = root / "runs/defense_v3/split_manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.is_file() else {}
    paths = SceneDataset(args.coco_dir).image_paths()
    device = torch.device(args.device)
    pending = [
        s
        for s in PATCH_SPECS
        if not (args.resume and (out / str(s["name"]) / "patch_raw.png").is_file())
    ]
    if args.limit is not None:
        pending = pending[: args.limit]
    print(f"cross-arch: {len(pending)} patch(es) on {device}")
    backgrounds, grouped = {}, {}
    for spec in pending:
        grouped.setdefault(str(spec["detector"]), []).append(spec)
    for det, det_specs in grouped.items():
        print(f"loading {det} ...")
        model = _load_model(det, device, args.dry_run)
        for spec in det_specs:
            split = str(spec["split"])
            if split not in backgrounds:
                if split == "val" and manifest.get("val_dev_backgrounds"):
                    ids = manifest["val_dev_backgrounds"]
                elif split == "val_confirm" and manifest.get("val_confirm_backgrounds"):
                    ids = manifest["val_confirm_backgrounds"]
                else:
                    ids = partition["train_backgrounds" if split == "train" else "val_backgrounds"]
                backgrounds[split] = _load_bgs(paths, ids, split, args, device)
            meta = _optimize_one(spec, model, backgrounds[split], args, device)
            print(f"  {spec['name']}: {spec['objective']} {spec['target']} {meta['elapsed_s']}s")
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
