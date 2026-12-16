"""Differentiable detector response wiring, EOT, and parametrizations for v4 patches."""

from __future__ import annotations

from types import SimpleNamespace

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torchvision.models import detection

from yolo_patch_forge.data.datasets import load_image_tensor
from yolo_patch_forge.models.yolo_adapter import DifferentiableYOLO

SEEN_DETECTORS = ("retinanet", "faster_rcnn", "fcos", "ssd300", "yolo")
UNSEEN_DETECTORS = ("ssdlite_mnv3", "fasterrcnn_mnv3")
ALL_DETECTORS = SEEN_DETECTORS + UNSEEN_DETECTORS
DETECTOR_MODELS = {
    "retinanet": "retinanet_resnet50_fpn_v2",
    "faster_rcnn": "fasterrcnn_resnet50_fpn_v2",
    "fcos": "fcos_resnet50_fpn",
    "ssd300": "ssd300_vgg16",
    "yolo": "yolo11n.pt",
    "ssdlite_mnv3": "ssdlite320_mobilenet_v3_large",
    "fasterrcnn_mnv3": "fasterrcnn_mobilenet_v3_large_fpn",
}
SPLIT_OFFSETS = {"train": 0, "val": 1000, "val_confirm": 2000}


def _gaussian_kernel(sigma: float, device: torch.device) -> torch.Tensor:
    radius = max(1, int(3.0 * sigma + 0.5))
    axis = torch.arange(-radius, radius + 1, device=device, dtype=torch.float32)
    weights = torch.exp(-0.5 * (axis / sigma) ** 2)
    weights = weights / weights.sum()
    kernel = (weights[:, None] * weights[None, :])[None, None]
    return kernel.expand(3, 1, -1, -1).contiguous()


class PatchParam(nn.Module):
    """Four v4 parametrizations: full RGB, coarse grid, smooth Gaussian, photo init."""

    def __init__(
        self,
        style: str,
        res: int,
        seed: int,
        device: torch.device,
        *,
        cell_size: int = 16,
        interp: str = "bilinear",
        sigma: float = 2.0,
        photo_crop: torch.Tensor | None = None,
    ) -> None:
        super().__init__()
        gen = torch.Generator().manual_seed(seed)
        self.style, self.res, self.interp = style, res, interp
        if style == "coarse":
            init = torch.randn((3, cell_size, cell_size), generator=gen) * 0.5
            self.raw = nn.Parameter(init.to(device))
        elif style == "smooth":
            init = torch.randn((3, res, res), generator=gen) * 0.5
            self.raw = nn.Parameter(init.to(device))
            self.register_buffer("kernel", _gaussian_kernel(sigma, device))
        else:
            if style == "photo_init" and photo_crop is not None:
                init = photo_crop.detach().float().clamp(0.03, 0.97)
            else:
                init = torch.rand((3, res, res), generator=gen).clamp(0.03, 0.97)
            self.raw = nn.Parameter(torch.logit(init).to(device))

    def forward(self) -> torch.Tensor:
        if self.style == "coarse":
            kwargs = {} if self.interp == "nearest" else {"align_corners": False}
            up = F.interpolate(
                self.raw[None], size=(self.res, self.res), mode=self.interp, **kwargs
            )[0]
            return torch.sigmoid(up)
        if self.style == "smooth":
            pad = self.kernel.shape[-1] // 2
            blurred = F.conv2d(self.raw[None], self.kernel, padding=pad, groups=3)[0]
            return torch.sigmoid(blurred)
        return torch.sigmoid(self.raw)


class _TinyTransform:
    image_mean = (0.485, 0.456, 0.406)
    image_std = (0.229, 0.224, 0.225)


class _TinyBackbone(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.conv = nn.Conv2d(3, 8, 16, stride=32, padding=8)

    def forward(self, images: torch.Tensor) -> dict[int, torch.Tensor]:
        return {0: self.conv(images)}


class _TinyHead(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.proj = nn.Conv2d(8, 91, 1)

    def forward(self, features: dict[int, torch.Tensor] | list[torch.Tensor]) -> dict:
        feat = features[0] if isinstance(features, dict) else features[0]
        logits = self.proj(torch.relu(feat)).flatten(2).transpose(1, 2)
        return {"cls_logits": logits}


class _TinyDetector(nn.Module):
    """Fast differentiable dry-run detector with the torchvision detector response interface."""

    _v4_tiny = True

    def __init__(self, device: torch.device) -> None:
        super().__init__()
        self.transform = _TinyTransform()
        self.backbone = _TinyBackbone()
        self.head = _TinyHead()
        self.anchor_generator = SimpleNamespace(num_anchors_per_location=lambda: [1])
        self.eval()
        self.requires_grad_(False)
        self.to(device)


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


def _select_logits(cls, target, target2, objective):
    if objective == "fpi":
        return cls[..., target]
    if objective == "multi":
        return 0.5 * (cls[..., target] + cls[..., target2])
    return cls[..., 1:].max(dim=-1).values


def _detresp(model, name, images, boxes, target, target2, objective, size):
    if name == "yolo":
        raw_boxes, probs = model.forward_raw(images)
        pb = boxes * size
        x1 = torch.maximum(raw_boxes[..., 0], pb[:, 0:1])
        y1 = torch.maximum(raw_boxes[..., 1], pb[:, 1:2])
        x2 = torch.minimum(raw_boxes[..., 2], pb[:, 2:3])
        y2 = torch.minimum(raw_boxes[..., 3], pb[:, 3:4])
        overlap = (x2 - x1).clamp_min(0.0) * (y2 - y1).clamp_min(0.0)
        mask = (overlap > 1e-4).float()
        logits = torch.logit(probs.float().clamp(1e-6, 1.0 - 1e-6))
        t1, t2 = target[1], target2[1] if target2 else None
        if objective == "fpi":
            scores = logits[..., t1]
        elif objective == "multi":
            scores = 0.5 * (logits[..., t1] + logits[..., t2])
        else:
            scores = logits.max(dim=-1).values
        return _response(scores, mask)

    dev = images.device
    mean = torch.as_tensor(model.transform.image_mean, device=dev)[None, :, None, None]
    std = torch.as_tensor(model.transform.image_std, device=dev)[None, :, None, None]
    raw = model.backbone((images - mean) / std)
    feats, weights = _flist(raw), _rweights(_flist(raw), boxes)
    if name.replace("_", "").startswith("fasterrcnn"):
        rpn = model.rpn.head(feats)[0]
        logits = [lvl.permute(0, 2, 3, 1).reshape(lvl.shape[0], -1) for lvl in rpn]
        masks = []
        for lvl, wt in zip(rpn, weights, strict=True):
            b, a, h, w = lvl.shape
            masks.append(wt.unsqueeze(-1).expand(b, h, w, a).reshape(b, -1))
        rpn_score = _response(torch.cat(logits, 1), torch.cat(masks, 1))
        pb = boxes * size
        cx, cy = (pb[:, 0] + pb[:, 2]) / 2, (pb[:, 1] + pb[:, 3]) / 2
        hw = (pb[:, 2] - pb[:, 0]).clamp_min(8) / 2
        hh = (pb[:, 3] - pb[:, 1]).clamp_min(8) / 2
        scales = torch.tensor([1.0, 1.25, 0.8], device=dev)
        w_s, h_s = hw[:, None] * scales[None], hh[:, None] * scales[None]
        x1 = (cx[:, None] - w_s).clamp(0, size - 1)
        y1 = (cy[:, None] - h_s).clamp(0, size - 1)
        x2 = (cx[:, None] + w_s).clamp(2, size)
        y2 = (cy[:, None] + h_s).clamp(2, size)
        prop_all = torch.stack([x1, y1, x2, y2], -1)
        props = [prop_all[i] for i in range(boxes.shape[0])]
        fmap = raw if isinstance(raw, dict) else {str(i): f for i, f in enumerate(feats)}
        pooled = model.roi_heads.box_roi_pool(fmap, props, [(size, size)] * boxes.shape[0])
        cls = model.roi_heads.box_predictor.cls_score(model.roi_heads.box_head(pooled))
        cls = cls.reshape(boxes.shape[0], -1, 91)
        selected = _select_logits(cls, target[0], target2[0] if target2 else None, objective)
        roi = (torch.logsumexp(selected, 1) - np.log(3)).mean()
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
    scores = _select_logits(cls, target[0], target2[0] if target2 else None, objective)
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
    horizontal = (patch[:, 1:] - patch[:, :-1]).abs().mean()
    vertical = (patch[:, :, 1:] - patch[:, :, :-1]).abs().mean()
    return horizontal + vertical


def _fill_circle_edges(patch):
    res = patch.shape[0]
    ys, xs = np.meshgrid(*[np.arange(res, dtype=np.float32)] * 2, indexing="ij")
    center = (res - 1) / 2.0
    dx, dy = xs - center, ys - center
    scale = np.minimum(1.0, (res / 2.0 - 1.5) / np.maximum(np.hypot(dx, dy), 1e-6))
    mx, my = center + dx * scale, center + dy * scale
    return cv2.remap(patch, mx.astype(np.float32), my.astype(np.float32), cv2.INTER_LINEAR)


def _load_bgs(paths, ids, split, args, device):
    rng = np.random.default_rng(4300 + SPLIT_OFFSETS[split])
    count = min(4 if args.dry_run else 32, len(ids))
    picked = rng.choice(len(ids), size=count, replace=False)
    loaded_ids = [int(ids[int(idx)]) for idx in picked]
    tensors = [load_image_tensor(paths[iid], args.img_size, device)[0][0] for iid in loaded_ids]
    return torch.stack(tensors).to(device), loaded_ids


def _load_model(detector, device, args):
    if args.dry_run:
        return _TinyDetector(device)
    if detector == "yolo":
        return DifferentiableYOLO("yolo11n.pt", weights_dir=args.weights_dir, device=str(device))
    builder = getattr(detection, DETECTOR_MODELS[detector])
    model = builder(weights="DEFAULT")
    model.eval()
    model.requires_grad_(False)
    return model.to(device)
