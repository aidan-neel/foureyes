"""Differentiable EOT geometry, warped-alpha response masks, and v9 objective/QC math."""

from __future__ import annotations

import math

import cv2
import numpy as np
import torch
import torch.nn.functional as F

QC_MIN_DELTA = 0.25
QC_MIN_RMS = 0.035
EARLY_STOP_DELTA = 0.40
EARLY_STOP_RMS = 0.045
MAX_BOX_COVER = 0.5
_NEG = -1e4


def cell_layout(k: int, wide: bool = True) -> tuple[int, int]:
    """Grid `(rows, cols)` for `K in {2, 3, 4}` collage cells (3 = a 1x3 or 3x1 strip)."""
    if k == 2:
        return (1, 2) if wide else (2, 1)
    if k == 3:
        return (1, 3) if wide else (3, 1)
    if k == 4:
        return (2, 2)
    raise ValueError(f"spatial collage needs K in {{2, 3, 4}}, got {k}")


def make_cell_masks(k: int, res: int, wide: bool = True, device=None) -> torch.Tensor:
    """One-hot `(K, res, res)` partition of the patch into `rows x cols` cells."""
    rows, cols = cell_layout(k, wide)
    masks = torch.zeros((k, res, res), device=device)
    ys = np.linspace(0, res, rows + 1).round().astype(int)
    xs = np.linspace(0, res, cols + 1).round().astype(int)
    for idx in range(k):
        r, c = divmod(idx, cols)
        masks[idx, ys[r] : ys[r + 1], xs[c] : xs[c + 1]] = 1.0
    return masks


def eot_params(
    batch: int,
    gen: torch.Generator,
    device,
    *,
    centers: torch.Tensor | None = None,
    sides: torch.Tensor | None = None,
    scale: tuple[float, float] = (0.08, 0.34),
    perspective: float = 0.12,
) -> dict[str, torch.Tensor]:
    """Sample per-image affine + perspective + photometric EOT parameters (normalized units)."""

    def u(lo, hi, *shape):
        return torch.empty(batch, *shape, device=device).uniform_(lo, hi, generator=gen)

    side = sides if sides is not None else u(*scale)
    aspect = u(0.8, 1.25)
    ctr = centers if centers is not None else torch.stack([u(0.2, 0.8), u(0.2, 0.8)], 1)
    return {
        "sx": side * torch.sqrt(aspect),
        "sy": side / torch.sqrt(aspect),
        "cx": ctr[:, 0],
        "cy": ctr[:, 1],
        "rot": u(-math.pi, math.pi),
        "shear": u(-0.15, 0.15),
        "kx": u(-perspective, perspective),
        "ky": u(-perspective, perspective),
        "contrast": u(0.7, 1.3, 1, 1, 1),
        "bright": u(0.75, 1.25, 1, 1, 1),
        "gain": u(0.88, 1.12, 3, 1, 1),
    }


def eot_grid(params: dict[str, torch.Tensor], size: int) -> torch.Tensor:
    """Inverse-sampling grid `(B, size, size, 2)` mapping image pixels into patch coords."""
    batch, dev = params["sx"].shape[0], params["sx"].device
    axis = torch.linspace(-1, 1, size, device=dev)
    gy, gx = torch.meshgrid(axis, axis, indexing="ij")
    gx, gy = gx[None].expand(batch, -1, -1), gy[None].expand(batch, -1, -1)

    def v(name):
        return params[name][:, None, None]

    px = (gx - (v("cx") * 2 - 1)) / v("sx")
    py = (gy - (v("cy") * 2 - 1)) / v("sy")
    ca, sa = torch.cos(v("rot")), torch.sin(v("rot"))
    qy = -px * sa + py * ca
    qx = px * ca + py * sa + v("shear") * qy
    denom = (1.0 + v("kx") * qx + v("ky") * qy).clamp_min(0.25)
    return torch.stack([qx / denom, qy / denom], dim=-1)


def warp_layers(layers: torch.Tensor, grid: torch.Tensor) -> torch.Tensor:
    """Warp `(C, H, W)` patch-space layers through the exact EOT grid -> `(B, C, S, S)`."""
    src = layers[None].expand(grid.shape[0], -1, -1, -1)
    return F.grid_sample(src, grid, mode="bilinear", padding_mode="zeros", align_corners=True)


def eot_composite(
    patch: torch.Tensor, backgrounds: torch.Tensor, params: dict[str, torch.Tensor]
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Composite `patch (3, R, R)` onto `backgrounds (B, 3, S, S)`; returns images, alpha, grid."""
    size = backgrounds.shape[-1]
    grid = eot_grid(params, size)
    ones = torch.ones((1, *patch.shape[-2:]), device=patch.device, dtype=patch.dtype)
    alpha = warp_layers(ones, grid)
    sampled = F.grid_sample(
        patch[None].expand(grid.shape[0], -1, -1, -1),
        grid,
        mode="bilinear",
        padding_mode="border",
        align_corners=True,
    )
    sampled = ((sampled - 0.5) * params["contrast"] + 0.5).clamp(0, 1)
    sampled = (sampled * params["bright"] * params["gain"]).clamp(0, 1)
    images = backgrounds * (1.0 - alpha) + sampled * alpha
    return images, alpha, grid


def sample_at_centers(maps: torch.Tensor, centers: torch.Tensor) -> torch.Tensor:
    """Bilinear-sample `(B, C, S, S)` maps at normalized `(N, 2)` xy centers -> `(B, C, N)`."""
    pts = (centers * 2.0 - 1.0)[None, None].expand(maps.shape[0], -1, -1, -1)
    out = F.grid_sample(maps, pts.to(maps.dtype), mode="bilinear", align_corners=False)
    return out[:, :, 0, :]


def alpha_response_mask(alpha: torch.Tensor, centers: torch.Tensor) -> torch.Tensor:
    """Warped-alpha response mask: anchor centers where EOT patch alpha `> 0.5` -> `(B, N)`."""
    return sample_at_centers(alpha, centers)[:, 0] > 0.5


def cell_anchor_masks(
    cell_masks: torch.Tensor, grid: torch.Tensor, centers: torch.Tensor
) -> torch.Tensor:
    """Warp one-hot `(K, R, R)` cell masks through the EOT grid; `(B, K, N)` assignment `> 0.5`."""
    warped = warp_layers(cell_masks, grid)
    return sample_at_centers(warped, centers) > 0.5


def box_anchor_mask(boxes: torch.Tensor, centers: torch.Tensor) -> torch.Tensor:
    """Anchors whose centers fall inside normalized `xyxy` boxes `(B, 4)` -> `(B, N)`."""
    cx, cy = centers[None, :, 0], centers[None, :, 1]
    inside_x = (cx >= boxes[:, 0:1]) & (cx <= boxes[:, 2:3])
    inside_y = (cy >= boxes[:, 1:2]) & (cy <= boxes[:, 3:4])
    return inside_x & inside_y


def masked_lme(
    scores: torch.Tensor, mask: torch.Tensor, topk: int = 8
) -> tuple[torch.Tensor, torch.Tensor]:
    """Top-k log-mean-exp of `(B, N)` raw logits over a boolean mask (avoids -log(N) dilution)."""
    filled = scores.float().masked_fill(~mask, _NEG)
    count = mask.float().sum(dim=1)
    k = min(topk, filled.shape[1])
    top = filled.topk(k, dim=1).values
    k_eff = count.clamp(min=1.0, max=float(k))
    lme = torch.logsumexp(top, dim=1) - torch.log(k_eff)
    valid = count > 0
    return torch.where(valid, lme, torch.zeros_like(lme)), valid


def _valid_mean(values: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    if not bool(valid.any()):
        return values.sum() * 0.0
    return values[valid].mean()


def tv_loss(patch: torch.Tensor) -> torch.Tensor:
    """Anisotropic total variation of a `(3, H, W)` patch."""
    dy = (patch[:, 1:] - patch[:, :-1]).abs().mean()
    dx = (patch[:, :, 1:] - patch[:, :, :-1]).abs().mean()
    return dy + dx


def semantic_fpi_loss(r: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    """Maximize target-class LME over the warped-alpha anchors (minimize its negation)."""
    return -_valid_mean(r, valid)


def collage_loss(r: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    """`-(0.5 mean_k r_k + 0.5 min_k r_k)` per image, averaged over images with every cell hit.

    `r` and `valid` are `(B, K)`; the `min_k` term stops one cell dominating the gradient.
    """
    rows = valid.all(dim=1)
    per = 0.5 * r.mean(dim=1) + 0.5 * r.min(dim=1).values
    return -_valid_mean(per, rows)


def grounded_fni_loss(r: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    """Focus FNI gradient on still-detected pseudo-GT boxes (`softplus(r + 2.5)`)."""
    return _valid_mean(F.softplus(r + 2.5), valid)


def grounded_placement(
    boxes: torch.Tensor,
    gen: torch.Generator,
    *,
    cover: tuple[float, float] = (0.24, 0.46),
    beside_p: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Centers `(B, 2)` and sides `(B,)` placing a patch on or beside each pseudo-GT box.

    Patch area is at most `cover[1]` of the box area, so with the EOT aspect/perspective
    jitter the warped alpha stays under the hard `MAX_BOX_COVER` (checked by `box_coverage`).
    """
    batch, dev = boxes.shape[0], boxes.device
    bw = (boxes[:, 2] - boxes[:, 0]).clamp_min(1e-4)
    bh = (boxes[:, 3] - boxes[:, 1]).clamp_min(1e-4)
    frac = torch.empty(batch, device=dev).uniform_(*cover, generator=gen)
    side = torch.sqrt(frac * bw * bh)
    u = torch.rand((batch, 3), generator=gen, device=dev)
    on_x = boxes[:, 0] + side / 2 + u[:, 0] * (bw - side).clamp_min(0.0)
    on_y = boxes[:, 1] + side / 2 + u[:, 1] * (bh - side).clamp_min(0.0)
    left = u[:, 1] < 0.5
    beside_x = torch.where(left, boxes[:, 0] - 0.1 * side, boxes[:, 2] + 0.1 * side)
    beside = u[:, 2] < beside_p
    cx = torch.where(beside, beside_x, on_x).clamp(0.02, 0.98)
    centers = torch.stack([cx, on_y.clamp(0.02, 0.98)], dim=1)
    return centers, side


def box_coverage(alpha: torch.Tensor, boxes: torch.Tensor) -> torch.Tensor:
    """Fraction of each normalized box `(B, 4)` covered by warped alpha `> 0.5` -> `(B,)`."""
    size = alpha.shape[-1]
    axis = (torch.arange(size, device=alpha.device, dtype=torch.float32) + 0.5) / size
    in_x = (axis[None] >= boxes[:, 0:1]) & (axis[None] <= boxes[:, 2:3])
    in_y = (axis[None] >= boxes[:, 1:2]) & (axis[None] <= boxes[:, 3:4])
    region = in_y[:, :, None] & in_x[:, None, :]
    hit = (alpha[:, 0] > 0.5) & region
    return hit.flatten(1).float().sum(1) / region.flatten(1).float().sum(1).clamp_min(1.0)


def mask_bbox(mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Normalized `xyxy` bounding boxes `(B, 4)` of boolean `(B, S, S)` masks, plus validity."""
    size = mask.shape[-1]
    rows, cols = mask.any(dim=2), mask.any(dim=1)
    idx = torch.arange(size, device=mask.device, dtype=torch.float32)
    big = float(size)
    x1 = torch.where(cols, idx, big).min(1).values
    x2 = torch.where(cols, idx, -1.0).max(1).values + 1
    y1 = torch.where(rows, idx, big).min(1).values
    y2 = torch.where(rows, idx, -1.0).max(1).values + 1
    valid = cols.any(1)
    boxes = torch.stack([x1, y1, x2, y2], 1).clamp(0, size) / size
    return torch.where(valid[:, None], boxes, torch.zeros_like(boxes)), valid


def jitter_boxes(boxes_px: torch.Tensor, size: int) -> torch.Tensor:
    """Three scale-jittered copies `(B, 3, 4)` of pixel boxes for ROI-head logits."""
    cx, cy = (boxes_px[:, 0] + boxes_px[:, 2]) / 2, (boxes_px[:, 1] + boxes_px[:, 3]) / 2
    hw = (boxes_px[:, 2] - boxes_px[:, 0]).clamp_min(8) / 2
    hh = (boxes_px[:, 3] - boxes_px[:, 1]).clamp_min(8) / 2
    scales = torch.tensor([1.0, 1.15, 0.85], device=boxes_px.device)
    ws, hs = hw[:, None] * scales, hh[:, None] * scales
    x1 = (cx[:, None] - ws).clamp(0, size - 2)
    y1 = (cy[:, None] - hs).clamp(0, size - 2)
    x2 = torch.maximum((cx[:, None] + ws).clamp(2, size), x1 + 2)
    y2 = torch.maximum((cy[:, None] + hs).clamp(2, size), y1 + 2)
    return torch.stack([x1, y1, x2, y2], -1)


def rms_blur_diff(patch: np.ndarray, control: np.ndarray, sigma: float = 2.0) -> float:
    """`RMS(gaussian_blur_sigma(patch - control))` on `[0, 1]` RGB floats (uint8 accepted)."""
    a, b = (_unit_float(x) for x in (patch, control))
    if a.shape != b.shape:
        raise ValueError(f"patch/control shape mismatch {a.shape} vs {b.shape}")
    diff = cv2.GaussianBlur(a - b, (0, 0), sigma, borderType=cv2.BORDER_REFLECT)
    return float(np.sqrt(np.mean(diff.astype(np.float64) ** 2)))


def _unit_float(img: np.ndarray) -> np.ndarray:
    arr = np.asarray(img)
    if arr.dtype == np.uint8:
        return arr.astype(np.float32) / 255.0
    return np.clip(arr.astype(np.float32), 0.0, 1.0)


def qc_decision(
    success_patch: float,
    success_step0: float,
    rms: float,
    *,
    min_delta: float = QC_MIN_DELTA,
    min_rms: float = QC_MIN_RMS,
) -> dict[str, float | bool]:
    """Hard post-NMS QC: accept only a `>= min_delta` gain over step 0 and `>= min_rms` change."""
    delta = float(success_patch) - float(success_step0)
    finite = all(math.isfinite(v) for v in (delta, float(rms)))
    accepted = finite and delta >= min_delta - 1e-9 and float(rms) >= min_rms - 1e-9
    return {
        "accepted": bool(accepted),
        "delta_success": round(delta, 6),
        "rms_blur_diff": round(float(rms), 6),
        "success_patch": round(float(success_patch), 6),
        "success_step0": round(float(success_step0), 6),
    }


def early_stop_ok(success_patch: float, success_step0: float, rms: float) -> bool:
    """Mid-run (step 300) early-stop rule: already well past the hard QC bar."""
    decision = qc_decision(
        success_patch, success_step0, rms, min_delta=EARLY_STOP_DELTA, min_rms=EARLY_STOP_RMS
    )
    return bool(decision["accepted"])


def box_iou(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Pairwise IoU between `(N, 4)` and `(M, 4)` xyxy boxes."""
    if a.numel() == 0 or b.numel() == 0:
        return torch.zeros((a.shape[0], b.shape[0]), device=a.device)
    lt = torch.maximum(a[:, None, :2], b[None, :, :2])
    rb = torch.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = (rb - lt).clamp_min(0).prod(-1)
    area_a = (a[:, 2:] - a[:, :2]).clamp_min(0).prod(-1)
    area_b = (b[:, 2:] - b[:, :2]).clamp_min(0).prod(-1)
    return inter / (area_a[:, None] + area_b[None] - inter).clamp_min(1e-9)


def overlaps_patch(boxes: torch.Tensor, patch_box: torch.Tensor, min_iou: float = 0.1):
    """Detections `(N, 4)` with IoU `>= min_iou` to `patch_box (4,)` or center inside it."""
    if boxes.numel() == 0:
        return torch.zeros(0, dtype=torch.bool, device=boxes.device)
    iou = box_iou(boxes, patch_box[None])[:, 0]
    cx, cy = (boxes[:, 0] + boxes[:, 2]) / 2, (boxes[:, 1] + boxes[:, 3]) / 2
    inside = (cx >= patch_box[0]) & (cx <= patch_box[2]) & (cy >= patch_box[1])
    inside = inside & (cy <= patch_box[3])
    return (iou >= min_iou) | inside


DETECTOR_BUILDERS = {
    "retinanet_r50_v2": "retinanet_resnet50_fpn_v2",
    "fcos_r50": "fcos_resnet50_fpn",
    "fasterrcnn_r50_v2": "fasterrcnn_resnet50_fpn_v2",
    "ssd300_vgg16": "ssd300_vgg16",
    "yolo11n": "yolo11n.pt",
}
_YOLO_STRIDES = (8, 16, 32)


def grid_centers(shapes, anchors, device) -> torch.Tensor:
    """Normalized `(N, 2)` anchor centers in torchvision/YOLO `(level, H, W, A)` flatten order."""
    out = []
    for (h, w), count in zip(shapes, anchors, strict=True):
        ys = (torch.arange(int(h), device=device, dtype=torch.float32) + 0.5) / int(h)
        xs = (torch.arange(int(w), device=device, dtype=torch.float32) + 0.5) / int(w)
        gy, gx = torch.meshgrid(ys, xs, indexing="ij")
        pts = torch.stack([gx, gy], -1).reshape(-1, 2)
        out.append(pts.repeat_interleave(int(count), dim=0))
    return torch.cat(out, 0)


class V9Detector:
    """Frozen detector exposing raw per-anchor logits, anchor centers, and post-NMS outputs."""

    def __init__(self, name: str, device, *, tiny: bool = False, weights_dir=None) -> None:
        if name not in DETECTOR_BUILDERS:
            raise ValueError(f"unknown v9 detector {name!r}")
        self.name, self.device, self.size, self.tiny = name, torch.device(device), 512, tiny
        self.kind = "onestage"
        if not tiny and name == "yolo11n":
            self.kind = "yolo"
        elif not tiny and name.startswith("fasterrcnn"):
            self.kind = "frcnn"
        self.net_size = 300 if (name == "ssd300_vgg16" and not tiny) else 512
        if tiny:
            from yolo_patch_forge.defense.v4_patch_models import _TinyDetector

            self.model = _TinyDetector(self.device)
        elif self.kind == "yolo":
            from yolo_patch_forge.models.yolo_adapter import DifferentiableYOLO

            self.model = DifferentiableYOLO(
                "yolo11n.pt", weights_dir=weights_dir, device=str(self.device)
            )
        else:
            from torchvision.models import detection

            model = getattr(detection, DETECTOR_BUILDERS[name])(weights="DEFAULT")
            if name != "ssd300_vgg16":
                model.transform.min_size, model.transform.max_size = (512,), 512
            model.eval().requires_grad_(False)
            self.model = model.to(self.device)

    def class_index(self, coco91: int, dense: int) -> int:
        """Native logit/label index: dense 0-79 for YOLO, COCO-91 category id otherwise."""
        return dense if self.kind == "yolo" else coco91

    def _normalize(self, images: torch.Tensor) -> torch.Tensor:
        t = self.model.transform
        mean = torch.as_tensor(t.image_mean, device=images.device)[None, :, None, None]
        std = torch.as_tensor(t.image_std, device=images.device)[None, :, None, None]
        if images.shape[-1] != self.net_size:
            images = F.interpolate(
                images, size=(self.net_size, self.net_size), mode="bilinear", align_corners=False
            )
        return (images - mean) / std

    def anchor_logits(self, images: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Raw class logits `(B, N, C)` and normalized anchor centers `(N, 2)`."""
        if self.kind == "yolo":
            _, probs = self.model.forward_raw(images)
            size = images.shape[-1]
            shapes = [(size // s, size // s) for s in _YOLO_STRIDES]
            centers = grid_centers(shapes, [1, 1, 1], images.device)
            logits = torch.logit(probs.float().clamp(1e-6, 1.0 - 1e-6))
        else:
            raw = self.model.backbone(self._normalize(images))
            feats = list(raw.values()) if isinstance(raw, dict) else [raw]
            logits = self.model.head(feats)["cls_logits"]
            anchors = list(self.model.anchor_generator.num_anchors_per_location())
            if len(anchors) != len(feats):
                anchors = [anchors[0]] * len(feats)
            centers = grid_centers([f.shape[-2:] for f in feats], anchors, images.device)
        if centers.shape[0] != logits.shape[1]:
            raise ValueError(f"{self.name}: {centers.shape[0]} centers vs {logits.shape[1]} logits")
        return logits, centers

    def frcnn_terms(self, images, roi_boxes, cls_ids):
        """RPN objectness `(B, N)`, centers `(N, 2)`, and ROI LME logits `(B, K)` on boxes."""
        model, batch, k = self.model, images.shape[0], roi_boxes.shape[1]
        raw = model.backbone(self._normalize(images))
        feats = list(raw.values())
        objectness, _ = model.rpn.head(feats)
        obj = torch.cat([lvl.permute(0, 2, 3, 1).reshape(batch, -1) for lvl in objectness], 1)
        anchors = model.rpn.anchor_generator.num_anchors_per_location()
        centers = grid_centers([f.shape[-2:] for f in feats], anchors, images.device)
        size = self.net_size
        props = jitter_boxes(roi_boxes.reshape(-1, 4) * size, size).reshape(batch, k * 3, 4)
        pooled = model.roi_heads.box_roi_pool(raw, list(props), [(size, size)] * batch)
        cls = model.roi_heads.box_predictor.cls_score(model.roi_heads.box_head(pooled))
        cls = cls.reshape(batch, k, 3, -1)
        sel = cls.gather(3, cls_ids[:, :, None, None].expand(batch, k, 3, 1))[..., 0]
        return obj, centers, torch.logsumexp(sel.float(), 2) - math.log(3.0)

    @torch.no_grad()
    def detect(self, images: torch.Tensor, conf: float = 0.05):
        """Post-NMS `(boxes_px, scores, native_labels)` per image in input pixel coordinates."""
        if self.tiny:
            empty = torch.zeros((0, 4), device=images.device)
            none = torch.zeros(0, device=images.device)
            return [(empty, none, none.long()) for _ in range(images.shape[0])]
        if self.kind == "yolo":
            out = []
            for dets in self.model.predict_nms(images, conf_threshold=conf, iou_threshold=0.45):
                rows = [[d.x1, d.y1, d.x2, d.y2] for d in dets]
                out.append(
                    (
                        torch.tensor(rows, device=images.device).reshape(-1, 4),
                        torch.tensor([d.confidence for d in dets], device=images.device),
                        torch.tensor([d.class_id for d in dets], device=images.device).long(),
                    )
                )
            return out
        outs = self.model(list(images))
        return [(o["boxes"], o["scores"], o["labels"]) for o in outs]


def detector_terms(det: V9Detector, images, mask_fn, cls_ids, roi_boxes, *, topk: int = 8):
    """Per-image, per-group `r (B, K)` = LME of target logits over masked anchors, + validity.

    `mask_fn(centers) -> (B, K, N)` selects anchors; `cls_ids (B, K)` are native class indices;
    `roi_boxes (B, K, 4)` normalized boxes feed the Faster R-CNN ROI term
    `0.5 * (RPN objectness LME + ROI logit LME)`.
    """
    if det.kind == "frcnn":
        obj, centers, roi = det.frcnn_terms(images, roi_boxes, cls_ids)
        masks = mask_fn(centers)
        b, k, n = masks.shape
        obj_k = obj[:, None].expand(b, k, n).reshape(b * k, n)
        r_rpn, valid = masked_lme(obj_k, masks.reshape(b * k, n), topk=topk)
        return 0.5 * (r_rpn.view(b, k) + roi), valid.view(b, k)
    scores, centers = det.anchor_logits(images)
    masks = mask_fn(centers)
    b, k, n = masks.shape
    z = scores.gather(2, cls_ids[:, None, :].expand(b, n, k)).permute(0, 2, 1)
    r, valid = masked_lme(z.reshape(b * k, n), masks.reshape(b * k, n), topk=topk)
    return r.view(b, k), valid.view(b, k)
