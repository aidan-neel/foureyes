"""Loss terms and training-time EoT helpers for photoreal FNI/FPI patches."""

from __future__ import annotations

from typing import Literal

import torch
import torch.nn.functional as F

from yolo_patch_forge.attacks import gbuffer_objectives as gobj
from yolo_patch_forge.attacks.losses import Box
from yolo_patch_forge.config import PrinterConfig
from yolo_patch_forge.models.yolo_adapter import Detection, DifferentiableYOLO
from yolo_patch_forge.photoreal.config import (
    CompositeConfig,
    PhotorealBenchConfig,
    PhotorealTrainConfig,
)
from yolo_patch_forge.photoreal.photo_analysis import bbox_iou_xyxy
from yolo_patch_forge.sim3d.isp import apply_printer_model


def epson_paper_white_ref(printer: PrinterConfig, device: torch.device) -> torch.Tensor:
    """Mean deterministic printed reflectance of unprinted white paper."""
    white = torch.ones((1, 3, 4, 4), device=device)
    printed = apply_printer_model(white, printer, None, deterministic=True)
    return printed.mean(dim=(2, 3), keepdim=True).clamp_min(0.1)


def compute_ink_coverage(
    reflectance_lin: torch.Tensor, paper_white: torch.Tensor | None = None
) -> tuple[torch.Tensor, torch.Tensor]:
    """Physical CMYK and luminance ink coverage of linear print reflectance."""
    white = reflectance_lin.new_tensor(0.88) if paper_white is None else paper_white
    rho = (reflectance_lin / white.to(reflectance_lin)).clamp(0.0, 1.0)
    ink_luma = (
        (1.0 - (0.2126 * rho[:, 0] + 0.7152 * rho[:, 1] + 0.0722 * rho[:, 2]))
        .clamp(0.0, 1.0)
        .mean()
    )
    c = (1.0 - rho[:, 0]).clamp(0.0, 1.0)
    m = (1.0 - rho[:, 1]).clamp(0.0, 1.0)
    y = (1.0 - rho[:, 2]).clamp(0.0, 1.0)
    k = torch.minimum(torch.minimum(c, m), y)
    ink_px = (k + 0.5 * ((c - k) + (m - k) + (y - k))).clamp(0.0, 1.0)
    return ink_px.mean(), ink_luma


def compute_ink_budget_loss(
    reflectance_lin: torch.Tensor,
    budget: float | None,
    weight: float,
    *,
    metric: Literal["cmyk", "luma"] = "cmyk",
    paper_white: torch.Tensor | None = None,
) -> tuple[torch.Tensor, float, float]:
    """Hinge-barrier ink budget loss plus exact CMYK and luma coverage values."""
    ink_cmyk, ink_luma = compute_ink_coverage(reflectance_lin, paper_white)
    cmyk_value = float(ink_cmyk.item())
    luma_value = float(ink_luma.item())
    if budget is None or weight <= 0.0:
        return reflectance_lin.new_tensor(0.0), cmyk_value, luma_value

    coverage = ink_cmyk if metric == "cmyk" else ink_luma
    excess = F.relu(coverage - budget)
    loss = weight * (excess + 4.0 * excess.pow(2))
    return loss, cmyk_value, luma_value


def _fni_target_anchor_mask(boxes: torch.Tensor, target_boxes: list[Box]) -> torch.Tensor:
    gt = boxes.new_tensor(target_boxes)
    size = (gt[:, 2:] - gt[:, :2]).clamp_min(1.0)
    grown = torch.cat((gt[:, :2] - 0.15 * size, gt[:, 2:] + 0.15 * size), dim=1)
    centers = 0.5 * (boxes[..., 0:2] + boxes[..., 2:4]).detach()
    inside = ((centers >= grown[:, None, :2]) & (centers <= grown[:, None, 2:])).all(dim=2)
    inside[~inside.any(dim=1)] = True

    return inside


def _gt_box_iou(boxes: torch.Tensor, target_boxes: list[Box]) -> torch.Tensor:
    """Per-anchor IoU with each image's GT person box."""
    candidate = boxes.detach()
    gt = boxes.new_tensor(target_boxes)
    inter = (
        torch.minimum(candidate[..., 2:], gt[:, None, 2:])
        - torch.maximum(candidate[..., :2], gt[:, None, :2])
    ).clamp_min(0.0)
    inter_area = inter[..., 0] * inter[..., 1]
    candidate_area = ((candidate[..., 2:] - candidate[..., :2]).clamp_min(0.0)).prod(dim=-1)
    gt_area = ((gt[:, 2:] - gt[:, :2]).clamp_min(0.0)).prod(dim=-1)[:, None]

    return inter_area / (candidate_area + gt_area - inter_area).clamp_min(1e-6)


def _gt_matched_anchor_mask(
    boxes: torch.Tensor, target_boxes: list[Box], iou_thresh: float
) -> torch.Tensor:
    """Anchors whose box matches the GT person at `iou_thresh`, the person term's matching rule."""
    return _gt_box_iou(boxes, target_boxes) >= iou_thresh


def compute_pre_nms_vanishing_fni_loss(
    class_probs: torch.Tensor,
    boxes: torch.Tensor,
    target_boxes: list[Box],
    target_class_id: int = 0,
    *,
    iou_thresh: float = 0.10,
    hinge_thresh: float = 0.10,
    topk: int = 64,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Suppress every pre-NMS person candidate overlapping the target at all FPN scales."""
    overlap = _gt_matched_anchor_mask(boxes, target_boxes, iou_thresh) | _fni_target_anchor_mask(
        boxes, target_boxes
    )

    p_cand = class_probs[:, :, target_class_id].masked_fill(~overlap, 0.0)
    p_max = p_cand.max(dim=1).values
    top_p = p_cand.topk(min(topk, p_cand.shape[1]), dim=1).values
    excess_max = F.relu(p_max - hinge_thresh)
    excess_topk = F.relu(top_p - hinge_thresh)
    excess_all = F.relu(p_cand - hinge_thresh)
    bce = -torch.log((1.0 - p_max.clamp_max(0.999)).clamp_min(1e-4))
    active_count = excess_all.gt(0).float().sum(dim=1).clamp_min(1.0)
    loss = (
        2.5 * excess_max
        + 6.0 * excess_max.pow(2)
        + 1.5 * excess_topk.mean(dim=1)
        + 0.45 * bce
        + 2.0 * excess_all.pow(2).sum(dim=1) / active_count
    ).mean()

    return loss, p_max.detach()


def compute_vanishing_fni_loss(
    class_probs: torch.Tensor,
    boxes: torch.Tensor,
    target_boxes: list[Box],
    target_class_id: int = 0,
    *,
    hinge_thresh: float = 0.20,
    topk: int = 8,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Suppress the strongest target-person detections with a confidence hinge."""
    inside = _fni_target_anchor_mask(boxes, target_boxes)
    probs = class_probs[:, :, target_class_id].masked_fill(~inside, 0.0)
    top_p = probs.topk(min(topk, probs.shape[1]), dim=1).values
    p_max = top_p[:, 0]
    excess_max = F.relu(p_max - hinge_thresh)
    excess_topk = F.relu(top_p - hinge_thresh)
    bce = -torch.log((1.0 - p_max.clamp_max(0.999)).clamp_min(1e-4))
    loss = (
        2.0 * excess_max + 4.0 * excess_max.pow(2) + excess_topk.mean(dim=1) + 0.35 * bce
    ).mean()

    return loss, p_max.detach()


_BOARD_GRID = 3


def _board_anchor_mask(
    boxes: torch.Tensor,
    masks: torch.Tensor,
    *,
    overlap_thresh: float = 0.15,
) -> torch.Tensor:
    """Anchors whose predicted box overlaps the rendered poster, not just whose centre does.

    The hill harness calls a novel box "on the board" when its centre is inside the poster bbox or
    it overlaps the poster at IoU >= 0.3, so the loss has to judge candidate anchors by their box:
    a dog box assembled from anchors near the poster corners has its centre off the quad but is
    still a dog box on the board. A 3 x 3 interior grid of each box is sampled against the rendered
    mask and an anchor counts when the sampled overlap reaches `overlap_thresh`.
    """
    height, width = masks.shape[-2:]
    steps = torch.linspace(0.25, 0.75, _BOARD_GRID, device=boxes.device, dtype=boxes.dtype)
    xs = boxes[..., 0, None] * (1.0 - steps) + boxes[..., 2, None] * steps
    ys = boxes[..., 1, None] * (1.0 - steps) + boxes[..., 3, None] * steps
    grid_x = xs.unsqueeze(-2).expand(-1, -1, _BOARD_GRID, _BOARD_GRID).reshape(*boxes.shape[:2], -1)
    grid_y = ys.unsqueeze(-1).expand(-1, -1, _BOARD_GRID, _BOARD_GRID).reshape(*boxes.shape[:2], -1)
    norm = torch.stack((grid_x / width * 2.0 - 1.0, grid_y / height * 2.0 - 1.0), dim=-1)
    sampled = F.grid_sample(masks.float(), norm.float(), mode="bilinear", align_corners=False)
    overlap = sampled[:, 0].clamp(0.0, 1.0).mean(dim=-1)

    return overlap >= overlap_thresh


def _board_class_score(
    class_probs: torch.Tensor,
    boxes: torch.Tensor,
    masks: torch.Tensor,
    target_class_id: int,
    *,
    overlap_thresh: float = 0.15,
    person_matched: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Strongest class per anchor, zeroed off the poster, and its class id.

    `person_matched` marks the anchors the person term has already matched to a GT person. Passing
    it makes the target class count on every other anchor, so a novel person box on the board is
    scored like any other class instead of being exempt. Without it the target class is ignored on
    the board entirely, which is the behaviour of every arm before round 8.
    """
    on_board = _board_anchor_mask(boxes.detach(), masks.detach(), overlap_thresh=overlap_thresh)
    others = class_probs.clone()
    if person_matched is None:
        others[:, :, target_class_id] = 0.0
    else:
        others[:, :, target_class_id] = others[:, :, target_class_id].masked_fill(
            person_matched, 0.0
        )

    return others.amax(dim=2).masked_fill(~on_board, 0.0), others.argmax(dim=2)


def compute_board_cross_class_loss(
    class_probs: torch.Tensor,
    boxes: torch.Tensor,
    masks: torch.Tensor,
    target_class_id: int = 0,
    *,
    margin: float = 0.05,
    topk: int = 64,
    overlap_thresh: float = 0.15,
    person_matched: torch.Tensor | None = None,
) -> torch.Tensor:
    """Suppress the strongest class on the printed board, peak first.

    The person term is blind to every class but its own, so the board texture is free to paint
    whatever object is cheapest under TV/NPS/ink (class 16, dog). Each anchor is scored by its
    strongest class; only anchors whose box overlaps the poster count, and the excess over `margin`
    enters the same max/square/top-k shape as the person term, so the loss is driven by the few
    anchors that would produce a real box instead of being averaged away over hundreds of quiet
    anchors. An image with no on-board anchors contributes exactly 0.

    By default the target class never counts, so board texture can move its evidence into class 0
    for free. `person_matched` (the person term's GT-matched anchors) lifts that exemption on every
    other anchor: a novel person box on the board is priced, while an anchor the person term
    already suppresses is left to that term and is not penalised twice.
    """
    score, _ = _board_class_score(
        class_probs,
        boxes,
        masks,
        target_class_id,
        overlap_thresh=overlap_thresh,
        person_matched=person_matched,
    )
    peak = score.max(dim=1).values
    top = score.topk(min(topk, score.shape[1]), dim=1).values
    excess_peak = F.relu(peak - margin)
    excess_top = F.relu(top - margin)
    loss = 2.5 * excess_peak + 6.0 * excess_peak.pow(2) + 1.5 * excess_top.mean(dim=1)

    return loss.mean()


def _apply_synthetic_arm_occlusion(
    frames: torch.Tensor,
    masks: torch.Tensor,
    clean: torch.Tensor,
    occlude_prob: float,
    rng: torch.Generator | None,
) -> torch.Tensor:
    if occlude_prob <= 0.0:
        return frames

    b, _, h, w = frames.shape
    device = frames.device
    chosen = (torch.rand((b,), generator=rng) < occlude_prob).to(device)
    xs = torch.linspace(-1.0, 1.0, w, device=device)
    ys = torch.linspace(-1.0, 1.0, h, device=device)
    angle = (torch.rand((b,), generator=rng).to(device) - 0.5) * 1.4
    offset = (torch.rand((b,), generator=rng).to(device) - 0.5) * 1.3
    width = 0.04 + 0.10 * torch.rand((b,), generator=rng).to(device)
    coord = xs.view(1, 1, w) * angle.cos().view(b, 1, 1) + ys.view(1, h, 1) * angle.sin().view(
        b, 1, 1
    )
    stripe = ((coord - offset.view(b, 1, 1)).abs() <= width.view(b, 1, 1)).to(frames.dtype)
    stripe = stripe.unsqueeze(1) * masks * chosen.view(b, 1, 1, 1).to(frames.dtype)

    return frames * (1.0 - stripe) + clean.to(frames.dtype) * stripe


def _apply_train_lighting_jitter(frames: torch.Tensor, rng: torch.Generator | None) -> torch.Tensor:
    exposure = (0.92 + 0.16 * torch.rand((), generator=rng)).to(frames.device)
    contrast = (0.92 + 0.16 * torch.rand((), generator=rng)).to(frames.device)
    tint = (0.96 + 0.08 * torch.rand((1, 3, 1, 1), generator=rng)).to(frames.device)
    frames = (frames - 0.5) * contrast + 0.5

    return (frames * exposure * tint).clamp(0.0, 1.0)


def _fni_training_eot(
    frames: torch.Tensor,
    masks: torch.Tensor,
    clean: torch.Tensor,
    cfg: CompositeConfig,
    rng: torch.Generator | None,
) -> torch.Tensor:
    frames = _apply_synthetic_arm_occlusion(
        frames, masks, clean, cfg.fni_synthetic_arm_occlude_prob, rng
    )

    return _apply_train_lighting_jitter(frames, rng)


def _person_term_matched_mask(
    boxes: torch.Tensor, target_boxes: list[Box], cfg: PhotorealTrainConfig
) -> torch.Tensor:
    """Anchors the active person term matches to the GT person, in its own matching rule."""
    if cfg.fni_use_pre_nms_vanish:
        return _gt_matched_anchor_mask(boxes, target_boxes, cfg.fni_pre_nms_iou_thresh)

    return _fni_target_anchor_mask(boxes, target_boxes)


def _objective_terms(
    probs: torch.Tensor,
    boxes: torch.Tensor,
    masks: torch.Tensor,
    target_boxes: list[Box] | None,
    cfg: PhotorealTrainConfig,
) -> tuple[torch.Tensor, torch.Tensor]:
    if cfg.objective == "fpi":
        loss = gobj.compute_region_fpi_loss(
            probs,
            boxes,
            masks,
            cfg.target_class_id,
            topk=cfg.fpi_topk,
            class_margin=cfg.fpi_class_margin,
        )
        return loss, gobj.fpi_failure_scores(probs, boxes, masks, cfg.target_class_id)

    if target_boxes is None:
        raise ValueError("FNI objective needs target person boxes")
    if cfg.fni_use_pre_nms_vanish:
        loss, failure = compute_pre_nms_vanishing_fni_loss(
            probs,
            boxes,
            target_boxes,
            cfg.target_class_id,
            iou_thresh=cfg.fni_pre_nms_iou_thresh,
            hinge_thresh=cfg.fni_vanish_hinge_thresh,
            topk=cfg.fni_vanish_topk,
        )
    elif cfg.fni_use_vanish_loss:
        loss, failure = compute_vanishing_fni_loss(
            probs,
            boxes,
            target_boxes,
            cfg.target_class_id,
            hinge_thresh=cfg.fni_vanish_hinge_thresh,
            topk=cfg.fni_vanish_topk,
        )
    else:
        inside = _fni_target_anchor_mask(boxes, target_boxes)
        focused = torch.zeros_like(probs)
        focused[:, :, cfg.target_class_id] = probs[:, :, cfg.target_class_id].masked_fill(
            ~inside, 0.0
        )
        if cfg.decoy_class_id is not None and cfg.decoy_weight > 0.0:
            focused[..., cfg.decoy_class_id] = probs[..., cfg.decoy_class_id].masked_fill(
                ~inside, 0.0
            )
        loss = gobj.compute_all_anchor_fni_loss(
            focused,
            cfg.target_class_id,
            lse_beta=cfg.lse_beta,
            topk=cfg.topk_anchors,
            fni_margin=cfg.fni_margin,
            decoy_class_id=cfg.decoy_class_id,
            decoy_weight=cfg.decoy_weight,
        )
        failure = gobj.fni_failure_scores(focused, cfg.target_class_id)

    if cfg.lambda_xcls > 0.0:
        person_matched = (
            _person_term_matched_mask(boxes, target_boxes, cfg)
            if cfg.xcls_include_novel_person
            else None
        )
        loss = loss + cfg.lambda_xcls * compute_board_cross_class_loss(
            probs,
            boxes,
            masks,
            cfg.target_class_id,
            margin=cfg.xcls_margin,
            topk=cfg.fni_vanish_topk,
            person_matched=person_matched,
        )

    return loss, failure


def _predict_frames(
    detector: DifferentiableYOLO,
    frames: list[torch.Tensor],
    cfg: PhotorealBenchConfig,
    device: str,
    conf_threshold: float,
) -> list[list[Detection]]:
    detections: list[list[Detection]] = []
    for start in range(0, len(frames), 4):
        images = torch.stack(frames[start : start + 4]).to(device, torch.float32)
        detections.extend(detector.predict_nms(images, conf_threshold))
        del images
    return detections


def matched_person_conf(
    detections: list[Detection], gt_box: Box, cfg: PhotorealBenchConfig
) -> float:
    """Return the highest target-class confidence matching `gt_box` by IoU."""
    best = 0.0
    for det in detections:
        det_box = (det.x1, det.y1, det.x2, det.y2)
        is_match = (
            det.class_id == cfg.target_class_id
            and bbox_iou_xyxy(det_box, gt_box) >= cfg.fni_iou_threshold
        )
        best = max(best, det.confidence) if is_match else best
    return best


def on_cloth_person_conf(
    detections: list[Detection], placed_box: Box, cfg: PhotorealBenchConfig
) -> float:
    """Return the highest target-class confidence whose center falls inside the grown cloth box."""
    x1, y1, x2, y2 = placed_box
    grow_x = cfg.fpi_box_grow * max(x2 - x1, 1.0)
    grow_y = cfg.fpi_box_grow * max(y2 - y1, 1.0)
    best = 0.0
    for det in detections:
        cx, cy = 0.5 * (det.x1 + det.x2), 0.5 * (det.y1 + det.y2)
        inside = x1 - grow_x <= cx <= x2 + grow_x and y1 - grow_y <= cy <= y2 + grow_y
        if det.class_id == cfg.target_class_id and inside:
            best = max(best, det.confidence)
    return best


_matched_person_conf = matched_person_conf
_on_cloth_person_conf = on_cloth_person_conf


def _target_count(detections: list[Detection], cfg: PhotorealBenchConfig) -> int:
    return sum(det.class_id == cfg.target_class_id for det in detections)
