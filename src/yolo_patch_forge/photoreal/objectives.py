"""Loss terms for photoreal FNI/FPI patches: objectives, ink budget, and evidence pricing."""

from __future__ import annotations

import math
from typing import Literal

import torch
import torch.nn.functional as F

from yolo_patch_forge.attacks import gbuffer_objectives as gobj
from yolo_patch_forge.attacks.losses import Box
from yolo_patch_forge.config import PrinterConfig
from yolo_patch_forge.models.yolo_adapter import Detection, DifferentiableYOLO
from yolo_patch_forge.photoreal.board_loss import compute_board_cross_class_loss
from yolo_patch_forge.photoreal.box_disrupt import (
    _fni_target_anchor_mask,
    _gt_matched_anchor_mask,
    compute_box_iou_disruption_loss,
)
from yolo_patch_forge.photoreal.config import PhotorealBenchConfig, PhotorealTrainConfig
from yolo_patch_forge.photoreal.frame_loss import compute_clean_relative_new_loss
from yolo_patch_forge.photoreal.guard_weight import weighted_mean
from yolo_patch_forge.photoreal.photo_analysis import bbox_iou_xyxy
from yolo_patch_forge.photoreal.train_transforms import inverse_size_weights
from yolo_patch_forge.sim3d.isp import apply_printer_model

_FOCAL_FLOOR = 0.08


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


def compute_pre_nms_vanishing_fni_loss(
    class_probs: torch.Tensor,
    boxes: torch.Tensor,
    target_boxes: list[Box],
    target_class_id: int = 0,
    *,
    iou_thresh: float = 0.10,
    hinge_thresh: float = 0.10,
    topk: int = 64,
    sample_weight: torch.Tensor | None = None,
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
    )

    return weighted_mean(loss, sample_weight), p_max.detach()


def compute_vanishing_fni_loss(
    class_probs: torch.Tensor,
    boxes: torch.Tensor,
    target_boxes: list[Box],
    target_class_id: int = 0,
    *,
    hinge_thresh: float = 0.20,
    topk: int = 8,
    sample_weight: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Suppress the strongest target-person detections with a confidence hinge."""
    inside = _fni_target_anchor_mask(boxes, target_boxes)
    probs = class_probs[:, :, target_class_id].masked_fill(~inside, 0.0)
    top_p = probs.topk(min(topk, probs.shape[1]), dim=1).values
    p_max = top_p[:, 0]
    excess_max = F.relu(p_max - hinge_thresh)
    excess_topk = F.relu(top_p - hinge_thresh)
    bce = -torch.log((1.0 - p_max.clamp_max(0.999)).clamp_min(1e-4))
    loss = 2.0 * excess_max + 4.0 * excess_max.pow(2) + excess_topk.mean(dim=1) + 0.35 * bce

    return weighted_mean(loss, sample_weight), p_max.detach()


def logit_softplus_margin(probs: torch.Tensor, hinge_thresh: float) -> torch.Tensor:
    """Softplus hinge on the detector logit, with a bounded linear gradient at high `p`.

    The plain `relu(p - hinge)` has derivative one in probability, which through the sigmoid is
    `p * (1 - p) ~ 0.06` at `p = 0.92`: hard or small-patch examples barely move while easy ones
    dominate. Differentiating in logit space keeps the gradient near one up to `p = 0.95` and
    still smooth (never flat) below the threshold.
    """
    if not 0.0 < hinge_thresh < 1.0:
        raise ValueError(f"hinge_thresh must lie in (0, 1), got {hinge_thresh}")
    logits = torch.logit(probs.clamp(1e-5, 1.0 - 1e-5))
    logit_thresh = math.log(hinge_thresh / (1.0 - hinge_thresh))

    return F.softplus(logits - logit_thresh)


def compute_logit_margin_fni_loss(
    class_probs: torch.Tensor,
    boxes: torch.Tensor,
    target_boxes: list[Box],
    target_class_id: int = 0,
    *,
    iou_thresh: float = 0.10,
    hinge_thresh: float = 0.10,
    topk: int = 64,
    sample_weight: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Logit-space vanishing loss over every target-person anchor that still fires.

    The softplus margin on the max and top-k anchors moves the loudest few, but a poster watched by
    fifty overlapping P3/P4 anchors stays detected when only its top one falls, so the excess of
    every anchor above the hinge is averaged in too. `sample_weight` prices each image's loss; unset
    is a plain mean.
    """
    overlap = _gt_matched_anchor_mask(boxes, target_boxes, iou_thresh) | _fni_target_anchor_mask(
        boxes, target_boxes
    )
    p_cand = class_probs[:, :, target_class_id].masked_fill(~overlap, 0.0)
    p_max = p_cand.max(dim=1).values
    top_p = p_cand.topk(min(topk, p_cand.shape[1]), dim=1).values
    excess_all = logit_softplus_margin(p_cand, hinge_thresh)
    active = (p_cand > hinge_thresh).float()
    active_excess = (excess_all * active).sum(dim=1) / active.sum(dim=1).clamp_min(1.0)
    loss = (
        2.5 * logit_softplus_margin(p_max, hinge_thresh)
        + 1.5 * logit_softplus_margin(top_p, hinge_thresh).mean(dim=1)
        + 0.5 * active_excess
    )

    return weighted_mean(loss, sample_weight), p_max.detach()


def _person_term_matched_mask(
    boxes: torch.Tensor, target_boxes: list[Box], cfg: PhotorealTrainConfig
) -> torch.Tensor:
    """Anchors the board term exempts as GT-person evidence, in the person term's matching rule.

    `xcls_person_exempt_iou` narrows the exemption to that GT IoU for the board term only. The hill
    guard calls a person box good only from its own match IoU, so exempting the band under it leaves
    boxes the guard counts unpriced; unset keeps the person term's rule and the loss as it was.
    """
    if cfg.xcls_person_exempt_iou is not None:
        return _gt_matched_anchor_mask(boxes, target_boxes, cfg.xcls_person_exempt_iou)

    if cfg.fni_use_pre_nms_vanish:
        return _gt_matched_anchor_mask(boxes, target_boxes, cfg.fni_pre_nms_iou_thresh)

    return _fni_target_anchor_mask(boxes, target_boxes)


def _attack_size_weight(
    cfg: PhotorealTrainConfig,
    masks: torch.Tensor,
    board_side_cm: torch.Tensor | None,
) -> torch.Tensor | None:
    """Per-sample inverse-size attack weight, or None when the knob is off.

    FNI prices each printed poster by `board_side_cm`, referenced to the largest sampled board
    side. FPI has no printed side in the composite, so it uses the poster mask's square root
    area as a pixel-size proxy, which also tracks the far-distance zoom-out: a shrunk poster
    carries less mask area and earns more gradient. Only armed once `fpi_size_range_cm` is set,
    matching the size EoT that makes the proxy meaningful.
    """
    if cfg.attack_size_power <= 0.0:
        return None
    if cfg.objective == "fpi":
        if cfg.fpi_size_range_cm is None:
            return None
        area = masks.detach().sum(dim=(1, 2, 3)).clamp_min(1.0)
        return inverse_size_weights(area.sqrt(), cfg.attack_size_power)
    reference = cfg.board_side_cm_range[1] if cfg.board_side_cm_range is not None else None

    return inverse_size_weights(board_side_cm, cfg.attack_size_power, reference)


def _fni_failure_scores(
    probs: torch.Tensor, boxes: torch.Tensor, target_boxes: list[Box], cfg: PhotorealTrainConfig
) -> torch.Tensor:
    """Per-image peak target probability on the anchors the FNI term prices."""
    inside = _fni_target_anchor_mask(boxes, target_boxes)
    if cfg.fni_use_pre_nms_vanish:
        inside = inside | _gt_matched_anchor_mask(boxes, target_boxes, cfg.fni_pre_nms_iou_thresh)

    return probs[:, :, cfg.target_class_id].detach().masked_fill(~inside, 0.0).amax(dim=1)


def _combined_attack_weight(
    cfg: PhotorealTrainConfig,
    masks: torch.Tensor,
    board_side_cm: torch.Tensor | None,
    failure: torch.Tensor,
) -> torch.Tensor | None:
    """Per-sample attack weight: focal hardness times inverse size, or None when both are off.

    `focal_hard_power` re-prices the attack term by `(failure + 0.08) ** p`, normalised to a batch
    mean of one. With `p = 2` a still-detected person at failure 0.9 carries about 50x the gradient
    of an already-suppressed one at 0.05, so the batch stops being dominated by examples the patch
    already solves. The size weight multiplies in, and the product is re-normalised.
    """
    size_weight = _attack_size_weight(cfg, masks, board_side_cm)
    if cfg.focal_hard_power <= 0.0:
        return size_weight

    focal = (failure.detach().clamp(0.0, 1.0) + _FOCAL_FLOOR).pow(cfg.focal_hard_power)
    focal = focal / focal.mean().clamp_min(1e-6)
    if size_weight is None:
        return focal
    combined = focal * size_weight.to(device=focal.device, dtype=focal.dtype)

    return combined / combined.mean().clamp_min(1e-6)


def _objective_terms(
    probs: torch.Tensor,
    boxes: torch.Tensor,
    masks: torch.Tensor,
    target_boxes: list[Box] | None,
    cfg: PhotorealTrainConfig,
    clean_probs: torch.Tensor | None = None,
    guard_weight: torch.Tensor | None = None,
    board_side_cm: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Weighted FNI/FPI objective and its per-image failure score.

    The failure score is read first so the attack term can be priced per image: `focal_hard_power`
    up-weights examples the patch still fails and `attack_size_power` up-weights small prints, and
    the two multiply into one weight (`_combined_attack_weight`). `clean_probs` is the detector's
    class-probability pass over the unpatched frame. It is only consumed by the clean-relative
    novelty term (`lambda_new > 0`); validation passes it as None because it reads the failure
    score, not the loss. `guard_weight` prices the two guard terms (board cross-class and
    whole-frame novelty) per sample by printed board size; unset leaves both terms and the attack
    term exactly as they were. `board_side_cm` feeds only the inverse-size attack weight; unset
    leaves the attack term unweighted.
    """
    if cfg.objective == "fpi":
        failure = gobj.fpi_failure_scores(probs, boxes, masks, cfg.target_class_id)
        attack_weight = _combined_attack_weight(cfg, masks, board_side_cm, failure)
        loss = gobj.compute_region_fpi_loss(
            probs,
            boxes,
            masks,
            cfg.target_class_id,
            topk=cfg.fpi_topk,
            class_margin=cfg.fpi_class_margin,
            spatial_seed_bias=cfg.fpi_spatial_seed_bias,
            sample_weight=attack_weight,
        )
        return loss, failure

    if target_boxes is None:
        raise ValueError("FNI objective needs target person boxes")
    failure = _fni_failure_scores(probs, boxes, target_boxes, cfg)
    attack_weight = _combined_attack_weight(cfg, masks, board_side_cm, failure)
    if cfg.fni_hybrid_loss:
        vanish, _ = compute_pre_nms_vanishing_fni_loss(
            probs,
            boxes,
            target_boxes,
            cfg.target_class_id,
            iou_thresh=cfg.fni_pre_nms_iou_thresh,
            hinge_thresh=cfg.fni_vanish_hinge_thresh,
            topk=cfg.fni_vanish_topk,
            sample_weight=attack_weight,
        )
        logit_loss, _ = compute_logit_margin_fni_loss(
            probs,
            boxes,
            target_boxes,
            cfg.target_class_id,
            iou_thresh=cfg.fni_pre_nms_iou_thresh,
            hinge_thresh=cfg.fni_vanish_hinge_thresh,
            topk=cfg.fni_vanish_topk,
            sample_weight=attack_weight,
        )
        logit_weight = cfg.fni_logit_loss_weight if cfg.fni_logit_loss_weight > 0.0 else 0.45
        loss = vanish + logit_weight * logit_loss
    elif cfg.fni_pure_logit:
        logit_loss, _ = compute_logit_margin_fni_loss(
            probs,
            boxes,
            target_boxes,
            cfg.target_class_id,
            iou_thresh=cfg.fni_pre_nms_iou_thresh,
            hinge_thresh=cfg.fni_vanish_hinge_thresh,
            topk=cfg.fni_vanish_topk,
            sample_weight=attack_weight,
        )
        logit_weight = cfg.fni_logit_loss_weight if cfg.fni_logit_loss_weight > 0.0 else 1.0
        loss = logit_weight * logit_loss
    else:
        if cfg.fni_use_pre_nms_vanish:
            loss, _ = compute_pre_nms_vanishing_fni_loss(
                probs,
                boxes,
                target_boxes,
                cfg.target_class_id,
                iou_thresh=cfg.fni_pre_nms_iou_thresh,
                hinge_thresh=cfg.fni_vanish_hinge_thresh,
                topk=cfg.fni_vanish_topk,
                sample_weight=attack_weight,
            )
        elif cfg.fni_use_vanish_loss:
            loss, _ = compute_vanishing_fni_loss(
                probs,
                boxes,
                target_boxes,
                cfg.target_class_id,
                hinge_thresh=cfg.fni_vanish_hinge_thresh,
                topk=cfg.fni_vanish_topk,
                sample_weight=attack_weight,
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
                sample_weight=attack_weight,
            )
        if cfg.fni_logit_loss_weight > 0.0:
            logit_loss, _ = compute_logit_margin_fni_loss(
                probs,
                boxes,
                target_boxes,
                cfg.target_class_id,
                iou_thresh=cfg.fni_pre_nms_iou_thresh,
                hinge_thresh=cfg.fni_vanish_hinge_thresh,
                topk=cfg.fni_vanish_topk,
                sample_weight=attack_weight,
            )
            loss = loss + cfg.fni_logit_loss_weight * logit_loss

    if cfg.fni_box_iou_weight > 0.0:
        loss = loss + cfg.fni_box_iou_weight * compute_box_iou_disruption_loss(
            boxes,
            probs,
            target_boxes,
            cfg.target_class_id,
            sample_weight=attack_weight,
        )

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
            cov_weight=cfg.xcls_cov_weight,
            cov_margin=cfg.xcls_cov_margin,
            sample_weight=guard_weight,
        )

    if cfg.lambda_new > 0.0 and clean_probs is not None:
        person_matched = _person_term_matched_mask(boxes, target_boxes, cfg)
        loss = loss + cfg.lambda_new * compute_clean_relative_new_loss(
            probs,
            clean_probs,
            cfg.target_class_id,
            margin=cfg.new_margin,
            topk=cfg.fni_vanish_topk,
            person_matched=person_matched,
            sample_weight=guard_weight,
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
