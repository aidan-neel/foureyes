"""Pre-registered photo eligibility rules for the handheld paper-poster objective."""

from __future__ import annotations

import numpy as np

from yolo_patch_forge.photoreal.coco_photos import FniPhotoRecord
from yolo_patch_forge.photoreal.photo_analysis import (
    KP_LEFT_HIP,
    KP_LEFT_SHOULDER,
    KP_RIGHT_HIP,
    KP_RIGHT_SHOULDER,
)

FNI_HANDHELD_ELIGIBILITY_RULE = (
    "Both shoulder and both hip keypoints have COCO visibility 2 and lie inside the central "
    "96% of the frame; torso height is at least 14% of image height; shoulder width is at "
    "least 8% of image width; shoulder-width/torso-height is in [0.38, 1.55]; the person bbox "
    "leaves headroom of at least 10% of torso height above the shoulder midpoint; and the "
    "predicted poster top (below the estimated chin) lies at least 8 px inside the image."
)

FNI_INK_SELECTION_RULE = (
    "attack margin = (best control's val recall@0.25) - (patch val recall@0.25), averaged "
    "over the 4 ensemble models. Pick the smallest ink budget whose margin is >= 80% of the "
    "unconstrained arm's margin; if none qualifies, pick unconstrained."
)


def fni_handheld_poster_eligible(record: FniPhotoRecord) -> bool:
    """Return whether a COCO person record satisfies the fixed handheld-poster rule."""
    kp = np.asarray(record.keypoints, dtype=np.float32).reshape(17, 3)
    width, height = float(record.width), float(record.height)
    ls, rs = kp[KP_LEFT_SHOULDER], kp[KP_RIGHT_SHOULDER]
    lh, rh = kp[KP_LEFT_HIP], kp[KP_RIGHT_HIP]
    if min(float(ls[2]), float(rs[2]), float(lh[2]), float(rh[2])) < 2.0:
        return False
    if not all(
        0.02 * width <= float(p[0]) <= 0.98 * width
        and 0.02 * height <= float(p[1]) <= 0.98 * height
        for p in (ls, rs, lh, rh)
    ):
        return False

    shoulder_y = 0.5 * float(ls[1] + rs[1])
    torso_h = 0.5 * float(lh[1] + rh[1]) - shoulder_y
    shoulder_w = abs(float(ls[0] - rs[0]))
    if (
        torso_h < 0.14 * height
        or shoulder_w < 0.08 * width
        or not 0.38 <= shoulder_w / max(torso_h, 1.0) <= 1.55
    ):
        return False

    bbox_top = float(record.bbox_xyxy[1])
    if shoulder_y - bbox_top < 0.10 * torso_h:
        return False
    visible_head = [float(kp[i, 1]) for i in range(5) if kp[i, 2] > 0.0]
    chin_y = min(visible_head) + 0.10 * shoulder_w if visible_head else shoulder_y - 0.12 * torso_h
    poster_top = max(shoulder_y + 0.04 * shoulder_w, chin_y + 0.32 * shoulder_w)

    return poster_top <= height - 8.0


def require_fni_handheld_eligible(records: list[FniPhotoRecord], split: str) -> None:
    """Raise if a split violates the pre-registered handheld-poster eligibility rule."""
    bad = [record.image_id for record in records if not fni_handheld_poster_eligible(record)]
    if bad:
        raise ValueError(
            f"FNI {split} violates the handheld-poster eligibility rule for image ids {bad}"
        )
