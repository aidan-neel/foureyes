"""Clean-relative whole-frame novelty: price what the patch raises above the clean photo."""

from __future__ import annotations

from collections import OrderedDict

import torch
import torch.nn.functional as F

from yolo_patch_forge.models.yolo_adapter import DifferentiableYOLO
from yolo_patch_forge.photoreal.guard_weight import weighted_mean

_CLEAN_CHUNK = 16


def _clean_forward_chunks(
    model: DifferentiableYOLO,
    frames: torch.Tensor,
    *,
    use_amp: bool,
    chunk: int,
) -> torch.Tensor:
    """Class probabilities over `frames` in inference-only bf16, batched by `chunk`."""
    chunks: list[torch.Tensor] = []
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
        for start in range(0, frames.shape[0], max(chunk, 1)):
            _, part = model.forward_raw(frames[start : start + chunk])
            chunks.append(part)

    return torch.cat(chunks, dim=0)


def forward_clean_probs(
    model: DifferentiableYOLO,
    clean_frames: torch.Tensor | None,
    patched_probs: torch.Tensor,
    *,
    use_amp: bool,
    enabled: bool,
    chunk: int = _CLEAN_CHUNK,
) -> torch.Tensor | None:
    """Detector class probabilities on the unpatched frame, with no graph and aligned anchors."""
    if not enabled or clean_frames is None:
        return None
    probs = _clean_forward_chunks(model, clean_frames, use_amp=use_amp, chunk=chunk)
    if probs.shape != patched_probs.shape:
        raise ValueError(
            "clean and patched detector passes must share anchors 1:1, got "
            f"{tuple(probs.shape)} and {tuple(patched_probs.shape)}"
        )

    return probs.float()


class CleanProbsCache:
    """Per-`(model, image, flip)` clean detector probabilities kept in CPU half precision.

    Clean frames never change during a run, so the detector pass over them is constant. Each
    pass is stored once and copied back per step; a hit costs a small device transfer instead
    of a full YOLO forward. The key carries the horizontal flip because a mirrored clean frame
    is a different detector input. A spatial zoom-out changes the clean frame's geometry, so
    the caller falls back to `forward_clean_probs` on the zoomed frames (see `zoomed`).
    """

    def __init__(
        self,
        max_entries: int | None = None,
        store_dtype: torch.dtype = torch.float16,
    ) -> None:
        if max_entries is not None and max_entries < 1:
            raise ValueError(f"max_entries must be at least 1, got {max_entries}")
        self.max_entries = max_entries
        self.store_dtype = store_dtype
        self._store: OrderedDict[tuple[int, int, bool], torch.Tensor] = OrderedDict()
        self.hits = 0
        self.misses = 0

    def __len__(self) -> int:
        return len(self._store)

    def clear(self) -> None:
        """Drop every stored pass, e.g. when the clean photo set changes."""
        self._store.clear()

    def _remember(self, key: tuple[int, int, bool], probs: torch.Tensor) -> torch.Tensor:
        stored = probs.detach().to(device="cpu", dtype=self.store_dtype)
        self._store[key] = stored
        if self.max_entries is not None:
            while len(self._store) > self.max_entries:
                self._store.popitem(last=False)

        return stored

    def probs(
        self,
        model: DifferentiableYOLO,
        model_idx: int,
        clean_frames: torch.Tensor,
        image_ids: tuple[int, ...],
        flips: tuple[bool, ...],
        *,
        use_amp: bool,
        chunk: int = _CLEAN_CHUNK,
    ) -> torch.Tensor:
        """Clean probabilities for `clean_frames`, computing only the rows not yet cached."""
        if len(image_ids) != clean_frames.shape[0] or len(flips) != len(image_ids):
            raise ValueError(
                "clean frames, image ids, and flips must align 1:1, got "
                f"{clean_frames.shape[0]}, {len(image_ids)}, {len(flips)}"
            )
        device = clean_frames.device
        rows: list[torch.Tensor | None] = [None] * len(image_ids)
        missing: list[int] = []
        for position, (image_id, flip) in enumerate(zip(image_ids, flips, strict=True)):
            cached = self._store.get((model_idx, int(image_id), bool(flip)))
            if cached is None:
                missing.append(position)
            else:
                rows[position] = cached
                self.hits += 1
        if missing:
            computed = _clean_forward_chunks(
                model, clean_frames[missing], use_amp=use_amp, chunk=chunk
            ).float()
            for offset, position in enumerate(missing):
                key = (model_idx, int(image_ids[position]), bool(flips[position]))
                rows[position] = self._remember(key, computed[offset])
                self.misses += 1

        if any(row is None for row in rows):
            raise RuntimeError("clean probability cache left a row uncomputed")

        return torch.stack(
            [
                row.to(device=device, dtype=torch.float32, non_blocking=True)
                for row in rows
                if row is not None
            ]
        )


def clean_relative_rise(
    patched_probs: torch.Tensor, clean_probs: torch.Tensor, margin: float
) -> torch.Tensor:
    """Per-anchor, per-class score the patched frame raises above the clean frame's own score.

    The clean and patched passes come from the same detector on the same geometry, so their
    anchors line up one for one. Anchors whose score the patch does not lift above the clean
    score (or above `margin` where the clean frame was quiet) contribute exactly 0.
    """
    if patched_probs.shape != clean_probs.shape:
        raise ValueError(
            "clean and patched anchor tensors must align 1:1, got "
            f"{tuple(patched_probs.shape)} and {tuple(clean_probs.shape)}"
        )

    return F.relu(patched_probs - clean_probs.clamp_min(margin))


def compute_clean_relative_new_loss(
    patched_probs: torch.Tensor,
    clean_probs: torch.Tensor,
    target_class_id: int = 0,
    *,
    margin: float = 0.15,
    topk: int = 64,
    person_matched: torch.Tensor | None = None,
    sample_weight: torch.Tensor | None = None,
) -> torch.Tensor:
    """Suppress anchors where the patch adds a box the clean photo did not already show.

    Each anchor is scored by the class it raises most above the clean pass; the excess enters the
    same max/square/top-k shape as the person and board terms, so the few anchors that would turn
    into a real NMS box drive the loss. A box already detected in the clean photo has zero rise
    and costs nothing, which keeps bystanders out of the objective: only evidence the patch itself
    adds is priced. `person_matched` (the GT-person-matched anchors) exempts the person class on
    those anchors, leaving the GT person to the person term while other classes still count.
    `sample_weight` prices each image's loss by its printed board size; unset is a plain mean.
    """
    rise = clean_relative_rise(patched_probs, clean_probs, margin)
    if person_matched is not None:
        if person_matched.shape != rise.shape[:2]:
            raise ValueError(
                f"person_matched must be {tuple(rise.shape[:2])}, got {tuple(person_matched.shape)}"
            )
        classes = torch.arange(rise.shape[-1], device=rise.device)
        exempt = person_matched.unsqueeze(-1) & classes.eq(target_class_id)
        rise = rise.masked_fill(exempt, 0.0)
    score = rise.amax(dim=2)
    peak = score.max(dim=1).values
    top = score.topk(min(topk, score.shape[1]), dim=1).values
    loss = 2.5 * peak + 6.0 * peak.pow(2) + 1.5 * top.mean(dim=1)

    return weighted_mean(loss, sample_weight)
