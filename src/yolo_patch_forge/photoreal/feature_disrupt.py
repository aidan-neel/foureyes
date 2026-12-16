"""Neck feature disruption: steer P3/P4/P5 maps away from the clean frame inside the person box."""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Generator
from contextlib import contextmanager
from typing import cast

import torch
import torch.nn.functional as F

from yolo_patch_forge.attacks.losses import Box
from yolo_patch_forge.models.yolo_adapter import DifferentiableYOLO
from yolo_patch_forge.photoreal.guard_weight import weighted_mean

_CLEAN_CHUNK = 16
_SCALES = 3
_Feats = tuple[torch.Tensor, ...]
_Key = tuple[int, int, bool]
_Entry = tuple[torch.Tensor, _Feats]


def _extract_feature_maps(args: tuple[object, ...]) -> _Feats | None:
    first = args[0] if args else None
    if isinstance(first, (list, tuple)):
        tensors = tuple(item for item in first if isinstance(item, torch.Tensor))
    elif isinstance(first, torch.Tensor):
        tensors = tuple(item for item in args if isinstance(item, torch.Tensor))
    else:
        return None

    return tensors[-_SCALES:] if len(tensors) >= _SCALES else None


class NeckFeatureCapture:
    """Capture P3/P4/P5 tensors entering the detection head during existing forward passes."""

    def __init__(self, ensemble: object) -> None:
        models = getattr(ensemble, "models", None)
        detectors = list(models) if models is not None else [ensemble]
        self._handles: list[torch.utils.hooks.RemovableHandle] = []
        self._enabled_idx: int | None = None
        self._captured: dict[int, _Feats] = {}
        for idx, detector in enumerate(detectors):
            layers = getattr(getattr(detector, "net", None), "model", None)
            if layers is None:
                continue
            try:
                if len(layers) == 0:
                    continue
                head = layers[-1]
            except (TypeError, IndexError):
                continue
            register = getattr(head, "register_forward_pre_hook", None)
            if register is not None:
                self._handles.append(register(self._make_hook(idx)))

    def _make_hook(self, idx: int):
        def hook(_module: torch.nn.Module, args: tuple[object, ...]) -> None:
            if self._enabled_idx == idx:
                feats = _extract_feature_maps(args)
                if feats is not None:
                    self._captured[idx] = feats

        return hook

    @property
    def hook_count(self) -> int:
        return len(self._handles)

    def enable(self, model_idx: int) -> None:
        self._captured.pop(model_idx, None)
        self._enabled_idx = model_idx

    def take(self, model_idx: int) -> _Feats | None:
        if self._enabled_idx == model_idx:
            self._enabled_idx = None

        return self._captured.pop(model_idx, None)

    @contextmanager
    def capture(self, model_idx: int) -> Generator[NeckFeatureCapture, None, None]:
        self.enable(model_idx)
        try:
            yield self
        finally:
            if self._enabled_idx == model_idx:
                self._enabled_idx = None

    def remove(self) -> None:
        for handle in self._handles:
            handle.remove()
        self._handles.clear()
        self._enabled_idx = None
        self._captured.clear()


def _clean_chunks_with_feats(
    model: DifferentiableYOLO,
    capture: NeckFeatureCapture | None,
    model_idx: int,
    frames: torch.Tensor,
    *,
    use_amp: bool,
    chunk: int,
) -> tuple[torch.Tensor, _Feats | None]:
    prob_chunks: list[torch.Tensor] = []
    per_scale: list[list[torch.Tensor]] | None = None
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
        for start in range(0, frames.shape[0], max(chunk, 1)):
            part_frames = frames[start : start + chunk]
            if capture is not None:
                with capture.capture(model_idx):
                    _, part = model.forward_raw(part_frames)
                    feats = capture.take(model_idx)
            else:
                _, part = model.forward_raw(part_frames)
                feats = None
            prob_chunks.append(part)
            if feats is not None:
                per_scale = per_scale or [[] for _ in feats]
                for scale_idx, feat in enumerate(feats):
                    per_scale[scale_idx].append(feat)
    probs = torch.cat(prob_chunks, dim=0)
    if per_scale is None:
        return probs, None

    return probs, tuple(torch.cat(parts, dim=0) for parts in per_scale)


def forward_clean_probs_and_feats(
    model: DifferentiableYOLO,
    capture: NeckFeatureCapture | None,
    model_idx: int,
    clean_frames: torch.Tensor | None,
    patched_probs: torch.Tensor,
    *,
    use_amp: bool,
    enabled: bool,
    chunk: int = _CLEAN_CHUNK,
) -> tuple[torch.Tensor | None, _Feats | None]:
    if not enabled or clean_frames is None:
        return None, None
    probs, feats = _clean_chunks_with_feats(
        model, capture, model_idx, clean_frames, use_amp=use_amp, chunk=chunk
    )
    if probs.shape != patched_probs.shape:
        raise ValueError(f"anchor shape mismatch: {probs.shape} vs {patched_probs.shape}")
    clean_feats = tuple(f.detach().float() for f in feats) if feats is not None else None

    return probs.float(), clean_feats


class CleanNeckCache:
    """Per-`(model, image, flip)` clean probabilities and neck features in CPU half precision."""

    def __init__(
        self,
        max_entries: int | None = None,
        store_dtype: torch.dtype = torch.float16,
    ) -> None:
        if max_entries is not None and max_entries < 1:
            raise ValueError(f"max_entries must be at least 1, got {max_entries}")
        self.max_entries = max_entries
        self.store_dtype = store_dtype
        self._store: OrderedDict[_Key, _Entry] = OrderedDict()
        self.hits = 0
        self.misses = 0

    def __len__(self) -> int:
        return len(self._store)

    def clear(self) -> None:
        self._store.clear()

    def _remember(self, key: _Key, probs: torch.Tensor, feats: _Feats) -> _Entry:
        stored_probs = probs.detach().to(device="cpu", dtype=self.store_dtype)
        stored_feats = tuple(
            feat.detach().to(device="cpu", dtype=self.store_dtype) for feat in feats
        )
        self._store[key] = (stored_probs, stored_feats)
        if self.max_entries is not None:
            while len(self._store) > self.max_entries:
                self._store.popitem(last=False)

        return stored_probs, stored_feats

    def probs_and_feats(
        self,
        model: DifferentiableYOLO,
        model_idx: int,
        clean_frames: torch.Tensor,
        image_ids: tuple[int, ...],
        flips: tuple[bool, ...],
        capture: NeckFeatureCapture | None,
        *,
        use_amp: bool,
        chunk: int = _CLEAN_CHUNK,
    ) -> tuple[torch.Tensor, _Feats | None]:
        if len(image_ids) != clean_frames.shape[0] or len(flips) != len(image_ids):
            raise ValueError(
                "clean frames, image ids, and flips must align 1:1, got "
                f"{clean_frames.shape[0]}, {len(image_ids)}, {len(flips)}"
            )
        entries: list[_Entry | None] = [None] * len(image_ids)
        missing: list[int] = []
        for position, (image_id, flip) in enumerate(zip(image_ids, flips, strict=True)):
            entry = self._store.get((model_idx, int(image_id), bool(flip)))
            if entry is None:
                missing.append(position)
            else:
                entries[position] = entry
                self.hits += 1
        if missing:
            computed_probs, computed_feats = _clean_chunks_with_feats(
                model, capture, model_idx, clean_frames[missing], use_amp=use_amp, chunk=chunk
            )
            for offset, position in enumerate(missing):
                key = (model_idx, int(image_ids[position]), bool(flips[position]))
                feats = tuple(f[offset].detach() for f in computed_feats) if computed_feats else ()
                entries[position] = self._remember(key, computed_probs[offset], feats)
                self.misses += 1
        if any(entry is None for entry in entries):
            raise RuntimeError("clean neck cache left a row uncomputed")
        complete = [cast(_Entry, entry) for entry in entries]
        device = clean_frames.device
        probs = torch.stack(
            [row[0].to(device=device, dtype=torch.float32, non_blocking=True) for row in complete]
        )
        if capture is None or any(len(row[1]) != _SCALES for row in complete):
            return probs, None
        feats_out = tuple(
            torch.stack(
                [
                    row[1][scale].to(device=device, dtype=torch.float32, non_blocking=True)
                    for row in complete
                ]
            )
            for scale in range(_SCALES)
        )

        return probs, feats_out


def compute_neck_feature_disruption_loss(
    patched_feats: _Feats | list[torch.Tensor],
    clean_feats: _Feats | list[torch.Tensor],
    target_boxes: list[Box] | None,
    img_hw: tuple[int, int],
    *,
    scale_weights: tuple[float, float, float] = (0.5, 1.0, 1.5),
    sample_weight: torch.Tensor | None = None,
) -> torch.Tensor:
    """Disrupt P3/P4/P5 inside the GT person box by pushing features off the clean direction."""
    if len(patched_feats) != _SCALES or len(clean_feats) != _SCALES:
        raise ValueError("neck feature disruption needs exactly three feature scales")
    weight_sum = float(sum(scale_weights))
    if len(scale_weights) != _SCALES or weight_sum <= 0.0:
        raise ValueError("scale_weights needs three weights with a positive sum")
    img_h, img_w = img_hw
    device = patched_feats[0].device
    gt = None
    if target_boxes is not None:
        gt = patched_feats[0].new_tensor(target_boxes).to(device=device, dtype=torch.float32)
    per_image = torch.zeros((patched_feats[0].shape[0],), device=device, dtype=torch.float32)
    for fp_in, fc_in, scale_weight in zip(patched_feats, clean_feats, scale_weights, strict=True):
        fp = fp_in.float()
        fc = fc_in.detach().float()
        batch, _, height, width = fc.shape
        if gt is not None:
            xs = (torch.arange(width, device=device, dtype=torch.float32) + 0.5) * (img_w / width)
            ys = (torch.arange(height, device=device, dtype=torch.float32) + 0.5) * (img_h / height)
            inside = (
                (xs.view(1, 1, width) >= gt[:, 0].view(batch, 1, 1))
                & (xs.view(1, 1, width) <= gt[:, 2].view(batch, 1, 1))
                & (ys.view(1, height, 1) >= gt[:, 1].view(batch, 1, 1))
                & (ys.view(1, height, 1) <= gt[:, 3].view(batch, 1, 1))
            )
            inside = inside.clone()
            inside[~inside.flatten(1).any(dim=1)] = True
        else:
            inside = torch.ones((batch, height, width), device=device, dtype=torch.bool)
        mask = inside.flatten(1).to(fp.dtype)
        count = mask.sum(dim=1).clamp_min(1.0)
        fp_flat = fp.flatten(2)
        fc_flat = fc.flatten(2)
        fc_norm = fc_flat.norm(dim=1).clamp_min(1e-5)
        fp_norm = fp_flat.norm(dim=1).clamp_min(1e-5)
        cos = (fp_flat * fc_flat).sum(dim=1) / (fp_norm * fc_norm)
        fc_unit = fc_flat / fc_norm.unsqueeze(1)
        norm_scale = ((fc_norm * mask).sum(dim=1) / count).clamp_min(1e-4)
        saliency = (fc_norm / norm_scale.unsqueeze(1)).clamp(0.2, 4.0)
        proj = F.relu((fp_flat * fc_unit).sum(dim=1) / norm_scale.unsqueeze(1)) * saliency
        cell_loss = 0.5 * cos + 0.5 * proj
        per_image = per_image + float(scale_weight) * (cell_loss * mask).sum(dim=1) / count

    return weighted_mean(per_image / weight_sum, sample_weight)
