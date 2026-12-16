"""T-SEA-style model-level shake-drop for feature maps entering each detection head."""

from __future__ import annotations

from collections.abc import Generator
from contextlib import contextmanager

import torch

_Feats = list[torch.Tensor] | tuple[torch.Tensor, ...]


def _shake_feats(feats: _Feats, std: float) -> _Feats:
    shaken = [feat * (1.0 + (2.0 * torch.rand_like(feat) - 1.0) * std) for feat in feats]
    if isinstance(feats, tuple):
        return tuple(shaken)

    return shaken


def _shake_args(args: tuple[object, ...], std: float) -> tuple[object, ...] | None:
    first = args[0] if args else None
    if isinstance(first, (list, tuple)):
        if not first or not all(isinstance(item, torch.Tensor) for item in first):
            return None
        feats: _Feats = first

        return (_shake_feats(feats, std), *args[1:])
    if not any(isinstance(item, torch.Tensor) for item in args):
        return None

    return tuple(
        item * (1.0 + (2.0 * torch.rand_like(item) - 1.0) * std)
        if isinstance(item, torch.Tensor)
        else item
        for item in args
    )


class SurrogateShakeHooks:
    """Perturb detection-head input features while enabled, leaving clean passes untouched."""

    def __init__(self, ensemble: object, std: float) -> None:
        self.std = float(std)
        self.enabled = False
        self._active_idx: int | None = None
        self._handles: list[torch.utils.hooks.RemovableHandle] = []
        models = getattr(ensemble, "models", None)
        detectors = list(models) if models is not None else [ensemble]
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
        def hook(_module: torch.nn.Module, args: tuple[object, ...]) -> tuple[object, ...] | None:
            if not self.enabled or self.std <= 0.0:
                return None
            if self._active_idx is not None and self._active_idx != idx:
                return None

            return _shake_args(args, self.std)

        return hook

    @property
    def hook_count(self) -> int:
        return len(self._handles)

    def enable(self, model_idx: int | None = None) -> None:
        self._active_idx = model_idx
        self.enabled = True

    def disable(self) -> None:
        self.enabled = False
        self._active_idx = None

    @contextmanager
    def active(self, model_idx: int | None = None) -> Generator[SurrogateShakeHooks, None, None]:
        previous_enabled, previous_idx = self.enabled, self._active_idx
        self.enable(model_idx)
        try:
            yield self
        finally:
            self.enabled, self._active_idx = previous_enabled, previous_idx

    def remove(self) -> None:
        for handle in self._handles:
            handle.remove()
        self._handles.clear()
        self.disable()
