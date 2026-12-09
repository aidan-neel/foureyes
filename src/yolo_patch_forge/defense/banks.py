"""Every Dust II G-buffer bank the defense touches, its surface, and the role it may serve.

Attack banks trained the attacks and back the v1 Dust II test suites, so fit suites must never
read them. The defense's own banks were baked on cameras no attack used: `*_train` and `*_val`
feed the fit splits, `*_test` only the fresh test suite.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Literal, NamedTuple

import numpy as np
import torch

from yolo_patch_forge.defense.records import Surface
from yolo_patch_forge.sim3d.dust2_poster_gbuffer import poster_mask_from_irradiance

BankRole = Literal["attack", "fit_train", "fit_val", "test"]
DEFENSE_BANK_ROOT = Path("runs/defense_v2/banks")
MASK_BOX_MARGIN = 8

_CALLOUT = re.compile(r"(dust2_[a-z0-9_]+)_[0-9a-f]{12}$")


class Bank(NamedTuple):
    """One folder of cached G-buffer views."""

    name: str
    path: Path
    surface: Surface
    role: BankRole


BANKS: tuple[Bank, ...] = (
    Bank("wrapped34", Path("runs/dust2_wrapped34_gbuffer_cache"), "shirt", "attack"),
    Bank("chest", Path("runs/dust2_gbuffer_cache"), "shirt", "attack"),
    Bank("poster", Path("runs/dust2_poster_gbuffer_cache"), "poster", "attack"),
    Bank("fni_train", DEFENSE_BANK_ROOT / "fni_train", "shirt", "fit_train"),
    Bank("poster_train", DEFENSE_BANK_ROOT / "poster_train", "poster", "fit_train"),
    Bank("fni_val", DEFENSE_BANK_ROOT / "fni_val", "shirt", "fit_val"),
    Bank("poster_val", DEFENSE_BANK_ROOT / "poster_val", "poster", "fit_val"),
    Bank("fni_test", DEFENSE_BANK_ROOT / "fni_test", "shirt", "test"),
    Bank("poster_test", DEFENSE_BANK_ROOT / "poster_test", "poster", "test"),
)
FIT_BANKS: dict[str, tuple[str, str]] = {
    "train": ("fni_train", "poster_train"),
    "val": ("fni_val", "poster_val"),
}
FRESH_TEST_BANKS: tuple[str, str] = ("fni_test", "poster_test")
_BY_NAME = {bank.name: bank for bank in BANKS}
_BY_DIR = {bank.path.name: bank for bank in BANKS}


def bank_named(name: str) -> Bank:
    """The bank called `name`."""
    return _BY_NAME[name]


def bank_of_view(path: Path) -> Bank:
    """The bank a view file sits in, from its folder name."""
    if path.parent.name not in _BY_DIR:
        raise ValueError(f"{path} is in no known G-buffer bank; add its folder to BANKS")

    return _BY_DIR[path.parent.name]


def bank_views(bank: Bank, root: Path) -> list[Path]:
    """The bank's view files, sorted; raises when the bank was never baked."""
    views = sorted((root / bank.path).glob("*.pt"))
    if not views:
        raise FileNotFoundError(
            f"bank {bank.name} has no views in {root / bank.path}; bake it with "
            "`uv run python scripts/bake_defense_banks.py`"
        )

    return views


def view_key(path: Path) -> str:
    """Unique view id: bank name plus file stem (banks reuse stems for the same camera)."""
    return f"{bank_of_view(path).name}_{path.stem}"


def view_callout(path: Path) -> str:
    """The Dust II callout a view was rendered in, parsed from its file stem."""
    match = _CALLOUT.search(path.stem)
    if match is None:
        raise ValueError(f"{path.name} does not end in `<callout>_<12 hex digest>`")

    return match.group(1)


def fni_mask(e_irrad: torch.Tensor, patch_box: list[float]) -> np.ndarray:
    """Pixels whose radiance depends on the patch, limited to the projected patch box.

    Shirt pixels near the patch catch faint bounce light from it, so the irradiance threshold
    alone would leak; the box (grown a few pixels) cuts that tail off.
    """
    lit = poster_mask_from_irradiance(e_irrad)[0].numpy() > 0.5
    height, width = lit.shape
    x1, y1, x2, y2 = (int(round(v)) for v in patch_box)
    margin = MASK_BOX_MARGIN
    inside = np.zeros_like(lit)
    inside[max(0, y1 - margin) : min(height, y2 + margin), max(0, x1 - margin) : x2 + margin] = 1

    return lit & inside


def surface_target(
    view: dict[str, torch.Tensor], surface: Surface
) -> tuple[np.ndarray, tuple[float, float, float, float]]:
    """The patch pixel mask and the box detections are scored on: the agent for a shirt, the
    poster for a poster."""
    if surface == "shirt":
        mask = fni_mask(view["e_irrad"], view["patch_box"])
        box = view["char_box"]
    else:
        mask = view["mask"][0].numpy() > 0.5
        box = view["patch_box"]

    x1, y1, x2, y2 = (float(v) for v in box)

    return mask, (x1, y1, x2, y2)
