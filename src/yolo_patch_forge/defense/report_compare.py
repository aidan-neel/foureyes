"""v1 versus v2 tables, read from v1's `report.json` and v2's one-shot test reports."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path

from pydantic import BaseModel

from yolo_patch_forge.defense.evaluate import SuiteReport
from yolo_patch_forge.defense.mitigation_test import MitigationReport

PRIMARY = "segnet"


class _V1Metrics(BaseModel):
    detector: str
    auroc: float | None
    tpr: dict[str, float | None]
    fpr: dict[str, float | None]


class _V1Attack(BaseModel):
    model: str
    recovery: float | None


class _V1Recipe(BaseModel):
    frozen: bool
    fni: list[_V1Attack]
    fpi: list[_V1Attack]


class _V1Mitigation(BaseModel):
    results: list[_V1Recipe]


class _V1Report(BaseModel):
    detection: dict[str, list[_V1Metrics]]
    mitigation: dict[str, _V1Mitigation]


Formatter = Callable[[float | None], str]


def load_v1(path: Path) -> _V1Report | None:
    """v1's report.json, or `None` when v1 was never reported."""
    if not path.is_file():
        return None

    return _V1Report.model_validate(json.loads(path.read_text()))


def detection_rows(
    v1: _V1Report, reports: dict[str, SuiteReport], pct: Formatter, num: Formatter
) -> list[list[str]]:
    """Per suite both versions ran: segmenter AUROC, TPR and FPR at the 1% and 5% gates."""
    rows: list[list[str]] = []
    for suite, report in reports.items():
        old = next((m for m in v1.detection.get(suite, []) if m.detector == PRIMARY), None)
        new = next(m for m in report.metrics if m.detector == PRIMARY)
        if old is None:
            continue

        rows.append(
            [
                suite,
                f"{num(old.auroc)} -> {num(new.auroc)}",
                f"{pct(old.tpr['1%'])} -> {pct(new.tpr['1%'])}",
                f"{pct(old.tpr['5%'])} -> {pct(new.tpr['5%'])}",
                f"{pct(old.fpr['5%'])} -> {pct(new.fpr['5%'])}",
            ]
        )

    return rows


def mitigation_rows(
    v1: _V1Report, reports: dict[str, MitigationReport], num: Formatter
) -> list[list[str]]:
    """Per suite, metric, and model: frozen-recipe recovery (FNI) or removal (FPI)."""
    rows: list[list[str]] = []
    for suite, report in reports.items():
        old = v1.mitigation.get(suite)
        if old is None:
            continue

        old_frozen = next(r for r in old.results if r.frozen)
        new_frozen = next(r for r in report.results if r.frozen)
        for kind, before, after in (
            ("FNI recovery", old_frozen.fni, new_frozen.fni),
            ("FPI removal", old_frozen.fpi, new_frozen.fpi),
        ):
            previous = {m.model: m.recovery for m in before}
            for metric in after:
                if metric.model in previous:
                    rows.append(
                        [
                            suite,
                            kind,
                            metric.model,
                            f"{num(previous[metric.model])} -> {num(metric.recovery)}",
                        ]
                    )

    return rows
