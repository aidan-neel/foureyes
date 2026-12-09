"""Collect the frozen calibration and every one-shot test report into report.json and REPORT.md.

Nothing here rescores a test suite: tables come from the saved test reports. Figures re-run the
frozen detector and mitigation on a handful of test images only to draw them.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

from yolo_patch_forge.defense.calibrate import FrozenCalibration, load_frozen
from yolo_patch_forge.defense.data import load_partition
from yolo_patch_forge.defense.evaluate import EVAL_ORDER, SuiteReport, load_report, report_path
from yolo_patch_forge.defense.mitigation_test import (
    MITIGATION_SUITES,
    MitigationReport,
    RecipeResult,
    mitigation_report_path,
)
from yolo_patch_forge.defense.records import DEFENSE_DIR, V1_DEFENSE_DIR, read_index
from yolo_patch_forge.defense.report_compare import detection_rows, load_v1, mitigation_rows
from yolo_patch_forge.defense.report_figures import draw_figures
from yolo_patch_forge.defense.report_text import HONESTY, LIMITATIONS, PROTOCOL
from yolo_patch_forge.defense.splits import load_manifest
from yolo_patch_forge.defense.train_detector import TrainSummary, load_train_summary

MANIFEST_NAME = "split_manifest.json"


def _pct(value: float | None) -> str:
    return "n/a" if value is None else f"{100 * value:.1f}%"


def _num(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.3f}"


def _table(header: list[str], rows: list[list[str]]) -> str:
    lines = [header, ["---"] * len(header), *rows]

    return "\n".join(f"| {' | '.join(cells)} |" for cells in lines)


def _frozen_section(frozen: FrozenCalibration, summary: TrainSummary) -> str:
    rows = [
        [
            name,
            _num(d.val_auroc),
            *(f"{p.threshold:.4g} (TPR {_pct(p.val_tpr)})" for p in d.operating_points),
            f"{'x peak ' if d.pixel_rule.relative else ''}{d.pixel_rule.value}",
            _num(d.val_mean_iou),
        ]
        for name, d in frozen.detectors.items()
    ]
    header = ["detector", "val AUROC", "thr @1% FPR", "thr @5% FPR", "pixel rule", "val IoU"]
    recipe = frozen.mitigation
    objective = ", ".join(f"{k}={v:.3f}" for k, v in frozen.mitigation_val_objective.items())

    return "\n\n".join(
        [
            f"Frozen {frozen.frozen_utc} at git `{frozen.git_head}` "
            f"(uncommitted src/tests changes: {frozen.git_dirty}). Checkpoint "
            f"`{next(iter(frozen.checkpoints))}` SHA-256 `{summary.checkpoint_sha256}`, "
            f"variant `{summary.selected_variant}` epoch {summary.selected_epoch}, inference "
            f"`{frozen.segnet_inference.model_dump()}`.",
            _table(header, rows),
            f"Mitigation recipe (val-selected): gate at {_pct(recipe.gate_fpr)} val FPR, "
            f"dilate {recipe.dilation_px} px, fill `{recipe.fill}`, drop boxes >= 50% inside "
            f"the mask. Val objective per recipe: {objective}.",
        ]
    )


def _detection_section(report: SuiteReport) -> str:
    header = ["detector", "pos", "neg (from)", "AUROC", "TPR@1%", "TPR@5%", "FPR@1%", "FPR@5%"]
    header += ["IoU (all pos)", "IoU (flagged)"]
    rows = [
        [
            m.detector,
            str(m.positives),
            f"{m.negatives} ({m.negatives_from})",
            _num(m.auroc),
            _pct(m.tpr["1%"]),
            _pct(m.tpr["5%"]),
            _pct(m.fpr["1%"]),
            _pct(m.fpr["5%"]),
            _num(m.mean_iou_positives),
            _num(m.mean_iou_flagged_positives),
        ]
        for m in report.metrics
    ]

    return _table(header, rows)


def _groups_section(report: SuiteReport, primary: str) -> str:
    metrics = next(m for m in report.metrics if m.detector == primary)
    rows = [[key, str(g.count), _pct(g.flagged_rate)] for key, g in metrics.groups.items()]

    return _table(["group", "n", f"flagged at 5% gate ({primary})"], rows)


def _recipe_rows(result: RecipeResult) -> list[list[str]]:
    name = result.recipe.label() + (" (frozen)" if result.frozen else "")
    rows: list[list[str]] = []
    for kind, metrics in (("FNI recall", result.fni), ("FPI halluc.", result.fpi)):
        for m in metrics:
            rows.append(
                [
                    name,
                    kind,
                    m.model,
                    str(m.positives),
                    _pct(m.clean_rate),
                    _pct(m.attacked_rate),
                    _pct(m.defended_rate),
                    _pct(m.defended_clean_rate),
                    _num(m.recovery),
                    f"{_pct(m.effective_fixed)} of {m.effective}",
                ]
            )

    return rows


def _mitigation_section(report: MitigationReport) -> str:
    header = ["recipe", "metric", "model", "n", "clean ref", "attacked", "defended"]
    header += ["defended ref", "recovery", "effective fixed"]
    rows = [row for result in report.results for row in _recipe_rows(result)]
    cost_header = ["recipe", "model", "neg flagged", "dets before->after", "person before->after"]
    cost_header += ["mAP50 before->after", "person AP50 before->after"]
    cost_rows = [
        [
            r.recipe.label(),
            c.model,
            _pct(r.negative_flagged_rate),
            f"{c.detections_before}->{c.detections_after}",
            f"{c.person_before}->{c.person_after}",
            f"{_num(c.map50_before)}->{_num(c.map50_after)}",
            f"{_num(c.person_ap50_before)}->{_num(c.person_ap50_after)}",
        ]
        for r in report.results
        for c in r.negatives_cost
    ]
    parts = [_table(header, rows)] if rows else []
    parts.append(_table(cost_header, cost_rows))

    return "\n\n".join(parts)


def _subsets_section(report: SuiteReport, primary: str) -> str:
    metrics = next(m for m in report.metrics if m.detector == primary)
    rows = [
        [
            name,
            str(sub.positives),
            str(sub.negatives),
            _num(sub.auroc),
            _pct(sub.tpr["5%"]),
            _pct(sub.fpr["1%"]),
            _pct(sub.fpr["5%"]),
        ]
        for name, sub in metrics.subsets.items()
    ]
    header = ["subset", "pos", "neg", "AUROC", "TPR@5%", "FPR@1%", "FPR@5%"]

    return _table(header, rows) if rows else ""


def _comparison_section(
    root: Path, reports: dict[str, SuiteReport], mitigations: dict[str, MitigationReport]
) -> str:
    v1 = load_v1(root / V1_DEFENSE_DIR / "report.json")
    if v1 is None:
        return "No v1 report.json was found, so there is no v1 comparison."

    detection = _table(
        ["suite", "AUROC v1 -> v2", "TPR@1% v1 -> v2", "TPR@5% v1 -> v2", "FPR@5% v1 -> v2"],
        detection_rows(v1, reports, _pct, _num),
    )
    mitigation = _table(
        ["suite", "metric", "model", "frozen recipe v1 -> v2"],
        mitigation_rows(v1, mitigations, _num),
    )

    return f"{detection}\n\n{mitigation}"


def write_report(
    root: Path, cache_dir: Path, weights_dir: Path, device: str, defense_dir: Path = DEFENSE_DIR
) -> Path:
    """Write report.json, REPORT.md, and figures from the saved calibration and test reports."""
    frozen = load_frozen(defense_dir)
    summary = load_train_summary(defense_dir)
    manifest = load_manifest(defense_dir / MANIFEST_NAME)
    partition = load_partition(cache_dir)
    suites = [s for s in EVAL_ORDER if report_path(s, defense_dir).is_file()]
    reports = {suite: load_report(suite, defense_dir) for suite in suites}
    mitigations = {
        suite: MitigationReport.model_validate_json(
            mitigation_report_path(suite, defense_dir).read_text()
        )
        for suite in MITIGATION_SUITES
        if mitigation_report_path(suite, defense_dir).is_file()
    }
    sizes = {suite: Counter(r.kind for r in read_index(suite, cache_dir)) for suite in suites}
    figures = draw_figures(frozen, root, cache_dir, weights_dir, device, defense_dir)
    payload = {
        "frozen": frozen.model_dump(),
        "train": summary.model_dump(exclude={"history"}),
        "manifest_splits": Counter(entry.split for entry in manifest.entries),
        "coco_partition": {
            "used_by_attacks_or_v1": partition.used_by_attacks_or_v1,
            "train_backgrounds": len(partition.train_backgrounds),
            "val_backgrounds": len(partition.val_backgrounds),
            "reserved_test": len(partition.reserved_test),
            "test_texture_photos": len(partition.test_texture_photos),
        },
        "suite_sizes": sizes,
        "detection": {s: [m.model_dump() for m in r.metrics] for s, r in reports.items()},
        "mitigation": {s: r.model_dump() for s, r in mitigations.items()},
        "figures": [path.as_posix() for path in figures],
    }
    (defense_dir / "report.json").write_text(json.dumps(payload, indent=2, default=str) + "\n")

    sections = ["# Patch detection and mitigation v2: leak-free report", HONESTY, PROTOCOL]
    sections.append(
        "## Suite sizes\n\n"
        + _table(
            ["suite", "patch", "benign", "clean"],
            [
                [s, *(str(c.get(k, 0)) for k in ("patch", "benign", "clean"))]
                for s, c in sizes.items()
            ],
        )
    )
    sections.append("## Frozen before testing\n\n" + _frozen_section(frozen, summary))
    sections.append("## v1 versus v2\n\n" + _comparison_section(root, reports, mitigations))
    for suite, report in reports.items():
        sections.append(f"## Detection: {suite}\n\n" + _detection_section(report))
        subsets = _subsets_section(report, frozen.primary_detector)
        if subsets:
            sections.append(f"### {suite}: subsets ({frozen.primary_detector})\n\n" + subsets)
        sections.append(
            f"### {suite}: groups\n\n" + _groups_section(report, frozen.primary_detector)
        )

    for suite, mitigation in mitigations.items():
        sections.append(f"## Mitigation: {suite}\n\n" + _mitigation_section(mitigation))

    sections.append("## Figures\n\n" + "\n".join(f"- `{p.as_posix()}`" for p in figures))
    sections.append(LIMITATIONS)
    path = defense_dir / "REPORT.md"
    path.write_text("\n\n".join(sections) + "\n")

    return path
