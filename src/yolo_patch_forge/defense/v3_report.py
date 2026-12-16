"""Compare frozen detector and mitigation results without rerunning inference."""

import json
from collections.abc import Iterator
from pathlib import Path

from yolo_patch_forge.defense.records import DEFENSE_DIR, V1_DEFENSE_DIR
from yolo_patch_forge.defense.report import _num, _pct, _table
from yolo_patch_forge.defense.v3_eval import EVAL_SUITES, load_frozen_v3, read_report, report_path
from yolo_patch_forge.defense.v3_schema import DEFENSE_V3_DIR


def _baseline(path: Path) -> dict:
    if not path.exists():
        return {}

    report = json.loads(path.read_bytes())
    primary = report["frozen"]["primary_detector"]
    metrics = {
        suite: next(row for row in rows if row["detector"] == primary)
        for suite, rows in report["detection"].items()
    }

    return {"detection": metrics, "mitigation": report.get("mitigation", {})}


def _detection(versions: dict) -> str:
    rows = []
    for suite in versions["v3"]["detection"]:
        if suite == "recorded":
            continue

        for version, report in versions.items():
            metrics = report.get("detection", {}).get(suite)
            if metrics is None:
                continue

            rows.append(
                [
                    suite,
                    version,
                    _num(metrics["auroc"]),
                    *[_pct(metrics[k][t]) for k in ("tpr", "fpr") for t in ("1%", "5%")],
                    _num(metrics["mean_iou_positives"]),
                ]
            )

    return _table(["Suite", "Version", "AUROC", "TPR@1", "TPR@5", "FPR@1", "FPR@5", "IoU"], rows)


def _trials(versions: dict) -> Iterator[tuple[str, str, dict]]:
    for suite in versions["v3"]["mitigation"]:
        for version, report in versions.items():
            data = report.get("mitigation", {}).get(suite)
            if not data:
                continue

            for trial in data["results"]:
                if not trial["frozen"] and not (version == "v3" and trial["recipe"]["oracle"]):
                    continue

                name = version if trial["frozen"] else "v3 oracle"
                yield suite, name, trial


def _mitigation(versions: dict) -> list[str]:
    attacks, preservation = [], []
    for suite, name, trial in _trials(versions):
        for kind in ("fni", "fpi"):
            for m in trial[kind]:
                attacks.append(
                    [
                        suite,
                        name,
                        m["model"],
                        kind.upper(),
                        _pct(m["recovery"]),
                        str(m.get("effective", "n/a")),
                        _pct(m.get("effective_fixed")),
                    ]
                )

        if suite != "coco_reserved":
            continue

        for cost in trial["negatives_cost"]:
            preservation.append(
                [
                    name,
                    cost["model"],
                    _num(cost["map50_before"]),
                    _num(cost["map50_after"]),
                    _num(cost["person_ap50_before"]),
                    _num(cost["person_ap50_after"]),
                ]
            )

    sections = []
    if attacks:
        sections.extend(
            [
                "## FNI recovery and FPI removal",
                _table(
                    ["Suite", "Version", "Model", "Mode", "Gap closed", "Effective", "Fixed"],
                    attacks,
                ),
            ]
        )

    if preservation:
        sections.extend(
            [
                "## Reserved COCO preservation",
                _table(
                    ["Version", "Model", "mAP50 before", "After", "Person AP50 before", "After"],
                    preservation,
                ),
            ]
        )

    return sections


def write_report(
    folder: Path = DEFENSE_V3_DIR, v1: Path = V1_DEFENSE_DIR, v2: Path = DEFENSE_DIR
) -> Path:
    frozen = load_frozen_v3(folder)
    detection, mitigation, timing = {}, {}, {}
    for suite in EVAL_SUITES:
        if not report_path(folder, suite).exists():
            continue

        report = read_report(folder, suite)
        detection[suite] = report.metrics
        timing[suite] = report.ms_per_image
        path = folder / f"test_report_mitigation_{suite}.json"
        if path.exists():
            data = json.loads(path.read_bytes())
            if data["suite"] != suite or data["frozen_sha256"] != report.frozen_sha256:
                raise ValueError(f"restore the matching {suite} mitigation report")

            mitigation[suite] = data

    if not detection:
        raise ValueError("evaluate at least one suite before writing a report")

    versions = {
        "v1": _baseline(v1 / "report.json"),
        "v2": _baseline(v2 / "report.json"),
        "v3": {"detection": detection, "mitigation": mitigation},
    }
    figures = [p.relative_to(folder).as_posix() for p in sorted((folder / "figures").glob("*.png"))]
    result = {
        "frozen": frozen.model_dump(mode="json"),
        "detection": detection,
        "mitigation": mitigation,
        "ms_per_image": timing,
        "figures": figures,
        "comparison": versions,
    }
    (folder / "report.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")

    val = frozen.val
    sections = [
        "# Patch defense v3",
        f"Frozen at {frozen.frozen_utc} on `{frozen.git_head}`. "
        f"Validation gates were {val.thr_at_1:.6g} at 1% FPR and {val.thr_at_5:.6g} at 5% FPR. "
        f"The pixel threshold was {val.pixel_threshold:g}. "
        f"Mitigation used `{frozen.mitigation.label()}`.",
        "## Detection across versions",
        "Earlier results informed v3 design. Reused suites measure regression. "
        "APRICOT uses box masks and reserved COCO negatives. Unseen prints appear separately.",
        _detection(versions),
        "## V3 diagnostics",
        "C is the fraction of negatives with fewer than 64 predicted pixels before gating.",
    ]
    rows = [
        [
            s,
            _num(timing[s]),
            _pct(m["C"]),
            _num(m["mean_iou_flagged_positives"]),
            _pct(m["unseen_benign_fpr"]["1%"]),
            _pct(m["unseen_benign_fpr"]["5%"]),
        ]
        for s, m in detection.items()
        if s != "recorded"
    ]
    sections.append(_table(["Suite", "ms/image", "C", "Flagged IoU", "Unseen@1", "Unseen@5"], rows))
    sections.extend(_mitigation(versions))

    if "recorded" in detection:
        sessions = detection["recorded"]["sessions"]
        rows = [
            [
                name,
                str(s["frames"]),
                _num(s["score_std"]),
                _num(s["mean_abs_change"]),
                str(s["flag_flips"]),
            ]
            for name, s in sessions.items()
        ]
        sections.extend(
            [
                "## Recorded sessions (qualitative)",
                _table(
                    ["Session", "Frames", "Score SD", "Mean absolute change", "Flag changes"], rows
                ),
            ]
        )

    sections.extend(f"![{Path(p).stem}]({p})" for p in figures)
    output = folder / "REPORT.md"
    output.write_text("\n\n".join(sections) + "\n")

    return output
