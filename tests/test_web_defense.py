import json
from pathlib import Path
from typing import Any, cast

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from yolo_patch_forge.config import ForgeSettings
from yolo_patch_forge.web.app import WebSettings, create_app
from yolo_patch_forge.web.defense import report_notes
from yolo_patch_forge.web.sim_service import MitsubaEngine

REPORT_MD = """# Patch detection

## Protocol

- **Splits.** Patches are grouped into lineages
  and each lineage sits in one split.
- **Freeze, then test once.** Thresholds are frozen first.

## Suite sizes

| suite | patch |

## Limitations

- No adaptive attacker.
"""


def _metrics(detector: str, auroc: float | None) -> dict:
    return {
        "detector": detector,
        "positives": 48,
        "negatives": 96,
        "negatives_from": "test_id",
        "auroc": auroc,
        "tpr": {"1%": 0.9, "5%": 0.95},
        "fpr": {"1%": 0.0, "5%": 0.03},
        "mean_iou_positives": 0.8,
        "mean_iou_flagged_positives": None,
        "mean_mask_area_negatives": 0.0,
        "shortcut_auroc_benign_vs_clean": 0.7,
        "groups": {
            "mode:fni": {"count": 16, "flagged_rate": 0.9},
            "negative:clean": {"count": 72, "flagged_rate": 0.0},
            "patch:runs/x/patch_raw.png": {"count": 4, "flagged_rate": 1.0},
        },
    }


def _attack(model: str) -> dict:
    return {
        "model": model,
        "positives": 24,
        "clean_rate": 0.75,
        "attacked_rate": 0.4,
        "defended_rate": 0.6,
        "defended_clean_rate": 0.75,
        "recovery": 0.5,
        "effective": 8,
        "effective_fixed": None,
    }


def _report() -> dict:
    recipe = {"gate_fpr": 0.05, "dilation_px": 12, "fill": "telea", "suppress_inside": True}
    point = {"target_fpr": 0.01, "threshold": 0.99, "val_tpr": 0.99, "val_fpr": 0.007}
    cost = {
        "model": "yolo11n.pt",
        "images": 500,
        "flagged_rate": 0.028,
        "detections_before": 10,
        "detections_after": 9,
        "person_before": 5,
        "person_after": 5,
        "map50_before": 0.53,
        "map50_after": 0.52,
        "person_ap50_before": None,
        "person_ap50_after": None,
    }
    result = {
        "recipe": recipe,
        "frozen": True,
        "fni": [_attack("yolo11n.pt")],
        "fpi": [],
        "negatives_cost": [cost],
        "negative_flagged_rate": 0.03,
    }
    detector = {
        "name": "segnet",
        "operating_points": [point],
        "pixel_rule": {"relative": False, "value": 0.6},
        "val_auroc": 0.999,
        "val_mean_iou": 0.94,
        "val_positives": 228,
        "val_negatives": 276,
    }
    return {
        "frozen": {
            "frozen_utc": "2026-12-09T11:19:27+00:00",
            "git_head": "df9c76e",
            "git_dirty": False,
            "calibration_suite": "val",
            "checkpoints": {"runs/defense/checkpoints/segnet.pt": "2df6"},
            "primary_detector": "segnet",
            "detectors": {"segnet": detector},
            "mitigation": recipe,
        },
        "train": {"selected_variant": "lraspp", "selected_epoch": 13, "history": []},
        "manifest_splits": {"train": 18, "val": 6},
        "coco_partition": {"reserved_test": 500},
        "suite_sizes": {"test_id": {"patch": 48, "clean": 72}},
        "detection": {"test_id": [_metrics("segnet", 0.99)], "apricot": [_metrics("segnet", None)]},
        "mitigation": {
            "test_id": {
                "suite": "test_id",
                "scored_utc": "t",
                "frozen_utc": "t",
                "results": [result],
            }
        },
        "figures": ["runs/defense/figures/test_id.png"],
    }


@pytest.fixture
def runs(tmp_path: Path) -> Path:
    runs = tmp_path / "runs"
    defense = runs / "defense"
    (defense / "figures").mkdir(parents=True)
    (defense / "report.json").write_text(json.dumps(_report()))
    (defense / "REPORT.md").write_text(REPORT_MD)
    Image.new("RGB", (8, 8)).save(defense / "figures" / "test_id.png")
    (runs / "defense_v2" / "logs").mkdir(parents=True)

    return runs


@pytest.fixture
def client(runs: Path, tmp_path: Path):
    forge = ForgeSettings(runs_dir=runs, device="cpu")
    engine = MitsubaEngine(forge, cast(Any, object), cast(Any, object))
    web = WebSettings(web_dataset_dir=tmp_path / "dataset", web_dist_dir=tmp_path / "dist")
    with TestClient(create_app(web, forge, engine)) as test_client:
        yield test_client


def test_defense_lists_only_runs_with_a_finished_report(client):
    body = client.get("/api/defense").json()

    assert [run["run"] for run in body["runs"]] == ["defense"]
    run = body["runs"][0]
    assert run["label"] == "v1" and run["frozen"]["primary_detector"] == "segnet"
    assert run["frozen"]["detectors"]["segnet"]["operating_points"][0]["target_fpr"] == 0.01
    assert [suite["suite"] for suite in run["suites"]] == ["test_id", "apricot"]
    assert client.get(run["report_url"]).text == REPORT_MD


def test_defense_suite_keeps_summary_groups_mitigation_and_figure(client):
    test_id, apricot = client.get("/api/defense").json()["runs"][0]["suites"]

    assert test_id["sizes"] == {"patch": 48, "clean": 72}
    assert list(test_id["detection"][0]["groups"]) == ["mode:fni", "negative:clean"]
    assert test_id["mitigation"]["results"][0]["fni"][0]["recovery"] == 0.5
    assert client.get(test_id["figure_url"]).headers["content-type"] == "image/png"
    assert apricot["mitigation"] is None and apricot["figure_url"] is None
    assert apricot["detection"][0]["auroc"] is None


def test_defense_v2_appears_once_its_report_lands_and_bad_reports_are_skipped(client, runs):
    (runs / "defense_v2" / "report.json").write_text(json.dumps(_report()))
    assert [run["label"] for run in client.get("/api/defense").json()["runs"]] == ["v1", "v2"]

    (runs / "defense" / "report.json").write_text(json.dumps({"frozen": {}}))
    assert [run["label"] for run in client.get("/api/defense").json()["runs"]] == ["v2"]


def test_report_notes_keep_protocol_and_limitation_bullets_with_wrapped_lines():
    notes = report_notes(REPORT_MD)

    assert [note.section for note in notes] == ["Protocol", "Limitations"]
    assert notes[0].items == [
        "**Splits.** Patches are grouped into lineages and each lineage sits in one split.",
        "**Freeze, then test once.** Thresholds are frozen first.",
    ]
    assert notes[1].items == ["No adaptive attacker."]
