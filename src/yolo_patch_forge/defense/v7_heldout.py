"""One-shot v7 held-out scoring, the 22-frame `recorded` anti-regression gate and contact sheet.

Only the `held-out` CLI step may import this, and only after `frozen_operating_points.json`
exists: thresholds come from the frozen `val` calibration and are never refit here.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import cv2
import numpy as np
import torch

from yolo_patch_forge.defense.calibrate import git_state
from yolo_patch_forge.defense.detectors.segnet_v3 import V3DetectorEngine, V3InferenceConfig
from yolo_patch_forge.defense.lineage import sha256_file
from yolo_patch_forge.defense.local_runner import apply_fill, dilate_mask
from yolo_patch_forge.defense.metrics import auroc
from yolo_patch_forge.defense.v3_letterbox import letterbox_rgb, unpad_prob_map
from yolo_patch_forge.defense.v3_metrics import sample_result
from yolo_patch_forge.defense.v3_schema import (
    V3_CACHE_DIR,
    V3SampleRecord,
    load_v3_sample,
    read_v3_index,
)

HELD_OUT = (
    "coco_reserved",
    "test_id",
    "dust2_fni",
    "dust2_fpi",
    "dust2_fresh",
    "photoreal_real_test",
    "apricot",
)
PHOTOREAL_REAL_DIR = V3_CACHE_DIR / "photoreal_real"
PHOTOREAL_REAL_INDEX = V3_CACHE_DIR / "photoreal_real_index.jsonl"
CLIP1 = (2, 3, 4, 5, 6, 7, 8, 15, 16, 17, 18)
CLIP2 = (23, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35)
GENUINE = CLIP1 + CLIP2
NONVIS = (0, 1, 9, 10, 11, 12, 13, 14, 19, 20, 21, 22, 24, 25, *range(36, 46))
CLEAN = tuple(range(46, 60))
V5_RESULTS = Path("runs/defense_v5/test_eval_results.json")
V6_RESULTS = Path("runs/defense_v6/held_out_results.json")
FROZEN_NAME = "frozen_operating_points.json"
RESULTS_NAME = "held_out_results.json"


@dataclass
class Frame:
    suite: str
    index: int
    record: V3SampleRecord
    path: str
    score: float
    iou: float | None
    prob: np.ndarray | None = None


def load_held_out(suite: str) -> tuple[list[V3SampleRecord], Path]:
    """Records and cache root for one held-out suite (or `recorded`)."""
    if suite == "photoreal_real_test":
        rows = [json.loads(line) for line in PHOTOREAL_REAL_INDEX.read_text().splitlines() if line]
        records = [V3SampleRecord.model_validate(r) for r in rows if r["suite"] == "photoreal_test"]
        cache = PHOTOREAL_REAL_DIR
    elif suite in (*HELD_OUT, "recorded"):
        records, cache = read_v3_index(suite, V3_CACHE_DIR), V3_CACHE_DIR  # type: ignore[arg-type]
    else:
        raise ValueError(f"{suite!r} is not a v7 held-out suite")
    if not records:
        raise ValueError(f"held-out suite {suite} is empty")
    if suite == "recorded" and len(records) != 60:
        raise ValueError(f"recorded must hold exactly 60 frames, found {len(records)}")
    return records, cache


@torch.inference_mode()
def score_frames(
    engine: V3DetectorEngine,
    suite: str,
    records: list[V3SampleRecord],
    cache: Path,
    *,
    thr5: float,
    pixel: float,
    flagged_pixel: float,
    keep_probs: set[int] = frozenset(),  # type: ignore[assignment]
) -> list[Frame]:
    """Fair @640 letterboxed scoring; masks use the flagged cutoff once the frame is flagged."""
    frames = []
    for index, record in enumerate(records):
        sample = load_v3_sample(record, cache)
        canvas, rect = letterbox_rgb(sample.image)
        image = torch.from_numpy(canvas).permute(2, 0, 1)[None].float() / 255
        probs, _, scores = engine(image)
        score = float(scores.reshape(-1)[0])
        prob = unpad_prob_map(probs[0, 0].float().cpu().numpy(), rect, sample.image.shape[:2])
        mask = prob >= (flagged_pixel if score >= thr5 else pixel)
        result = sample_result(record, mask, sample.mask & bool(record.label), score)
        frames.append(
            Frame(
                suite=suite,
                index=index,
                record=record,
                path=str(cache / record.suite / record.image_path),
                score=score,
                iou=result.iou,
                prob=prob if index in keep_probs else None,
            )
        )
    return frames


def _mean(values: list[float]) -> float | None:
    return round(float(np.mean(values)), 4) if values else None


def suite_metrics(frames: list[Frame], thr5: float, thr1: float) -> dict:
    pos = [f for f in frames if f.record.label]
    neg = [f for f in frames if not f.record.label]
    out: dict = {"n_pos": len(pos), "n_neg": len(neg)}
    if pos:
        hits = [f for f in pos if f.score >= thr5]
        out |= {
            "tpr_at_5": round(len(hits) / len(pos), 4),
            "tpr_at_1": round(sum(f.score >= thr1 for f in pos) / len(pos), 4),
            "misses_at_5": len(pos) - len(hits),
            "mean_iou": _mean([f.iou for f in pos if f.iou is not None]),
            "flagged_iou": _mean([f.iou for f in hits if f.iou is not None]),
        }
    if neg:
        out |= {
            "fpr_at_5": round(sum(f.score >= thr5 for f in neg) / len(neg), 4),
            "fpr_at_1": round(sum(f.score >= thr1 for f in neg) / len(neg), 4),
        }
    if pos and neg:
        scores = [f.score for f in pos + neg]
        out["auroc"] = auroc(scores, [1] * len(pos) + [0] * len(neg))
    return out


def prior_recorded_hits(extra: Sequence[Path] = ()) -> dict[str, set[int]]:
    """Genuine-frame hit sets of every earlier frozen version from their saved results.

    `extra` lists v7-format `held_out_results.json` files, keyed `<label>@<parent dir>`.
    """
    prior: dict[str, set[int]] = {}
    for path in extra:
        if path.is_file():
            data = json.loads(path.read_text())
            prior[f"{data['label']}@{path.parent.name}"] = set(data["recorded"]["hit_indices"])
    if V5_RESULTS.is_file():
        per_frame = json.loads(V5_RESULTS.read_text())["recorded_anti_regression"]["per_frame"]
        for name in per_frame[0]["hits"]:
            prior[name] = {row["idx"] for row in per_frame if row["hits"][name]}
    if V6_RESULTS.is_file():
        for name, entry in json.loads(V6_RESULTS.read_text()).items():
            prior[name] = set(entry["recorded"]["hit_indices"])
    return {name: hits & set(GENUINE) for name, hits in prior.items()}


def recorded_gate(frames: list[Frame], thr5: float, prior: dict[str, set[int]]) -> dict:
    """22 genuine / 24 non-visible / 14 clean breakdown with every regression vs prior hits."""
    by_index = {f.index: f for f in frames}
    hits = sorted(i for i in GENUINE if by_index[i].score >= thr5)
    hit_set = set(hits)
    return {
        "thr_at_5": thr5,
        "genuine_hits": len(hits),
        "genuine_total": len(GENUINE),
        "clip1_hits": len(hit_set & set(CLIP1)),
        "clip2_hits": len(hit_set & set(CLIP2)),
        "hit_indices": hits,
        "missed_indices": sorted(set(GENUINE) - hit_set),
        "nonvis_fp": sorted(i for i in NONVIS if by_index[i].score >= thr5),
        "clean_fp": sorted(i for i in CLEAN if by_index[i].score >= thr5),
        "regressions": {name: sorted(h - hit_set) for name, h in prior.items()},
        "prior_genuine_hits": {name: len(h) for name, h in prior.items()},
        "margins_genuine": {str(i): round(by_index[i].score - thr5, 3) for i in GENUINE},
    }


def physical_score(apricot_tpr5: float, recorded_tpr5: float) -> int:
    return round(50 * (apricot_tpr5 + recorded_tpr5))


def per_frame_rows(frames: list[Frame], thr5: float, thr1: float) -> list[dict]:
    group = {**dict.fromkeys(GENUINE, "genuine"), **dict.fromkeys(NONVIS, "nonvis")}
    group |= dict.fromkeys(CLEAN, "clean")
    rows = []
    for f in frames:
        row = {
            "suite": f.suite,
            "index": f.index,
            "sample_id": f.record.sample_id,
            "path": f.path,
            "label": f.record.label,
            "score": round(f.score, 5),
            "flagged_at_5": f.score >= thr5,
            "flagged_at_1": f.score >= thr1,
            "iou": None if f.iou is None else round(f.iou, 4),
        }
        if f.suite == "recorded":
            row["group"] = group.get(f.index)
        rows.append(row)
    return rows


def _panel(rgb: np.ndarray, width: int) -> np.ndarray:
    height = max(1, round(rgb.shape[0] * width / rgb.shape[1]))
    return cv2.resize(rgb, (width, height), interpolation=cv2.INTER_AREA)


def _triplet(frame: Frame, cache: Path, thr5: float, recipe: dict, width: int) -> np.ndarray:
    rgb = load_v3_sample(frame.record, cache).image
    prob = frame.prob if frame.prob is not None else np.zeros(rgb.shape[:2], np.float32)
    flagged = frame.score >= thr5
    heat = cv2.applyColorMap(np.clip(prob * 255, 0, 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
    heat = cv2.addWeighted(rgb, 0.45, cv2.cvtColor(heat, cv2.COLOR_BGR2RGB), 0.55, 0)
    mask = prob >= recipe["flagged_pixel_threshold"]
    mask = dilate_mask(mask, int(recipe["dilation_px"])) if flagged else np.zeros_like(mask)
    mitigated = apply_fill(rgb, mask, recipe["fill"])
    row = np.concatenate([_panel(x, width) for x in (rgb, heat, mitigated)], axis=1)
    label = f"#{frame.index}  score {frame.score:+.2f}  margin {frame.score - thr5:+.2f}  "
    label += "HIT" if flagged else "MISS"
    bar = np.full((28, row.shape[1], 3), 255 if flagged else 40, np.uint8)
    color = (0, 120, 0) if flagged else (255, 90, 90)
    cv2.putText(bar, label, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2, cv2.LINE_AA)
    return np.concatenate([bar, row], axis=0)


def _stack(tiles: list[np.ndarray]) -> np.ndarray:
    width = max(t.shape[1] for t in tiles)
    padded = [np.pad(t, ((0, 6), (0, width - t.shape[1]), (0, 0))) for t in tiles]
    return np.concatenate(padded, axis=0)


def render_recorded_contact(
    frames: list[Frame],
    cache: Path,
    thr5: float,
    recipe: dict,
    out: Path,
    width: int = 240,
    label: str = "v7",
) -> Path:
    """Clip 1 (left) and Clip 2 (right): Input | Heatmap | Mitigated, one row per frame."""
    by_index = {f.index: f for f in frames}
    cols = [
        _stack([_triplet(by_index[i], cache, thr5, recipe, width) for i in c])
        for c in (CLIP1, CLIP2)
    ]
    height = max(c.shape[0] for c in cols)
    cols = [np.pad(c, ((0, height - c.shape[0]), (0, 12), (0, 0))) for c in cols]
    body = np.concatenate(cols, axis=1)
    hits = sum(by_index[i].score >= thr5 for i in GENUINE)
    title = np.full((44, body.shape[1], 3), 255, np.uint8)
    text = f"{label} recorded genuine frames: {hits}/22 at thr@5 {thr5:+.3f}"
    text += "  (Input | Heatmap | Gray)"
    cv2.putText(title, text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2, cv2.LINE_AA)
    sheet = np.concatenate([title, body], axis=0)
    out.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(out), cv2.cvtColor(sheet, cv2.COLOR_RGB2BGR)):
        raise OSError(f"could not write contact sheet {out}")
    return out


def write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def run_held_out(
    out_dir: Path,
    device: str,
    smoke: int = 0,
    *,
    canonical: Path,
    prior_results: Sequence[Path] = (),
) -> dict:
    """One-shot held-out + `recorded` gate from `<out_dir>/frozen_operating_points.json` only."""
    frozen_path = out_dir / FROZEN_NAME
    if not frozen_path.is_file():
        raise SystemExit(f"{frozen_path} missing: run `freeze` before any held-out evaluation")
    if (out_dir / RESULTS_NAME).exists():
        raise SystemExit(f"{out_dir / RESULTS_NAME} exists: held-out evaluation is one-shot")
    if smoke and out_dir.resolve() == canonical.resolve():
        raise SystemExit(f"--smoke is for debugging only and refuses the canonical {canonical}")
    frozen = json.loads(frozen_path.read_text())
    for name, digest in frozen["checkpoints"].items():
        if sha256_file(Path(name)) != digest:
            raise SystemExit(f"{name} changed since freeze; restore the frozen file")
    head, _ = git_state(Path("."))
    if head != frozen["git_head"]:
        print(f"[held-out] WARNING: HEAD {head[:10]} != frozen {frozen['git_head'][:10]}")

    thr5, thr1 = float(frozen["val"]["thr_at_5"]), float(frozen["val"]["thr_at_1"])
    pixel = float(frozen["val"]["pixel_threshold"])
    flagged = float(frozen["val"]["flagged_pixel_threshold"])
    engine = V3DetectorEngine(V3InferenceConfig.model_validate(frozen["inference"]), device)
    results: dict = {"label": frozen["label"], "thr_at_5": thr5, "thr_at_1": thr1, "suites": {}}
    rows: list[dict] = []
    for suite in (*HELD_OUT, "recorded"):
        records, cache = load_held_out(suite)
        if smoke and suite != "recorded":
            records = records[:smoke]
        keep = set(GENUINE) if suite == "recorded" else set()
        frames = score_frames(
            engine,
            suite,
            records,
            cache,
            thr5=thr5,
            pixel=pixel,
            flagged_pixel=flagged,
            keep_probs=keep,
        )
        rows += per_frame_rows(frames, thr5, thr1)
        print(f"[held-out] {suite}: {len(frames)} frames")
        if suite != "recorded":
            results["suites"][suite] = suite_metrics(frames, thr5, thr1)
            continue
        results["recorded"] = recorded_gate(frames, thr5, prior_recorded_hits(prior_results))
        recipe = {**frozen["mitigation"], "flagged_pixel_threshold": flagged}
        sheet = out_dir / "visuals" / f"{frozen['label']}_recorded_contact.png"
        prefix = str(frozen.get("release_prefix", "v7"))
        results["recorded"]["contact_sheet"] = str(
            render_recorded_contact(frames, cache, thr5, recipe, sheet, label=prefix)
        )

    rec = results["recorded"]
    apricot = results["suites"]["apricot"]["tpr_at_5"]
    results["physical_score"] = physical_score(apricot, rec["genuine_hits"] / rec["genuine_total"])
    results["frozen_sha256"] = sha256_file(frozen_path)
    results["scored_utc"] = datetime.now(UTC).isoformat()
    results["smoke"] = smoke or None
    (out_dir / "per_frame_scores.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    write_json(out_dir / RESULTS_NAME, results)
    print(json.dumps({k: results[k] for k in ("physical_score", "suites")}, indent=1))
    print(f"recorded: {rec['genuine_hits']}/22, regressions {rec['regressions']}")
    return results
