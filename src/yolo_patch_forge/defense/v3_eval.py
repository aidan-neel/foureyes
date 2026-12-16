"""Freeze validation choices and score each held-out suite once."""

from __future__ import annotations

import fcntl
import hashlib
import json
import subprocess
import time
from collections import defaultdict
from collections.abc import Callable, Generator, Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import torch
from pydantic import BaseModel

from yolo_patch_forge.defense.calibrate import DEFENSE_CODE_PATHS, git_state
from yolo_patch_forge.defense.detectors.segnet_v3 import V3DetectorEngine, V3InferenceConfig
from yolo_patch_forge.defense.detectors.v3_signals import YOLO_WEIGHTS
from yolo_patch_forge.defense.leak_audit import FROZEN_OPERATING_POINTS
from yolo_patch_forge.defense.lineage import sha256_file
from yolo_patch_forge.defense.metrics import auroc, rate_at_threshold
from yolo_patch_forge.defense.mitigate import MitigationRecipe
from yolo_patch_forge.defense.mitigation_eval import EVAL_MODELS, YoloBank
from yolo_patch_forge.defense.scoring import SEGNET_PIXEL_GRID
from yolo_patch_forge.defense.textures import family_of
from yolo_patch_forge.defense.v3_letterbox import letterbox_rgb, unpad_prob_map
from yolo_patch_forge.defense.v3_metrics import (
    V3SampleResult,
    V3ValReport,
    evaluate_v3_grid,
    sample_result,
)
from yolo_patch_forge.defense.v3_mitigation import (
    MITIGATION_SUITES,
    Prediction,
    score_mitigation,
    select_mitigation,
)
from yolo_patch_forge.defense.v3_schema import (
    DEFENSE_V3_DIR,
    V3_CACHE_DIR,
    V3_TEST_SUITES,
    V3SampleRecord,
    V3Suite,
    load_v3_sample,
    read_v3_index,
)

EVAL_SUITES = (*V3_TEST_SUITES, "recorded")


class FrozenV3(BaseModel, allow_inf_nan=False):
    frozen_utc: str
    git_head: str
    checkpoints: dict[str, str]
    inference: V3InferenceConfig
    weights_dir: Path
    val: V3ValReport
    mitigation: MitigationRecipe
    pixel_grid_J: dict[str, float]
    mitigation_objective: dict[str, float]

    @property
    def threshold(self) -> float:
        return self.val.thr_at_1 if self.mitigation.gate_fpr == 0.01 else self.val.thr_at_5

    @property
    def flagged_pixel_threshold(self) -> float | None:
        return self.val.flagged_pixel_threshold


class ScoredFrame(BaseModel):
    record: V3SampleRecord
    result: V3SampleResult
    area: int
    visible_px: int

    @property
    def score(self) -> float:
        return self.result.score

    def map_path(self, folder: Path) -> Path:
        key = hashlib.sha256(self.record.sample_id.encode()).hexdigest()

        return folder / "maps" / self.record.suite / f"{key}.npz"

    def maps(self, folder: Path) -> tuple[np.ndarray, np.ndarray]:
        with np.load(self.map_path(folder), allow_pickle=False) as data:
            return data["probability"].astype(np.float32) / 255, data["mask"]


class SuiteReportV3(BaseModel):
    suite: V3Suite
    frozen_sha256: str
    scored_utc: str
    ms_per_image: float
    metrics: dict
    frames: list[ScoredFrame]


def _clean_head(root: Path) -> str:
    head, dirty = git_state(root)
    untracked = subprocess.run(
        ["git", "ls-files", "--others", "--exclude-standard", "--", *DEFENSE_CODE_PATHS],
        cwd=root,
        check=True,
        capture_output=True,
        timeout=15,
    )
    if dirty or untracked.stdout:
        raise RuntimeError("commit all defense code before freezing or testing")

    return head


def _audit(cache: Path) -> list:
    from yolo_patch_forge.defense.v3_data import audit_v3

    return audit_v3(cache)


@contextmanager
def _exclusive(folder: Path, report: Path | None = None) -> Generator[None]:
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / ".evaluation.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if report is None and any(folder.glob("test_report_*.json")):
            raise PermissionError("cannot re-freeze after a test report exists")

        if report is not None and report.exists():
            raise PermissionError(f"{report} already exists, refusing to rescore")

        yield


def _write(path: Path, data: dict) -> None:
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def freeze_v3(
    config: V3InferenceConfig,
    cache_dir: Path = V3_CACHE_DIR,
    defense_dir: Path = DEFENSE_V3_DIR,
    device: str = "cuda",
    *,
    root: Path = Path("."),
    weights_dir: Path = Path("weights"),
    audit: Callable[[Path], list] = _audit,
    flagged_pixel_threshold: float | None = None,
) -> FrozenV3:
    with _exclusive(defense_dir):
        head = _clean_head(root)
        if violations := audit(cache_dir):
            raise ValueError(f"resolve v3 leakage before freezing: {violations[:3]}")

        if not config.checkpoints:
            raise ValueError("supply trained segmenter checkpoints to freeze")

        paths = [*config.checkpoints, *(weights_dir / name for name in EVAL_MODELS)]
        if config.recon_ae_checkpoint:
            paths.append(config.recon_ae_checkpoint)

        if YOLO_WEIGHTS.is_file():
            paths.append(YOLO_WEIGHTS)

        hashes = {str(p): sha256_file(p) for p in paths}
        engine = V3DetectorEngine(config.model_copy(deep=True), device)
        grid = evaluate_v3_grid(
            engine,
            SEGNET_PIXEL_GRID,
            cache_dir=cache_dir,
            batch_size=1,
            flagged_pixel_threshold=flagged_pixel_threshold,
        )
        val = max(grid, key=lambda report: report.J)
        assert val.score_rule is not None
        engine.config.score_rule = val.score_rule
        best, trials = select_mitigation(
            engine,
            val,
            cache_dir,
            weights_dir,
            flagged_pixel_threshold=flagged_pixel_threshold,
            thr_at_5=val.thr_at_5,
        )

        frozen = FrozenV3(
            frozen_utc=datetime.now(UTC).isoformat(),
            git_head=head,
            checkpoints=hashes,
            inference=engine.config,
            weights_dir=weights_dir,
            val=val,
            mitigation=best.recipe,
            pixel_grid_J={str(r.pixel_threshold): r.J for r in grid},
            mitigation_objective={r.recipe.label(): r.objective for r in trials},
        )
        _check_hashes(frozen)
        if head != _clean_head(root):
            raise RuntimeError("defense code changed during calibration, repeat freeze")

        _write(defense_dir / "val_mitigation.json", {"recipes": [r.model_dump() for r in trials]})
        _write(defense_dir / FROZEN_OPERATING_POINTS, frozen.model_dump(mode="json"))

        return frozen


def _check_hashes(frozen: FrozenV3) -> None:
    for name, digest in frozen.checkpoints.items():
        if sha256_file(Path(name)) != digest:
            raise ValueError(f"restore the frozen checkpoint at {name}")


def load_frozen_v3(folder: Path) -> FrozenV3:
    frozen = FrozenV3.model_validate_json((folder / FROZEN_OPERATING_POINTS).read_bytes())
    _check_hashes(frozen)

    return frozen


def report_path(folder: Path, suite: V3Suite) -> Path:
    if suite not in EVAL_SUITES:
        raise ValueError("choose a held-out v3 suite or recorded")

    return folder / f"test_report_{suite}.json"


def read_report(folder: Path, suite: V3Suite) -> SuiteReportV3:
    report = SuiteReportV3.model_validate_json(report_path(folder, suite).read_bytes())
    if report.suite != suite or report.frozen_sha256 != sha256_file(
        folder / FROZEN_OPERATING_POINTS
    ):
        raise ValueError(f"restore the original frozen operating points and {suite} report")

    return report


def _rates(frames: list[ScoredFrame], val: V3ValReport) -> dict:
    scores = [f.score for f in frames]

    return {
        "1%": rate_at_threshold(scores, val.thr_at_1),
        "5%": rate_at_threshold(scores, val.thr_at_5),
    }


def _mean(values: list) -> float | None:
    return float(np.mean(values)) if values else None


def _stability(frames: list[ScoredFrame], threshold: float) -> dict:
    sessions = defaultdict(list)
    for frame in frames:
        sessions[frame.record.background_id].append(frame.score)

    stability = {}
    for session, values in sessions.items():
        flags = np.asarray(values) >= threshold
        stability[session] = {
            "frames": len(values),
            "score_std": float(np.std(values)),
            "mean_abs_change": _mean(np.abs(np.diff(values)).tolist()),
            "flag_flips": int(np.count_nonzero(np.diff(flags))),
        }

    return {"qualitative": True, "sessions": stability}


def suite_metrics(
    frames: list[ScoredFrame], negatives: list[ScoredFrame], frozen: FrozenV3
) -> dict:
    val = frozen.val
    pos = [f for f in frames if f.record.label]
    unseen = [f for f in frames if not f.record.label and f.record.is_unseen_benign]
    groups = defaultdict(list)

    for frame in frames:
        r = frame.record
        if r.label:
            groups[f"patch:{r.patch_key or r.lineage_id or r.sample_id}"].append(frame)
        elif r.kind == "benign":
            texture = r.texture_id or "unknown"
            family = family_of(texture) if ":" in texture else texture
            groups[f"benign:{family}"].append(frame)

    scores = [f.score for f in pos + negatives]
    labels = [1] * len(pos) + [0] * len(negatives)

    return {
        "positives": len(pos),
        "negatives": len(negatives),
        "negatives_from": negatives[0].record.suite if negatives else None,
        "auroc": auroc(scores, labels),
        "tpr": _rates(pos, val),
        "fpr": _rates(negatives, val),
        "unseen_benign_fpr": _rates(unseen, val),
        "unseen_benign_count": len(unseen),
        "mean_iou_positives": _mean([f.result.iou for f in pos]),
        "mean_iou_flagged_positives": _mean(
            [f.result.iou for f in pos if f.score >= frozen.threshold]
        ),
        "C": _mean([f.result.pred_pixels < 64 for f in negatives]),
        "mean_mask_area_negatives": _mean([f.result.pred_pixels / f.area for f in negatives]),
        "groups": {k: {"count": len(v), "rates": _rates(v, val)} for k, v in groups.items()},
    }


@torch.inference_mode()
def _score(
    engine: V3DetectorEngine,
    records: list[V3SampleRecord],
    cache: Path,
    folder: Path,
    pixel: float,
    flagged: float | None = None,
    thr_at_5: float = 0.0,
) -> tuple[list[ScoredFrame], float]:
    frames = []
    elapsed = 0.0
    (folder / "maps" / records[0].suite).mkdir(parents=True, exist_ok=True)

    for record in records:
        sample = load_v3_sample(record, cache)
        canvas, rect = letterbox_rgb(sample.image)
        image = torch.from_numpy(canvas).permute(2, 0, 1)[None].float() / 255
        if not frames and engine.device.type == "cuda":
            engine(torch.zeros_like(image))
            torch.cuda.synchronize(engine.device)

        start = time.perf_counter()
        probabilities, _, scores = engine(image)
        probability = unpad_prob_map(
            probabilities[0, 0].cpu().numpy(), rect, sample.image.shape[:2]
        )
        score = scores.item()
        elapsed += time.perf_counter() - start
        truth = sample.mask & bool(record.label)
        cutoff = flagged if flagged is not None and score >= thr_at_5 else pixel
        mask = probability >= cutoff
        frame = ScoredFrame(
            record=record,
            result=sample_result(record, mask, truth, score),
            area=mask.size,
            visible_px=int(truth.sum()),
        )
        np.savez_compressed(
            frame.map_path(folder),
            probability=np.rint(probability * 255).astype(np.uint8),
            mask=mask,
        )
        frames.append(frame)

    return frames, 1000 * elapsed / len(frames)


def evaluate_v3_suite(
    suite: V3Suite,
    cache_dir: Path = V3_CACHE_DIR,
    defense_dir: Path = DEFENSE_V3_DIR,
    device: str = "cuda",
    *,
    root: Path = Path("."),
    audit: Callable[[Path], list] = _audit,
) -> SuiteReportV3:
    path = report_path(defense_dir, suite)
    with _exclusive(defense_dir, path):
        frozen = load_frozen_v3(defense_dir)
        if _clean_head(root) != frozen.git_head:
            raise RuntimeError("check out the frozen commit before testing")

        if violations := audit(cache_dir):
            raise ValueError(f"resolve v3 leakage before testing: {violations[:3]}")

        records = read_v3_index(suite, cache_dir)
        if not records or any(r.suite != suite for r in records):
            raise ValueError(f"rebuild the empty or mismatched {suite} index")

        if len({r.sample_id for r in records}) != len(records):
            raise ValueError(f"remove duplicate sample IDs from {suite}")

        reference = []
        if suite in ("apricot", "apricot_tainted"):
            reference = read_report(defense_dir, "coco_reserved").frames

        engine = V3DetectorEngine(frozen.inference, device)
        frames, ms = _score(
            engine,
            records,
            cache_dir,
            defense_dir,
            frozen.val.pixel_threshold,
            frozen.val.flagged_pixel_threshold,
            frozen.val.thr_at_5,
        )
        negatives = reference or [
            f for f in frames if not f.record.label and not f.record.is_unseen_benign
        ]
        if not negatives:
            negatives = [f for f in frames if not f.record.label]

        metrics = (
            _stability(frames, frozen.threshold)
            if suite == "recorded"
            else suite_metrics(frames, negatives, frozen)
        )
        report = SuiteReportV3(
            suite=suite,
            frozen_sha256=sha256_file(defense_dir / FROZEN_OPERATING_POINTS),
            scored_utc=datetime.now(UTC).isoformat(),
            ms_per_image=ms,
            metrics=metrics,
            frames=frames,
        )
        _write(path, report.model_dump(mode="json"))

        return report


def mitigate_v3_suite(
    suite: V3Suite,
    cache_dir: Path = V3_CACHE_DIR,
    defense_dir: Path = DEFENSE_V3_DIR,
    device: str = "cuda",
) -> dict:
    if suite not in MITIGATION_SUITES:
        raise ValueError(f"mitigation requires a paired or clean suite, got {suite}")

    path = defense_dir / f"test_report_mitigation_{suite}.json"
    with _exclusive(defense_dir, path):
        frozen = load_frozen_v3(defense_dir)
        report = read_report(defense_dir, suite)
        bank = YoloBank(EVAL_MODELS, frozen.weights_dir, device)

        def predictions() -> Iterator[Prediction]:
            for frame in report.frames:
                sample = load_v3_sample(frame.record, cache_dir)
                yield sample, frame.score, frame.maps(defense_dir)[1]

        results = score_mitigation(
            predictions(), frozen.mitigation, frozen.threshold, bank, cache_dir
        )
        data = {
            "suite": suite,
            "frozen_sha256": report.frozen_sha256,
            "results": [r.model_dump() for r in results],
        }
        _write(path, data)

        return data
