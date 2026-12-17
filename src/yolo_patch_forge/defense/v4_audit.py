"""Leak audit for defense v4 physical stress caches."""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

from PIL import Image

from yolo_patch_forge.defense.leak_audit import Violation
from yolo_patch_forge.defense.textures_unseen import UNSEEN_FAMILIES
from yolo_patch_forge.defense.v3_schema import V3SampleRecord
from yolo_patch_forge.defense.v4_build import UNSEEN_DETECTORS


def _audit_rows(
    cache_dir: Path,
    manifest: dict,
    reserved: set[int],
    pools: dict[str, set[int]],
    root: Path,
    out: list[Violation],
) -> dict[str, list[tuple[V3SampleRecord, dict]]]:
    def flag(code: str, detail: str) -> None:
        out.append(Violation(code=code, detail=detail, fix="rebuild the v4 cache cleanly"))

    suite_rows: dict[str, list[tuple[V3SampleRecord, dict]]] = {}
    for suite, allowed in pools.items():
        folder = cache_dir / suite
        index = folder / "index.jsonl"
        if not index.is_file():
            flag("v4_missing_suite", f"{suite}: missing {index}")
            suite_rows[suite] = []
            continue
        rows = []
        for line in index.read_text().splitlines():
            if not line.strip():
                continue
            raw = json.loads(line)
            try:
                record = V3SampleRecord.model_validate(raw)
            except Exception as exc:  # noqa: BLE001
                flag("v4_invalid_record", f"{suite}/{raw.get('sample_id')}: {exc}")
                continue
            rows.append((record, raw))
        suite_rows[suite] = rows
        for record, raw in rows:
            if record.background_id.startswith("coco:"):
                try:
                    bid = int(record.background_id[5:])
                except ValueError:
                    bid = None
                if bid is not None:
                    if bid not in allowed:
                        flag(
                            "v4_background_split_leak",
                            f"{suite}/{record.sample_id}: {record.background_id} outside pool",
                        )
                    if bid in reserved:
                        flag(
                            "v4_reserved_background_leak",
                            f"{suite}/{record.sample_id}: {record.background_id} is reserved",
                        )
            else:
                flag(
                    "v4_unexpected_background",
                    f"{suite}/{record.sample_id}: {record.background_id}",
                )
            image_path = Path(record.image_path)
            if not image_path.is_absolute():
                image_path = folder / image_path
            if not image_path.is_file():
                flag("v4_missing_image", f"{suite}/{record.sample_id}: {record.image_path}")
            else:
                with Image.open(image_path) as opened:
                    if opened.size != (640, 640):
                        flag("v4_image_size", f"{suite}/{record.sample_id}: {opened.size}")
            if record.label == 1 and record.visible_pixels < 64:
                flag(
                    "v4_small_visible",
                    f"{suite}/{record.sample_id}: {record.visible_pixels} visible pixels",
                )
            if record.kind == "benign":
                parts = (record.texture_id or "").split(":")
                family = parts[1] if len(parts) > 1 else (record.texture_id or "")
                if family in UNSEEN_FAMILIES:
                    flag("v4_unseen_family", f"{suite}/{record.sample_id}: {family}")
            if suite == "v4_train" and record.kind == "patch":
                tag = str(raw.get("source_tag") or raw.get("view_id") or "")
                detector = tag.removeprefix("v4_train:") if tag.startswith("v4_train:") else tag
                if detector in UNSEEN_DETECTORS:
                    flag("v4_unseen_detector_in_train", f"v4_train/{record.sample_id}: {detector}")
                if record.patch_key:
                    key_path = Path(record.patch_key)
                    candidates = (
                        [key_path] if key_path.is_absolute() else [root / key_path, key_path]
                    )
                    for candidate in candidates:
                        meta_path = candidate.parent / "meta.json"
                        if meta_path.is_file():
                            meta_det = str(json.loads(meta_path.read_text()).get("detector", ""))
                            if meta_det in UNSEEN_DETECTORS:
                                flag(
                                    "v4_unseen_detector_in_train",
                                    f"v4_train/{record.sample_id}: {meta_det}",
                                )
                            break
    return suite_rows


def audit_v4_cache(cache_dir: Path, split_manifest_path: Path) -> list[Violation]:
    """Audit v4_train, val_physical_stress, and val_confirm_physical for every leak."""
    cache_dir = Path(cache_dir)
    manifest = json.loads(Path(split_manifest_path).read_text())
    partition = manifest["partition"]
    reserved = {int(v) for v in partition["reserved_test"]}
    reserved |= {int(v) for v in partition["test_texture_photos"]}
    pools = {
        "v4_train": {int(v) for v in partition["train_backgrounds"]},
        "val_physical_stress": {int(v) for v in manifest["val_dev_backgrounds"]},
        "val_confirm_physical": {int(v) for v in manifest["val_confirm_backgrounds"]},
    }
    root = Path(split_manifest_path).resolve().parent.parent.parent
    out: list[Violation] = []
    suite_rows = _audit_rows(cache_dir, manifest, reserved, pools, root, out)

    suite_bgs = {
        suite: {
            int(record.background_id[5:])
            for record, _ in rows
            if record.background_id.startswith("coco:") and record.background_id[5:].isdigit()
        }
        for suite, rows in suite_rows.items()
    }
    names = list(pools)
    for index, first in enumerate(names):
        for second in names[index + 1 :]:
            shared = suite_bgs[first] & suite_bgs[second]
            if shared:
                out.append(
                    Violation(
                        code="v4_background_overlap",
                        detail=f"{first} and {second} share background ids {sorted(shared)[:5]}",
                        fix="rebuild the v4 cache cleanly",
                    )
                )
    for attr, code in (("lineage_id", "v4_lineage_overlap"), ("patch_key", "v4_patch_overlap")):
        owners: dict[str, set[str]] = defaultdict(set)
        for suite, rows in suite_rows.items():
            for record, _ in rows:
                value = getattr(record, attr)
                if value:
                    owners[str(value)].add(suite)
        for value, suites in sorted(owners.items()):
            if len(suites) > 1:
                out.append(
                    Violation(
                        code=code,
                        detail=f"{value} appears in {sorted(suites)}",
                        fix="rebuild the v4 cache cleanly",
                    )
                )
    return out
