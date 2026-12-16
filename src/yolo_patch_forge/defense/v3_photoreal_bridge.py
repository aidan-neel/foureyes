"""Leak-free defense v3 bridge that renders matched real photoreal compositor samples."""

from __future__ import annotations

import json
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from yolo_patch_forge.defense import v3_schema as S
from yolo_patch_forge.defense import v3_textures as T
from yolo_patch_forge.defense.postprocess import seed_for
from yolo_patch_forge.defense.textures_unseen import UNSEEN_FAMILIES, unseen_texture
from yolo_patch_forge.photoreal.config import CompositeConfig, PhotoSplitConfig

PHOTOREAL_REAL_ROOT = "photoreal_real"
PHOTOREAL_INDEX_NAME = "photoreal_real_index.jsonl"
MANIFEST_NAME = "split_manifest.json"
GUARD_MIN_PIXELS = 64
GUARD_MIN_DIFF = 0.018
MAX_GUARD_ATTEMPTS = 12
VAL_UNSEEN_MIX = 0.40
_PHOTO_CACHE_MAX = 16
_FPI_KINDS = {"hanging_pins_2", "hanging_pins_3", "rail_drape", "table_edge"}
SUITES = ("train", "val", "val_confirm", "photoreal_test")
DEFAULT_POS = {"train": 720, "val": 180, "val_confirm": 90, "photoreal_test": 180}
MODE_FIELDS = {
    "v5": ("fni", "cloth", "shirt", 0.28),
    "v4": ("fni", "cloth", "shirt", 0.18),
    "poster_handheld": ("fni", "paper", "poster", 0.20),
    "poster_wall": ("fpi", "paper", "poster", 0.18),
    "cloth_v2": ("fpi", "cloth", "cloth", 0.16),
}


def normalize_texture(texture: np.ndarray) -> np.ndarray:
    arr = np.asarray(texture)
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError(f"expected an (H, W, 3) texture, got {arr.shape}")
    scale = 255.0 if float(arr.max(initial=0.0)) > 1.5 else 1.0
    return np.clip(arr.astype(np.float32) / scale, 0.0, 1.0)


def mode_config(name: str, *, train: bool) -> CompositeConfig:
    objective, media, _surface, _weight = MODE_FIELDS[name]
    cfg = CompositeConfig(deterministic=not train, jpeg_prob=0.5 if train else 0.35, media=media)

    return cfg.model_copy(update={f"{objective}_mode": name})


def mode_quota(total: int, rng: np.random.Generator) -> list[str]:
    if total <= 0:
        return []
    weights = [fields[3] for fields in MODE_FIELDS.values()]
    raw = [total * weight for weight in weights]
    counts = [int(np.floor(value)) for value in raw]
    order = sorted(range(len(weights)), key=lambda i: raw[i] - counts[i], reverse=True)
    for i in order[: total - sum(counts)]:
        counts[i] += 1
    names = [name for name, count in zip(MODE_FIELDS, counts, strict=True) for _ in range(count)]
    return [names[int(i)] for i in rng.permutation(len(names))]


def scaled_counts(suite: str, limit: int | None = None) -> tuple[int, int]:
    pos = DEFAULT_POS[suite]
    neg = pos * 2 // 3
    if limit is None:
        return pos, neg
    total = min(pos + neg, limit)
    neg_n = int(round(total * neg / (pos + neg))) if total > 0 else 0
    if total >= 2:
        neg_n = min(max(neg_n, 1), total - 1)
    return total - neg_n, neg_n


def _family_from_texture_id(texture_id: str | None) -> str | None:
    return texture_id.split(":")[1] if texture_id and ":" in texture_id else texture_id or None


def _resolve_record_paths(record: S.V3SampleRecord, index_path: Path) -> S.V3SampleRecord:
    folder = index_path.parent / PHOTOREAL_REAL_ROOT / record.suite
    if not folder.is_dir():
        return record

    def absolute(value: str | None) -> str | None:
        if value is None:
            return None
        path = Path(value)
        return str(path if path.is_absolute() else (folder / path).resolve())

    paths = {"image_path": absolute(record.image_path), "mask_path": absolute(record.mask_path)}
    return record.model_copy(update=paths)


def read_photoreal_index(
    index_path: Path, *, suite: str | None = None, resolve_paths: bool = True
) -> list[S.V3SampleRecord]:
    index_path = Path(index_path)
    records = []
    for line in index_path.read_text().splitlines():
        if not line.strip():
            continue
        record = S.V3SampleRecord.model_validate_json(line)
        if suite is None or record.suite == suite:
            records.append(_resolve_record_paths(record, index_path) if resolve_paths else record)
    return records


def _record_payload(record: S.V3SampleRecord) -> dict[str, Any]:
    payload = record.model_dump(mode="json")
    family = _family_from_texture_id(record.texture_id) if record.kind == "benign" else None
    area = record.visible_pixels if record.label else 0
    payload.update(source_tag=record.view_id or "", benign_family=family, patch_area_px=area)
    return payload


def write_photoreal_index(records: Sequence[S.V3SampleRecord], index_path: Path) -> None:
    ids = [record.sample_id for record in records]
    if len(set(ids)) != len(ids):
        repeated = sorted({sid for sid in ids if ids.count(sid) > 1})
        raise ValueError(f"duplicate sample ids in photoreal real index: {repeated[:3]}")
    index_path = Path(index_path)
    index_path.parent.mkdir(parents=True, exist_ok=True)
    lines = [json.dumps(_record_payload(r)) for r in sorted(records, key=lambda r: r.sample_id)]
    index_path.write_text("\n".join(lines) + ("\n" if lines else ""))


def partition_photo_roles(
    split_manifest: dict[str, Any], photo_manifest: Any
) -> dict[str, dict[str, list[Any]]]:
    part = split_manifest["partition"]
    sets = (
        ("photoreal_test", {int(v) for v in part["reserved_test"]}),
        ("val", {int(v) for v in split_manifest["val_dev_backgrounds"]}),
        ("val_confirm", {int(v) for v in split_manifest["val_confirm_backgrounds"]}),
        ("train", {int(v) for v in part["train_backgrounds"]}),
    )
    pm = photo_manifest
    fni = (pm.fni_train, pm.fni_val, pm.fni_hill_val, pm.fni_test)
    fpi = (pm.fpi_train, pm.fpi_val, pm.fpi_test)
    roles: dict[str, dict[str, list[Any]]] = {s: {"fni": [], "fpi": []} for s in SUITES}
    seen: set[tuple[str, int]] = set()
    for objective, groups in (("fni", fni), ("fpi", fpi)):
        for group in groups:
            for record in group:
                image_id = int(record.image_id)
                if (objective, image_id) in seen:
                    continue
                seen.add((objective, image_id))
                suite = next((name for name, members in sets if image_id in members), None)
                if suite is not None:
                    roles[suite][objective].append(record)
    for by_objective in roles.values():
        for records in by_objective.values():
            records.sort(key=lambda record: int(record.image_id))
    return roles


def partition_patch_pools(
    split_manifest: dict[str, Any],
) -> dict[str, dict[str, list[tuple[str, str]]]]:
    lineage_split = split_manifest["photoreal_lineage_split"]
    pools: dict[str, dict[str, list[tuple[str, str]]]] = {s: {"fni": [], "fpi": []} for s in SUITES}
    for lineage, keys in sorted(split_manifest["photoreal_members"].items()):
        role = str(lineage_split.get(lineage))
        suite = "photoreal_test" if role in ("test_photoreal", "test") else role
        if suite not in pools:
            continue
        for key in sorted(keys):
            if "/fni_" in key:
                pools[suite]["fni"].append((key, lineage))
            elif "/fpi_" in key:
                pools[suite]["fpi"].append((key, lineage))
    return pools


def _family_schedule(suite: str, count: int, rng: np.random.Generator) -> list[str]:
    if suite == "train":
        families = [T.V3_TRAIN_FAMILIES[i % 10] for i in range(count)]
    elif suite == "photoreal_test":
        families = [UNSEEN_FAMILIES[i % 6] for i in range(count)]
    else:
        n_val = int(round(count * VAL_UNSEEN_MIX))
        families = [T.V3_VAL_UNSEEN_FAMILIES[i % 4] for i in range(n_val)]
        families += [T.V3_TRAIN_FAMILIES[i % 10] for i in range(count - n_val)]
    return [str(families[int(i)]) for i in rng.permutation(len(families))]


def _load_drapes(drapes_dir: Path) -> dict[str, list[Any]]:
    from yolo_patch_forge.photoreal.drape_render import load_drape_bank

    torso = load_drape_bank(drapes_dir, kind_filter={"torso"})
    hanging = load_drape_bank(drapes_dir, kind_filter=_FPI_KINDS)
    if not torso or not hanging:
        raise ValueError(f"drape bank at {drapes_dir} needs torso and hanging drapes")
    return {"fni": torso, "fpi": hanging}


def _get_photo(objective: str, record: Any, ctx: dict[str, Any]) -> Any:
    from yolo_patch_forge.photoreal.coco_photos import prepare_fni_photo, prepare_fpi_photo

    key = (objective, int(record.image_id))
    cache = ctx["photo_cache"]
    if key in cache:
        cache[key] = cache.pop(key)
        return cache[key]
    prep = prepare_fni_photo if objective == "fni" else prepare_fpi_photo
    photo = prep(record, ctx["coco_dir"], S.V3_IMG_SIZE, **ctx[f"{objective}_kwargs"])
    cache[key] = photo
    if len(cache) > _PHOTO_CACHE_MAX:
        cache.pop(next(iter(cache)))
    return photo


def _composite_attempt(task, attempt, mode_cfg, drapes, ctx):
    import torch

    from yolo_patch_forge.photoreal.compositor import composite_fni_batch, composite_fpi_batch

    suite, mode_name, kind, index, patch_key, extra, pool, base = task
    objective = MODE_FIELDS[mode_name][0]
    seed = seed_for("photoreal-real", suite, kind, mode_name, str(index), str(attempt))
    record = pool[(base + attempt) % len(pool)]
    photo = _get_photo(objective, record, ctx)
    drape = drapes[int(np.random.default_rng(seed).integers(len(drapes)))]
    generator = torch.Generator(device="cpu").manual_seed(seed % (2**63))
    with torch.no_grad():
        if kind == "patch":
            tensor = ctx["patch_cache"][patch_key]
        else:
            fn = unseen_texture if extra in UNSEEN_FAMILIES else T.v3_benign_texture
            tex_seed = seed_for("photoreal-real", suite, "tex", mode_name, extra, str(index))
            texture = normalize_texture(fn(extra, tex_seed, list(ctx["texture_photos"][suite])))
            tensor = torch.from_numpy(np.ascontiguousarray(texture.transpose(2, 0, 1))).unsqueeze(0)
        composite = composite_fni_batch if objective == "fni" else composite_fpi_batch
        out = composite(tensor, [photo], [drape], ctx["printer"], mode_cfg, generator)
        frames, masks = out[0], out[1]
    frame = frames[0].detach().to(torch.float32).clamp(0.0, 1.0)
    frame_np = np.clip(frame.permute(1, 2, 0).numpy() * 255.0 + 0.5, 0, 255).astype(np.uint8)
    mask_bin = masks[0, 0].detach().to(torch.float32).clamp(0.0, 1.0).numpy() > 0.25
    if kind == "patch":
        if int(mask_bin.sum()) < GUARD_MIN_PIXELS:
            return None
        clean = photo.image_srgb.detach().to(torch.float32).permute(1, 2, 0).numpy()
        diff = float(np.abs(frame.permute(1, 2, 0).numpy()[mask_bin] - clean[mask_bin]).mean())
        if diff < GUARD_MIN_DIFF:
            return None

    return frame_np, mask_bin, record, photo


def build_photoreal_real(
    *,
    suites: Sequence[str],
    cache_dir: Path = S.V3_CACHE_DIR,
    index_path: Path | None = None,
    manifest_path: Path | None = None,
    split_cfg: PhotoSplitConfig | None = None,
    drapes_dir: Path = Path("runs/photoreal/drapes"),
    limit_per_split: int | None = None,
) -> list[S.V3SampleRecord]:
    from yolo_patch_forge.attacks.patch_io import load_patch_tensor
    from yolo_patch_forge.config import PrinterConfig
    from yolo_patch_forge.photoreal.coco_photos import build_or_load_splits

    cache_dir = Path(cache_dir)
    index_path = Path(index_path) if index_path is not None else cache_dir / PHOTOREAL_INDEX_NAME
    manifest_path = Path(manifest_path) if manifest_path else S.DEFENSE_V3_DIR / MANIFEST_NAME
    manifest = json.loads(manifest_path.read_text())
    split_cfg = split_cfg or PhotoSplitConfig()
    photo_manifest = build_or_load_splits(split_cfg)
    photo_roles = partition_photo_roles(manifest, photo_manifest)
    patch_pools = partition_patch_pools(manifest)
    drapes = _load_drapes(Path(drapes_dir))
    photoreal_root = Path(split_cfg.split_path).resolve().parent
    img_root = Path(split_cfg.coco_dir)
    ctx: dict[str, Any] = {"coco_dir": img_root, "printer": PrinterConfig()}
    ctx.update(photo_cache={}, patch_cache={})
    ctx["fni_kwargs"] = {"remove_shirt_logo": True, "surface_device": "cpu"}
    ctx["fni_kwargs"]["depth_cache_dir"] = photoreal_root / "depth_cache/maps"
    ctx["fni_kwargs"]["parsing_cache_dir"] = photoreal_root / "parsing_cache/masks"
    ctx["fni_kwargs"]["surface_cache_dir"] = photoreal_root / "surface_cache"
    ctx["fpi_kwargs"] = {"depth_cache_dir": photoreal_root / "depth_cache/maps"}
    parts = ("fni", "fpi")
    ctx["texture_photos"] = {
        s: [img_root / "images" / r.file_name for o in parts for r in photo_roles[s][o]]
        for s in SUITES
    }
    existing = read_photoreal_index(index_path, resolve_paths=False) if index_path.is_file() else []
    merged = [record for record in existing if record.suite not in set(suites)]
    new_records: list[S.V3SampleRecord] = []
    for suite in suites:
        if suite not in SUITES:
            raise ValueError(f"unknown photoreal real suite {suite!r}")
        pos_count, neg_count = scaled_counts(suite, limit_per_split)
        pos_modes = mode_quota(pos_count, np.random.default_rng(seed_for("pr", suite, "pos")))
        neg_modes = mode_quota(neg_count, np.random.default_rng(seed_for("pr", suite, "neg")))
        families = _family_schedule(
            suite, neg_count, np.random.default_rng(seed_for("pr", suite, "fam"))
        )
        lineage_groups: dict[str, dict[str, list[str]]] = {}
        for objective in parts:
            groups: dict[str, list[str]] = defaultdict(list)
            for key, lineage in patch_pools[suite][objective]:
                groups[lineage].append(key)
            lineage_groups[objective] = groups
        lineage_counts: dict[str, int] = defaultdict(int)
        photo_counts: dict[tuple[str, int], int] = defaultdict(int)
        tasks: list[tuple[Any, ...]] = []
        for i, mode_name in enumerate(pos_modes):
            objective = MODE_FIELDS[mode_name][0]
            groups = lineage_groups[objective]
            if not groups:
                raise ValueError(f"no {objective} photoreal patches for {suite}")
            lineages = sorted(groups)
            cursor = lineage_counts[objective]
            lineage = lineages[cursor % len(lineages)]
            keys = sorted(groups[lineage])
            patch_key = keys[(cursor // len(lineages)) % len(keys)]
            lineage_counts[objective] += 1
            if patch_key not in ctx["patch_cache"]:
                ctx["patch_cache"][patch_key] = load_patch_tensor(Path(patch_key), 256, "cpu")
            pool = photo_roles[suite][objective]
            if not pool:
                raise ValueError(f"no {objective} photos for {suite}")
            base = photo_counts[(objective, 1)]
            photo_counts[(objective, 1)] += 1
            tasks.append((suite, mode_name, "patch", i, patch_key, lineage, pool, base))
        for i, mode_name in enumerate(neg_modes):
            objective = MODE_FIELDS[mode_name][0]
            pool = photo_roles[suite][objective]
            if not pool:
                raise ValueError(f"no {objective} photos for {suite}")
            base = photo_counts[(objective, 0)]
            photo_counts[(objective, 0)] += 1
            tasks.append((suite, mode_name, "benign", i, None, families[i], pool, base))
        mode_cfgs = {name: mode_config(name, train=suite == "train") for name in MODE_FIELDS}
        folder = cache_dir / PHOTOREAL_REAL_ROOT / suite
        (folder / "images").mkdir(parents=True, exist_ok=True)
        (folder / "masks").mkdir(parents=True, exist_ok=True)
        for task in tasks:
            suite, mode_name, kind, index, patch_key, extra, _pool, _base = task
            objective, _media, surface, _weight = MODE_FIELDS[mode_name]
            result = None
            for attempt in range(MAX_GUARD_ATTEMPTS if kind == "patch" else 1):
                result = _composite_attempt(
                    task, attempt, mode_cfgs[mode_name], drapes[objective], ctx
                )
                if result is not None:
                    break
            if result is None:
                continue
            frame_np, mask_bin, record, _photo = result
            is_patch = kind == "patch"
            sample_id = f"pr_{suite}_{mode_name}_{'benign_' if not is_patch else ''}{index:05d}"
            image_rel = f"images/{sample_id}.png"
            Image.fromarray(frame_np).save(folder / image_rel)
            mask_rel, visible_pixels = None, 0
            if is_patch:
                mask_rel = f"masks/{sample_id}.png"
                Image.fromarray(mask_bin.astype(np.uint8) * 255).save(folder / mask_rel)
                visible_pixels = int(mask_bin.sum())
            family = extra if not is_patch else None
            unseen = bool(family and (family in UNSEEN_FAMILIES or T.is_val_unseen_family(family)))
            data = {"sample_id": sample_id, "suite": suite, "domain": "photoreal"}
            data.update(label=int(is_patch), kind=kind, image_path=image_rel, mask_path=mask_rel)
            data.update(surface=surface, visible_pixels=visible_pixels)
            data.update(patch_key=patch_key if is_patch else None)
            data.update(lineage_id=extra if is_patch else None)
            data.update(texture_id=f"{suite}:{family}:{mode_name}:{index}" if family else None)
            data.update(background_id=f"coco:{int(record.image_id)}")
            data.update(view_id=f"photoreal_real:{mode_name}")
            data.update(attack_mode=objective if is_patch else None, is_unseen_benign=unseen)
            new_records.append(S.V3SampleRecord.model_validate(data))
    merged.extend(new_records)
    write_photoreal_index(merged, index_path)
    return new_records


def audit_photoreal_real(index_path: Path, manifest_path: Path) -> list[str]:
    index_path = Path(index_path)
    manifest = json.loads(Path(manifest_path).read_text())
    rows = [json.loads(line) for line in index_path.read_text().splitlines() if line.strip()]
    for payload in rows:
        S.V3SampleRecord.model_validate(payload)
    violations: list[str] = []
    reserved = {int(v) for v in manifest.get("partition", {}).get("reserved_test", [])}
    bgs: dict[str, set[str]] = defaultdict(set)
    for row in rows:
        bgs[row["suite"]].add(str(row["background_id"]))
    names = sorted(bgs)
    for i, left in enumerate(names):
        for right in names[i + 1 :]:
            overlap = sorted(bgs[left] & bgs[right])
            if overlap:
                violations.append(f"background_id overlap {left}/{right}: {overlap[:3]}")
    fit_suites = set(S.V3_FIT_SUITES)
    for row in rows:
        suite, sample_id, bg = row["suite"], row["sample_id"], str(row["background_id"])
        tail = bg[5:]
        image_id = int(tail) if bg.startswith("coco:") and tail.isdigit() else None
        if suite in fit_suites and image_id is not None and image_id in reserved:
            violations.append(f"reserved_test background in {suite}/{sample_id}: {bg}")
    lineage_suites: dict[str, set[str]] = defaultdict(set)
    for row in rows:
        if row.get("lineage_id"):
            lineage_suites[str(row["lineage_id"])].add(row["suite"])
    for lineage, found in sorted(lineage_suites.items()):
        if len(found) > 1:
            violations.append(f"lineage_id overlap {lineage}: {sorted(found)}")
    for row in rows:
        suite, sample_id = row["suite"], row["sample_id"]
        family = row.get("benign_family") or _family_from_texture_id(row.get("texture_id"))
        if not family:
            continue
        if suite in fit_suites and family in UNSEEN_FAMILIES:
            violations.append(f"unseen benign family in {suite}/{sample_id}: {family}")
        if suite == "train" and (T.is_val_unseen_family(family) or family.startswith("val_")):
            violations.append(f"val unseen family in train/{sample_id}: {family}")
    for row in rows:
        if not int(row.get("label", 0)):
            continue
        suite, sample_id, mask_path = row["suite"], row["sample_id"], row.get("mask_path")
        if not mask_path:
            violations.append(f"missing mask_path for positive {suite}/{sample_id}")
            continue
        path = Path(str(mask_path))
        if not path.is_absolute():
            path = index_path.parent / PHOTOREAL_REAL_ROOT / suite / path
        if not path.is_file():
            violations.append(f"missing mask file for positive {suite}/{sample_id}: {path}")
            continue
        with Image.open(path) as opened:
            pixels = int((np.asarray(opened.convert("L")) > 127).sum())
        if pixels < GUARD_MIN_PIXELS:
            violations.append(f"small/empty mask for positive {suite}/{sample_id}: {pixels}px")
    return violations
