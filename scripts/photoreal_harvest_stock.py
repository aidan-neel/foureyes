"""Harvest licensed high-resolution stock photos into strict creator-disjoint splits."""

from __future__ import annotations

import argparse
import importlib
import json
import socket
from collections import Counter
from pathlib import Path
from typing import Any, cast

import cv2
import numpy as np
from PIL import Image

from yolo_patch_forge.photoreal.clip_filter import _realism_square_window


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=Path("runs/photoreal/stock_people"))
    parser.add_argument("--target-train", type=int, default=300)
    parser.add_argument("--target-val", type=int, default=40)
    parser.add_argument("--target-test", type=int, default=60)
    parser.add_argument("--target-graphic-tees", type=int, default=80)
    parser.add_argument("--max-candidates", type=int, default=2400)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    return parser


def _discover(sources: Any, max_candidates: int) -> list[Any]:
    ov_casual = max(1, int(max_candidates * 0.12))
    ov_graphic = max(1, int(max_candidates * 0.05))
    wm_casual = max(1, int(max_candidates * 0.65))
    wm_graphic = max(1, int(max_candidates * 0.18))
    casual, graphic = sources.CASUAL_QUERIES, sources.GRAPHIC_TEE_QUERIES
    casual_cats, graphic_cats = (
        sources.WIKIMEDIA_CASUAL_CATEGORIES,
        sources.WIKIMEDIA_GRAPHIC_CATEGORIES,
    )
    found = [
        *sources.discover_wikimedia_candidates(
            casual, casual_cats, "casual", max_total=wm_casual, max_per_creator=10
        ),
        *sources.discover_openverse_candidates(
            casual, "casual", max_total=ov_casual, max_per_creator=10
        ),
        *sources.discover_wikimedia_candidates(
            graphic, graphic_cats, "graphic_tee", max_total=wm_graphic, max_per_creator=10
        ),
        *sources.discover_openverse_candidates(
            graphic, "graphic_tee", max_total=ov_graphic, max_per_creator=10
        ),
    ]
    unique = {str(c.image_url or c.source_url): c for c in found}
    return list(unique.values())[:max_candidates]


def _read_rgb(path: Path) -> np.ndarray:
    with Image.open(path) as image:
        return np.asarray(image.convert("RGB"), dtype=np.uint8)


def _crop_from_record(rgb_u8: np.ndarray, record: Any) -> np.ndarray:
    quad = np.asarray(record.torso_quad, dtype=np.float32)
    low, high = quad.min(axis=0), quad.max(axis=0)
    window = _realism_square_window((low[0], low[1], high[0], high[1]), *rgb_u8.shape[:2][::-1])
    return rgb_u8[window[1] : window[3], window[0] : window[2]]


def _cache_rows(path: Path) -> tuple[list[dict[str, Any]], Counter[str], set[str]]:
    rows, reasons, keys = [], Counter(), set()
    if not path.is_file():
        return rows, reasons, keys
    for line in path.read_text("utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        rows.append(row)
        cand = row.get("candidate", {})
        keys.add(str(cand.get("image_url") or cand.get("source_url") or cand.get("sha256", "")))
        if not row.get("accepted"):
            reasons[row.get("reason", "unknown")] += 1
    return rows, reasons, keys


def _load_accepted(
    rows: list[dict[str, Any]], out_dir: Path, entry_t: Any, record_t: Any
) -> tuple[list[tuple[Any, Any]], dict[int, np.ndarray]]:
    accepted, crops = [], {}
    for row in rows:
        if not row.get("accepted"):
            continue
        entry = entry_t.model_validate(row["entry"])
        record = record_t.model_validate(row["record"])
        image_path = out_dir / "images" / entry.file_name
        if not image_path.is_file():
            continue
        accepted.append((entry, record))
        crops[entry.image_id] = _crop_from_record(_read_rgb(image_path), record)
    return accepted, crops


def _append_cache(path: Path, row: dict[str, Any]) -> None:
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row) + "\n")


def main() -> int:
    args = _parser().parse_args()
    orig_getaddrinfo = socket.getaddrinfo

    def _ipv4_getaddrinfo(
        host: Any, port: Any, family: int = 0, type: int = 0, proto: int = 0, flags: int = 0
    ) -> Any:
        return orig_getaddrinfo(host, port, socket.AF_INET, type, proto, flags)

    cast(Any, socket).getaddrinfo = _ipv4_getaddrinfo
    from yolo_patch_forge.photoreal.coco_photos import FniPhotoRecord

    stock_filter = importlib.import_module("yolo_patch_forge.photoreal.stock_filter")
    StockManifestEntry = stock_filter.StockManifestEntry
    StockPhotoGate = stock_filter.StockPhotoGate

    sources = importlib.import_module("yolo_patch_forge.photoreal.stock_sources")
    out_dir = args.out_dir
    stock_filter.DEFAULT_STOCK_DIR = out_dir
    raw_dir, image_dir = out_dir / "downloads", out_dir / "images"
    cache_path = out_dir / "raw_cache.jsonl"
    raw_dir.mkdir(parents=True, exist_ok=True)
    image_dir.mkdir(parents=True, exist_ok=True)
    rows, reasons, seen = _cache_rows(cache_path) if args.resume else ([], Counter(), set())
    accepted, crops = _load_accepted(rows, out_dir, StockManifestEntry, FniPhotoRecord)
    cand_cache = out_dir / "candidates_cache.json"
    if args.resume and cand_cache.is_file():
        candidates = [
            sources.StockCandidate.model_validate(item)
            for item in json.loads(cand_cache.read_text("utf-8"))
        ]
    else:
        candidates = _discover(sources, args.max_candidates)
        cand_cache.write_text(
            json.dumps([c.model_dump() for c in candidates], indent=2), encoding="utf-8"
        )
    print(f"Discovered {len(candidates)} unique high-res candidates.", flush=True)
    gate = StockPhotoGate(out_dir / "weights", device=args.device)

    for index, cand in enumerate(candidates, 1):
        key = str(getattr(cand, "image_url", "") or getattr(cand, "source_url", ""))
        if key in seen:
            continue
        print(f"[{index}/{len(candidates)}] {key}", flush=True)
        cand_dump = cand.model_dump() if hasattr(cand, "model_dump") else vars(cand)
        try:
            downloaded = sources.download_candidate_image(cand, raw_dir)
            if downloaded is None:
                raise ValueError("candidate download rejected")
            raw_path, sha256, phash, _, _ = downloaded
            rgb_u8 = _read_rgb(raw_path)
            payload = raw_path.read_bytes()
            image_id = int(sha256[:7], 16) + 1_000_000
            # fmt: off
            evaluated = gate.evaluate_photo(
                rgb_u8, image_id, Path("runs/photoreal/parsing_cache/masks"), candidate=cand,
                sha256=sha256, phash=phash,
            )
            # fmt: on
            reason = "ok" if evaluated else gate.last_reject_reason
            # fmt: off
            row = {
                "candidate": cand_dump, "path": str(raw_path), "sha256": sha256,
                "accepted": evaluated is not None, "reason": reason,
            }
            # fmt: on
            if evaluated is not None:
                (image_dir / evaluated.manifest.file_name).write_bytes(payload)
                row["entry"] = evaluated.manifest.model_dump()
                row["record"] = evaluated.record.model_dump()
                accepted.append((evaluated.manifest, evaluated.record))
                crops[image_id] = evaluated.torso_crop_rgb_u8
            _append_cache(cache_path, row)
            if evaluated is None:
                raw_path.unlink(missing_ok=True)
                reasons[reason] += 1
            else:
                n_cas = sum(1 for e, _ in accepted if not e.is_graphic_tee)
                n_gfx = sum(1 for e, _ in accepted if e.is_graphic_tee)
                need_cas = args.target_train + args.target_val + args.target_test + 40
                if n_cas >= need_cas and n_gfx >= args.target_graphic_tees:
                    print(f"Reached pool targets ({n_cas} casual, {n_gfx} graphic).", flush=True)
                    break
            seen.add(key)
        except Exception as exc:  # network/decode/model failures are per-candidate
            reasons["download-or-decode"] += 1
            # fmt: off
            _append_cache(cache_path, {
                "candidate": cand_dump, "accepted": False, "reason": "download-or-decode",
                "error": f"{type(exc).__name__}: {exc}",
            })
            # fmt: on
            seen.add(key)

    # fmt: off
    manifest, entries, printed = stock_filter.build_creator_disjoint_splits(
        accepted, target_train=args.target_train, target_val=args.target_val,
        target_test=args.target_test,
    )
    # fmt: on
    for record in printed:
        crop = crops.get(record.image_id)
        if crop is not None and crop.size:
            crop_path = out_dir / "real_graphic_tees" / record.crop_path
            cv2.imwrite(str(crop_path), cv2.cvtColor(crop, cv2.COLOR_RGB2BGR))
    reasons["phash-dup"] += len(accepted) - len(entries)
    # fmt: off
    counts = {
        "train": len(manifest.fni_train), "val": len(manifest.fni_val),
        "test_v3": len(manifest.fni_test), "real_graphic_tee": len(printed),
        "unassigned": sum(entry.split == "unassigned" for entry in entries),
    }
    creator_counts = {
        n: len({r.creator_key for r in entries if r.split == ("test" if n == "test_v3" else n)})
        for n in counts
    }
    # fmt: on
    met = counts["train"] >= args.target_train and counts["val"] >= args.target_val
    met &= (
        counts["test_v3"] >= args.target_test
        and counts["real_graphic_tee"] >= args.target_graphic_tees
    )
    print("\nRejection breakdown:")
    for reason, count in sorted(reasons.items()):
        print(f"  {reason}: {count}")
    print("Final split counts:")
    for split, count in counts.items():
        print(f"  {split}: {count} photos, {creator_counts[split]} creators")
    print("STATUS:", "targets met" if met else "targets short; quality thresholds unchanged")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
