"""Build all split-isolated Defense v14 training datasets (CPU-only)."""

from __future__ import annotations

import argparse
import json
import shutil
import time

from yolo_patch_forge.defense.v14_data import V14_CACHE_DIR, build_v14_phys_twins
from yolo_patch_forge.defense.v14_textures import (
    build_v14_tail_negatives,
    filter_v4_hard_phys_index,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--tail-count", type=int, default=1200)
    args = parser.parse_args()

    t0 = time.perf_counter()
    twins_dir = V14_CACHE_DIR / "v14_train_phys_twins"
    tail_dir = V14_CACHE_DIR / "v14_train_tail_neg"
    for d in (twins_dir, tail_dir):
        if d.exists():
            shutil.rmtree(d)

    twins_audit = build_v14_phys_twins(out_dir=twins_dir, workers=args.workers)
    tail_audit = build_v14_tail_negatives(
        out_dir=tail_dir, count=args.tail_count, workers=args.workers
    )
    v4_audit = filter_v4_hard_phys_index()

    summary = {
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "twins": twins_audit,
        "tail_neg": tail_audit,
        "v4_hard_phys_filtered": v4_audit,
    }
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
