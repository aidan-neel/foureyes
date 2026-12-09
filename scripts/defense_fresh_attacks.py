"""Generate fresh, independent-lineage attack patches to train and test the patch detector.

Every run starts from its own seeded init (never the seed-42 spectral init of the attack
history), optimises on the defense's own G-buffer banks, and samples its attack settings, so
the detector sees many kinds of adversarial texture. Each run records its intended split; the
split manifest still groups lineages and overrides that when two runs end up alike.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from bake_defense_banks import AGENTS, BANK_ROOT, SPLITS

from yolo_patch_forge.attacks.dust2_gbuffer_trainer import (
    Dust2GBufferTrainConfig,
    train_dust2_gbuffer_patch,
)
from yolo_patch_forge.config import ForgeSettings
from yolo_patch_forge.sim3d.dust2_gbuffer import Dust2GBufferEoT, bake_dust2_gbuffer_bank
from yolo_patch_forge.sim3d.dust2_poster_gbuffer import bake_poster_gbuffer_bank

OUT_ROOT = Path("runs/defense_attacks")
MODEL_POOL = ("yolo11n.pt", "yolov8n.pt", "yolo11s.pt", "yolov8s.pt")
FPI_TARGETS = {
    "person": 0,
    "car": 2,
    "traffic_light": 9,
    "stop_sign": 11,
    "dog": 16,
    "umbrella": 25,
    "bottle": 39,
    "chair": 56,
    "tv": 62,
    "clock": 74,
}
INIT_MODES = ("uniform", "color_blocks", "spectral_noise", "uniform", "color_blocks")
SPLIT_CYCLE = ("train", "train", "val", "train", "train", "test", "train")


def run_plan(count: int, seed: int) -> list[dict[str, object]]:
    """Deterministic list of diverse attack settings; index i always maps to the same run."""
    rng = np.random.default_rng(seed)
    plan: list[dict[str, object]] = []
    per_objective = {"fni": 0, "fpi": 0}
    for index in range(count):
        objective = "fpi" if rng.uniform() < 0.4 else "fni"
        target = str(rng.choice(list(FPI_TARGETS))) if objective == "fpi" else "person"
        models = [
            str(m) for m in rng.choice(MODEL_POOL, size=int(rng.integers(2, 4)), replace=False)
        ]
        budget = int(rng.choice([150, 250, 400, 600]))
        raw_share = float(rng.uniform(0.0, 0.6))
        split = SPLIT_CYCLE[per_objective[objective] % len(SPLIT_CYCLE)]
        per_objective[objective] += 1
        plan.append(
            {
                "name": f"fresh_{index:03d}_{objective}_{target}",
                "split": split,
                "objective": objective,
                "target": target,
                "target_class_id": FPI_TARGETS[target],
                "models": models,
                "init_mode": INIT_MODES[int(rng.integers(len(INIT_MODES)))],
                "seed": 5000 + index * 17,
                "steps": int(budget * (1.0 - raw_share)),
                "raw_refine_steps": int(budget * raw_share),
                "lr": float(np.exp(rng.uniform(np.log(0.03), np.log(0.12)))),
                "tv_weight": float(np.exp(rng.uniform(np.log(0.03), np.log(4.0)))),
                "nps_weight": float(np.exp(rng.uniform(np.log(0.02), np.log(2.0)))),
                "decoy": bool(objective == "fni" and rng.uniform() < 0.3),
                "far_blur": float(rng.choice([0.0, 0.0, 1.2])),
            }
        )

    return plan


def _views(objective: str) -> list:
    callouts, viewpoints, mounts, base_seed = SPLITS["train"]
    if objective == "fpi":
        return bake_poster_gbuffer_bank(
            BANK_ROOT / "poster_train",
            mounts=mounts,
            callouts=callouts,
            viewpoints=viewpoints,
            base_seed=base_seed + 500,
        )

    return bake_dust2_gbuffer_bank(
        BANK_ROOT / "fni_train",
        agents=AGENTS,
        callouts=callouts,
        viewpoints=viewpoints,
        base_seed=base_seed,
    )


def run_one(spec: dict[str, object], settings: ForgeSettings, batch_size: int) -> None:
    out_dir = OUT_ROOT / str(spec["name"])
    if (out_dir / "patch_raw.png").is_file():
        return

    objective = str(spec["objective"])
    models = tuple(str(m) for m in spec["models"])  # type: ignore[union-attr]
    cfg = Dust2GBufferTrainConfig(
        name=str(spec["name"]),
        batch_size=batch_size,
        objective=objective,  # type: ignore[arg-type]
        target_class_id=int(spec["target_class_id"]),  # type: ignore[arg-type]
        physical_side_cm=61.0 if objective == "fpi" else 34.0,
        models=models,
        core_models_count=min(2, len(models)),
        aux_models_per_step=min(2, len(models) - min(2, len(models))),
        steps=int(spec["steps"]),  # type: ignore[arg-type]
        raw_refine_steps=int(spec["raw_refine_steps"]),  # type: ignore[arg-type]
        init_mode=spec["init_mode"],  # type: ignore[arg-type]
        seed=int(spec["seed"]),  # type: ignore[arg-type]
        lr=float(spec["lr"]),  # type: ignore[arg-type]
        tv_weight=float(spec["tv_weight"]),  # type: ignore[arg-type]
        nps_weight=float(spec["nps_weight"]),  # type: ignore[arg-type]
        decoy_class_id=77 if spec["decoy"] else None,
        decoy_weight=0.08 if spec["decoy"] else 0.0,
        eot=Dust2GBufferEoT(far_blur_sigma_max=float(spec["far_blur"])),  # type: ignore[arg-type]
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "fresh_attack.json").write_text(json.dumps(spec, indent=2) + "\n")
    train_dust2_gbuffer_patch(cfg, _views(objective), out_dir, settings, log_every=100)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count", type=int, default=72)
    parser.add_argument("--seed", type=int, default=20261209)
    parser.add_argument("--worker", type=int, default=0)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    plan = run_plan(args.count, args.seed)
    if args.dry_run:
        print(json.dumps(plan, indent=1))
        return 0

    settings = ForgeSettings()
    for spec in plan[args.worker :: args.workers]:
        try:
            run_one(spec, settings, batch_size=12)
        except torch.OutOfMemoryError:
            torch.cuda.empty_cache()
            print(f"OOM at batch 12, retrying {spec['name']} at batch 6", flush=True)
            run_one(spec, settings, batch_size=6)
        print(f"done {spec['name']}", flush=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
