"""Defense v10 anti-flicker: strictly `val`-only video flicker benchmark and ablation.

`cache-val`  renders val clips (val_dev_backgrounds + val patch pool only) and caches raw model
             outputs (score, prob map, cascade flag) for v8_fable / v6_opus / v6_haiku.
`ablate`     CPU replay of `raw` vs `v6_temporal` vs `v10` (+ exit-threshold sweep) across every
             clip family, both gates and 5-60 FPS / duplicate / dropped cadences; writes JSON and
             `visuals/v10_flicker_contact.png`. `--synthetic` replays a model-free CPU cache.
`bench-cpu`  times full `V10Stabilizer.update()` (p50/p95/p99) on 640x360 and 640x640 frames.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from datetime import UTC, datetime
from pathlib import Path

import cv2
import numpy as np

from yolo_patch_forge.defense.v10_stabilizer import V10Stabilizer, V10StabilizerConfig
from yolo_patch_forge.defense.v10_video_eval import (
    CLIP_FRAMES,
    CONDITIONS,
    ENTER,
    EXIT,
    FAMILIES,
    SPLIT,
    V10_DIR,
    ClipMeta,
    ClipScores,
    clip_metrics,
    iter_val_clips,
    load_cache,
    quantize_prob,
    replay,
    save_meta,
    save_scores,
    summarize,
)

DEFAULT_MODELS = "v8_fable,v6_opus,v6_haiku"
SYNTH_THR = (1.749117, 3.0)
CONTACT_NAME = "v10_flicker_contact.png"
TABLE_KEYS = (
    "recall",
    "toggles_per_pos_clip",
    "temporal_iou",
    "ghost_frac",
    "frame_fpr",
    "video_fpr",
    "exit_frames",
    "onset_ms",
)


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True, default=float) + "\n")


def cmd_cache_val(args) -> int:
    from yolo_patch_forge.defense.local_catalog import resolve_checkpoints, resolve_model_spec
    from yolo_patch_forge.defense.local_runner import LocalPatchDetector

    root = Path(".").resolve()
    cache_dir: Path = args.output_dir / "val_cache"
    models = [m.strip() for m in args.models.split(",") if m.strip()]
    detectors, info = {}, {}
    for name in models:
        spec = resolve_model_spec(name)
        ckpts = resolve_checkpoints(spec, repo_root=root, auto_download=not args.no_download)
        det = LocalPatchDetector(spec, ckpts, device=args.device)
        det.warmup(2)
        detectors[name] = det
        info[name] = {
            "label": spec.label,
            "thr_at_5": spec.thr_at_5,
            "thr_at_1": spec.thr_at_1,
            "checkpoints": [str(p) for p in ckpts],
            "backend": det.backend_label,
        }
        print(f"[cache-val] loaded {name} ({spec.label}) on {det.backend_label}")
    near = {name: [] for name in models}
    n_clips = 0
    for meta, frames, (left, top, w, h) in iter_val_clips(root, scale=args.scale):
        save_meta(cache_dir, meta)
        for name, det in detectors.items():
            engine = det._engine
            tracks_cascade = engine is not None and engine.config.cascade_gray_zone is not None
            scores, probs, cascade = [], [], []
            for canvas in frames:
                before = engine.cascade_secondary_calls if tracks_cascade else 0
                prob, score, _ = det.predict_canvas(canvas)
                after = engine.cascade_secondary_calls if tracks_cascade else 0
                scores.append(score)
                probs.append(quantize_prob(prob[top : top + h, left : left + w]))
                cascade.append(int(after > before) if tracks_cascade else -1)
            arr = np.asarray(scores, dtype=np.float32)
            save_scores(
                cache_dir,
                name,
                meta.clip_id,
                ClipScores(arr, np.stack(probs), np.asarray(cascade, np.int8)),
            )
            if meta.family == "borderline_patch":
                near[name] += (np.abs(arr - info[name]["thr_at_5"]) <= 1.0).tolist()
        n_clips += 1
        print(f"[cache-val] {meta.clip_id}: {len(frames)} frames x {len(models)} models")
    for name in models:
        info[name]["borderline_within_1_logit_of_gate"] = float(np.mean(near[name] or [math.nan]))
    manifest = {
        "split": SPLIT,
        "scale": args.scale,
        "clips": n_clips,
        "models": info,
        "families": list(FAMILIES),
        "created_utc": datetime.now(UTC).isoformat(),
    }
    write_json(cache_dir / "manifest.json", manifest)
    print(f"wrote {cache_dir}")
    return 0


def _blob(h: int, w: int, cx: float, cy: float, rx: float, ry: float, peak: float) -> np.ndarray:
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    d = np.sqrt(((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2)
    return (peak / (1.0 + np.exp(np.clip((d - 1.0) * 10.0, -50.0, 50.0)))).astype(np.float32)


def _pool_score(prob: np.ndarray) -> float:
    p = np.clip(prob, 1e-6, 1 - 1e-6)
    return float(cv2.boxFilter(np.log(p / (1 - p)), -1, (12, 12)).max())


def synthetic_cache(per_family: int, seed: int = 0, h: int = 360, w: int = 640):
    """Model-free CPU stand-in: noisy blobs whose scores jitter around the v8 gate."""
    thr5 = SYNTH_THR[0]
    metas: list[ClipMeta] = []
    scores: dict[str, ClipScores] = {}
    ident = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], np.float32)
    for i in range(per_family):
        for fam in FAMILIES:
            rng = np.random.default_rng(seed * 1000 + i * 31 + FAMILIES.index(fam))
            cx, cy = rng.uniform(200, 440), rng.uniform(120, 240)
            speed = {"pan_patch": 6.0, "fast_move": 24.0}.get(fam, 0.0)
            probs, sc, gts, poses = [], [], [], []
            present = np.ones(CLIP_FRAMES, bool)
            if fam == "enter_exit":
                present[:] = False
                present[ENTER:EXIT] = True
            for t in range(CLIP_FRAMES):
                pose = ident.copy()
                pose[0, 2] = speed * (t - CLIP_FRAMES / 2) + rng.normal(0, 0.3)
                pose[1, 2] = rng.normal(0, 0.3)
                if fam == "borderline_patch":
                    peak = 1.0 / (1.0 + math.exp(-(thr5 + rng.uniform(-1.0, 1.0))))
                elif fam == "hard_negative":
                    peak = 0.40 if rng.uniform() > 0.1 else 0.90
                else:
                    peak = float(rng.uniform(0.95, 0.995))
                base = _blob(h, w, cx, cy, 46, 34, peak)
                gt = _blob(h, w, cx, cy, 46, 34, 1.0) >= 0.5
                prob = cv2.warpAffine(base, pose, (w, h))
                gt = cv2.warpAffine(gt.astype(np.uint8), pose, (w, h), flags=cv2.INTER_NEAREST)
                if fam == "clean_static" or not present[t]:
                    prob = np.zeros((h, w), np.float32)
                    gt = np.zeros_like(gt)
                    if fam == "clean_static" and t == 10:
                        prob = _blob(h, w, cx, cy, 18, 18, 0.95)
                if fam != "hard_negative":
                    prob = prob * rng.uniform(0.93, 1.0, prob.shape).astype(np.float32)
                noise = rng.uniform(0.0, 0.06, (h // 8, w // 8)).astype(np.float32)
                prob = np.maximum(prob, cv2.resize(noise, (w, h)))
                probs.append(quantize_prob(prob))
                sc.append(_pool_score(prob) + rng.normal(0, 0.25))
                gts.append(gt.astype(bool) & (fam not in ("clean_static", "hard_negative")))
                poses.append(pose)
            if fam in ("clean_static", "hard_negative"):
                present[:] = False
            small = np.stack(
                [
                    cv2.cvtColor(cv2.resize((70 + p // 2), (w // 2, h // 2)), cv2.COLOR_GRAY2RGB)
                    for p in probs
                ]
            )
            clip_id = f"synthetic__{fam}__{i:03d}"
            metas.append(
                ClipMeta(clip_id, fam, present, np.stack(gts), np.stack(poses), True, small)
            )
            scores[clip_id] = ClipScores(
                np.asarray(sc, np.float32), np.stack(probs), np.full(CLIP_FRAMES, -1, np.int8)
            )
    manifest = {
        "split": SPLIT,
        "synthetic": True,
        "models": {"synthetic": {"thr_at_5": SYNTH_THR[0], "thr_at_1": SYNTH_THR[1]}},
    }
    return manifest, metas, {"synthetic": scores}


def _tile(meta: ClipMeta, run, k: int, label: str) -> np.ndarray:
    src = run.src[k]
    img = meta.frames_small[src].copy()
    mask = (
        cv2.resize(run.masks[k].astype(np.uint8), img.shape[1::-1], interpolation=cv2.INTER_NEAREST)
        > 0
    )
    img[mask] = (0.45 * img[mask] + 0.55 * np.array([255, 40, 40])).astype(np.uint8)
    color = (255, 60, 60) if run.flagged[k] else (60, 220, 60)
    text = f"{label} f{src} {'ON' if run.flagged[k] else 'off'}"
    cv2.putText(img, text, (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)
    return img


def render_contact(path: Path, metas, scores, model: str, thr: tuple[float, float]) -> None:
    rows = []
    picks = [
        m
        for fam in ("borderline_patch", "pan_patch", "enter_exit")
        for m in metas
        if m.family == fam
    ][:3]
    for meta in picks:
        for mode in ("raw", "v6_temporal", "v10"):
            cfg = V10StabilizerConfig() if mode == "v10" else None
            run = replay(
                meta,
                scores[model][meta.clip_id],
                mode,
                gate="recall",
                thr_5=thr[0],
                thr_1=thr[1],
                condition="30",
                v10_config=cfg,
            )
            cols = np.linspace(0, len(run.src) - 1, 8).round().astype(int)
            tag = f"{meta.family[:10]} {mode}"
            rows.append(np.concatenate([_tile(meta, run, int(k), tag) for k in cols], axis=1))
    if not rows:
        return
    width = max(r.shape[1] for r in rows)
    rows = [cv2.copyMakeBorder(r, 2, 2, 0, width - r.shape[1], cv2.BORDER_CONSTANT) for r in rows]
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), cv2.cvtColor(np.concatenate(rows, axis=0), cv2.COLOR_RGB2BGR))


def cmd_ablate(args) -> int:
    if args.synthetic:
        manifest, metas, scores = synthetic_cache(args.synthetic_per_family)
    else:
        manifest, metas, scores = load_cache(args.cache_dir)
    models = list(manifest["models"]) if args.models == "all" else args.models.split(",")
    modes: dict[str, V10StabilizerConfig | None] = {"raw": None, "v6_temporal": None}
    modes["v10"] = V10StabilizerConfig()
    for frac in args.exit_sweep:
        modes[f"v10_exit{frac:g}"] = V10StabilizerConfig(
            recall_exit_frac=frac, strict_exit_frac=frac
        )
    rows: list[dict] = []
    started = time.perf_counter()
    for model in models:
        thr = (manifest["models"][model]["thr_at_5"], manifest["models"][model]["thr_at_1"])
        for gate in args.gates.split(","):
            for cond in args.conditions.split(","):
                for mode, cfg in modes.items():
                    for meta in metas:
                        run = replay(
                            meta,
                            scores[model][meta.clip_id],
                            mode,
                            gate=gate,
                            thr_5=thr[0],
                            thr_1=thr[1],
                            condition=cond,
                            v10_config=cfg,
                        )
                        tags = {"model": model, "gate": gate, "mode": mode, "condition": cond}
                        rows.append(clip_metrics(meta, run) | tags | {"family": meta.family})
    summary = summarize(rows)
    elapsed = time.perf_counter() - started
    name = "ablation_val_synthetic.json" if args.synthetic else "ablation_val.json"
    payload = {
        "split": SPLIT,
        "synthetic": bool(args.synthetic),
        "elapsed_s": elapsed,
        "modes": list(modes),
        "summary": summary,
        "rows": rows,
    }
    write_json(args.output_dir / name, payload)
    print(_table(summary, models, args.gates.split(","), list(modes)))
    contact = args.output_dir / "visuals" / CONTACT_NAME
    first = models[0]
    thr0 = (manifest["models"][first]["thr_at_5"], manifest["models"][first]["thr_at_1"])
    render_contact(contact, metas, scores, first, thr0)
    print(f"\nwrote {args.output_dir / name} and {contact} ({elapsed:.1f}s replay)")
    return 0


def _table(summary: dict, models: list[str], gates: list[str], modes: list[str]) -> str:
    lines = []
    head = f"{'model|gate|mode|fps':44s}" + "".join(f"{k[:11]:>12s}" for k in TABLE_KEYS)
    for model in models:
        for gate in gates:
            lines.append(head)
            for cond in CONDITIONS:
                for mode in modes:
                    row = summary.get(f"{model}|{gate}|{mode}|{cond}")
                    if row is None:
                        continue
                    vals = "".join(f"{row[k]:12.3f}" for k in TABLE_KEYS)
                    lines.append(f"{model + '|' + gate + '|' + mode + '|' + cond:44s}{vals}")
            lines.append("")
    return "\n".join(lines)


def cmd_bench_cpu(args) -> int:
    report = {}
    for h, w in ((360, 640), (640, 640)):
        rng = np.random.default_rng(0)
        maps = [_blob(h, w, 160 + 6 * i, h / 2, 60, 45, 0.95) for i in range(30)]
        maps = [np.maximum(m, rng.uniform(0, 0.05, m.shape).astype(np.float32)) for m in maps]
        rgb = np.full((h, w, 3), 90, np.uint8)
        stab = V10Stabilizer()
        times = []
        for i in range(args.iters + 20):
            score = 5.0 if i % 7 != 3 else 0.9
            t0 = time.perf_counter()
            stab.update(
                maps[i % 30],
                score,
                thr_5=SYNTH_THR[0],
                thr_1=SYNTH_THR[1],
                source_seq=i,
                capture_ms=i * 33.33,
                context_key="bench",
                frame_rgb=rgb,
            )
            if i >= 20:
                times.append((time.perf_counter() - t0) * 1000.0)
        pct = np.percentile(times, [50, 95, 99])
        report[f"{w}x{h}"] = {"p50_ms": pct[0], "p95_ms": pct[1], "p99_ms": pct[2]}
        print(f"[bench-cpu] {w}x{h}: p50 {pct[0]:.3f} ms  p95 {pct[1]:.3f} ms  p99 {pct[2]:.3f} ms")
    write_json(args.output_dir / "bench_cpu_v10.json", {"iters": args.iters, **report})
    return 0


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = parser.add_subparsers(dest="command", required=True)
    cache = sub.add_parser("cache-val", help="render val clips and cache raw model outputs")
    cache.add_argument("--device", default="cuda")
    cache.add_argument("--models", default=DEFAULT_MODELS)
    cache.add_argument("--output-dir", type=Path, default=V10_DIR)
    cache.add_argument("--scale", type=float, default=0.25, help="0.25 quick dev set, 1.0 full")
    cache.add_argument("--no-download", action="store_true")
    cache.set_defaults(func=cmd_cache_val)
    abl = sub.add_parser("ablate", help="CPU replay: raw vs v6_temporal vs v10 (+ exit sweep)")
    abl.add_argument("--cache-dir", type=Path, default=V10_DIR / "val_cache")
    abl.add_argument("--output-dir", type=Path, default=V10_DIR)
    abl.add_argument("--models", default="all")
    abl.add_argument("--gates", default="recall,strict")
    abl.add_argument("--conditions", default=",".join(CONDITIONS))
    abl.add_argument("--exit-sweep", type=float, nargs="*", default=[0.15, 0.45])
    abl.add_argument("--synthetic", action="store_true", help="model-free CPU synthetic cache")
    abl.add_argument("--synthetic-per-family", type=int, default=2)
    abl.set_defaults(func=cmd_ablate)
    bench = sub.add_parser("bench-cpu", help="V10Stabilizer.update() CPU latency percentiles")
    bench.add_argument("--iters", type=int, default=500)
    bench.add_argument("--output-dir", type=Path, default=V10_DIR)
    bench.set_defaults(func=cmd_bench_cpu)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
