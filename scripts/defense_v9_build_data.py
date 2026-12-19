"""Defense v9 Slice 1: train-only patch generation, matched twin rendering, and split audit."""

from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path

import numpy as np
import torch

from yolo_patch_forge.data.datasets import SceneDataset, load_image_tensor
from yolo_patch_forge.defense import v9_data as D
from yolo_patch_forge.defense import v9_patchgen as G
from yolo_patch_forge.defense.v4_build import COCO, V3_MANIFEST
from yolo_patch_forge.defense.v9_patch_losses import QC_MIN_DELTA, QC_MIN_RMS, V9Detector

PGT_MIN_SCORE, PGT_MIN_SIDE, OPT_SIZE = 0.5, 0.08, 512
DRY_RUN_BOX = [0.3, 0.3, 0.7, 0.7, 1.0]


class GenCtx:
    """Device, train-only image paths, uint8 letterboxed loads, and lazy pseudo-GT per detector."""

    def __init__(self, device: str, paths: dict, train: list[int], out: Path, dry_run: bool):
        self.device, self.paths, self.train, self.out = device, paths, train, out
        self.dry_run, self.det, self.det_name = dry_run, None, None
        self.weights_dir: Path | None = None
        self._pgt: dict[str, dict] = {}

    def use_detector(self, name: str) -> V9Detector:
        if self.det_name != name:
            self.det = None
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            weights = self.weights_dir
            self.det = V9Detector(name, self.device, tiny=self.dry_run, weights_dir=weights)
            self.det_name = name
        return self.det

    def load(self, ids) -> torch.Tensor:
        """`(N, 3, 512, 512)` uint8 gray-letterboxed backgrounds on the device."""
        tensors = [load_image_tensor(self.paths[int(i)], OPT_SIZE, "cpu")[0] for i in ids]
        u8 = (torch.cat(tensors) * 255.0 + 0.5).clamp(0, 255).to(torch.uint8)
        return u8.to(self.device)

    def pgt(self, spec: dict) -> dict:
        """Pseudo-GT `{str(id): [[x1,y1,x2,y2,score,native_cls], ...]}`, largest box first."""
        if spec["objective"] != "grounded_fni":
            return {}
        name = spec["detector"]
        if name not in self._pgt:
            path = self.out / "patches" / "pseudo_gt" / f"{name}_{OPT_SIZE}.json"
            self._pgt[name] = build_pseudo_gt(self.use_detector(name), self, path)
        return self._pgt[name]


@torch.no_grad()
def build_pseudo_gt(det: V9Detector, ctx: GenCtx, path: Path) -> dict:
    if path.is_file():
        return json.loads(path.read_text())
    table: dict[str, list] = {}
    if ctx.dry_run:
        person = det.class_index(*G.TARGETS["person"])
        table = {str(i): [[*DRY_RUN_BOX, person]] for i in ctx.train}
    for start in range(0, 0 if ctx.dry_run else len(ctx.train), 8):
        chunk = ctx.train[start : start + 8]
        images = ctx.load(chunk).float() / 255.0
        for iid, (boxes, scores, labels) in zip(chunk, det.detect(images), strict=True):
            rows = []
            triples = zip(boxes.tolist(), scores.tolist(), labels.tolist(), strict=True)
            for box, score, label in triples:
                x1, y1, x2, y2 = (float(v) / OPT_SIZE for v in box)
                if score >= PGT_MIN_SCORE and min(x2 - x1, y2 - y1) >= PGT_MIN_SIDE:
                    rows.append([x1, y1, x2, y2, float(score), int(label)])
            if rows:
                table[str(iid)] = sorted(rows, key=lambda r: (r[2] - r[0]) * (r[3] - r[1]))[::-1]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(table) + "\n")
    return table


def attempt_pools(
    spec: dict, attempt: int, train: list[int], pgt: dict, n_opt: int, n_eval: int, det=None
):
    """Disjoint opt / eval / init-source train pools from a deterministic per-attempt shuffle."""
    rng = np.random.default_rng(G.hash_u64("v9-pools", spec["name"], attempt))
    if spec["objective"] != "grounded_fni":
        cands = train
    else:
        all_pgt = [i for i in train if str(i) in pgt]
        allowed = G.fni_group_classes(det, spec) if det is not None else set()
        focused = (
            [i for i in all_pgt if any(int(r[5]) in allowed for r in pgt[str(i)])]
            if allowed
            else all_pgt
        )
        cands = focused if len(focused) >= n_opt + n_eval else all_pgt
    order = [int(cands[int(j)]) for j in rng.permutation(len(cands))]
    if len(order) < n_opt + n_eval:
        raise ValueError(f"{spec['name']}: only {len(order)} usable train backgrounds")
    opt, ev = order[:n_opt], order[n_opt : n_opt + n_eval]
    used = set(opt) | set(ev)
    init = [int(i) for i in train if int(i) not in used]
    return {"opt": opt, "eval": ev, "init": init}


def _load_split(manifest_path: Path, coco_dir: Path) -> tuple[list[int], dict]:
    manifest = json.loads(Path(manifest_path).read_text())
    train, held = D.train_ids(manifest), D.held_out_ids(manifest)
    leaks = {k: len(set(train) & v) for k, v in held.items() if set(train) & v}
    if leaks:
        raise RuntimeError(f"train_backgrounds overlaps held-out splits: {leaks}")
    paths = SceneDataset(Path(coco_dir)).image_paths()
    return [i for i in train if i in paths], paths


def _save(path: Path, state: dict) -> None:
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(state, indent=2) + "\n")
    tmp.replace(path)


def gen_patches(args: argparse.Namespace) -> int:
    out = Path(args.output_dir)
    patches = out / "patches"
    patches.mkdir(parents=True, exist_ok=True)
    manifest_path = patches / "manifest.json"
    state = {"version": "defense_v9_patches", "spec_seed": args.spec_seed}
    state.update(accepted={}, attempts=[])
    if args.resume and manifest_path.is_file():
        state = json.loads(manifest_path.read_text())
        if state.get("spec_seed") != args.spec_seed:
            raise ValueError("resume manifest was built with a different --spec-seed")
    state["qc"] = {"min_delta_success": QC_MIN_DELTA, "min_rms_blur_diff": QC_MIN_RMS}
    train, paths = _load_split(args.manifest, args.coco_dir)
    device = "cpu" if args.dry_run else args.device
    ctx = GenCtx(device, paths, train, out, args.dry_run)
    ctx.weights_dir = args.weights_dir
    specs = G.build_v9_patch_specs(args.spec_seed)[: args.max_lineages]
    state["specs"] = specs
    n_opt, n_eval = (8, 4) if args.dry_run else (args.n_opt, args.n_eval)
    while len(state["attempts"]) < args.max_attempts:
        pending = [s for s in specs if s["name"] not in state["accepted"]]
        if not pending:
            break
        for det_name in G.DETECTOR_QUOTAS:
            for spec in (s for s in pending if s["detector"] == det_name):
                if len(state["attempts"]) >= args.max_attempts:
                    break
                attempt = sum(a["name"] == spec["name"] for a in state["attempts"])
                det = ctx.use_detector(det_name)
                pools = attempt_pools(spec, attempt, train, ctx.pgt(spec), n_opt, n_eval, det=det)
                meta = G.run_attempt(det, spec, attempt, pools, ctx, patches / "lineages", args)
                state["attempts"].append(meta)
                if meta["accepted"]:
                    state["accepted"][spec["name"]] = meta
                verdict = "ACCEPT" if meta["accepted"] else "reject"
                print(
                    f"[{len(state['attempts'])}/{args.max_attempts}] {spec['name']} a{attempt}: "
                    f"{verdict} delta={meta['delta_success']:.3f} rms={meta['rms_blur_diff']:.3f}",
                    flush=True,
                )
                _save(manifest_path, state)
    _save(manifest_path, state)
    print(f"accepted {len(state['accepted'])}/{len(specs)} lineages in {len(state['attempts'])}")
    return 0


def render_data(args: argparse.Namespace) -> int:
    summary = D.build_v9_train(
        args.root,
        args.output_dir,
        args.manifest,
        args.coco_dir,
        pairs_per_lineage=args.pairs_per_lineage,
        seed=args.seed,
    )
    print(json.dumps(summary, indent=2))
    return 0


def audit_splits(args: argparse.Namespace) -> int:
    report = D.audit_v9_splits(args.root, args.output_dir, args.manifest)
    print(json.dumps({k: v for k, v in report.items() if k != "violations"}, indent=2))
    print(f"audit: {len(report['violations'])} violation(s)")
    for item in report["violations"][:20]:
        print("  -", item)
    return 0 if report["ok"] else 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("gen-patches", help="optimize + QC the 80 pre-registered v9 lineages")
    r = sub.add_parser("render-data", help="render matched positive/control train twins")
    a = sub.add_parser("audit-splits", help="zero-leakage audit of every v9 background id")
    for p in (g, r, a):
        p.add_argument("--output-dir", type=Path, default=D.V9_DIR)
        p.add_argument("--manifest", type=Path, default=V3_MANIFEST)
    for p in (g, r):
        p.add_argument("--coco-dir", type=Path, default=COCO)
    for p in (r, a):
        p.add_argument("--root", type=Path, default=Path("."), help="repo root for relative paths")
    g.add_argument("--device", default="cuda")
    g.add_argument("--max-lineages", type=int, default=80)
    g.add_argument("--max-attempts", type=int, default=120, help="total attempt budget")
    g.add_argument("--steps", type=int, default=300)
    g.add_argument("--batch-size", type=int, default=4)
    g.add_argument("--n-opt", type=int, default=G.N_OPT_BGS)
    g.add_argument("--n-eval", type=int, default=G.N_EVAL_BGS)
    g.add_argument("--spec-seed", type=int, default=9001)
    g.add_argument("--weights-dir", type=Path, default=None)
    g.add_argument("--resume", action="store_true")
    g.add_argument("--no-early-stop", action="store_true")
    g.add_argument("--dry-run", action="store_true", help="CPU tiny detectors + tiny pools")
    r.add_argument("--pairs-per-lineage", type=int, default=12)
    r.add_argument("--seed", type=int, default=9009)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.cmd == "gen-patches":
        if args.n_opt < G.N_OPT_BGS and not args.dry_run:
            raise SystemExit(f"--n-opt must be >= {G.N_OPT_BGS} train backgrounds")
        return gen_patches(args)
    if args.cmd == "render-data":
        return render_data(args)
    return audit_splits(args)


if __name__ == "__main__":
    raise SystemExit(main())
