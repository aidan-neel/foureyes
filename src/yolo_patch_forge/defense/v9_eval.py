"""Defense v9 Fable: pre-registered epoch/soup pairs vs the frozen v8 pair, gated by bootstrap.

Every candidate runs the frozen v8 deployment shape (576px, soft_or, collapsed FPN, single
scale, high-only cascade `(None, 4.0)`, no RoI). `select` reads only `val` and `val_*_stress`;
`confirm` reads only `val_confirm*` and scores only `v8_init_ref` plus one locked candidate.
Deltas are paired (same frames) and resampled by patch lineage so repeated renders of one
lineage move together.
"""

from __future__ import annotations

import json
import math
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from yolo_patch_forge.defense.lineage import sha256_file
from yolo_patch_forge.defense.v3_schema import POSITIVE_VAL_DOMAINS, V3SampleRecord
from yolo_patch_forge.defense.v4_build import V4_PATCHES_DIR
from yolo_patch_forge.defense.v7_ablation import PIXEL_THRESHOLD, STRESS, load_val_suite
from yolo_patch_forge.defense.v7_eval import (
    CONFIRM,
    cap_per_cell,
    fixed_threshold_metrics,
    load_confirm_suite,
    soup_checkpoints,
    v7_config,
)
from yolo_patch_forge.defense.v7_heldout import write_json
from yolo_patch_forge.defense.v7_round2 import (
    TINY_PIXELS,
    Candidate,
    Member,
    stress_block,
    val_block,
)
from yolo_patch_forge.defense.v8_eval import score_v8, v8_config

V9_DIR = Path("runs/defense_v9")
V8_FROZEN = Path("runs/defense_v8/frozen_operating_points.json")
INIT = {
    "a": Path("runs/defense_v8/stripped/r11a_soup_a50_rgb.pt"),
    "b": Path("runs/defense_v8/stripped/r11b_soup_a50_rgb.pt"),
}
RUNS = {
    "a": V9_DIR / "train_runs" / "r13a_convnext_s_v9",
    "b": V9_DIR / "train_runs" / "r13b_swinv2_t_v9",
}
PRIOR_RESULTS = (
    Path("runs/defense_v7/held_out_results.json"),
    Path("runs/defense_v7/round2/held_out_results.json"),
    Path("runs/defense_v8/held_out_results.json"),
)
REF = "v8_init_ref"
CONTROL = "control"
INPUT_SIZE, FUSION, CASCADE_HI = 576, "soft_or", 4.0
EPOCHS = (1, 2, 3)
SELECT_NAME = "val_selection_v9.json"
CONFIRM_NAME = "val_confirm_v9.json"
CONVERGED_NAME = "converged_lineages.json"
BOOT_N, BOOT_SEED = 2000, 9001
BOOTSTRAP = {"draws": BOOT_N, "seed": BOOT_SEED, "cluster": "lineage_id or sample_id"}
MARGIN_RECALL, MARGIN_SLICE, MARGIN_STRESS, MARGIN_CONFIRM = 0.010, 0.025, 0.030, 0.030
SUPERIORITY, COCO_FPR_MAX, CONVERGED_GAIN = 0.020, 0.010, 0.5


def lineage_of(record: V3SampleRecord) -> str:
    return record.lineage_id or record.sample_id


def _resampled(k: int, stat: Callable[[np.ndarray], np.ndarray], n: int, seed: int) -> np.ndarray:
    """`stat(w)` for `n` cluster resamples; row `w[i]` counts how often each of `k` is drawn."""
    rng = np.random.default_rng(seed)
    probs = np.full(k, 1.0 / k)
    chunks = []
    for start in range(0, n, 250):
        weights = rng.multinomial(k, probs, size=min(250, n - start)).astype(np.float64)
        chunks.append(stat(weights))
    return np.concatenate(chunks)


def _ci(observed: tuple[float, float], draws: np.ndarray, k: int, size: int) -> dict:
    deltas = draws[:, 0] - draws[:, 1]
    lo90, hi90 = np.nanpercentile(deltas, [5, 95]).tolist()
    lo95, hi95 = np.nanpercentile(deltas, [2.5, 97.5]).tolist()
    return {
        "cand": observed[0],
        "ref": observed[1],
        "delta": observed[0] - observed[1],
        "ci90": [lo90, hi90],
        "ci95": [lo95, hi95],
        "clusters": k,
        "n": size,
    }


def _reduce(hits: np.ndarray, counts: np.ndarray, how: str) -> np.ndarray:
    rate = np.divide(hits, counts, out=np.full(hits.shape, np.nan), where=counts > 0)
    return np.nanmin(rate, axis=-1) if how == "worst" else np.nanmean(rate, axis=-1)


def paired_clustered_ci(
    hit_c: np.ndarray,
    hit_b: np.ndarray,
    clusters: Sequence[str],
    strata: Sequence[str] | None = None,
    *,
    how: str = "pooled",
    n: int = BOOT_N,
    seed: int = BOOT_SEED,
) -> dict | None:
    """Paired candidate-minus-reference recall with cluster-bootstrap 90%/95% CIs.

    `how="pooled"` is plain recall; `"mean"`/`"worst"` average or minimise per-stratum recall.
    """
    hit_c, hit_b = np.asarray(hit_c, np.float64), np.asarray(hit_b, np.float64)
    if not len(hit_c):
        return None
    _, cl = np.unique(np.asarray(clusters), return_inverse=True)
    if strata is None or how == "pooled":
        st = np.zeros(len(hit_c), np.int64)
    else:
        st = np.unique(np.asarray(strata), return_inverse=True)[1]
    k, s = int(cl.max()) + 1, int(st.max()) + 1
    flat = cl * s + st
    cols = [np.bincount(flat, weights=w, minlength=k * s).reshape(k, s) for w in (hit_c, hit_b)]
    count = np.bincount(flat, minlength=k * s).reshape(k, s).astype(np.float64)
    table = np.concatenate([*cols, count], axis=1)

    def stat(weights: np.ndarray) -> np.ndarray:
        tot = weights @ table
        c, b, m = tot[:, :s], tot[:, s : 2 * s], tot[:, 2 * s :]
        return np.stack([_reduce(c, m, how), _reduce(b, m, how)], axis=1)

    observed = stat(np.ones((1, k)))[0]
    draws = _resampled(k, stat, n, seed)
    return _ci((float(observed[0]), float(observed[1])), draws, k, len(hit_c))


def worst_lineage_ci(
    hit_c: np.ndarray,
    hit_b: np.ndarray,
    lineages: Sequence[str],
    frac: float = 0.20,
    *,
    n: int = BOOT_N,
    seed: int = BOOT_SEED,
) -> dict | None:
    """Paired delta of mean recall over the worst `ceil(frac * k)` lineages, lineage-resampled."""
    if not len(lineages):
        return None
    _, inv = np.unique(np.asarray(lineages), return_inverse=True)
    k = int(inv.max()) + 1
    count = np.bincount(inv, minlength=k)
    rates = [
        np.bincount(inv, weights=np.asarray(h, np.float64), minlength=k) / count
        for h in (hit_c, hit_b)
    ]
    m = max(1, math.ceil(round(frac * k, 9)))
    orders = [np.argsort(rate, kind="stable") for rate in rates]

    def stat(weights: np.ndarray) -> np.ndarray:
        out = []
        for rate, order in zip(rates, orders, strict=True):
            w = weights[:, order]
            take = np.clip(m - (np.cumsum(w, axis=1) - w), 0, w)
            out.append(take @ rate[order] / m)
        return np.stack(out, axis=1)

    observed = stat(np.ones((1, k)))[0]
    draws = _resampled(k, stat, n, seed)
    return _ci((float(observed[0]), float(observed[1])), draws, k, len(inv))


def non_inferior(stat: dict | None, margin: float) -> dict:
    if stat is None:
        return {"pass": None, "rule": f"lower90 >= -{margin}"}
    return {**stat, "rule": f"lower90 >= -{margin}", "pass": stat["ci90"][0] >= -margin}


def superior(stat: dict | None, min_delta: float = SUPERIORITY) -> dict:
    rule = f"delta >= +{min_delta} and lower90 > 0"
    if stat is None:
        return {"pass": None, "rule": rule}
    return {**stat, "rule": rule, "pass": stat["delta"] >= min_delta and stat["ci90"][0] > 0}


def all_pass(gates: dict) -> bool:
    return all(g["pass"] is not False for g in gates.values() if "pass" in g)


def matched_threshold(neg_scores: np.ndarray, target_fpr: float) -> float:
    """The `matched_fpr_recall` threshold: strictest `>=` cut whose FPR stays <= target."""
    neg = np.sort(np.asarray(neg_scores, np.float64))[::-1]
    allowed = math.floor(round(target_fpr * len(neg), 9))
    return -math.inf if allowed >= len(neg) else float(np.nextafter(neg[allowed], np.inf))


def _signed_gain(meta: dict) -> float | None:
    if "eval_before" in meta and "eval_after" in meta:
        return float(meta["eval_after"] - meta["eval_before"])
    d = meta.get("score_delta")
    if d is None and "score_init" in meta and "score_final" in meta:
        d = meta["score_final"] - meta["score_init"]
    if d is None:
        return None
    return float(-d if str(meta.get("objective", "")).lower() == "fni" else d)


def converged_lineages(
    cache: Path, patches_dir: Path = V4_PATCHES_DIR, min_gain: float = CONVERGED_GAIN
) -> dict:
    """v4 lineages whose saved optimization gain moved >= `min_gain` logit (cached).

    Falls back to lineages without any `photo_init` metadata when no gain fields exist.
    """
    if cache.is_file():
        return json.loads(cache.read_text())
    gained, fallback, has_eval = set(), set(), False
    for meta_path in sorted(patches_dir.glob("*/meta.json")):
        meta = json.loads(meta_path.read_text())
        lineage = str(meta.get("lineage_id") or "")
        if not lineage:
            continue
        gain = _signed_gain(meta)
        if gain is not None:
            has_eval = True
            if gain >= min_gain:
                gained.add(lineage)
        if "photo_init" not in json.dumps(meta):
            fallback.add(lineage)
    source = "eval_gain" if has_eval else "non_photo_init" if fallback else "unavailable"
    found = gained if has_eval else fallback
    payload = {"source": source, "min_gain": min_gain, "lineages": sorted(found)}
    write_json(cache, payload)
    return payload


def v9_pairs(
    init: dict[str, Path], runs: dict[str, Path], soup_dir: Path, control: tuple[Path, Path] | None
) -> tuple[dict[str, tuple[Path, Path]], dict[Path, tuple[Path, Path]]]:
    """The 7 pre-registered pairs (+ optional control) and the 50/50 soups they need."""
    pairs = {REF: (init["a"], init["b"])}
    soups: dict[Path, tuple[Path, Path]] = {}
    for ep in EPOCHS:
        trained = {t: runs[t] / f"epoch_{ep:02d}_ema.pt" for t in ("a", "b")}
        pairs[f"E{ep}"] = (trained["a"], trained["b"])
        souped = {t: soup_dir / f"r13{t}_e{ep}_soup50.pt" for t in ("a", "b")}
        soups |= {souped[t]: (init[t], trained[t]) for t in ("a", "b")}
        pairs[f"E{ep}_soup50"] = (souped["a"], souped["b"])
    if control is not None:
        pairs[CONTROL] = control
    return pairs, soups


def v9_plan(
    pairs: dict[str, tuple[Path, Path]],
) -> tuple[dict[str, Member], dict[str, Candidate]]:
    members: dict[str, Member] = {}
    cands: dict[str, Candidate] = {}
    for name, (a, b) in pairs.items():
        for path in (a, b):
            members.setdefault(str(path), Member(v7_config([path], input_size=INPUT_SIZE), True))
        cfg = v8_config([a, b], fusion_mode=FUSION, input_size=INPUT_SIZE, cascade_hi=CASCADE_HI)
        cands[name] = Candidate((str(a), str(b)), FUSION, cfg)
    return members, cands


def load_select_data(max_per_cell: int) -> dict:
    """`val` and `val_*_stress` only: selection never reads a `val_confirm*` suite."""
    return {suite: load_val_suite(suite, max_per_cell) for suite in ("val", *STRESS)}


def load_confirm_data(max_per_cell: int) -> dict:
    data = {}
    for suite in CONFIRM:
        records, cells, folder = load_confirm_suite(suite)
        data[suite] = (*cap_per_cell(records, cells, max_per_cell), folder)
    return data


def _describe(cand: Candidate) -> dict:
    return {
        "members": [{"path": p, "sha256": sha256_file(Path(p))} for p in cand.members],
        "fusion": cand.fusion,
        "input_size": cand.config.input_size,
        "inference": cand.config.model_dump(mode="json"),
    }


def _matched_gate(records, arrays_c, arrays_b, thr_b, mask_extra=None) -> dict | None:
    """Candidate TPR at the reference's own FPR@5 vs reference TPR@5, lineage-clustered."""
    labels = np.array([bool(r.label) for r in records])
    sc, sb = np.asarray(arrays_c["score"]), np.asarray(arrays_b["score"])
    target = float((sb[~labels] >= thr_b).mean())
    thr_c = matched_threshold(sc[~labels], target)
    pos = labels if mask_extra is None else labels & mask_extra
    lineages = [lineage_of(r) for r, keep in zip(records, pos, strict=True) if keep]
    stat = paired_clustered_ci(sc[pos] >= thr_c, sb[pos] >= thr_b, lineages)
    return None if stat is None else {**stat, "matched_fpr": target, "thr": thr_c}


def select_gates(data: dict, scores: dict, name: str, report: dict, converged: set[str]) -> dict:
    thr_c, thr_b = report[name]["val"]["thr_at_5"], report[REF]["val"]["thr_at_5"]
    records = data["val"][0]
    sc, sb = scores["val"][name]["score"], scores["val"][REF]["score"]
    label = np.array([bool(r.label) for r in records])
    domain = np.array([r.domain for r in records])
    pos = label & np.isin(domain, POSITIVE_VAL_DOMAINS)
    tiny = pos & np.array([0 < r.visible_pixels < TINY_PIXELS for r in records])
    lineage = np.array([lineage_of(r) for r in records])
    slices = {
        "val_recall_at_5": (pos, MARGIN_RECALL),
        "val_dust2_shirt_at_5": (pos & (domain == "dust2_shirt"), MARGIN_SLICE),
        "val_cross_arch_at_5": (pos & (domain == "cross_arch"), MARGIN_SLICE),
        "val_tiny_at_5": (tiny, MARGIN_SLICE),
    }
    gates = {
        key: non_inferior(paired_clustered_ci(sc[m] >= thr_c, sb[m] >= thr_b, lineage[m]), margin)
        for key, (m, margin) in slices.items()
    }
    worst = worst_lineage_ci(sc[pos] >= thr_c, sb[pos] >= thr_b, lineage[pos])
    gates["val_worst20_lineage_at_5"] = non_inferior(worst, MARGIN_SLICE)
    coco = ~label & (domain == "clean_coco")
    fp_c, fp_b = int((sc[coco] >= thr_c).sum()), int((sb[coco] >= thr_b).sum())
    fpr_c = fp_c / max(1, int(coco.sum()))
    gates["val_clean_coco_fpr_at_5"] = {
        "fpr": fpr_c,
        "fp": fp_c,
        "ref_fp": fp_b,
        "rule": f"fpr <= {COCO_FPR_MAX} and fp <= ref_fp + 1",
        "pass": fpr_c <= COCO_FPR_MAX and fp_c <= fp_b + 1,
    }
    for suite in ("val_webcam_stress", "val_motion_stress"):
        records_s, cells, _ = data[suite]
        lab = np.array([bool(r.label) for r in records_s])
        a, b = scores[suite][name]["score"], scores[suite][REF]["score"]
        lin = [lineage_of(r) for r, keep in zip(records_s, lab, strict=True) if keep]
        cell = [c for c, keep in zip(cells, lab, strict=True) if keep]
        for how in ("mean", "worst"):
            stat = paired_clustered_ci(a[lab] >= thr_c, b[lab] >= thr_b, lin, cell, how=how)
            gates[f"{suite}_{how}_cell_tpr"] = non_inferior(stat, MARGIN_STRESS)
        gates[f"{suite}_fpr"] = {
            "cand": float((a[~lab] >= thr_c).mean()) if (~lab).any() else None,
            "ref": float((b[~lab] >= thr_b).mean()) if (~lab).any() else None,
            "rule": "reported, not gated",
        }
    phys = data["val_physical_stress"][0]
    arrays_c, arrays_b = scores["val_physical_stress"][name], scores["val_physical_stress"][REF]
    primary = _matched_gate(phys, arrays_c, arrays_b, thr_b)
    gates["primary_physical_matched_fpr"] = superior(primary)
    keep = np.array([lineage_of(r) in converged for r in phys])
    converged_stat = _matched_gate(phys, arrays_c, arrays_b, thr_b, keep)
    gates["converged_physical_matched_fpr"] = {
        **(converged_stat or {}),
        "rule": "reported, not gated",
        "lineages": len(converged),
    }
    return gates


def select_report(data: dict, scores: dict, cands: dict[str, Candidate], converged: set) -> dict:
    report: dict[str, dict] = {}
    for name in [REF, *(n for n in cands if n != REF)]:
        is_ref = name == REF
        ref_arrays = None if is_ref else scores["val"][REF]
        ref_thr = None if is_ref else report[REF]["val"]["thr_at_5"]
        val = val_block(data["val"][0], scores["val"][name], ref_arrays, ref_thr)
        stress = {}
        for suite in STRESS:
            records, cells, _ = data[suite]
            target = None if is_ref else report[REF]["stress"][suite]["fpr_at_5"]
            arrays = scores[suite][name]
            stress[suite] = stress_block(records, cells, arrays, val["thr_at_5"], target)
        report[name] = {**_describe(cands[name]), "val": val, "stress": stress}
        gates = {} if is_ref else select_gates(data, scores, name, report, converged)
        report[name] |= {"gates": gates, "passed": None if is_ref else all_pass(gates)}
    return report


def select_v9(args) -> dict:
    """Score the pre-registered pairs on `val` + `val_*_stress`; returns the selection JSON."""
    init = {"a": args.init_a, "b": args.init_b}
    runs = {"a": args.r13a_dir, "b": args.r13b_dir}
    control = None
    if args.control_pair:
        parts = [Path(p) for p in args.control_pair.split(",") if p.strip()]
        if len(parts) != 2:
            raise SystemExit("--control-pair needs exactly p1,p2")
        control = (parts[0], parts[1])
    pairs, soups = v9_pairs(init, runs, args.output_dir / "soups", control)
    needed = {p for pair in pairs.values() for p in pair if p not in soups}
    missing = sorted(str(p) for p in needed if not p.is_file())
    if missing:
        raise SystemExit(f"missing checkpoints: {missing}")
    for out, (a, b) in soups.items():
        soup_checkpoints(a, b, out, alpha=0.5)
    members, cands = v9_plan(pairs)
    data = load_select_data(args.max_per_cell)
    if set(data) & set(CONFIRM):
        raise SystemExit("select must never read val_confirm suites")
    scores = score_v8(data, members, cands, args.output_dir / "selection_cache", args)
    found = converged_lineages(args.output_dir / CONVERGED_NAME, args.patches_dir)
    report = select_report(data, scores, cands, set(found["lineages"]))
    v8 = json.loads(args.v8_frozen.read_text())
    ref_thr, frozen_thr = report[REF]["val"]["thr_at_5"], float(v8["val"]["thr_at_5"])
    if abs(ref_thr - frozen_thr) > 1e-3:
        print(f"[select] WARNING: v8 ref thr@5 {ref_thr:.4f} != frozen {frozen_thr:.4f}")
    protocol = {
        "version": "defense_v9",
        "stage": "select",
        "reference": REF,
        "v8_frozen": {"path": str(args.v8_frozen), "sha256": sha256_file(args.v8_frozen)},
        "suites": ["val", *STRESS],
        "shape": {"input_size": INPUT_SIZE, "fusion": FUSION, "cascade_gray_zone": [None, 4.0]},
        "bootstrap": BOOTSTRAP,
        "margins": {"recall": MARGIN_RECALL, "slice": MARGIN_SLICE, "stress": MARGIN_STRESS},
        "superiority": SUPERIORITY,
        "converged": {
            "source": found["source"],
            "min_gain": found["min_gain"],
            "count": len(found["lineages"]),
        },
        "pixel_threshold": PIXEL_THRESHOLD,
        "max_per_cell": args.max_per_cell,
        "created_utc": datetime.now(UTC).isoformat(),
    }
    return {"protocol": protocol, "candidates": report}


def confirm_gates(data: dict, scores: dict, name: str, thresholds: dict) -> dict:
    (thr_c, thr1_c), (thr_b, thr1_b) = thresholds[name], thresholds[REF]
    out = {}
    for suite, (records, cells, _) in data.items():
        sc, sb = scores[suite][name]["score"], scores[suite][REF]["score"]
        label = np.array([bool(r.label) for r in records])
        lineage = [lineage_of(r) for r, keep in zip(records, label, strict=True) if keep]
        stat = paired_clustered_ci(sc[label] >= thr_c, sb[label] >= thr_b, lineage)
        gates = {"tpr_at_5": non_inferior(stat, MARGIN_CONFIRM)}
        if suite == "val_confirm_physical":
            stat = _matched_gate(records, scores[suite][name], scores[suite][REF], thr_b)
            gate = non_inferior(stat, MARGIN_CONFIRM)
            if gate["pass"] is not None:
                gate["pass"] = bool(gate["pass"] and stat["delta"] > 0)
                gate["rule"] += " and delta > 0"
            gates["matched_fpr"] = gate
        out[suite] = {
            "cand": fixed_threshold_metrics(records, cells, sc, thr_c, thr1_c),
            "ref": fixed_threshold_metrics(records, cells, sb, thr_b, thr1_b),
            "gates": gates,
        }
    return out


def confirm_v9(args) -> dict:
    """One-shot locked confirmation of `args.candidate` against `v8_init_ref`."""
    path = args.output_dir / CONFIRM_NAME
    if path.exists() and not args.force:
        raise SystemExit(f"{path} exists: confirmation is one-shot (pass --force to redo)")
    selection = json.loads((args.output_dir / SELECT_NAME).read_text())["candidates"]
    if args.candidate == REF or args.candidate not in selection:
        raise SystemExit(f"--candidate must be a non-reference name in {SELECT_NAME}")
    if not selection[args.candidate]["passed"] and not args.allow_failed_select:
        raise SystemExit(f"{args.candidate} failed selection gates; refusing to confirm it")
    locked = {n: selection[n] for n in (REF, args.candidate)}
    pairs = {}
    for name, entry in locked.items():
        for member in entry["members"]:
            if sha256_file(Path(member["path"])) != member["sha256"]:
                raise SystemExit(f"{member['path']} changed since selection")
        pairs[name] = tuple(Path(m["path"]) for m in entry["members"])
    members, cands = v9_plan(pairs)
    data = load_confirm_data(args.max_per_cell)
    scores = score_v8(data, members, cands, args.output_dir / "confirm_cache", args)
    thresholds = {n: (e["val"]["thr_at_5"], e["val"]["thr_at_1"]) for n, e in locked.items()}
    suites = confirm_gates(data, scores, args.candidate, thresholds)
    gates = {f"{s}:{k}": g for s, entry in suites.items() for k, g in entry["gates"].items()}
    payload = {
        "protocol": {
            "version": "defense_v9",
            "stage": "confirm",
            "reference": REF,
            "suites": list(CONFIRM),
            "thresholds": "unchanged per-candidate val thr@5/thr@1 from selection",
            "bootstrap": BOOTSTRAP,
            "margin": MARGIN_CONFIRM,
            "selection_sha256": sha256_file(args.output_dir / SELECT_NAME),
            "created_utc": datetime.now(UTC).isoformat(),
        },
        "candidate": args.candidate,
        "locked": locked,
        "suites": suites,
        "passed": all_pass(gates),
    }
    write_json(path, payload)
    return payload
