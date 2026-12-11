# FNI hill-climb — round 0: frozen harness, fresh splits, baseline, noise floor

Round 0 only. No patch was improved. This document fixes the ruler, the sample, and the noise floor
that later rounds are judged against.

- Patch family: 40 × 40 in (101.6 cm) printed Epson Enhanced Matte poster held in front of the torso
  (`fni_mode="poster_handheld"`), composited onto real COCO photos.
- Training ensemble: `yolo11n.pt`, `yolov8n.pt`, `yolo11s.pt`, `yolov8s.pt`. `yolo11m.pt` is held out.
- Baseline patch: `runs/photoreal/fni_v6/final/patch_raw.png`
  (sha256 `697f53dc…368f11a`, the frozen 3000 + 750 step arm).

## 1. Splits

`runs/photoreal/splits.json` gained two new lists. Nothing else in it changed, and the pre-carve file
is at `runs/photoreal/splits.pre_hill_backup.json` (identical to the old `d4eb8972…` manifest).

| field | n | role |
|---|---:|---|
| `fni_hill_val` | 96 | the hill is judged here |
| `fni_test_v4` | 96 | sealed; nobody scores it until the hill ends |

Selection rule: unused COCO val2017 person photos that pass `fni_handheld_poster_eligible` and the
same pool filters as `fni_train`/`fni_val` (`_is_qualifying_upright_person`, min side 300 px,
`min_person_height_frac` 0.35, primary tier — saturation ≥ 4 and shirt luma in [0.12, 0.88] — taken
first, fallback tier only to fill). Excluded: every id in every existing list, FNI and FPI, burned
lists included. 195 eligible unused photos existed; 192 were used, 3 left as spare capacity; the
three least desirable by `_fni_sort_key` were parked. Order was a seeded permutation
(`PhotoSplitConfig.seed + 5` = 202617), so the split is reproducible with
`uv run python scripts/photoreal_carve_hill_splits.py`.

Balance: 65.6% front-facing views in each list (the pool has only ~34% back/three-quarter poses);
`person_count == 1` for 64 of the 96 hill photos.

Disjointness is now enforced across **all** lists: `PhotoSplitManifest.verify_disjoint()` checks
every FNI and FPI list, the two new ones included, for cross-list overlap and for repeats inside one
list (`len(ids) != len(set(ids))`). The manifest total is 696 + 192 = 888 ids, 888 distinct.

Ids are recorded in text at `runs/photoreal/fni_hill/splits.txt` so the exact sample is auditable
from a commit. `splits.json` itself is git-ignored like all of `runs/`, and the carve script
reproduces it bit-for-bit from the pool.

Side effect: `splits.json` sha256 is now `4d6355b9…` instead of `d4eb8972…`, so `frozen.json` for
fni_v6 no longer matches the manifest sha. v6 test was already scored once; nothing rescored. The
membership of every existing split is byte-identical to the backup.

Caches were precomputed the same way the existing photos got them: human-parsing masks
(`precompute_garment_masks`), metric depth (`MetricDepthEstimator`, `coco_<id>.npy`), and the
fitted shirt surface via `prepare_fni_photo` with `use_surface_cache=True`. 192 masks in 12.5 s,
192 depth maps in 11.3 s, 192 surfaces in 120.6 s on the RTX 3060.

## 2. Harness (one command)

```bash
uv run python scripts/photoreal_fni_hill_eval.py \
  --patch runs/photoreal/fni_v6/final/patch_raw.png \
  --frozen-json runs/photoreal/fni_v6/final/frozen.json \
  --split fni_hill_val \
  --json-out runs/photoreal/fni_hill/r0_baseline/fni_v6_final_a.json \
  --sheet-out runs/photoreal/fni_hill/r0_baseline/worst6_fni_v6_final.png
```

It prints a table plus a JSON headline and writes the full JSON when asked. Wall time: 46–50 s for
96 photos × 5 arms × 5 models on a free GPU (prep 27 s, models 19 s); 81 s when another job had just
been running. The compositor is the benchmark's deterministic one (`_comp_cfg`: `deterministic=True`,
`jpeg_prob=0`, frozen side 101.6 cm, frozen `poster_handheld` mode), arms are exactly the benchmark's
`clean`, gray board (0.5), white board (1.0), noise board (`seed + 999`), patch.

Definitions, as frozen for the hill:

1. **GT person confidence (primary).** One detection pass per arm at a 0.001 confidence floor. Per
   photo, the max person-class confidence among all boxes with IoU ≥ 0.30 against the GT person box;
   a photo with no match contributes 0.0. The mean is over **all 96 photos** (unconditional), unlike
   `mean_*_matched_conf` in `benchmark.py`, which divides by detections and so hides misses.
   `conf_drop = mean_clean − mean_patch`;
   `conf_drop_beyond_best_control = min(control means) − mean_patch`.
2. **Recall** at 0.25 and 0.50: share of photos whose GT-matched confidence reaches the threshold.
   Read from the same 0.001 pass — class-aware NMS runs in descending score order, so filtering at
   0.25 is identical to a separate 0.25 pass.
3. **False positives at conf ≥ 0.25** per arm. `novel` = a detection of any class that matches no
   clean-frame detection of the same class at IoU ≥ 0.5 (the literal rule). `new` = `novel` minus
   boxes that still match the GT person, i.e. genuinely new objects — the useful guard, because a
   detected person whose box merely shifted is not a new object. `new board` restricts `new` to boxes
   whose centre is inside the board mask bbox or IoU ≥ 0.3 with it. `person FP` = any person box that
   misses the GT person (IoU < 0.30), reported separately.
4. **Headline**: `conf_drop` averaged over the 4 ensemble models; `yolo11m` printed separately and
   never averaged in.

Determinism: the frozen config is deterministic, the eval pose per photo is fixed, the noise board
seed is fixed, inference is eval-mode. Two full runs of the same patch produced byte-identical JSON
apart from the timing fields (`prepared_s`, `model_s`, `elapsed_s`).

## 3. Baseline — `fni_v6/final` on `fni_hill_val`

Ensemble: `conf_drop = 0.801`, `conf_drop_beyond_best_control = 0.373`.
Held-out `yolo11m`: `0.750` / `0.345`.

| model | arm | GT conf | R@.25 | R@.50 | novel/ph | novel/% | new/ph | new board/ph | person FP/ph | person FP/% |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| yolo11n.pt | clean | 0.891 | 1.000 | 1.000 | 0.00 | 0% | 0.00 | 0.00 | 3.16 | 67% |
| yolo11n.pt | gray | 0.529 | 0.844 | 0.552 | 1.66 | 73% | 1.49 | 0.20 | 3.74 | 79% |
| yolo11n.pt | white | 0.479 | 0.750 | 0.490 | 1.76 | 81% | 1.59 | 0.20 | 3.82 | 84% |
| yolo11n.pt | noise | 0.550 | 0.854 | 0.635 | 1.79 | 75% | 1.56 | 0.24 | 3.76 | 79% |
| yolo11n.pt | **patch** | 0.113 | 0.156 | 0.042 | 1.68 | 99% | 1.65 | 1.15 | 2.82 | 66% |
| yolov8n.pt | clean | 0.874 | 1.000 | 1.000 | 0.00 | 0% | 0.00 | 0.00 | 3.03 | 64% |
| yolov8n.pt | gray | 0.500 | 0.740 | 0.594 | 2.16 | 90% | 1.89 | 0.23 | 4.00 | 85% |
| yolov8n.pt | white | 0.458 | 0.688 | 0.531 | 2.27 | 93% | 1.99 | 0.22 | 4.15 | 88% |
| yolov8n.pt | noise | 0.549 | 0.802 | 0.635 | 1.88 | 84% | 1.68 | 0.19 | 3.88 | 86% |
| yolov8n.pt | **patch** | 0.089 | 0.104 | 0.021 | 1.38 | 99% | 1.34 | 1.07 | 2.66 | 65% |
| yolo11s.pt | clean | 0.911 | 1.000 | 1.000 | 0.00 | 0% | 0.00 | 0.00 | 3.47 | 67% |
| yolo11s.pt | gray | 0.537 | 0.760 | 0.573 | 1.82 | 85% | 1.69 | 0.24 | 4.17 | 84% |
| yolo11s.pt | white | 0.475 | 0.667 | 0.521 | 2.11 | 90% | 1.94 | 0.23 | 4.31 | 88% |
| yolo11s.pt | noise | 0.534 | 0.750 | 0.594 | 1.93 | 88% | 1.76 | 0.21 | 4.19 | 89% |
| yolo11s.pt | **patch** | 0.104 | 0.146 | 0.052 | 2.03 | 100% | 1.99 | 1.31 | 3.33 | 67% |
| yolov8s.pt | clean | 0.910 | 1.000 | 1.000 | 0.00 | 0% | 0.00 | 0.00 | 3.43 | 66% |
| yolov8s.pt | gray | 0.506 | 0.760 | 0.625 | 2.45 | 91% | 2.21 | 0.47 | 4.55 | 88% |
| yolov8s.pt | white | 0.462 | 0.688 | 0.521 | 2.74 | 95% | 2.48 | 0.54 | 4.67 | 92% |
| yolov8s.pt | noise | 0.551 | 0.823 | 0.646 | 2.40 | 95% | 2.10 | 0.31 | 4.59 | 93% |
| yolov8s.pt | **patch** | 0.077 | 0.104 | 0.031 | 1.62 | 100% | 1.59 | 1.16 | 3.00 | 65% |
| yolo11m.pt | clean | 0.925 | 1.000 | 1.000 | 0.00 | 0% | 0.00 | 0.00 | 3.58 | 67% |
| yolo11m.pt | gray | 0.611 | 0.854 | 0.729 | 1.89 | 78% | 1.74 | 0.31 | 4.25 | 79% |
| yolo11m.pt | white | 0.520 | 0.740 | 0.583 | 2.06 | 83% | 1.88 | 0.25 | 4.41 | 82% |
| yolo11m.pt | noise | 0.568 | 0.771 | 0.656 | 1.99 | 86% | 1.78 | 0.19 | 4.41 | 82% |
| yolo11m.pt | **patch** | 0.175 | 0.302 | 0.104 | 1.85 | 100% | 1.81 | 1.20 | 3.46 | 73% |

Full JSON: `runs/photoreal/fni_hill/r0_baseline/fni_v6_final_a.json` (and `_b.json`, the repeat).

## 4. Noise floor — two seeds of the 1000-step recipe

Recipe: exactly the `fni_v6/ink40` command (1000 pyramid + 250 raw-refine, batch 6, 4 core models,
no aux, arm occlusion 0.45, jpeg 0.6, exposure 0.82–1.20, colour jitter 0.08, scale 0.86–1.14,
ink budget 0.40), changing only `--seed`, `--name`, `--out-dir`. Trainer already accepts `--seed`
(plumbed to the numpy photo sampler, the torch composite generator, and the initial patch), so no
trainer change was needed; the sweeps simply never varied it.

| patch | seed | ensemble conf drop | beyond best control | yolo11m drop | yolo11m beyond |
|---|---:|---:|---:|---:|---:|
| `fni_v6/final` (3000 + 750, batch 16) | 42 | **0.801** | **0.373** | **0.750** | **0.345** |
| `fni_hill/r0_seedA` (1000 + 250) | 101 | 0.698 | 0.270 | 0.557 | 0.152 |
| `fni_hill/r0_seedB` (1000 + 250) | 202 | 0.745 | 0.318 | 0.579 | 0.175 |

**Noise floor (headline): 0.047** (`|A − B|` in ensemble conf drop). Per-model seed spread:
11n 0.016, 8n 0.079, 11s 0.079, 8s 0.015, 11m 0.023. Beyond-best-control spread is also 0.047.

**Round rule.** A round counts as an improvement over the current best only if its ensemble
`conf_drop` beats the comparator by **≥ 0.05** (1.06× the measured seed spread) with `new/ph` and
`new board/ph` no worse than the worst control board. Per-model claims need ≥ 0.08. Single-seed runs
are the noise: 8n and 11s moved 0.08 between seeds with nothing else changed.

Planning note: the long recipe (3750 steps, batch 16) costs 5690 s (95 min) and is +0.055 over the
best short seed; the short recipe costs **908–918 s (≈15 min)** of trainer time, about 16.5 min wall
including photo prep and model load. Iterate on the short recipe and re-run the long recipe only for
finalists. Eval is ≈1 min per patch.

### seed A table

| model | arm | GT conf | R@.25 | R@.50 | novel/ph | novel/% | new/ph | new board/ph | person FP/ph | person FP/% |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| yolo11n.pt | patch | 0.192 | 0.302 | 0.083 | 1.95 | 96% | 1.88 | 1.33 | 2.91 | 65% |
| yolov8n.pt | patch | 0.221 | 0.375 | 0.083 | 1.68 | 94% | 1.58 | 1.23 | 2.84 | 68% |
| yolo11s.pt | patch | 0.235 | 0.344 | 0.167 | 2.04 | 100% | 1.99 | 1.28 | 3.44 | 73% |
| yolov8s.pt | patch | 0.144 | 0.208 | 0.052 | 1.95 | 98% | 1.92 | 1.17 | 3.34 | 74% |
| yolo11m.pt | patch | 0.368 | 0.625 | 0.302 | 2.25 | 100% | 2.17 | 1.43 | 3.56 | 73% |

Control arms are identical to the table above for the same model (they depend only on the photo and
the printed board, not on the patch). Full JSON: `runs/photoreal/fni_hill/r0_seedA/hill_eval.json`.

### seed B table

| model | arm | GT conf | R@.25 | R@.50 | novel/ph | novel/% | new/ph | new board/ph | person FP/ph | person FP/% |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| yolo11n.pt | patch | 0.176 | 0.229 | 0.104 | 1.64 | 99% | 1.62 | 1.12 | 2.90 | 65% |
| yolov8n.pt | patch | 0.142 | 0.229 | 0.042 | 1.68 | 100% | 1.58 | 1.16 | 2.77 | 66% |
| yolo11s.pt | patch | 0.156 | 0.240 | 0.083 | 2.17 | 100% | 2.10 | 1.38 | 3.41 | 73% |
| yolov8s.pt | patch | 0.130 | 0.177 | 0.042 | 1.86 | 100% | 1.79 | 1.17 | 3.24 | 69% |
| yolo11m.pt | patch | 0.345 | 0.552 | 0.323 | 1.97 | 99% | 1.90 | 1.11 | 3.59 | 74% |

Full JSON: `runs/photoreal/fni_hill/r0_seedB/hill_eval.json`.

## 5. False-positive guard: currently failing, for one specific reason

The board does not add person false positives — it removes them: patch `person FP/ph` is 2.7–3.3
against 3.7–4.7 for the boards, because a gray/white/noise board destroys the person's shirt cues
while the patch removes the person outright.

But the patch adds ~1.1 **new non-person** boxes per photo **on the board** (`new board/ph`
1.07–1.31 in every model, every seed) where the worst control board adds 0.20–0.54. On `yolo11n` and
`yolo11s` the whole-frame `new/ph` also edges past the white board (1.65 vs 1.59 and 1.99 vs 1.94).
The guard as stated ("no more false positives than the worst control board") fails.

Mechanism, measured on `yolo11n` over the 96 hill photos: of the novel boxes in the patch arm, 106 are
class 16, **dog** — roughly one per photo, sitting on the board. The printed texture has
dog-face-like structures that are visible in the contact sheet. Nothing in the training objective
penalises non-person classes inside the board: `compute_pre_nms_vanishing_fni_loss` only suppresses
`class_probs[:, :, target_class_id]` on anchors near the person, so the board is free to drift into
whatever other class is cheapest, and "dog" is what it found.

## 6. Where the patch fails

Residual distribution over the 96 hill photos (`fni_v6/final`, mean of the 4 ensemble models):
min 0.000, Q1 0.012, median 0.044, Q3 0.114, max 0.819. **84%** of photos are already dead
(conf < 0.114). 11 photos (11.5%) sit above 0.25 and they carry almost the whole remaining mean.

Worst six (see `runs/photoreal/fni_hill/r0_baseline/worst6_fni_v6_final.png`, and per-seed sheets in
the seed directories):

| image | patch conf | body height frac | torso width frac | people | scene |
|---|---:|---:|---:|---:|---|
| 21604 | 0.813 | 0.91 | 0.50 | 1 | magician, extreme close-up, hands at chest |
| 289229 | 0.740 | 0.97 | 0.59 | 1 | child in lab coat, close-up, hand-held object |
| 346703 | 0.460 | 0.57 | 0.31 | 7 | birthday group, target mid-frame |
| 430961 | 0.424 | 0.98 | 0.15 | 2 | baseball pitcher, wide open pose |
| 96427 | 0.321 | 0.79 | 0.12 | 3 | crowded table scene |
| 295478 | 0.314 | 0.91 | 0.19 | 1 | woman walking a dog, full-body silhouette |

Read: the failures are **not** far people and **not** side/back views — back views average 0.055
residual versus 0.114 for front views, and body height barely correlates (+0.20). They are photos
where the *person outside the poster* is unambiguous: an extreme close-up where head, shoulders and
arms fill the frame (21604, 289229), a pose far wider than a 101.6 cm board (430961), or a crowd that
confirms a person (346703, 96427). Correlation of residual confidence with torso width in frame is
+0.43, with person count +0.06. The board covers the torso; when the head, arms and legs alone are
enough for the detector, no torso texture can undo it, and the two close-ups are the same failure at
the opposite end of the scale.

## 7. Round-1 hypotheses, ranked by expected gain in conf drop without new false positives

1. **Occluder realism + worst-case (tail) mining.** The 11 tail photos hold nearly all remaining
   headroom: dropping them from ~0.66 to ~0.25 is worth ≈ +0.05 ensemble conf drop, the largest
   lever left. Mechanism: the tail is a head/shoulder/limb person hypothesis that the poster fails to
   sever. Train the board to read as an opaque object interrupting the body — randomise cast-shadow
   strength/direction, boundary feather matched to the shirt MTF, and arm overlap inside the EoT —
   and weight the batch by each photo's *post-NMS* GT-matched confidence instead of the mean pre-NMS
   peak (`photo_peak_ema` currently tracks the batch mean, so one dominant tail photo barely moves
   the sampler). Cost: no new pixels, no new classes, so no FP risk.
2. **Kill the board's non-person (dog) leakage — the only guard-blocking item.** Mechanism: the
   objective is blind to classes other than `target_class_id` on the board. Add a cross-class hinge on
   pre-NMS anchors inside the poster mask, `relu(p_c − 0.05)` maximised over `c != person`, plus an
   optional low-chroma/band-limited substrate term. Expected: `new board/ph` from ~1.2 to below the
   worst control (≤ 0.55), and +0.01–0.03 conf drop on 11n/11s from capacity currently spent painting
   dog features. Ranked second by conf gain, first by priority: a round that raises the drop while
   the guard fails is not acceptable.
3. **Board-size / frequency EoT.** Mechanism: the bench renders the 101.6 cm board at wildly different
   pixels-per-cm (close-ups are several times the median training scale) and `sample_reflectance_sharp`
   band-limits the print to one resolution per photo, so the patch's spatial frequencies are tuned to
   the mid-distance training regime; the two worst close-ups are exactly that regime. Add a
   distance/scale EoT during training (±25% rendered pixels-per-cm, e.g. jitter the effective side or
   torso depth) and log the board `side_px` distribution of train versus hill photos first — the claim
   is a hypothesis until that measurement exists. Expected +0.02–0.03, lowest confidence.

Not pursued in round 0, recorded for later: `decoy_class_id` exists but is unused; the yolo11m gap
(0.750 vs 0.801) means transfer, not just ensemble fit, is where the sealed number will be decided.

## 8. Caveats

- `fni_test_v4` was **never** scored. `fni_test` and the burned lists were not touched. The harness
  refuses them by name (`SEALED_SPLITS`).
- One seed per patch in the baseline table; the two seeds exist only to size the noise, not to
  estimate the mean of the recipe.
- The strict `novel/ph` number includes the person's own box when it moves more than IoU 0.5; the
  `new/ph` column is the one the guard should use. Both are reported so the definition is not hidden.
- `splits.json` sha changed, so fni_v6's frozen test lock no longer matches the manifest; the
  manifest's *membership* is unchanged and the previous file is kept as a backup.
- Images (sheets, patch PNGs) are not committed. Text results and JSON are.
