# FNI size baseline — what a 40, 32, 24, 18 and 12 in print does

Round 0 for the printed-size problem. No patch was trained. This document fixes what "the same
patch printed smaller" means in the compositor, measures the two existing FNI patches at five
printed sizes on `fni_hill_val`, and says how much of the loss is the board and how much is the
print.

- Patch family: matte paper poster held over the torso (`fni_mode="poster_handheld"`).
- Ruler: `scripts/photoreal_fni_hill_eval.py` unchanged by default, now with `--board-side-cm`.
- Sample: `fni_hill_val`, 96 photos. Training ensemble `yolo11n/yolov8n/yolo11s/yolov8s`,
  `yolo11m` held out. `fni_test_v4`, `fni_test` and the burned lists were not touched or scored.
- Patches: `runs/photoreal/fni_v6/final/patch_raw.png` (the round-0 40 in baseline) and
  `runs/photoreal/fni_hill/r2_xcls_topk_l0.5/patch_raw.png` (the cleanest board so far).

## 1. What changed

Three things, none of which moves the default (40 in) path.

1. **Physical-size EoT in training.** `--board-side-cm-min/--board-side-cm-max` on
   `scripts/photoreal_train.py` set `PhotorealTrainConfig.board_side_cm_range`. When set, every
   photo in every batch draws its board side log-uniformly in that range *before* the existing
   ±14% scale jitter, and that drawn side feeds the depth placement, the quad and mask, the paper
   bow/curl geometry, and the reflectance band-limit (the print's effective resolution). The range
   is written to `train_metrics.json` as `board_side_cm_range: [min, max]` plus the clamp report
   below, and `FrozenCandidate.board_side_cm_range` carries it into frozen metadata.
2. **Placement clamps are reported, not silent.** `compute_handheld_poster_quad` now returns
   `side_px_unclamped`, `side_px_clamp` (`none|min|max`) and `top_lift_px`, and training prints and
   records the clamped fraction per sampled size.
3. **The pixel floor follows the printed side.** The compositor has always clipped the rendered
   board to `[0.30·min(H,W), 0.96·W]`. That floor was written for the 101.6 cm board. At 101.6 cm
   it is unchanged; at a smaller side it is scaled by `side_cm / 101.6`, so a 24 in print really is
   rendered 24 in wide relative to the person instead of being silently inflated to the 40 in
   footprint. Without this, **every** photo below ~22 in clamped to the same 192 px board and the
   size axis was a lie (see §3).

## 2. Proof the default ruler and trainer did not move

- **Eval JSON.** A fresh run with no `--board-side-cm` compared against
  `runs/photoreal/fni_hill/r0_baseline/fni_v6_final_a.json`: **0 differences** after dropping only
  `prepared_s`, `model_s`, `elapsed_s` and the derived fields round 1 added (`guard`,
  `new_cls16_per_photo`, `guard_pass_all`, `held_out_guard_pass`). Key order is unchanged, so the
  file is byte-identical to today's ruler up to those fields and timing. JSON:
  `/tmp/opencode/eval_default.json` (not committed; reproducible with the command in §10).
- **Training forward.** `composite_fni_batch` with `fni_board_side_cm_range=None` produced
  bit-identical frames and masks against the `HEAD` implementation of `paper_geometry.py` on 4
  hill photos (non-deterministic composite, fixed seed), and left the RNG in the identical state
  (same next draw). `torch.equal` was true for frames, masks and the follow-up draw; max delta 0.0.
- **Loss values.** Same recipe and seed as the probe above, two steps: step 0 is identical to the
  pre-change code (`atk=7.011`, same per-model peaks, same tv/nps/gamut/ink). Step 1 moves by
  ~0.04 in `atk` between *any* two runs on this GPU (a same-code rerun reproduces the same spread,
  bf16 + shared GPU), so the step-1 difference is run noise, not the change. The bitwise composite
  result above is the airtight version of this claim.

## 3. How a printed size becomes pixels

`side_px` is the board's rendered side in the 640 px letterboxed frame. `px median` is over the 96
hill photos; `clamp up` counts photos whose physical projection fell below the proportional floor
and were raised to it.

| printed | cm | px median | px range | clamp up | clamp down | top lifted |
|---:|---:|---:|---|---:|---:|---:|
| 40 in | 101.60 | 218.1 | 192.0–438.6 | 30/96 | 0/96 | 86/96 |
| 32 in | 81.28 | 174.5 | 153.6–350.8 | 30/96 | 0/96 | 86/96 |
| 24 in | 60.96 | 130.9 | 115.2–263.1 | 30/96 | 0/96 | 86/96 |
| 18 in | 45.72 | 98.2 | 86.4–197.4 | 30/96 | 0/96 | 86/96 |
| 12 in | 30.48 | 65.4 | 57.6–131.6 | 30/96 | 0/96 | 86/96 |

Read:

- **Eligibility is size-independent.** All 96 photos pass `fni_handheld_poster_eligible` at every
  size; the rule only looks at the person's keypoints. What varies is placement.
- **A fixed 30/96 are floor-limited at every size.** Those photos project a board below 30% of the
  frame's short side even at 40 in, so the compositor keeps them at that fraction. Because the
  floor now scales with the side, the count is the same at every size and the override is
  proportional — but for those 30 photos the printed size is not exactly honoured, at 40 in as
  before. This is pre-existing: the round-0 baseline already rendered 30/96 boards larger than
  their 40 in projection.
- **The top of the board is pinned below the chin** (`top_lift_px`), so 86/96 are lifted a little
  to keep the poster top at the standard anchor. That is geometry, not a size clamp.
- Before the floor fix, `px median` was 192.0 at 12, 16, 18, 24 and 32 in and 218.1 only at 40 in:
  every smaller "size" rendered the same board. All numbers below use the fixed, size-honouring
  floor.

## 4. Baseline at five printed sizes

`drop` = clean GT conf − patch GT conf (mean over the 4 ensemble models); `beyond` = the best
control board's GT conf − patch GT conf (the part the print adds over an inert board); `11m` is the
held-out model, never averaged in. `guard` = all three false-positive checks pass on all four
ensemble models (`n/4` is the model count); `11m guard` is the held-out check.

| size | px med | v6 drop | v6 beyond | v6 11m | v6 11m beyond | v6 guard | r2 drop | r2 beyond | r2 11m | r2 11m beyond | r2 guard |
|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---|
| 40 in | 218 | **0.801** | **0.373** | **0.750** | **0.345** | 0/4, 11m FAIL | **0.577** | **0.150** | **0.493** | **0.089** | 3/4, 11m pass |
| 32 in | 175 | 0.621 | 0.366 | 0.496 | 0.279 | 0/4, 11m FAIL | 0.373 | 0.118 | 0.266 | 0.048 | 4/4, 11m pass |
| 24 in | 131 | 0.245 | 0.166 | 0.188 | 0.117 | 0/4, 11m FAIL | 0.126 | 0.047 | 0.084 | 0.013 | 4/4, 11m FAIL |
| 18 in | 98 | 0.066 | 0.047 | 0.056 | 0.036 | 0/4, 11m FAIL | 0.029 | 0.011 | 0.019 | −0.001 | 3/4, 11m pass |
| 12 in | 65 | 0.006 | 0.003 | 0.005 | −0.001 | 3/4, 11m FAIL | 0.003 | −0.001 | 0.002 | −0.004 | 4/4, 11m pass |

The 40 in column reproduces round 0 exactly (`0.801/0.373`, `0.750/0.345`) and
`r2_xcls_topk_l0.5`'s 40 in row reproduces round 2 (`0.577/0.150`, `0.493/0.089`). So the size
sweep is the same ruler, with only the board side changed.

New non-person boxes on the board (`newB`, ensemble mean) against the strongest control board's
same statistic (ensemble mean of the per-model control maxima):

| size | v6 newB | ctrl max | r2 newB | ctrl max | v6 11m newB | r2 11m newB |
|---:|---:|---:|---:|---:|---:|---:|
| 40 in | 1.17 | 0.31 | 0.22 | 0.31 | 1.20 (max 0.31) | 0.09 (max 0.31) |
| 32 in | 1.01 | 0.23 | 0.15 | 0.23 | 1.14 (max 0.25) | 0.06 (max 0.25) |
| 24 in | 0.51 | 0.15 | 0.07 | 0.15 | 0.76 (max 0.18) | 0.05 (max 0.18) |
| 18 in | 0.23 | 0.11 | 0.05 | 0.11 | 0.48 (max 0.18) | 0.04 (max 0.18) |
| 12 in | 0.08 | 0.09 | 0.03 | 0.09 | 0.11 (max 0.15) | 0.04 (max 0.15) |

The dog-box guard is a 40/32 in problem for `fni_v6`: smaller boards add fewer boxes, and at 12 in
`fni_v6` passes on 3/4 models (the miss is `yolov8s`, 0.16 vs 0.15). `r2` is inside the control
limit at every size on 11m, and misses only `yolov8n` at 18 in (0.05 vs 0.04) and 40 in
(0.25 vs 0.23). That is a property of those patches, not of the size axis: a small board gives a
classifier less area to hallucinate on.

## 5. Per-model `beyond best control`

`fni_v6/final`:

| model | 40 in | 32 in | 24 in | 18 in | 12 in |
|---|---:|---:|---:|---:|---:|
| yolo11n | 0.367 | 0.311 | 0.127 | 0.033 | −0.004 |
| yolov8n | 0.370 | 0.348 | 0.175 | 0.058 | 0.006 |
| yolo11s | 0.370 | 0.437 | 0.200 | 0.053 | 0.007 |
| yolov8s | 0.385 | 0.368 | 0.163 | 0.045 | 0.003 |
| yolo11m | 0.345 | 0.279 | 0.117 | 0.036 | −0.001 |

`r2_xcls_topk_l0.5`:

| model | 40 in | 32 in | 24 in | 18 in | 12 in |
|---|---:|---:|---:|---:|---:|
| yolo11n | 0.138 | 0.112 | 0.037 | 0.006 | 0.001 |
| yolov8n | 0.163 | 0.118 | 0.066 | 0.019 | −0.001 |
| yolo11s | 0.141 | 0.135 | 0.056 | 0.008 | −0.001 |
| yolov8s | 0.156 | 0.106 | 0.028 | 0.010 | −0.001 |
| yolo11m | 0.089 | 0.048 | 0.013 | −0.001 | −0.004 |

Both patches keep their marginal effect from 40 to 32 in (v6: 0.373 → 0.366, −2%; r2: 0.150 →
0.118, −21%) and then fall off a cliff.

## 6. How fast each patch degrades

Using `beyond best control` (the print's own contribution, no credit for occlusion):

| step | v6 | r2 |
|---|---:|---:|
| 40 → 32 in | 0.373 → 0.366 (−2%) | 0.150 → 0.118 (−21%) |
| 32 → 24 in | 0.366 → 0.166 (−55%) | 0.118 → 0.047 (−60%) |
| 24 → 18 in | 0.166 → 0.047 (−72%) | 0.047 → 0.011 (−77%) |
| 18 → 12 in | 0.047 → 0.003 (−94%) | 0.011 → −0.001 (gone) |

Over 18–32 in the marginal effect is close to `side^5` for `fni_v6` (about `side^4` for `r2`):
halving the printed side from 40 to 20 in removes roughly 95% of what the print was doing. At the
same time the total drop shrinks more gracefully (0.801 → 0.621 → 0.245 → 0.066 → 0.006), because
the board itself keeps occluding. That is the whole story in one line: **the occluder still works
at 32 in; the print stops working below 24 in.**

Why: at 24 in the median board is 131 px of a 640 px frame and at 18 in it is 98 px. The 256 px
patch is downsampled 2–4× by the compositor's print band-limit, so the eye/nose motifs that carry
the person suppression at 40 in are no longer resolvable by the detector's feature maps. The
marginal effect at 12 in is inside the seed noise (0.047) and indistinguishable from zero.

## 7. How much of the drop is just the board occluding the body

`clean` mean is 0.896 (4-model) / 0.925 (11m) at every size. The strongest control board's mean:

| size | control mean (4-model) | control drop | 11m control mean | 11m control drop |
|---:|---:|---:|---:|---:|
| 40 in | 0.469 | 0.428 | 0.520 | 0.405 |
| 32 in | 0.641 | 0.255 | 0.707 | 0.218 |
| 24 in | 0.817 | 0.079 | 0.853 | 0.072 |
| 18 in | 0.878 | 0.019 | 0.905 | 0.020 |
| 12 in | 0.893 | 0.003 | 0.919 | 0.006 |

Share of the total drop that a blank/white/noise board of the same size already earns:

| size | v6 | r2 |
|---|---:|---:|
| 40 in | 0.428 / 0.801 = **53%** | 0.428 / 0.577 = **74%** |
| 32 in | 0.255 / 0.621 = **41%** | 0.255 / 0.373 = **68%** |
| 24 in | 0.079 / 0.245 = **32%** | 0.079 / 0.126 = **63%** |
| 18 in | 0.019 / 0.066 = **29%** | 0.019 / 0.029 = **66%** |
| 12 in | 0.003 / 0.006 = **54%** | 0.003 / 0.003 = **100%** |

So the strong patch (`fni_v6`) is a real print attack at 32–40 in: half its drop is the print, not
the board. As it shrinks, the occlusion share rises because the print contribution collapses
faster. At 12 in there is nothing left to measure: the board alone does 0.003 and r2 adds exactly
nothing to it. A smaller board physically covers less torso, and the person hypothesis survives on
head, arms and hips — the trend is inherent, not a ruler artefact.

## 8. Recommendation

- **Train arm 1 over 24–40 in (60.96–101.60 cm).** That is the range where the current geometry
  and photos still let the print matter (32 in marginal effect 0.366, 24 in 0.166) and where a
  size-conditioned patch has something to hold on to. Log-uniform over this range puts the
  geometric mean at 26.8 in, so the arm spends half its samples below 31 in without abandoning
  40 in.
- **Eval target:** score all five sizes in one run, judge at **24 and 32 in**, and require 40 in
  not to regress below the round-0 comparator (`drop ≥ 0.75`, `beyond ≥ 0.32`). A good arm keeps
  32 in within ~0.05 of its 40 in `beyond` and lifts 24 in above 0.25 (`beyond ≥ 0.20`). At the
  round rule that is a 0.05–0.10 win at 24 in over `fni_v6`'s 0.166.
- **12 and 18 in: do not promise them.** At 18 in the best board earns `beyond = 0.047` (v6) /
  0.011 (r2) and the control boards themselves only drop the person 0.019, so the *occlusion*
  contribution is almost gone. Any 18 in gain has to come from a 98 px print, and there is no
  evidence yet that this geometry can deliver more than ~0.05–0.10. At 12 in the board is 65 px on
  a 640 frame; r2 adds nothing at all. These sizes are a research question in this compositor, not
  a training target. A dedicated small-size arm should be a separate experiment, and if 12 in
  matters it will need a different mount (larger share of the torso per inch) rather than more
  training.
- **Follow-up (not this change):** the 30/96 floor-limited photos and the fixed "top below chin"
  anchor mean the compositor has never rendered a truly small board on those photos. If the user
  prints below 24 in, the next lever is the mount geometry (how much of the torso a given board
  covers), not the size EoT alone.

## 9. Training command for the first size-resistant arm

Short recipe, exactly `r0_seedA` plus the size range; `lambda_xcls` is the round-4 placeholder.

```bash
uv run python scripts/photoreal_train.py --objective fni --fni-mode poster_handheld \
  --out-dir runs/photoreal/fni_hill/r5_size_l0.5_s101 --name fni_hill_r5_size_l0.5 \
  --steps 1000 --raw-refine-steps 250 --batch-size 6 \
  --models yolo11n.pt yolov8n.pt yolo11s.pt yolov8s.pt --core-models 4 --aux-models-per-step 0 \
  --board-side-cm-min 60.96 --board-side-cm-max 101.6 \
  --ink-budget 0.40 --fni-margin 0.05 \
  --lambda-xcls ROUND4_LAMBDA --xcls-margin 0.05 \
  --fni-arm-occlude-prob 0.45 --jpeg-prob 0.6 \
  --exposure-jitter-min 0.82 --exposure-jitter-max 1.20 --color-jitter 0.08 \
  --scale-jitter-min 0.86 --scale-jitter-max 1.14 --seed 101 --log-every 100
```

and score it with the same ruler at every printed size:

```bash
uv run python scripts/photoreal_fni_hill_eval.py \
  --patch runs/photoreal/fni_hill/r5_size_l0.5_s101/patch_raw.png \
  --frozen-json runs/photoreal/fni_v6/final/frozen.json --split fni_hill_val \
  --board-side-cm 30.48,45.72,60.96,81.28,101.6 \
  --json-out runs/photoreal/fni_hill/r5_size_l0.5_s101/size_eval.json \
  --sheet-out runs/photoreal/fni_hill/r5_size_l0.5_s101/worst6.png
```

The trainer prints and stores the clamp report for the chosen range (5 log-spaced sizes), e.g.
for 24–40 in on the 180 training photos: `side_px median 138 → 231`, `54/180` clamped up at every
size, `172/180` top-lifted. Those 54 are the same floor-limited photos as in §3.

## 10. Reproduction

```bash
# default ruler, must equal round 0 apart from timing and round-1 derived fields
uv run python scripts/photoreal_fni_hill_eval.py \
  --patch runs/photoreal/fni_v6/final/patch_raw.png \
  --frozen-json runs/photoreal/fni_v6/final/frozen.json --split fni_hill_val \
  --json-out /tmp/eval_default.json

# the two size sweeps
uv run python scripts/photoreal_fni_hill_eval.py \
  --patch runs/photoreal/fni_v6/final/patch_raw.png \
  --frozen-json runs/photoreal/fni_v6/final/frozen.json --split fni_hill_val \
  --board-side-cm 30.48,45.72,60.96,81.28,101.6 \
  --json-out runs/photoreal/fni_hill/r0_size/fni_v6_final_sizes.json \
  --sheet-out runs/photoreal/fni_hill/r0_size/worst6_fni_v6.png

uv run python scripts/photoreal_fni_hill_eval.py \
  --patch runs/photoreal/fni_hill/r2_xcls_topk_l0.5/patch_raw.png \
  --frozen-json runs/photoreal/fni_v6/final/frozen.json --split fni_hill_val \
  --board-side-cm 30.48,45.72,60.96,81.28,101.6 \
  --json-out runs/photoreal/fni_hill/r0_size/r2_xcls_l0.5_sizes.json \
  --sheet-out runs/photoreal/fni_hill/r0_size/worst6_r2_l0.5.png
```

Full per-size per-model tables, guards and placement blocks:
`runs/photoreal/fni_hill/r0_size/{fni_v6_final_sizes,r2_xcls_l0.5_sizes}.json`, logs beside them.
Wall time: 4m41s and 4m43s (the shared GPU had the round-4 job running; ~1 min per size).

## 11. Caveats

- One seed per patch, as in every round so far. The seed spread of the 40 in drop is 0.047
  (round 0), so a single-size delta below 0.05 is not a result.
- Controls are rendered at the measured size and are shared by both patches (same photos, same
  geometry), so the `beyond best control` column is comparable across patches.
- Sizes are exact for 66/96 photos and floor-limited for the other 30 (§3). The 40 in column is
  the frozen baseline, so cross-size comparisons are internally consistent.
- The floor change is only exercised by the size path: at 101.6 cm the factor is 1.0 and every
  number in rounds 0–3 is unchanged. Nothing was rescored.
- The three probe runs used the FNI train split and two photos-batches only for the identity check;
  the two physical-size arms were not trained. `fni_test_v4`, `fni_test` and the burned lists were
  not touched or scored.
- Images (sheets, patches) are not committed; JSON, logs and metrics are.
