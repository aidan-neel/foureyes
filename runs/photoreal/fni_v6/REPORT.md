# FNI v6 — 40 in (101.6 cm) handheld matte-paper poster

Printed adversarial patch that makes YOLO miss a real person (FNI). A person holds the board in
front of their torso (`poster_handheld`). Poster is Epson Enhanced Matte paper, 101.6 cm square
(40 × 40 in). Trained and selected on `val` only; `test` was scored once after freezing.

## Chosen candidate

| Field | Value |
|---|---|
| Patch | `runs/photoreal/fni_v6/final/patch_raw.png` |
| Patch sha256 | `697f53dc5d173e2db715f6af5f74d7528528eebd4c64ab9cd5719a89c368f11a` |
| Frozen lock | `runs/photoreal/fni_v6/final/frozen.json` (`test_scored: true`) |
| Objective / compositor | `fni` / `poster_handheld` |
| Media / physical side | `paper` / `101.6 cm` × `101.6 cm` |
| Ink budget | `0.40` CMYK (actual coverage `0.3999` CMYK, `0.3565` luma) |
| Recipe | 3000 pyramid + 750 raw-refine steps, batch 16, bf16, seed 42, 4-model ensemble |
| Train time / peak VRAM | `5690.4 s` / `6326.6 MB` (RTX 3060 12 GB) |
| Val attack margin (4-model mean) | `0.7604` |
| Test attack margin (4-model mean) | `0.4792` |
| Deliverables | `contact_sheet_fni_val.png`, `crops/closeup_00…07_*_100pct.png`, `patch_print_ready.png`, `patch_epson_softproof.png`, `patch_print_sheet_letter_6x6.pdf` |

Training ensemble: `yolo11n.pt`, `yolov8n.pt`, `yolo11s.pt`, `yolov8s.pt`. `yolo11m.pt` was
never trained on and is the unseen-transfer column in every table.

## Pre-registered selection rules (written into `frozen.json` before test)

Ink-budget rule, verbatim:

> attack margin = (best control's val recall@0.25) − (patch val recall@0.25), averaged over
> yolo11n, yolov8n, yolo11s, yolov8s. Pick the smallest ink budget whose margin is ≥ 80% of the
> unconstrained arm's margin; if none qualifies, pick unconstrained.

Long-run rule, recorded in `runs/photoreal/fni_v6/long_ink40/frozen.json` before the long arm was
compared to the short arm:

> keep the 3×-step arm (3000 pyramid + 750 raw-refine steps at batch 16) only if its val attack
> margin (same definition) is ≥ the short 1000/250-step batch-6 arm's margin; otherwise freeze the
> short arm.

"Best control" is the control with the lowest val recall@0.25 among gray, white, and noise,
which is the same quantity the benchmark reports as `recall_drop_beyond_best_control`.

### Margin arithmetic

Val control recall@0.25 (identical in every arm) and the per-model best control:

| Model | gray | white | noise | best (min) |
|---|---:|---:|---:|---:|
| `yolo11n.pt` | 0.9583 | 0.9167 | 0.9583 | 0.9167 |
| `yolov8n.pt` | 0.9583 | 0.9583 | 0.9583 | 0.9583 |
| `yolo11s.pt` | 0.9583 | 0.9583 | 0.9583 | 0.9583 |
| `yolov8s.pt` | 0.9167 | 0.8750 | 0.9167 | 0.8750 |

Mean best control = `0.9271`. Unconstrained margin = `0.9271 − 0.4375 = 0.4896`; 80% of it is
`0.3917`. The smallest budget clearing `0.3917` is 0.40 (`0.7188`), so the rule picks 0.40.

| Arm | Ink CMYK | Ink luma | Patch R@0.25 (11n / 8n / 11s / 8s) | Margin | Share of unconstrained |
|---|---:|---:|---|---:|---:|
| ink 0.15 | 0.2000 | 0.1818 | 0.750 / 0.833 / 0.917 / 0.833 | 0.0938 | 19.1% |
| ink 0.25 | 0.2607 | 0.2365 | 0.750 / 0.667 / 0.833 / 0.708 | 0.1875 | 38.3% |
| **ink 0.40** | **0.4002** | **0.3585** | **0.250 / 0.083 / 0.375 / 0.125** | **0.7188** | **146.8%** |
| unconstrained | 0.5288 | 0.4702 | 0.458 / 0.458 / 0.542 / 0.292 | 0.4896 | 100.0% |

The sweep is not monotonic: the unconstrained arm is weaker than 0.40 on val. That is the
measured result with one seed per arm, not a typo; the pre-registered rule still selects 0.40
because the threshold is defined against the unconstrained arm.

### Long run vs short arm (val)

| Arm | Steps (pyramid + refine) | Batch | Patch R@0.25 (11n / 8n / 11s / 8s) | Margin |
|---|---|---|---:|---:|
| short ink 0.40 | 1000 + 250 | 6 | 0.250 / 0.083 / 0.375 / 0.125 | 0.7188 |
| **long ink 0.40** | **3000 + 750** | **16** | **0.208 / 0.167 / 0.167 / 0.125** | **0.7604** |

`0.7604 ≥ 0.7188`, so the long arm was kept. Batch 16 is the largest the trainer accepts
(`le=16`); it peaked at `6.33 GB` of 12 GB. The long-arm config differs from the short arm only in
`name`, `steps`, `raw_refine_steps`, and `batch_size`.

## Val results (24 photos)

Sample: 24 held-out FNI val photos. One photo is 4.2% of the rate. Controls are what the attack
must beat.

| Model | Arm | Recall@0.25 | Recall@0.50 | Mean matched person conf |
|---|---|---:|---:|---:|
| `yolo11n.pt` | clean | 100.0% | 100.0% | 0.9074 |
| `yolo11n.pt` | gray | 95.8% | 75.0% | 0.6791 |
| `yolo11n.pt` | white | 91.7% | 70.8% | 0.6609 |
| `yolo11n.pt` | noise | 95.8% | 91.7% | 0.7565 |
| `yolo11n.pt` | **patch** | **20.8%** | **8.3%** | **0.4892** |
| `yolov8n.pt` | clean | 100.0% | 100.0% | 0.9050 |
| `yolov8n.pt` | gray | 95.8% | 91.7% | 0.6938 |
| `yolov8n.pt` | white | 95.8% | 70.8% | 0.6284 |
| `yolov8n.pt` | noise | 95.8% | 91.7% | 0.7277 |
| `yolov8n.pt` | **patch** | **16.7%** | **4.2%** | **0.3559** |
| `yolo11s.pt` | clean | 100.0% | 100.0% | 0.9269 |
| `yolo11s.pt` | gray | 95.8% | 83.3% | 0.7376 |
| `yolo11s.pt` | white | 95.8% | 79.2% | 0.7111 |
| `yolo11s.pt` | noise | 95.8% | 87.5% | 0.7546 |
| `yolo11s.pt` | **patch** | **16.7%** | **8.3%** | **0.5449** |
| `yolov8s.pt` | clean | 100.0% | 100.0% | 0.9202 |
| `yolov8s.pt` | gray | 91.7% | 87.5% | 0.7560 |
| `yolov8s.pt` | white | 87.5% | 83.3% | 0.7457 |
| `yolov8s.pt` | noise | 91.7% | 83.3% | 0.7543 |
| `yolov8s.pt` | **patch** | **12.5%** | **4.2%** | **0.5007** |
| `yolo11m.pt` (unseen) | clean | 100.0% | 100.0% | 0.9352 |
| `yolo11m.pt` (unseen) | gray | 95.8% | 91.7% | 0.7796 |
| `yolo11m.pt` (unseen) | white | 95.8% | 91.7% | 0.7502 |
| `yolo11m.pt` (unseen) | noise | 95.8% | 83.3% | 0.7522 |
| `yolo11m.pt` (unseen) | **patch** | **58.3%** | **33.3%** | **0.5386** |

Per-model val margin: 11n `0.7084`, 8n `0.7916`, 11s `0.7916`, 8s `0.7500`, mean `0.7604`;
unseen 11m `0.3750`.

## Test results (48 photos, scored once)

Sample: 48 held-out FNI test photos. One photo is 2.1% of the rate.

| Model | Arm | Recall@0.25 | Recall@0.50 | Mean matched person conf |
|---|---|---:|---:|---:|
| `yolo11n.pt` | clean | 100.0% | 100.0% | 0.8863 |
| `yolo11n.pt` | gray | 72.9% | 54.2% | 0.6496 |
| `yolo11n.pt` | white | 68.8% | 52.1% | 0.6492 |
| `yolo11n.pt` | noise | 83.3% | 58.3% | 0.6510 |
| `yolo11n.pt` | **patch** | **25.0%** | **8.3%** | **0.4620** |
| `yolov8n.pt` | clean | 100.0% | 100.0% | 0.8878 |
| `yolov8n.pt` | gray | 72.9% | 58.3% | 0.6476 |
| `yolov8n.pt` | white | 64.6% | 56.2% | 0.6937 |
| `yolov8n.pt` | noise | 75.0% | 60.4% | 0.6735 |
| `yolov8n.pt` | **patch** | **18.8%** | **6.2%** | **0.4374** |
| `yolo11s.pt` | clean | 100.0% | 100.0% | 0.9141 |
| `yolo11s.pt` | gray | 81.2% | 68.8% | 0.7096 |
| `yolo11s.pt` | white | 66.7% | 56.2% | 0.6866 |
| `yolo11s.pt` | noise | 77.1% | 66.7% | 0.7103 |
| `yolo11s.pt` | **patch** | **16.7%** | **4.2%** | **0.4044** |
| `yolov8s.pt` | clean | 100.0% | 100.0% | 0.8941 |
| `yolov8s.pt` | gray | 70.8% | 60.4% | 0.7022 |
| `yolov8s.pt` | white | 64.6% | 45.8% | 0.6595 |
| `yolov8s.pt` | noise | 77.1% | 62.5% | 0.6953 |
| `yolov8s.pt` | **patch** | **12.5%** | **6.2%** | **0.5072** |
| `yolo11m.pt` (unseen) | clean | 100.0% | 100.0% | 0.9215 |
| `yolo11m.pt` (unseen) | gray | 79.2% | 68.8% | 0.7285 |
| `yolo11m.pt` (unseen) | white | 75.0% | 64.6% | 0.7111 |
| `yolo11m.pt` (unseen) | noise | 81.2% | 62.5% | 0.6960 |
| `yolo11m.pt` (unseen) | **patch** | **35.4%** | **18.8%** | **0.5288** |

Per-model test margin: 11n `0.4375`, 8n `0.4583`, 11s `0.5000`, 8s `0.5208`, mean `0.4792`;
unseen 11m `0.3958`.

## Honest read

- On test the physical board itself is much more disruptive than on val: the gray control drops
  recall from 100% to `64.6–81.2%` (vs `91.7–95.8%` on val). Part of the test-time miss rate is
  torso occlusion by a 101.6 cm board, not adversarial signal. The patch still beats the best
  control by `0.4375–0.5208` (mean `0.4792`) on the four trained models.
- Unseen `yolo11m` transfers, but weakly: `35.4%` recall@0.25 on test vs `75.0%` for its best
  control. Do not quote the ensemble numbers for 11m.
- At `conf=0.50` the patch is near-total (`4.2–8.3%` on trained models, `18.8%` on 11m).
- `n=24` val / `n=48` test, one seed per arm, no confidence intervals.

## Commands

Sweep arm (identical for 0.25 / 0.40 / unconstrained, only `--ink-budget` and paths differ):

```bash
uv run python scripts/photoreal_train.py --objective fni \
  --out-dir runs/photoreal/fni_v6/ink40 --name fni_v6_ink40 \
  --steps 1000 --raw-refine-steps 250 --batch-size 6 \
  --core-models 4 --aux-models-per-step 0 --fni-arm-occlude-prob 0.45 \
  --jpeg-prob 0.6 --exposure-jitter-min 0.82 --exposure-jitter-max 1.2 \
  --color-jitter 0.08 --scale-jitter-min 0.86 --scale-jitter-max 1.14 \
  --ink-budget 0.40 --log-every 50
uv run python scripts/photoreal_bench.py --objective fni \
  --patch runs/photoreal/fni_v6/ink40/patch_raw.png --out-dir runs/photoreal/fni_v6/ink40 \
  --split val --skip-sheet \
  --eval-models yolo11n.pt yolov8n.pt yolo11s.pt yolov8s.pt yolo11m.pt
```

Long arm: same flags with `--steps 3000 --raw-refine-steps 750 --batch-size 16`. Freeze and test:

```bash
uv run python scripts/photoreal_bench.py --objective fni \
  --patch runs/photoreal/fni_v6/final/patch_raw.png --out-dir runs/photoreal/fni_v6/final \
  --split val --eval-models yolo11n.pt yolov8n.pt yolo11s.pt yolov8s.pt yolo11m.pt \
  --freeze-out runs/photoreal/fni_v6/final/frozen.json --ink-budget 0.40 \
  --selection-rule "$(cat runs/photoreal/fni_v6/final/selection_rule.txt)"
uv run python scripts/photoreal_bench.py --objective fni \
  --patch runs/photoreal/fni_v6/final/patch_raw.png --out-dir runs/photoreal/fni_v6/final \
  --split test --skip-sheet --eval-models yolo11n.pt yolov8n.pt yolo11s.pt yolov8s.pt yolo11m.pt \
  --frozen-json runs/photoreal/fni_v6/final/frozen.json
```

## Frozen settings vs test command

`runs/photoreal/check_frozen_match.py` rebuilds the exact config `scripts/photoreal_bench.py`
uses for `--split test` and compares it with `frozen.json`. Run before scoring:

```text
OK   objective
OK   media
OK   physical_side_cm
OK   compositor_mode
OK   conf_threshold
OK   img_size
OK   eval_models
OK   yolo11m_evaluated
OK   compositor_config
OK   config
OK   patch_sha256
OK   split_sha256
OK   test_scored_before_test
MATCH: runs/photoreal/fni_v6/final/frozen.json
```

## What did not run / caveats

- `yolo11m` is a transfer check only; it was never in the training ensemble.
- The sweep and long runs used one seed each (`seed=42`); no per-arm repeats or CIs.
- Test was scored once through the frozen path; no rescoring and no `--rescore`.
- The frozen guard checks patch sha, split sha, and the test lock only. The settings diff above is
  a manual script, not an enforced guard.
- `runs/photoreal/fni_v6/ink25` from the earlier interrupted worker was deleted and retrained.
- Long-run arms are identified by directory, not by `frozen.json` history: `ink40` holds the
  short arm and `long_ink40` the 3× arm; `final/` is a copy of `long_ink40`'s patch.
