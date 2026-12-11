# FNI hill — sealed test result: the 40 in λ 0.7 long arm

**The pre-registered predicate passes.** On `fni_test_v4` at 101.6 cm (40 in) the four-model
ensemble unconditional GT confidence drop is **0.7239** against the 0.60 floor, `beyond best
control` is **0.3208**, and the guard passes on all four ensemble models and on the held-out
`yolo11m`. This is the only time the sealed split has ever been scored.

## 1. What was scored, and the seal

The orchestrator fixed the choice before any test score existed: two seeds of the `r4_long_l0.7`
recipe met the hill predicate at 40 in, `r4_long_l0.7_s202` (val drop 0.71623) and
`r4_long_l0.7_s101` (0.71432), and the rule was the higher val drop. The scored patch is therefore
`runs/photoreal/fni_hill/r4_long_l0.7_s202/patch_raw.png`, copied byte for byte to
`runs/photoreal/fni_hill/final/patch_raw.png`.

| item | value |
|---|---|
| patch sha256 | `5c66a354b19b829ef49c5ad4e049a21430a814764c8b373ef8bc9db2c6ce6ce6` |
| split | `fni_test_v4`, 96 photos, `runs/photoreal/splits.json` |
| split sha256 | `4d6355b9b8d60934ca058eb50cff686f13c1d0d1f3f8ba3eebe82800ecae53b9` |
| frozen commit | `f5bf28b` (`chore(photoreal): freeze the FNI hill winner`), before scoring |
| guard code commit | `adda047` (`feat(photoreal): guard the one-shot FNI sealed test`) |
| scored at | 2026-12-11T13:12:47Z |
| result | `runs/photoreal/fni_hill/final/test_eval.json` (marked in `final/frozen.json`) |

The compositor and eval settings are the ones the hill eval has used all along, taken from
`runs/photoreal/fni_v6/final/frozen.json` and recorded verbatim in `final/frozen.json`: deterministic
`poster_handheld`, 640 px, conf 0.25, GT match IoU 0.30, `epson_enhanced_matte`, controls (gray,
white, noise) rendered by the same compositor, guard at 0.25 on new board boxes, new boxes, and person
FP. Five printed sizes: 30.48, 45.72, 60.96, 81.28, 101.6 cm. One run, 200.3 s on the RTX 3060:

```bash
uv run python scripts/photoreal_fni_hill_eval.py \
  --final-test runs/photoreal/fni_hill/final/frozen.json \
  --json-out runs/photoreal/fni_hill/final/test_eval.json \
  --sheet-out runs/photoreal/fni_hill/final/worst6.png --device cuda
```

## 2. The pre-registered predicate: PASS

> At 101.6 cm (40 in), ensemble unconditional GT conf drop ≥ 0.60 **and** `guard_pass_all`.

| statistic | required | test | verdict |
|---|---:|---:|---|
| ensemble conf drop | ≥ 0.60 | **0.72394** | met |
| guard, four ensemble models | all pass | 4/4 pass | met |
| held-out `yolo11m` guard | (secondary) | pass | — |
| held-out `yolo11m` drop | (secondary) | 0.57469 | — |

**PASS.** The margin on the drop is 0.124, and the guard passes with every model below every control
limit.

## 3. Test vs val, five printed sizes

`val` for 40 in is the frozen patch itself (`r4_long_l0.7_s202`). The scored patch was only val-scored
at 40 in, so the 12–32 in val column is the sibling seed `r4_long_l0.7_s101` from
`r4_long_l0.7_s101/size_eval.json`; the two seeds differ by 0.002 at 40 in. `gap` = test − val.

| size | test drop | val drop | gap | test beyond | val beyond | test 11m drop | val 11m drop | test guard | val guard |
|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| 12 in | 0.001 | 0.003 | −0.002 | −0.002 | −0.000 | 0.002 | 0.003 | 3/4 | 4/4 |
| 18 in | 0.022 | 0.033 | −0.011 | 0.002 | 0.014 | 0.024 | 0.025 | 3/4 | 4/4 |
| 24 in | 0.138 | 0.141 | −0.003 | 0.070 | 0.062 | 0.096 | 0.105 | 4/4 | 4/4 |
| 32 in | **0.501** | **0.479** | +0.022 | 0.264 | 0.224 | 0.331 | 0.318 | 4/4 | 4/4 |
| 40 in | **0.724** | **0.716** | **+0.008** | **0.321** | **0.289** | 0.575 | 0.591 | **4/4** | **4/4** |

The two rows that matter (32 and 40 in) reproduce the val behaviour, and the 40 in effect is 0.008
above val. The 12 and 18 in drops are no-ops on both splits, as in the hill. The only val/test
disagreement is the guard at 12 and 18 in: val passes 4/4, test fails 3/4 on one `yolov8s` person-FP
box (see §5).

## 4. The 40 in row, per model

`newB` = new non-person boxes on the board per photo; `ctrl` = that model's worst control board;
`pFP` = person boxes that miss the GT person per photo, against its control. Val values are
`r4_long_l0.7_s202/hill_eval.json`, the pre-registered val score.

| model | test drop | val drop | test beyond | val beyond | test `newB`/ctrl | test `pFP`/ctrl | guard |
|---|---:|---:|---:|---:|---|---|---|
| yolo11n | 0.725 | 0.704 | 0.375 | 0.293 | 0.17/0.28 | 2.57/3.33 | pass |
| yolov8n | 0.697 | 0.687 | 0.266 | 0.271 | 0.17/0.40 | 2.69/3.84 | pass |
| yolo11s | 0.711 | 0.706 | 0.334 | 0.270 | 0.15/0.35 | 3.03/3.99 | pass |
| yolov8s | 0.763 | 0.768 | 0.308 | 0.320 | 0.20/0.52 | 3.18/4.38 | pass |
| yolo11m (held out) | 0.575 | 0.591 | 0.228 | 0.186 | 0.07/0.43 | 3.44/3.95 | pass |

Ensemble mean `newB` is 0.169 against an ensemble control max of 0.388; ensemble mean `pFP` is 2.87
against 3.89. No dog boxes (class 16) on the board on any model at any size. The binding val model
(`yolo11n`, 0.17 vs 0.28) has more margin on test than on val. `yolov8s` carries the largest `newB`
on both splits (val 0.25/0.54, test 0.20/0.52) and still passes with 0.32 of margin.

## 5. Guard per size and model

Cells are `newB`/control; a failing person-FP cell is shown explicitly. `11m` is held out and not part
of `guard_pass_all`.

| size | yolo11n | yolov8n | yolo11s | yolov8s | yolo11m | failing stat |
|---:|---|---|---|---|---|---|
| 12 in | 0.00/0.05 pass | 0.01/0.06 pass | 0.00/0.07 pass | 0.00/0.04 **pFP 3.177/3.167 fail** | 0.00/0.09 pass | 8s person FP, 1 box |
| 18 in | 0.01/0.07 pass | 0.01/0.08 pass | 0.03/0.11 pass | 0.04/0.14 **pFP 3.177/3.167 fail** | 0.01/0.14 pass | 8s person FP, 1 box |
| 24 in | 0.07/0.13 pass | 0.04/0.14 pass | 0.02/0.10 pass | 0.06/0.19 pass | 0.03/0.17 pass | none |
| 32 in | 0.08/0.16 pass | 0.14/0.17 pass | 0.06/0.26 pass | 0.18/0.33 pass | 0.08/0.22 pass | none |
| 40 in | 0.17/0.28 pass | 0.17/0.40 pass | 0.15/0.35 pass | 0.20/0.52 pass | 0.07/0.43 pass | none |

Both failures are the same single `yolov8s` person box on the board (3.1771 against 3.1667), one box
over 96 photos. That is the whole of the test/val guard disagreement.

## 6. Val → test gap

- **40 in drop: +0.008** (0.716 → 0.724), `beyond`: +0.032 (0.289 → 0.321). The sealed split is not
  harder; it is 0.8 points easier on the headline, well inside the 0.047 seed spread measured in
  round 0.
- **Held-out 11m: −0.016** (0.591 → 0.575), `beyond` +0.042. The model that never trained still
  moves by less than the 40 in on the ensemble.
- **12–32 in:** drops within 0.02 of the sibling-seed val row, both directions, except 32 in
  (+0.022) and 18 in (−0.011). Nothing suggests the val selection picked a test-specific artefact.
- **Guard:** the only movement is the one `yolov8s` person box at 12/18 in. At 40 in every guard
  margin is wider on test than on val.
- The six worst test photos at 40 in share no image with the val worst six, which is the expected
  independence of the two splits.

## 7. Worst six at 40 in

Sheet: `runs/photoreal/fni_hill/final/worst6_101.6cm.png` (one sheet per size, `worst6_<cm>cm.png`).
Confidence is the five-model mean from the sheet.

| image | patch conf |
|---|---:|
| 532690 | 0.640 |
| 319721 | 0.625 |
| 564091 | 0.604 |
| 477288 | 0.559 |
| 352582 | 0.516 |
| 343803 | 0.506 |

## 8. Caveats

- **96 photos.** One photo is 1/96 = 0.0104 of a per-photo mean; the 12/18 in guard failures are
  exactly that, one box. The drop at 40 in is 0.124 above the floor, so the predicate does not rest
  on a single photo, but the per-size guard rows at 12/18 in do.
- **Composited photos, not physical prints.** The board is rendered by the deterministic benchmark
  compositor onto real COCO photos. Paper, ink, lighting and camera are simulated; a physical print
  can differ.
- **Small boards are clamped.** At 12 in the median board is 66 px and at 18 in it is 98 px, and 33
  of 96 photos hit the compositor's minimum placement clamp. Those rows are indicative, not a
  promise, as the hill has said all along.
- **One patch family.** The frozen patch is the λ 0.7 long recipe at seed 202; the second seed exists
  only at 40 in. No other size has a second-seed val or test number, so the 24/32 in rows have no
  seed-spread estimate.
- **The sealed split was scored once.** `test_eval.json` is the only test result; `frozen.json` is
  marked `test_scored` with its timestamp and path. There was no re-run, no second patch, and no
  change after seeing these numbers.
- Images (patch, sheets) are not committed, following the hill's precedent; JSON, logs and this
  report are.
