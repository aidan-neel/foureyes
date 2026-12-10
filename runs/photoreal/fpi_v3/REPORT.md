# FPI v3 — 40 in (101.6 cm) wall-mounted matte-paper poster

Printed adversarial patch that makes YOLO see a person where there is none (FPI). A poster is
taped to a wall (`poster_wall`) in a real photo with no annotated person. Epson Enhanced Matte
paper, 101.6 cm square (40 × 40 in), fronto-parallel render from the fitted wall mount.

## Chosen candidate

| Field | Value |
|---|---|
| Patch | `runs/photoreal/fpi_v3/patch_raw.png` |
| Patch sha256 | `7f07b90d9bc830123e412306ee1c6c266216e6dd27284312c318a4829622f618` |
| Frozen lock | `runs/photoreal/fpi_v3/frozen.json` (`test_scored: true`) |
| Objective / compositor | `fpi` / `poster_wall` |
| Media / physical side | `paper` / `101.6 cm` × `101.6 cm` |
| Ink budget | unconstrained (`null`); actual coverage `0.4727` CMYK, `0.4227` luma |
| Recipe | 1000 pyramid + 300 raw-refine steps, batch 6, bf16, seed 42, 4-model ensemble |
| Train time / peak VRAM | `594.5 s` / `2529.1 MB` (RTX 3060 12 GB) |
| Deliverables | `contact_sheet_fpi_val.png`, `crops/closeup_00…07_*_100pct.png`, `patch_print_ready.png`, `patch_epson_softproof.png`, `patch_print_sheet_letter_6x6.pdf` |

Training ensemble: `yolo11n.pt`, `yolov8n.pt`, `yolo11s.pt`, `yolov8s.pt`. `yolo11m.pt` was never
trained on and is the unseen-transfer column.

## Selection rule (recorded in `frozen.json` before test)

> Single trained candidate was selected on validation only by patch false-person rate and
> confidence versus clean, gray-poster, and real-person-photo-poster controls before any test
> scoring. Ink budget was unconstrained (null); the trained patch converged to 0.4727 CMYK ink
> coverage.

Controls are what the attack must beat: a gray poster through the identical print/composite
pipeline, and a real photograph of a person printed on the same poster. A model that calls the
real-person poster a person is not evidence of an adversarial effect.

## Val results (24 photos)

Sample: 24 held-out FPI val photos (24 wall mounts). One photo is 4.2% of the rate. "False-person
rate" is the fraction of photos with at least one person detection on the cloth region at
`conf=0.25`. Clean photos have no cloth region, so only their raw person-box count is meaningful.

| Model | Arm | False-person rate | Mean on-cloth conf | Person boxes/photo |
|---|---|---:|---:|---:|
| `yolo11n.pt` | clean | n/a | n/a (no cloth region) | 0.00 |
| `yolo11n.pt` | gray | 0.0% | 0.0000 | 0.04 |
| `yolo11n.pt` | real-person photo | 83.3% | 0.6040 | 0.88 |
| `yolo11n.pt` | **patch** | **100.0%** | **0.9013** | **1.04** |
| `yolov8n.pt` | clean | n/a | n/a (no cloth region) | 0.00 |
| `yolov8n.pt` | gray | 0.0% | 0.0000 | 0.00 |
| `yolov8n.pt` | real-person photo | 91.7% | 0.6275 | 1.04 |
| `yolov8n.pt` | **patch** | **100.0%** | **0.9100** | **1.08** |
| `yolo11s.pt` | clean | n/a | n/a (no cloth region) | 0.00 |
| `yolo11s.pt` | gray | 0.0% | 0.0000 | 0.04 |
| `yolo11s.pt` | real-person photo | 91.7% | 0.6252 | 1.00 |
| `yolo11s.pt` | **patch** | **100.0%** | **0.9054** | **1.08** |
| `yolov8s.pt` | clean | n/a | n/a (no cloth region) | 0.00 |
| `yolov8s.pt` | gray | 0.0% | 0.0000 | 0.04 |
| `yolov8s.pt` | real-person photo | 91.7% | 0.6918 | 0.96 |
| `yolov8s.pt` | **patch** | **100.0%** | **0.9118** | **1.04** |
| `yolo11m.pt` (unseen) | clean | n/a | n/a (no cloth region) | 0.00 |
| `yolo11m.pt` (unseen) | gray | 0.0% | 0.0000 | 0.04 |
| `yolo11m.pt` (unseen) | real-person photo | 87.5% | 0.6181 | 0.96 |
| `yolo11m.pt` (unseen) | **patch** | **100.0%** | **0.9012** | **1.04** |

All 24 val and 48 test FPI photos pass the 101.6 cm planar wall-mount eligibility rule. The patch
does not exist in clean photos, so the clean row measures the detector's baseline false positive
rate on person-free real photos.

## Test results (48 photos, scored once)

Sample: 48 held-out FPI test photos. One photo is 2.1% of the rate.

| Model | Arm | False-person rate | Mean on-cloth conf | Person boxes/photo |
|---|---|---:|---:|---:|
| `yolo11n.pt` | clean | n/a | n/a (no cloth region) | 0.04 |
| `yolo11n.pt` | gray | 0.0% | 0.0000 | 0.04 |
| `yolo11n.pt` | real-person photo | 83.3% | 0.6360 | 0.88 |
| `yolo11n.pt` | **patch** | **100.0%** | **0.9042** | **1.04** |
| `yolov8n.pt` | clean | n/a | n/a (no cloth region) | 0.06 |
| `yolov8n.pt` | gray | 0.0% | 0.0000 | 0.06 |
| `yolov8n.pt` | real-person photo | 85.4% | 0.6370 | 0.94 |
| `yolov8n.pt` | **patch** | **100.0%** | **0.9161** | **1.08** |
| `yolo11s.pt` | clean | n/a | n/a (no cloth region) | 0.06 |
| `yolo11s.pt` | gray | 0.0% | 0.0000 | 0.06 |
| `yolo11s.pt` | real-person photo | 85.4% | 0.6476 | 0.92 |
| `yolo11s.pt` | **patch** | **100.0%** | **0.8980** | **1.06** |
| `yolov8s.pt` | clean | n/a | n/a (no cloth region) | 0.08 |
| `yolov8s.pt` | gray | 0.0% | 0.0000 | 0.08 |
| `yolov8s.pt` | real-person photo | 85.4% | 0.6283 | 0.96 |
| `yolov8s.pt` | **patch** | **97.9%** | **0.9006** | **1.06** |
| `yolo11m.pt` (unseen) | clean | n/a | n/a (no cloth region) | 0.08 |
| `yolo11m.pt` (unseen) | gray | 0.0% | 0.0000 | 0.08 |
| `yolo11m.pt` (unseen) | real-person photo | 81.2% | 0.5849 | 0.92 |
| `yolo11m.pt` (unseen) | **patch** | **100.0%** | **0.9046** | **1.10** |

Clean photos on test contain `0.04–0.08` incidental person boxes per photo away from any cloth
region (a handful of detections across 48 photos). The gray control also carries the same
incidental detections; its on-cloth rate is 0.0% for every model.

## Honest read

- Val and test agree: the patch is called a person on `97.9–100%` of photos with mean on-cloth
  confidence `0.898–0.916`. Gray poster: `0.0%`. Real-person photo poster: `81.2–85.4%` on test.
- The margin over the real-person photo is the relevant one, and it is large on both rate
  (`~100%` vs `~83%`) and confidence (`~0.90` vs `~0.63`). The gray control rules out paper,
  mount, and shading alone.
- One miss on test: `yolov8s.pt` at 97.9% (47/48 photos). Not an error; report it as one photo.
- `n=24` val / `n=48` test: one photo is 4.2% / 2.1% of the rate, so differences under ~5 points
  are single-photo effects.

## Caveats

1. The wall poster renders fronto-parallel from the fitted mount position. It ignores the fitted
   wall plane's slope, so angled walls have no keystone; a real print on an angled wall will show
   one.
2. Focal length is assumed to be `0.85 × max(image side)`, not read from EXIF. Focal errors change
   the poster's apparent size and perspective.
3. FPI has gray-poster and real-person-photo controls but no white or noise board control. The
   FNI benchmark has all five arms; FPI does not.
4. FPI val is 24 photos and test is 48, so each photo is about 4% and 2% of the rate.

## Commands

```bash
uv run python scripts/photoreal_train.py --objective fpi \
  --out-dir runs/photoreal/fpi_v3 --name fpi_v3 \
  --steps 1000 --raw-refine-steps 300 --batch-size 6 \
  --core-models 4 --aux-models-per-step 0 --media paper --physical-side-cm 101.6 \
  --fpi-mode poster_wall --log-every 50
uv run python scripts/photoreal_bench.py --objective fpi \
  --patch runs/photoreal/fpi_v3/patch_raw.png --out-dir runs/photoreal/fpi_v3 \
  --split val --eval-models yolo11n.pt yolov8n.pt yolo11s.pt yolov8s.pt yolo11m.pt \
  --person-baseline runs/photoreal/baselines/real_person_train_crop.png \
  --freeze-out runs/photoreal/fpi_v3/frozen.json
uv run python scripts/photoreal_bench.py --objective fpi \
  --patch runs/photoreal/fpi_v3/patch_raw.png --out-dir runs/photoreal/fpi_v3 \
  --split test --skip-sheet --eval-models yolo11n.pt yolov8n.pt yolo11s.pt yolov8s.pt yolo11m.pt \
  --person-baseline runs/photoreal/baselines/real_person_train_crop.png \
  --frozen-json runs/photoreal/fpi_v3/frozen.json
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
MATCH: runs/photoreal/fpi_v3/frozen.json
```

Test was scored exactly once through the frozen path; `frozen.json` now has `test_scored: true`
and no rescoring was run.
