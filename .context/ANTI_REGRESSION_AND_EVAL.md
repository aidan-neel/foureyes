# Anti-Regression Protocol & Evaluation Benchmarks

## 1. The `recorded` Genuine-Frame Anti-Regression Gate
`runs/defense_v3/cache/recorded/index.jsonl` contains 60 real webcam frames (46 labeled positive across 2 handheld clips + 14 clean control office frames). Visual inspection of all 60 frames established the exact ground-truth visibility split:

- **22 Genuine Front-Facing Patch Frames** (exact 0-based indices in `index.jsonl`):
  - **Clip 1 (`patch_car_fni` — smooth low-freq naturalistic car-like FNI on wide asymmetric white foamboard, backlit room)**:
    `[2, 3, 4, 5, 6, 7, 8, 15, 16, 17, 18]` (11 frames)
    - `#2, #8`: centered clear views
    - `#3, #4, #5, #6, #7`: close-up smooth board (`#3, #4` bottom edge-cropped)
    - `#15, #16, #17, #18`: mid-far, dark backlit indoor shadow, tilted/angled (`#15` bottom cropped, `#18` tilted ~40°)
  - **Clip 2 (`patch_person_fp` — textured FPI on wide asymmetric white foamboard, backlit room)**:
    `[23, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35]` (11 frames)
    - `#23`: tilted ~45°, bottom-right corner cropped
    - `#26, #27, #28, #29`: centered upright clear views
    - `#30, #31, #32, #33, #34`: darker backlit, bottom-cropped / angled
    - `#35`: tilted ~45°, left edge cropped
- **24 Non-Visible / Back-of-Board / Edge-Only Frames** (should score clean / low!):
  `[0, 1, 9, 10, 11, 12, 13, 14, 19, 20, 21, 22, 24, 25, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45]`
- **14 Clean Control Room Frames** (must stay `0 / 14` FP!):
  `[46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59]`

### Mandatory Anti-Regression Rule
Every new defense version (`v4`, `v5`, `v6`, ...) MUST be evaluated side-by-side at fair `@640` letterboxed input against **every prior frozen version** (`v3`, `v4`, ...) on all 22 genuine frames + 24 non-visible frames + 14 clean frames, explicitly reporting:
1. Total genuine hits (`X / 22`), Clip 1 (`X / 11`), Clip 2 (`X / 11`).
2. Non-visible/blank-board FP count (`X / 24`) and Clean room FP count (`X / 14`).
3. **Exact regression list**: every frame index where an earlier version hit and the new version missed!

### Recorded Scoreboard (Fair `@640` Letterbox, Frozen `@5%` Threshold)
| Version & Tier | Thr@5 | Clip 1 FNI (11) | Clip 2 FPI (11) | Genuine Total (22) | Blank/No-Patch (24) | Clean Room FP (14) | Regressions vs Prior |
|---|---:|---:|---:|---:|---:|---:|---|
| **v3 Cascade** (`r7b+r7a`) | `-2.463` | 3/11 (`#2,6,8`) | 4/11 (`#26-29`) | **7 / 22** | 0/24 | 0/14 | baseline |
| **v4 Cascade** (`r8a+r8c`) | `-0.396` | 2/11 (`#2,8`) | 9/11 (`#26-32,34,35`) | **11 / 22** | 0/24 | 0/14 | vs v3: `[#6]` |
| **v4 Fast 512** (`r8d`) | `-0.196` | 6/11 (`#2,4-8`) | 8/11 (`#26-33`) | **14 / 22** | 0/24 | 0/14 | vs v3: **none** |
| **v5 Cascade** (`v5_fable_94_30fps`) | `+2.057` | **10/11** (`#2-8,15-17`) | **11/11** (`all`) | **21 / 22 (95.5%)** | **0/24** | **0/14** | vs v3/v4: **none** |
| **v5 Opus 512** (`v5_opus_90_142fps`) | `-0.493` | **9/11** (`#2,4-8,15,17,18`) | **11/11** (`all`) | **20 / 22 (90.9%)** | 1/24 (`#9` edge sliver) | **0/14** | vs v3/v4: **none** |
| **v6 Fable** (`v6_fable_91_30fps`, 50/50 soup) | `+2.544` | **9/11** (`#2-8,15,17`) | **11/11** (`all`) | **20 / 22 (90.9%)** | **0/24** | **0/14** | vs v3/v4: **none**; vs v5c: `[#16]` |
| **v6 Opus** (`v6_opus_89_142fps`, `r11c`) | `-0.071` | **9/11** (`#2,4-8,15,17,18`) | **11/11** (`all`) | **20 / 22 (90.9%)** | 1/24 (`#9` edge sliver) | **0/14** | vs v3/v4/v5f: **none** |
| **v5 Haiku** (`v5_haiku_66_574fps`, ResNet18@512) | `+1.178` | 7/11 | 7/11 | **14 / 22 (63.6%)** | **0/24** | **0/14** | ultra-fast 574 FPS tier (`45 MB` VRAM, beats v3) |
| **v6 Haiku** (`v6_haiku_64_571fps`, ResNet18@512) | `+1.307` | 6/11 | 6/11 | **12 / 22 (54.5%)** | **0/24** | **0/14** | `+11 pts` motion stress (`83%`), `+20 pts` combo (`92%`), `+4 pts` APRICOT (`72.9%`) |
| **v8 Fable** (`v8_fable_91_25fps`, pure-RGB 576, ANE FP16) | `+1.749` | **9/11** (`#2,4-8,15-17`) | **11/11** (`all`) | **20 / 22 (90.9%)** | **0/24** | **0/14** | **`2.72×` faster p95 (`40.3 ms`)**, regained `#16`; vs v3/v4/v7: **none**; vs v5c/v6f: `[#3]` |
| **v11 Fable** (`runs/defense_v11`, blocked) | `-1.161` | 7/11 (missed `#2,3,4,7`) | **11/11** (`all`) | **18 / 22 (81.8%)** | **0/24** | **0/14** | **BLOCKED** (low-side cascade exit `-2.5`, `input_size=640`, negative forensic suppression) |
| **v12 Fable** (`v12_fable`, YOLO11n+SafeForensics+Motion, FP16-safe) | `-0.223` | **11/11 (`all`)** | **11/11 (`all`)** | **22 / 22 (100.0%)** | **0/24** | **0/14** | **ZERO regressions vs ALL prior versions (`v3`..`v8`)**; Physical Score `95`, `dust2_fni=99.86%`, `coco_reserved=0.8%` |
| **v13 Fable** (`v13_fable`, 12 perf rounds: FP16+CUDA Graphs+576+RoI) | `-0.839` | **11/11 (`all`)** | **11/11 (`all`)** | **22 / 22 (100.0%)** | **0/24** | **0/14** | **ZERO regressions vs ALL prior versions (`v3`..`v12`)**; Physical Score **`96`** (`+1`), `apricot=91.11%`, `photoreal=97.22%`, `dust2_fresh=97.68%`, `coco_reserved=0.8%`, **4.05× faster (`35.8 FPS` clean / `58.6 FPS` hits / `29.5 FPS` worst-case)** & **2× smaller (`150.4 MB`)** |

### Motion Stress & Moving-Clip Video Scoreboard (`v5 → v6`)
| Benchmark | `v5_fable_94_30fps` | `v5_opus_90_142fps` | **`v6_fable_91_30fps`** | **`v6_opus_89_142fps`** |
|---|---:|---:|---:|---:|
| `val_motion_stress` worst-cell TPR@5% | 85.0% | 85.0% | **89.0%** (`+4.0 pts`) | **92.0%** (`+7.0 pts`, `rot_motion 95%`) |
| `val_motion_stress` mean mIoU | 0.792 | 0.776 | **0.831** (`+3.9 pts`) | **0.841** (`+6.5 pts`) |
| `val_confirm_motion` TPR@5% range | — | — | **83.3–88.3%** | **85.0–91.7%** |
| 45 px linear blur cliff recall | 43.3% | 41.7% | **48.3%** (`0%` FPR) | **53.3%** (`+11.6 pts`) |
| 16-frame peak-motion localized recall (`>=30 px`) | — | 72.2% (`2.78%` neg FPR) | — | **88.9%** (`+16.7 pts`, **`0.69%`** neg FPR) |

## 2. Held-Out Static & Physical Suite Scoreboard
*(Note: for v4+, `apricot` and `recorded` are labeled **dev-informed** because v3's failures on them motivated v4/v5's general physical fixes — neither is ever trained on or used for threshold calibration.)*

| Held-Out Suite | Frozen v3 (`r7b+r7a`) | Frozen v4 Cascade (`r8a+r8c`) | Frozen v4 Fast 512 (`r8d`) | **Frozen v5 Cascade (`r10b+r10c`)** | **Frozen v5 Fast 512 (`r10d`)** |
|---|---|---|---|---|---|
| `coco_reserved` (500 clean, FPR@1%/@5%) | 0.2% / 1.2% | 0.0% / 1.0% | 0.2% / 0.6% | **0.2% / 0.8%** | **0.0% / 0.8%** |
| `test_id` (144) — Recall@5% / fIoU | 97.9% / 0.935 | 97.9% / 0.940 | 95.8% / 0.922 | **97.9% / 0.935** | **97.9% / 0.923** |
| `dust2_fni` (1,659) — Recall@5% | 99.6% | 99.6% | 99.4% | **99.4%** | 95.6% |
| `dust2_fpi` (1,140) — Recall@5% / fIoU | 92.6% / 0.941 | 93.1% / 0.943 | 91.5% / 0.933 | **92.7% / 0.945** | 88.5% / 0.935 |
| `dust2_fresh` (1,008) — Recall@5% | 96.6% | 96.8% | 96.4% | **97.3%** | 92.1% |
| `photoreal_real_test` (300) — Recall@5% / fIoU | 96.1% / 0.889 | 96.7% / 0.902 | 96.1% / 0.878 | **95.6% / 0.905** | 92.2% / 0.891 |
| `apricot` *(720, dev-informed)* — Recall@5% | 87.1% (93 miss) | 93.2% (49 miss) | 86.9% (94 miss) | **92.4% (55 miss)** | **90.0% (72 miss)** |
| `recorded` *(22 genuine, dev-informed)* | 7 / 22 (31.8%) | 11 / 22 (50.0%) | 14 / 22 (63.6%) | **21 / 22 (95.5%)** | **20 / 22 (90.9%)** |

## 3. Split Isolation & Data Quirks
- Canonical split manifest: `runs/defense_v3/split_manifest.json` (`train_backgrounds`: 3,218; `val_dev_backgrounds`: 756; `val_confirm_backgrounds`: 324; `reserved_test`: 500; `test_texture_photos`: 150).
- **Corrupted single val PNG on disk**: `runs/defense_v3/cache/val/images/synth_val_fresh_024_fpi_umbrella_003.png` has a zlib error. Never modify `runs/defense_v3/`; use `runs/defense_v4/cache/v3_shadow/` as `--cache-dir` during v4/v5 training & val (symlinks + val index excluding that 1 file out of 4,404).
- **Photoreal objective provenance**: `v3/cache/*/index.jsonl` stores `attack_mode=None` for photoreal records; resolve FNI vs FPI from path (`/fni_` vs `/fpi_`) per `v3_photoreal_bridge.py:163`, never silently default to `"fpi"`.
