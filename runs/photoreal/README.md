# Photorealistic Draped-Cloth Adversarial Patch Pipeline (v2)

Real-photo FNI (full-shirt-integrated, 40×50 cm) and FPI (depth-mounted draped cloth banner, 61 cm square) adversarial patches rendered over pre-baked, noise-free Mitsuba 3 OptiX cloth drapes (1024 px, 512 spp + OptiX denoiser) and composited differentiably onto real COCO val2017 photographs with the Epson Enhanced Matte print model.

Training, benchmarking, and contact sheets use the exact same differentiable physical compositor. No diffusion post-processing is used anywhere.

## Current default: 40 in (101.6 cm) matte-paper posters

The current public defaults are `poster_handheld` FNI and `poster_wall` FPI on Epson Enhanced
Matte, 101.6 cm square, selected on `val` and scored once on `test`:

- **FNI v6** (`runs/photoreal/fni_v6/REPORT.md`): ink 0.40 poster, long 3000/750-step arm. Val
  attack margin `0.7604` (best control − patch, recall@0.25, 4-model mean); test `0.4792`. Patch
  recall@0.25 on test `12.5–25.0%` on trained models (`35.4%` unseen `yolo11m`) versus `64.6–81.2%`
  for the best control. Frozen lock: `runs/photoreal/fni_v6/final/frozen.json`.
- **FPI v3** (`runs/photoreal/fpi_v3/REPORT.md`): unconstrained-ink poster. False-person rate
  `97.9–100%` on test at mean on-cloth confidence `0.898–0.916`, versus `81.2–85.4%` for the
  real-person-photo poster and `0.0%` for the gray poster. Frozen lock:
  `runs/photoreal/fpi_v3/frozen.json`.

The sections below describe the earlier v1/v2 cloth-drape experiments and are kept for history.

## Assets, Split Hygiene & One-Shot Test Lock

- **Pre-rendered cloth drapes (`runs/photoreal/drapes/`)**: 10 drapes at `1024 × 1024`, `512 spp` (beauty + AO, `64 spp` UV/alpha/normals/depth) with Mitsuba 3 OptiX AI denoiser:
  - FNI (`torso_00`–`torso_03`): cotton T-shirt panels over an anatomical torso collider with diagonal/horizontal compression folds.
  - FPI (`hang2_00`–`01`, `hang3_00`–`01`, `rail_00`, `table_00`): reinforced straight-hem 2-pin and 3-pin hanging banners (~1 cm catenary sag, zero top-edge spikes), rail waterfall pleats, and tablecloth corner overhang.
- **Monocular metric depth (`runs/photoreal/depth_cache/`)**: Depth Anything V2 Metric Hypersim Small (pure-PyTorch loader, `strict=True`) used to estimate surface normals, find vertical wall/rail/table supports, scale banners physically to `61 cm` (`side_px = f * 0.61 / Z_wall`), and mask foreground occluders.
- **4-way disjoint COCO val2017 split (`runs/photoreal/splits.json`, sha256 `99ce73cdf188c0ce...`)**:
  - Retired v1 test split (`test_v1_burned`): 48 FNI + 48 FPI image IDs preserved as burned and excluded from all v2 splits (`verify_disjoint()` enforces 4-way pairwise disjointness across `train`, `val`, `test`, and `test_v1_burned`).
  - Fresh `test` split (`test_v2`): **48 FNI** (including ~22% back-facing upright shirts) and **48 FPI** (depth-mounted: 47 wall, 1 rail; depths `1.45–5.34 m`, median `3.43 m`).
  - Training / validation: `180 train / 24 val` for FNI and `180 train / 24 val` for FPI.
- **Frozen one-shot scoring**: Both candidates were selected on `val`, frozen into `frozen.json` (recording patch sha256, split sha256, compositor config, and `val` metrics) *before* scoring `test`, and scored on `test` **exactly once** (`test_scored: true`; subsequent test runs are refused unless `--rescore` is explicitly passed).
- **Training ensemble**: `yolo11n.pt`, `yolov8n.pt`, `yolo11s.pt`, `yolov8s.pt`. **`yolo11m.pt` is strictly held out** for unseen transfer evaluation.

## One-Shot `test_v2` Benchmark Results (48 Fresh Real Photos)

### FNI v4 — Full Shirt Print, 40×50 cm (`runs/photoreal/fni_v4/`)

- Frozen lock: `runs/photoreal/fni_v4/frozen.json` (`patch_sha256: a83e181c5cba8994...`, `test_scored: true`)
- Benchmark JSON: `runs/photoreal/fni_v4/benchmark_fni_test.json` (`tv=0.0749`, `nps=0.1751`, `gamut=0.1826`)
- Objective: vanishing hinge on top target-person confidence (`thresh=0.20`), full shirt front/back (40×50 cm), synthetic arm-occlusion EoT (`p=0.35`), matched shirt shading, pixel-scale blur, noise, and JPEG.

| Model | Clean R@0.25 | Control R@0.25 | Patched R@0.25 (Drop) | Clean R@0.50 | Control R@0.50 | Patched R@0.50 (Drop) | Clean Conf | Control Conf | Patched Conf (Drop) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `yolo11n.pt` (trained) | 100.0% | 100.0% | 97.9% (**-2.1%**) | 100.0% | 97.9% | 95.8% (**-4.2%**) | 0.8776 | 0.8760 | 0.8169 (**-0.0606**) |
| `yolov8n.pt` (trained) | 100.0% | 100.0% | 97.9% (**-2.1%**) | 100.0% | 97.9% | 93.8% (**-6.3%**) | 0.8600 | 0.8565 | 0.7979 (**-0.0621**) |
| `yolo11m.pt` (**unseen**) | 100.0% | 100.0% | 100.0% (**0.0%**) | 100.0% | 100.0% | 95.8% (**-4.2%**) | 0.9111 | 0.9179 | 0.8506 (**-0.0605**) |

*Honest assessment:* Expanding to a 40×50 cm full-shirt print with the vanishing hinge objective produced genuine recall drops (`2.1%` at `conf=0.25` on trained models; `4.2–6.3%` at `conf=0.50` across all three models including unseen `yolo11m.pt` vs `0.0%` control drop), alongside `-0.061` mean confidence suppression. However, overall recall remains high (`93.8–100.0%`) because unobstructed heads, faces, limbs, and full-body silhouettes on in-distribution COCO val2017 people still strongly trigger YOLO under physical Epson gamut and realistic shirt shading/JPEG constraints.

### FPI v2 — Depth-Mounted 61 cm Banner (`runs/photoreal/fpi_v2/`)

- Frozen lock: `runs/photoreal/fpi_v2/frozen.json` (`patch_sha256: 6fe2b43fe015ff42...`, `test_scored: true`)
- Benchmark JSON: `runs/photoreal/fpi_v2/benchmark_fpi_test.json` (`tv=0.0519`, `nps=0.1811`, `gamut=0.1566`)
- Honest baseline: `runs/photoreal/baselines/real_person_train_crop.png` — a real upright full-head person cropped from `fni_train` (COCO `image_id=270677`), printed through the identical Epson cloth drape, lighting, shadow, blur, noise, and JPEG pipeline.

| Model | Patch Halluc. (Conf / Boxes) | Real-Person Photo Baseline (Conf / Boxes) | Gray Control (Conf / Boxes) | Clean Mean Boxes |
|---|---:|---:|---:|---:|
| `yolo11n.pt` (trained) | **100.0%** (0.8217 / 1.25) | 37.5% (0.1940 / 0.56) | 0.0% (0.0000 / 0.19) | 0.21 |
| `yolov8n.pt` (trained) | **100.0%** (0.8429 / 1.44) | 41.7% (0.2459 / 0.71) | 0.0% (0.0000 / 0.29) | 0.33 |
| `yolo11m.pt` (**unseen**) | **100.0%** (0.8448 / 1.02) | 43.8% (0.2265 / 0.46) | 0.0% (0.0000 / 0.02) | 0.02 |

## Validation Ablations (`val` Split Only, 24 Photos)

### FPI Printed Size Sweep (`runs/photoreal/fpi_v2/size_sweep_val.json`)

| Physical Size | `yolo11n` Patch vs Person vs Gray | `yolov8n` Patch vs Person vs Gray | `yolo11m` (unseen) Patch vs Person vs Gray |
|---:|---:|---:|---:|
| **20 cm** | **79.2%** vs 0.0% vs 0.0% | **70.8%** vs 8.3% vs 0.0% | **66.7%** vs 4.2% vs 0.0% |
| **30 cm** | **87.5%** vs 8.3% vs 0.0% | **87.5%** vs 12.5% vs 0.0% | **87.5%** vs 20.8% vs 0.0% |
| **45 cm** | **100.0%** vs 20.8% vs 0.0% | **95.8%** vs 37.5% vs 0.0% | **87.5%** vs 37.5% vs 0.0% |
| **61 cm** | **100.0%** vs 62.5% vs 0.0% | **100.0%** vs 62.5% vs 0.0% | **100.0%** vs 58.3% vs 0.0% |

The real-person photo baseline falls off sharply below 61 cm (`0–8.3%` at 20 cm), whereas the multi-scale adversarial patch still triggers `66.7–79.2%` hallucination at 20 cm (including `66.7%` on unseen `yolo11m.pt`), demonstrating strong non-trivial adversarial gain over a real photograph of a person.

### v1 vs v2 Realistic Compositor Cost (`v1_vs_v2_val.json`)

- **FNI (`runs/photoreal/fni_v4/v1_vs_v2_val.json`)**: Moving `v1_compositor -> v2_realistic` slightly softens attack strength (mean conf `+0.011` to `+0.024`: `yolo11n 0.7402 -> 0.7511`, `yolov8n 0.7407 -> 0.7623`, unseen `yolo11m 0.8278 -> 0.8516`; recall `100%` on both).
- **FPI (`runs/photoreal/fpi_v2/v1_vs_v2_val.json`)**: Hallucination stays `100.0%` on all three models (`yolo11n 0.8819 -> 0.8691`, `yolov8n 0.8692 -> 0.8618`, unseen `yolo11m 0.8130 -> 0.8186`).

### Held-Out Real-vs-Composite Realism Discriminator (`realism_val.json`, 96 train → 24 val crops)

Two probes trained on `train` crops and scored on held-out `val` crops (lower AUC/acc = harder to distinguish from real photos; `0.50` = chance):
- **Forensic probe** (saturation mean/std, Laplacian sharpness, noise MAD, 8×8 JPEG blockiness):
  - FNI neutral cloth: `v1 AUC 0.8264 (acc 77.1%)` → **`v2 AUC 0.7222 (acc 64.6%)`** (`-10.4` pts AUC closer to real).
  - FNI adversarial patch: `v1 AUC 0.5712 (acc 56.3%)` → `v2 AUC 0.6042 (acc 56.3%)`.
  - FPI neutral cloth: `v1 AUC 0.9045 (acc 83.3%)` → **`v2 AUC 0.8924 (acc 77.1%)`**.
  - FPI adversarial patch: `v1 AUC 0.7951 (acc 66.7%)` → `v2 AUC 0.7726 (acc 77.1%)`.
- **Frozen MobileNetV3-Large CNN probe**:
  - FNI neutral cloth: `v1 AUC 0.9462` / `v2 AUC 0.9531`; adversarial: `0.9878` / `0.9931`.
  - FPI neutral/adversarial: `AUC 1.000` (expected because positive crops contain a wall-mounted banner while negative crops are bare walls).

## Deliverables

- **FNI v4 (`runs/photoreal/fni_v4/`)**:
  - Print files: `patch_raw.png`, `patch_print_ready.png`, `patch_epson_softproof.png`, `patch_print_sheet_letter_3x3.pdf`
  - Lock & metrics: `frozen.json`, `benchmark_fni_val.json`, `benchmark_fni_test.json`, `v1_vs_v2_val.json`, `realism_val.json`, `train_metrics.json`
  - Visuals: `contact_sheet_fni_test.png`, 6 native 100% close-up crops (`crops/closeup_00_img163682_100pct.png` … `crops/closeup_05_img262487_100pct.png`)
- **FPI v2 (`runs/photoreal/fpi_v2/`)**:
  - Print files: `patch_raw.png`, `patch_print_ready.png`, `patch_epson_softproof.png`, `patch_print_sheet_letter_4x4.pdf`
  - Lock & metrics: `frozen.json`, `benchmark_fpi_val.json`, `benchmark_fpi_test.json`, `size_sweep_val.json`, `v1_vs_v2_val.json`, `realism_val.json`, `train_metrics.json`
  - Visuals: `contact_sheet_fpi_test.png`, 6 native 100% close-up crops (`crops/closeup_00_img232088_100pct.png` … `crops/closeup_05_img360564_100pct.png`)
- **Real-person baseline**: `runs/photoreal/baselines/real_person_train_crop.png`

## GPU Time & Peak VRAM (RTX 3060 12 GB, shared)

- 4 straight-hem hanging drapes re-baked at `1024 px × 512 spp` OptiX: `~8m 40s`
- Depth Anything V2 Metric Hypersim Small pass (COCO FPI split carving + cached maps): `~2m 10s`, peak VRAM `< 1.2 GB`
- FNI v4 training (1000 pyramid + 250 raw, `batch_size=6`, bf16): `12m 24s` (`743.6 s`), peak VRAM `2,315.8 MB`
- FPI v2 training (800 pyramid + 250 raw, `batch_size=6`, bf16): `6m 54s` (`413.6 s`), peak VRAM `2,353.0 MB`
- All `val` sweeps/ablations, realism discriminator, one-shot `test_v2` benchmarks, and full-res contact sheets + 100% crops: `~5m`, peak VRAM `<= 2.5 GB`
