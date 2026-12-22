# Foureyes (v12 / v10 / v8 / v6 / v5 / Haiku) — Localizer Node Porting Handoff

This document is a **complete, self-contained porting manual** for taking Foureyes out of `aidan-neel/foureyes` (`yolo-patch-forge`) and dropping it into an external **node-based flow platform** as a **Localizer** node (input: camera/video RGB or BGR frame → output: patch bounding-box detections + heatmap + probability map + binary mask + optional neutralized frame).

It runs on **Apple Silicon M5 Pro (`mps` FP16 + CoreML ANE)**, **NVIDIA CUDA (`CUDA Graph FP16` / `BF16`)**, or **CPU** with **ZERO `ultralytics`, ZERO `yolo11n.pt`, ZERO `mitsuba`, and ZERO `fastapi` dependencies**.

> **For coding agents porting this into the Localizer repo:** Follow Sections 1–7 in exact order. Do **NOT** port legacy `v3` (`yolo11n.pt` / `r7a` / `r7b`). Do **NOT** invent thresholds, normalization, or preprocessing — every exact file, import edit, checksum, threshold, and verification check is given below.

---

## 1. Choose Your Tier (All 7 Supported Drop-In)

All models share the same runtime code and naming rule `v<N>_<tier>_<physScore>_<fps>fps` (where `<physScore>` is the average of APRICOT Recall@5% and 22-frame real handheld webcam Recall):

| Model ID | Release Name | Arch & Input | Weight Size | RTX 3060 Speed | M5 Pro Target | `thr@5%` (Recall) | `thr@1%` (Strict) | Best For |
|---|---|---|---:|---:|---:|---:|---:|---|
| **`v12_fable`** *(Recommended max-accuracy & motion Fable)* | `v12_fable` | Single-file cascade (`ConvNeXt-S` + `SwinV2-T` + shared frozen `YOLO11n` P3/P4/P5 + `SafeForensicBranch`, `512+640` max, `prob`, Hermite cascade fade, FP16-safe) | 301 MB | ~56 ms on hits (`18 FPS`) / ~114 ms clean (`9 FPS`) | `mps` FP16-safe (`512/576/640`) | `-0.222939` | `+7.618869` | **Best overall & motion accuracy**: **`22/22` (100%) webcam** (`0` regressions vs `v3..v8`, `0/24` blank, `0/14` clean), Physical Score **`95`**, `96.6%` motion stress (`95%` worst), `92.7/89.3/84.7%` 45/55/65px blur, `99.86%` Dust2 FNI, `0.8%` `coco_reserved` |
| **`v12_opus`** *(Fast single-model YOLO11n+Motion)* | `v12_opus` | Single `ConvNeXt-S` + `YOLO11n` + `SafeForensicBranch` @ 512 | 193 MB | **36.9 ms (`27.1 FPS` worst-case noise)** | `mps` FP16-safe | `-1.237369` | `+6.319680` | High-recall single-model motion tier (`95.10%` `val`, `0.73%` `clean_coco` FPR; requires `ultralytics` + `yolo11n.pt`) |
| **`v8_fable`** *(Pure-RGB ANE-safe Fable)* | `v8_fable_91_25fps` | Single-file pure-RGB cascade (`ConvNeXt-S` + `SwinV2-T`, `CollapsedFPN`, `576px`, `eps=1e-4`, `soft_or`) | 299 MB | **40.3 ms p95 (~25 FPS) / ~20 ms on hits** (**2.72× faster** than `v6_fable`) | **CoreML FP16 ANE-safe** (`mps` FP16) | `+1.749117` | `+6.759398` | Pure-RGB zero-YOLO Fable (`20/22` webcam, `90.6%` APRICOT, `99.4%` Dust2 FNI, **100% CoreML ANE-safe**) |
| **`v6_opus`** *(Recommended high-FPS default)* | `v6_opus_89_142fps` | ConvNeXt-Tiny @ 512 (no YOLO) | 108 MB | **142 FPS** compiled / **90 FPS** eager | ~65–110 FPS (`mps` FP16) | `-0.070518` | `+5.182890` | **Best overall live Localizer**: `20/22` real webcam, `92%` motion stress, `0.0% / 1.0%` clean COCO FPR |
| **`v6_haiku`** *(Fastest / ANE-native)* | `v6_haiku_64_571fps` | BN-Folded ResNet18-TinyFPN @ 512 (pure RGB, no forensics, no RoI) | **44.9 MB** | **571 FPS** raw / **507 FPS** full pipeline (`31 MB` VRAM) | **180–400+ FPS** (`mps` / CoreML FP16 ANE) | `+1.307270` | `+5.015120` | Ultra-high FPS, multi-camera, low-power, or **CoreML FP16 ANE** (`83%` motion stress, `0/14` clean FP) |
| **`v6_fable`** *(Max accuracy, 1 file)* | `v6_fable_91_30fps` | Single-file cascade bundle (`ConvNeXt-S` + `SwinV2-T`, `512+640`, `soft_or`) | 299 MB | ~11–30 FPS | ~15–30 FPS (`mps` FP16) | `+2.543852` | `+7.533321` | Highest-accuracy offline / low-FPS streams (`20/22` webcam, `92.1%` APRICOT, `99.6%` Dust2 FNI) |
| **`v5_opus`** | `v5_opus_90_142fps` | ConvNeXt-Tiny @ 512 | 108 MB | **142 FPS** compiled / **90 FPS** eager | ~65–110 FPS | `-0.493370` | `+4.892929` | Static cameras without fast hand motion (`20/22` webcam, `90.0%` APRICOT) |
| **`v5_haiku`** | `v5_haiku_66_574fps` | BN-Folded ResNet18-TinyFPN @ 512 | **44.9 MB** | **574 FPS** raw / **510 FPS** full | **180–400+ FPS** (`mps` / CoreML FP16 ANE) | `+1.178200` | `+4.856590` | Static ultra-fast edge (`14/22` webcam, `0/14` clean FP) |
| **`v5_fable`** *(1 file)* | `v5_fable_94_30fps` | Single-file cascade bundle (`ConvNeXt-S` + `SwinV2-T`) | 299 MB | ~11–30 FPS | ~15–30 FPS | `+2.057185` | `+6.935096` | Max static webcam recall (**`21/22` = 95.5%**, `0/24` blank FP, `0/14` clean FP) |

> **Default recommendation for the Localizer node:** Expose `model_id` as a node dropdown defaulting to **`v6_opus`** (142 FPS + motion robustness), with **`v8_fable`** for fastest max-accuracy ANE-safe Fable and **`v6_haiku`** for 570 FPS / low-power ANE flows. Every tier is a **single `.pt` file**. For video/camera streams, enable **Defense v10 `V10Stabilizer`** (`<1 ms`, Section 10 — replaces `v6_temporal` and cuts live flicker toggles by 53–80%); use `temporal=False` for independent single images.

---

## 2. What the Localizer Node Does (Exact 7-Step Contract)

1. **Input**: `uint8` image of any size `(H, W, 3)` in **RGB** (if your platform delivers OpenCV BGR, pass `input_is_bgr=True` or convert `cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)` first!).
2. **Letterbox to `640×640`** (`v3_letterbox.letterbox_rgb`) with aspect-ratio-preserving resize and constant gray padding **`114`**. **NEVER skip this.** Passing raw `1920×1080` breaks receptive fields, `pool12` scale, and RoI crop geometry by 3×.
3. **Run `LocalPatchDetector.predict_canvas(canvas_640)`**:
   - **Haiku (`v6_haiku` / `v5_haiku`)**: Resizes `640 → 512`, runs BN-folded pure-RGB `ResNet18TinyFPN` in FP16 (`CUDA Graph FP16` on NVIDIA, `MPS FP16` on Apple Silicon), upsamples logits to `640×640`, scores with `pool12`.
   - **Opus (`v6_opus` / `v5_opus`)**: Runs `ConvNeXt-Tiny` at `input_size=512` with `ForensicDiscrepancyBranch` (kept FP32 via `autocast(enabled=False)`), adaptive flat-top RoI refinement (`skip_above_logit=4.0`), upsamples to `640×640`, scores with `pool12`.
   - **Fable (`v6_fable` / `v5_fable`)**: Unpacks the single-file cascade bundle (`ConvNeXt-S` + `SwinV2-T`) via `load_v3_models()` and runs multi-scale (`0.8, 1.0`, `scale_fusion="max"`) with one-sided high-only exit `cascade_gray_zone=(None, 4.0)` and `fusion_mode="soft_or"`.
   - **Important**: `score` is a **logit** (roughly `-10` to `+12`), **NOT** a `0..1` probability.
4. **Optional `<0.4 ms` Temporal Tracking** (`v6_temporal.TemporalPatchTracker`, video streams only):
   - Runs quarter-resolution connected components + bounded velocity coasting (max 3 frames / 150 ms for confirmed tracks, 1 frame for high-conf hits, hard ROI support gate so one false blip can NEVER latch forever) and computes velocity-adaptive `extra_dilation_px` (0–12 px).
5. **Gate & Conditional Pixel Mask (in 640-space)**:
   - **High Recall gate (default, user-preferred)**: `flagged = (score >= spec.thr_at_5)` (or temporal `upd.flagged`).
   - **Strict gate**: `flagged = (score >= spec.thr_at_1)`.
   - If `flagged`: `mask_640 = dilate_mask(prob_crop >= 0.15, 12 + extra_dilation_px)` using elliptical kernel (`cv2.MORPH_ELLIPSE`).
   - If not `flagged`: `mask = all False`, `detections = []`.
6. **Unpad & Resize Back to Original `(H, W)`**:
   - Crop out the `(left, top, new_w, new_h)` valid content region from `prob_640` and resize `prob_map` (`INTER_LINEAR`) and `mask` (`INTER_NEAREST`) back to original `(orig_h, orig_w)`.
7. **Outputs**:
   - `detections`: connected components of `mask` → `list[PatchDetection]` (`x1, y1, x2, y2, confidence, mean_prob, area_px, label="adversarial_patch"`) in original `(H, W)` pixel coords.
   - `heatmap_rgb`: `(H, W, 3)` uint8 Inferno colormap blended 55% over original RGB (45%).
   - `prob_map`: `(H, W)` float32 in `[0, 1]`.
   - `mask`: `(H, W)` bool dilated binary mask.
   - `mitigated_rgb` (optional): `(H, W, 3)` uint8 with masked patch replaced via `"gray"` (`114` fill) or `"svd80"` (0.8 singular-value rank reduction, keeping top 20% singular values).
   - `flagged` (`bool`), `score` (`float`), `threshold` (`float`), `track_state` (`"off"|"clean"|"tentative"|"confirmed"|"coasting"`), `model_ms` (`float`).

---

## 3. Exact Repo Filetree — What to COPY vs IGNORE

Copy **only the 12 pure-PyTorch/NumPy runtime files** (~2,927 lines total). Ignore everything else in the repo.

```text
foureyes/ (repo: aidan-neel/foureyes, branch: main)
├── docs/
│   ├── LOCALIZER_PORTING_HANDOFF.md         <-- THIS FILE
│   ├── LOCAL_RUNNER.md                      <-- Quick-start CLI reference
│   ├── DEFENSE_V6_OPERATING_POINTS.json     <-- Frozen v6 Sonnet/Fable metadata
│   ├── DEFENSE_V6_HAIKU_OPERATING_POINTS.json
│   ├── DEFENSE_V5_OPERATING_POINTS.json
│   └── DEFENSE_V5_HAIKU_OPERATING_POINTS.json
│
├── src/yolo_patch_forge/defense/
│   ├── detectors/                           <-- [COPY ALL 8 FILES BELOW]
│   │   ├── segnet_v3.py                     (498 lines) PatchSegNetV3, V3DetectorEngine, load_v3_models (supports folded_bn & Fable bundles)
│   │   ├── segnet.py                        (112 lines) _MEAN, _STD, PatchSegNet, topk_score
│   │   ├── v3_signals.py                    (282 lines) ForensicDiscrepancyBranch, pool_peaks (YOLO import is lazy & unused in v4+)
│   │   ├── v3_scoring.py                    ( 99 lines) ScoreRule, score_logits, soft_or/prob/logit fusion
│   │   ├── v3_roi_refine.py                 (142 lines) RoiRefineConfig, flat-top 2x zoom + skip_above_logit
│   │   ├── v3_recon_ae.py                   (141 lines) Imported by segnet_v3.py (unused at runtime; 1-line import fix in Step 1)
│   │   ├── v4_dinov2.py                     (220 lines) Imported by segnet_v3.py (arch registry)
│   │   └── v6_haiku.py                      (236 lines) ResNet18TinyFPN, Turbo512Net, fold_bn_eval, FusedHaikuGuard
│   │
│   ├── v3_letterbox.py                      ( 40 lines) <-- [COPY] letterbox_rgb, unpad_prob_map
│   ├── v6_temporal.py                       (398 lines) <-- [COPY] <0.4ms TemporalPatchTracker
│   ├── local_catalog.py                     (307 lines) <-- [COPY] Frozen specs, thresholds, Forge/GitHub auto-downloader
│   ├── local_runner.py                      (466 lines) <-- [COPY] LocalPatchDetector, _HaikuFastGraph, dilate/gray/svd80, CoreML helper
│   └── v3_train*.py, v3_data*.py, ...       <-- [IGNORE] All training, compositing, eval scripts
│
├── scripts/
│   └── foureyes_local.py                    (450 lines) <-- [REFERENCE] Standalone webcam/RTSP/benchmark CLI
│
├── src/yolo_patch_forge/web/, models/, photoreal/, patches/   <-- [IGNORE]
├── web/, tests/, runs/, weights/                              <-- [IGNORE]
```

---

## 4. Checkpoint Weights, Download URLs & Verified SHA-256s

Weights are **NOT in git**. Download only the tier(s) you need via **GitHub CLI (`gh`)** or **direct HTTPS from Forge** (or let `local_catalog.resolve_checkpoints()` auto-download them into `~/.cache/foureyes/`):

| Model ID | File(s) to Download | Size | GitHub Release (`aidan-neel/foureyes`) | Forge Direct Download URL (`https://forge.aneel.dev/api/defense/live/downloads/<id>`) | Verified SHA-256 |
|---|---|---:|---|---|---|
| **`v8_fable`** | `v8_fable_91_25fps.pt` *(1-file ANE-safe bundle)* | 299 MB | `foureyes-v8.0` | `.../foureyes_v8_fable` | `b34b099a265d5df4c8b938c21465b8a18cff4420f2e78988043b3d263dd5a186` |
| **`v8_fable` TS** | `v8_fable_91_25fps_ts.pt` *(CoreML FP16 ANE)* | 299 MB | `foureyes-v8.0` | `.../foureyes_v8_fable_ts` | `4bbc379e498f05de2fa4f397fecc29a06d9bffe4f367756248a03856a72dec41` |
| **`v6_opus`** | `v6_opus_89_142fps.pt` | 108 MB | `foureyes-v6.0` | `.../foureyes_v6_fast` | `fbe531415abf6dfbfad14aa9cac26c16944167fe36da765cc700cb4dc4f6bc5c` |
| **`v6_haiku`** | `v6_haiku_64_571fps.pt` *(BN-folded)* | 44.9 MB | `foureyes-haiku-v1.0` | `.../foureyes_v6_haiku` | `84336e148431966f16d2dcf2c54b32bf7ee2125d94e8b7aed5774fc02f9edb86` |
| **`v6_haiku` TS** | `v6_haiku_64_571fps_ts.pt` *(CoreML ANE)* | 45.0 MB | `foureyes-haiku-v1.0` | `.../foureyes_v6_haiku_ts` | *(see `SHA256SUMS.txt` in release)* |
| **`v6_fable`** | `v6_fable_91_30fps.pt` *(1-file bundle)* | 299 MB | `foureyes-v6.0` | `.../foureyes_v6_fable` | `7bd04c5392ff3a3b6c08b529108ca3253ed3cc9407b9a5e72c43a11de6b26b00` |
| **`v5_opus`** | `v5_opus_90_142fps.pt` | 108 MB | `foureyes-v5.0` | `.../foureyes_v5_fast` | `afd1f44faae9f6f02313174f91dcb733b79b007969901f36a15b5387ec69ac62` |
| **`v5_haiku`** | `v5_haiku_66_574fps.pt` *(BN-folded)* | 44.9 MB | `foureyes-haiku-v1.0` | `.../foureyes_v5_haiku` | `78ced581ab61e6e9384409fefcf41559046a483ce3df7dafb32e5366920eb370` |
| **`v5_fable`** | `v5_fable_94_30fps.pt` *(1-file bundle)* | 299 MB | `foureyes-v5.0` | `.../foureyes_v5_fable` | `8d41fb7f56f9b80fcae69b759667dffa1a1caa48e2490cf442dba7060c59b7b4` |

Quick download via GitHub CLI:
```bash
gh release download foureyes-v8.0 --repo aidan-neel/foureyes --dir ~/.cache/foureyes
gh release download foureyes-v6.0 --repo aidan-neel/foureyes --dir ~/.cache/foureyes
gh release download foureyes-haiku-v1.0 --repo aidan-neel/foureyes --dir ~/.cache/foureyes
```

> **100% Offline Safe**: `load_v3_checkpoint()` creates every backbone with `pretrained_backbone=False`. It **never** downloads ImageNet weights. Once the `.pt` files are on disk, inference runs completely offline.

---

## 5. Minimal Python Dependencies (Localizer Platform)

Do **NOT** install `ultralytics`, `mitsuba`, `drjit`, `trimesh`, `fastapi`, `uvicorn`, `matplotlib`, or `pydantic-settings`. Your Localizer node only needs **5 packages**:

```text
python >= 3.11 (tested on 3.12)
torch >= 2.6, < 2.12
torchvision >= 0.21
opencv-python-headless >= 4.10   # (or opencv-python if already installed)
numpy >= 2.0
pydantic >= 2.10
# Optional (macOS ANE export only): coremltools >= 8.0
```

*(Note for Windows NVIDIA GPUs: install PyTorch from `https://download.pytorch.org/whl/cu128` rather than CPU-only PyPI wheels. On macOS Apple Silicon M5 Pro, standard PyPI `torch` includes `mps`.)*

---

## 6. Exact Step-by-Step Porting Instructions

### Step 1: Copy the 12 Runtime Files Into Your Target Repo

Create a clean package folder in the Localizer platform (example: `localizers/foureyes/`) with this exact layout:

```text
localizers/foureyes/
├── __init__.py          # empty file
├── node.py              # Step 3 drop-in Localizer adapter below
├── v3_letterbox.py      # copied from src/yolo_patch_forge/defense/v3_letterbox.py
├── v6_temporal.py       # copied from src/yolo_patch_forge/defense/v6_temporal.py
├── local_catalog.py     # copied from src/yolo_patch_forge/defense/local_catalog.py
├── local_runner.py      # copied from src/yolo_patch_forge/defense/local_runner.py
└── detectors/
    ├── __init__.py      # empty file
    ├── segnet_v3.py     # copied from src/yolo_patch_forge/defense/detectors/segnet_v3.py
    ├── segnet.py        # copied from src/yolo_patch_forge/defense/detectors/segnet.py
    ├── v3_signals.py    # copied from src/yolo_patch_forge/defense/detectors/v3_signals.py
    ├── v3_scoring.py    # copied from src/yolo_patch_forge/defense/detectors/v3_scoring.py
    ├── v3_roi_refine.py # copied from src/yolo_patch_forge/defense/detectors/v3_roi_refine.py
    ├── v3_recon_ae.py   # copied from src/yolo_patch_forge/defense/detectors/v3_recon_ae.py
    ├── v4_dinov2.py     # copied from src/yolo_patch_forge/defense/detectors/v4_dinov2.py
    └── v6_haiku.py      # copied from src/yolo_patch_forge/defense/detectors/v6_haiku.py
```

### Step 2: Rewrite Internal Imports (Exact 6-File Checklist)

Only **6 files** import `yolo_patch_forge.*`. Make these exact mechanical replacements:

1. **`localizers/foureyes/detectors/v3_recon_ae.py` (lines 11–12)**:
   - Replace `from yolo_patch_forge.defense.detectors.v3_signals import _mean, _standardize` → `from .v3_signals import _mean, _standardize`
   - Replace `from yolo_patch_forge.defense.v3_schema import DEFENSE_V3_DIR` → `DEFENSE_V3_DIR = Path("runs/defense_v3")`
2. **`localizers/foureyes/detectors/segnet_v3.py` (lines 17–38)**:
   - Replace every `from yolo_patch_forge.defense.detectors.` → `from .`
3. **`localizers/foureyes/detectors/v3_scoring.py` (lines 15–16)**:
   - Replace `from yolo_patch_forge.defense.detectors.` → `from .`
4. **`localizers/foureyes/detectors/v3_roi_refine.py` (lines 16, 19)**:
   - Replace `from yolo_patch_forge.defense.detectors.` → `from .`
5. **`localizers/foureyes/detectors/v6_haiku.py` (line 14)**:
   - Replace `from yolo_patch_forge.defense.detectors.` → `from .`
6. **`localizers/foureyes/local_runner.py` (lines 16–36)**:
   - Replace `from yolo_patch_forge.defense.detectors.` → `from .detectors.`
   - Replace `from yolo_patch_forge.defense.` → `from .`

Verify **zero** `yolo_patch_forge` imports remain:
```bash
grep -rn "yolo_patch_forge" localizers/foureyes/
# Expected: no output
```

> **Apple Silicon `mps` Note:** Unlike v3, native `mps` FP16 autocast, `contiguous_format` (avoiding CUDA-only `channels_last`), `fold_bn_eval` loading, and zero-sync RoI skips are **already built into `segnet_v3.py`, `v3_signals.py`, and `local_runner.py`**. No manual MPS patches are needed!

### Step 3: Drop In `localizers/foureyes/node.py`

Save this complete adapter as `localizers/foureyes/node.py` (wire `LocalizerOutput` to your flow platform's node schema):

```python
"""Self-contained Foureyes (v6/v5/Haiku) Localizer node for node-based flow platforms."""

from __future__ import annotations

import math
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import cv2
import numpy as np

from .local_catalog import DEFAULT_CACHE_DIR, resolve_checkpoints, resolve_model_spec
from .local_runner import LocalGate, LocalPatchDetector, apply_fill, dilate_mask
from .v3_letterbox import MODEL_INPUT, PAD_GRAY, letterbox_rgb
from .v6_temporal import TemporalPatchTracker

FillOption = Literal["none", "gray", "svd80"]
ModelId = Literal["v6_opus", "v6_haiku", "v6_fable", "v5_opus", "v5_haiku", "v5_fable"]


@dataclass(frozen=True)
class PatchDetection:
    """Single localized adversarial patch bounding box in original (H, W) pixel coordinates."""

    x1: float
    y1: float
    x2: float
    y2: float
    confidence: float   # Peak patch probability in [0, 1] inside this component
    mean_prob: float    # Mean patch probability in [0, 1] inside this component
    area_px: int        # Pixel area of the dilated component in original (H, W) space
    label: str = "adversarial_patch"


@dataclass
class LocalizerOutput:
    """Standard Localizer node output: detections + heatmap + mask + optional mitigation."""

    flagged: bool
    score: float                         # Raw pool12 logit (NOT 0..1 probability)
    threshold: float                     # Active logit gate threshold
    display_confidence: float            # 0..1 sigmoid(score - threshold); 0.50 == at threshold
    track_state: str                     # "off" | "clean" | "tentative" | "confirmed" | "coasting"
    model_ms: float                      # Pure detector inference time (ms)
    detections: list[PatchDetection]     # Bounding boxes in original (H, W) coordinates
    prob_map: np.ndarray                 # (H, W) float32 in [0, 1]
    mask: np.ndarray                     # (H, W) bool dilated binary mask
    heatmap_rgb: np.ndarray              # (H, W, 3) uint8 Inferno overlay on original RGB
    mitigated_rgb: np.ndarray | None     # (H, W, 3) uint8 if fill != "none"


def _extract_detections(
    mask: np.ndarray, prob_map: np.ndarray, min_area_px: int = 16
) -> list[PatchDetection]:
    if not mask.any():
        return []
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
    dets: list[PatchDetection] = []
    for idx in range(1, count):
        area = int(stats[idx, cv2.CC_STAT_AREA])
        if area < min_area_px:
            continue
        x = int(stats[idx, cv2.CC_STAT_LEFT])
        y = int(stats[idx, cv2.CC_STAT_TOP])
        w = int(stats[idx, cv2.CC_STAT_WIDTH])
        h = int(stats[idx, cv2.CC_STAT_HEIGHT])
        region = prob_map[labels == idx]
        dets.append(
            PatchDetection(
                x1=float(x),
                y1=float(y),
                x2=float(x + w),
                y2=float(y + h),
                confidence=round(float(region.max()), 4),
                mean_prob=round(float(region.mean()), 4),
                area_px=area,
            )
        )
    return sorted(dets, key=lambda d: -d.confidence)


class FoureyesLocalizerNode:
    """Thread-safe Localizer node supporting v6/v5 Haiku, Opus, and Fable on MPS/CUDA/CPU."""

    def __init__(
        self,
        model_id: ModelId = "v6_opus",
        *,
        checkpoints: tuple[str | Path, ...] | None = None,
        cache_dir: str | Path = DEFAULT_CACHE_DIR,
        auto_download: bool = False,
        gate: LocalGate = "recall",
        fill: FillOption = "none",
        dilation_px: int = 12,
        temporal: bool = True,
        device: str = "auto",
        compile_models: bool = False,
        fp32: bool = False,
    ) -> None:
        self.spec = resolve_model_spec(model_id)
        if checkpoints is not None:
            resolved = tuple(Path(p) for p in checkpoints)
        else:
            resolved = resolve_checkpoints(
                self.spec, cache_dir=Path(cache_dir), auto_download=auto_download
            )
        self.gate: LocalGate = gate
        self.fill: FillOption = fill
        self.dilation_px = dilation_px
        self._lock = threading.Lock()
        self.detector = LocalPatchDetector(
            self.spec,
            resolved,
            device=device,
            compile_models=compile_models,
            fp32=fp32,
        )
        self.detector.warmup(2)
        self.tracker: TemporalPatchTracker | None = TemporalPatchTracker() if temporal else None

    @property
    def device(self) -> str:
        return str(self.detector.device)

    def reset_stream(self) -> None:
        """Call when switching cameras, restarting RTSP, or processing unrelated images."""
        with self._lock:
            if self.tracker is not None:
                self.tracker.reset()

    def run(
        self, frame: np.ndarray, *, input_is_bgr: bool = False, stream_key: str = "default"
    ) -> LocalizerOutput:
        """Run patch localization on one uint8 `(H, W, 3)` image."""
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB) if input_is_bgr else frame
        orig_h, orig_w = rgb.shape[:2]
        canvas, (left, top, new_w, new_h) = letterbox_rgb(rgb, MODEL_INPUT, PAD_GRAY)

        with self._lock:
            prob_canvas, score, model_ms = self.detector.predict_canvas(canvas)
            prob_crop = prob_canvas[top : top + new_h, left : left + new_w]
            threshold = self.detector.threshold(self.gate)
            flagged = bool(score >= threshold)
            track_state = "off"
            extra_dilation = 0
            if self.tracker is not None:
                upd = self.tracker.update(
                    prob_crop,
                    score,
                    thr_1=self.spec.thr_at_1,
                    thr_5=threshold,
                    pixel_threshold=self.spec.flagged_pixel_threshold,
                    context_key=f"{self.spec.name}:{stream_key}",
                )
                prob_crop = upd.prob_map
                flagged = upd.flagged
                track_state = upd.track_state
                extra_dilation = upd.extra_dilation_px

        # Dilate in 640-space so dilation_px=12 + velocity margin stay resolution-consistent
        cutoff = self.spec.flagged_pixel_threshold if flagged else self.spec.pixel_threshold
        if flagged:
            mask_crop = dilate_mask(prob_crop >= cutoff, self.dilation_px + extra_dilation)
            mask = cv2.resize(
                mask_crop.astype(np.uint8), (orig_w, orig_h), interpolation=cv2.INTER_NEAREST
            ).astype(bool)
        else:
            mask = np.zeros((orig_h, orig_w), dtype=bool)

        prob_map = cv2.resize(prob_crop, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)
        detections = _extract_detections(mask, prob_map) if flagged else []
        heat_u8 = np.clip(prob_map * 255.0, 0, 255).astype(np.uint8)
        heat_rgb = cv2.cvtColor(cv2.applyColorMap(heat_u8, cv2.COLORMAP_INFERNO), cv2.COLOR_BGR2RGB)
        heatmap_rgb = cv2.addWeighted(rgb, 0.45, heat_rgb, 0.55, 0)
        mitigated_rgb = None if self.fill == "none" else apply_fill(rgb, mask, self.fill)
        margin = max(-20.0, min(20.0, score - threshold))
        display_conf = round(1.0 / (1.0 + math.exp(-margin)), 4)

        return LocalizerOutput(
            flagged=flagged,
            score=round(score, 4),
            threshold=round(threshold, 4),
            display_confidence=display_conf,
            track_state=track_state,
            model_ms=round(model_ms, 3),
            detections=detections,
            prob_map=prob_map,
            mask=mask,
            heatmap_rgb=heatmap_rgb,
            mitigated_rgb=mitigated_rgb,
        )
```

---

## 7. Verification Smoke Test (Run Right After Porting)

```python
import time
import numpy as np
from localizers.foureyes.node import FoureyesLocalizerNode

node = FoureyesLocalizerNode(
    model_id="v6_opus",                 # also test "v6_haiku" or "v6_fable"
    checkpoints=("/path/to/v6_opus_89_142fps.pt",),
    gate="recall",
    fill="gray",
    temporal=True,
    device="auto",                      # picks "mps" on M5 Pro, "cuda" on NVIDIA
)
print("Device:", node.device, "| Backend:", node.detector.backend_label)

# 1. Verify clean 720p frame is NOT flagged and shapes/dtypes match
blank = np.full((720, 1280, 3), 120, dtype=np.uint8)
out = node.run(blank)
assert out.prob_map.shape == (720, 1280) and out.prob_map.dtype == np.float32
assert out.heatmap_rgb.shape == (720, 1280, 3) and out.heatmap_rgb.dtype == np.uint8
assert out.mask.shape == (720, 1280) and out.mask.dtype == bool
assert not out.flagged, f"Clean frame should not flag (score={out.score})"

# 2. Measure steady-state speed
t0 = time.perf_counter()
for _ in range(20):
    out = node.run(blank)
ms = (time.perf_counter() - t0) * 50.0
print(f"OK! score={out.score:+.3f} (thr={out.threshold:+.3f}), {ms:.2f} ms/frame ({1000/ms:.1f} FPS)")
```

---

## 8. Apple Silicon M5 Pro CoreML / ANE Notes (CRITICAL!)

- **Haiku (`v6_haiku_64_571fps` / `v5_haiku_66_574fps`) IS 100% CoreML FP16 ANE-safe**:
  - Zero `ForensicDiscrepancyBranch`, all `Conv2d+BatchNorm2d` layers algebraically folded, verified finite in FP16 on black, white, constant-114 gray, and random inputs.
  - Convert in 4 lines (or call `local_runner.bench_coreml_haiku()`):
    ```python
    import torch, coremltools as ct
    traced = torch.jit.load("v6_haiku_64_571fps_ts.pt")
    mlmodel = ct.convert(
        traced,
        inputs=[ct.TensorType(name="images", shape=(1, 3, 512, 512))],
        compute_precision=ct.precision.FLOAT16,
        compute_units=ct.ComputeUnit.ALL,
    )
    mlmodel.save("v6_haiku_64_571fps_fp16.mlpackage")
    ```
- **Opus (`v6_opus_89_142fps` / `v5_opus_90_142fps`) CoreML FP16 WARNING**:
  - `ForensicDiscrepancyBranch` uses `floor**2 = 1e-8`, which underflows to `0` in **pure FP16** on constant `114` gray letterbox bars (`0 * rsqrt(0) = NaN`).
  - PyTorch `mps` FP16 (`LocalPatchDetector`) is **completely safe** because `v3_signals.py:72` wraps forensics in `torch.autocast(..., enabled=False)`.
  - If converting `v6_opus_89_142fps_ts.pt` to CoreML, pass **`compute_precision=ct.precision.FLOAT32`** (or keep forensic ops FP32) and verify `np.isfinite` on a constant-114 gray image!
- **TorchScript Threshold Parity Note**:
  - The exported `*_ts.pt` models compute `pool12` at native `512×512` (whereas `LocalPatchDetector` upsamples `512 → 640` before `pool12` so it matches the frozen `val` thresholds bit-for-bit). Use `LocalPatchDetector` (`mps` FP16) for exact threshold parity, or upsample CoreML logits `512 → 640` before `pool12`.

---

## 9. Top 10 Footguns (Read Before Debugging!)

1. **OpenCV BGR vs RGB**: `cv2.imread()` / `cv2.VideoCapture.read()` return **BGR**. Always pass `input_is_bgr=True` to `FoureyesLocalizerNode.run()` or convert to RGB first.
2. **Skipping `640×640` letterboxing**: NEVER feed raw `1920×1080` or `1280×720` directly into the network. Always letterbox with pad `114` first, then unpad & resize outputs back.
3. **Double-normalizing pixels**: Input tensors MUST be `[0.0, 1.0]`. `PatchSegNetV3` applies ImageNet mean/std normalization internally (`segnet_v3.py:173`).
4. **Treating `score` as a `0..1` probability**: `score` is a `pool12` **logit**. For UI gauges/confidence bars, display `out.display_confidence` (`sigmoid(score - threshold)`, where `0.50` = right on the threshold), NOT `sigmoid(score)`.
5. **Loading BN-folded Haiku checkpoints with old `segnet_v3.py`**: `v6_haiku_64_571fps.pt` and `v5_haiku_66_574fps.pt` have `folded_bn=True`. You MUST use the updated `segnet_v3.py` (from `main` `>= 91a660e`) which calls `fold_bn_eval(model)` before `load_state_dict()`.
6. **Mixing up thresholds across models**: Every tier has its own calibrated `thr@5%` and `thr@1%` (see Section 1 table; `local_catalog.py` stores all 6 automatically). Never reuse v3's `-2.4627` on v5/v6/Haiku.
7. **Forgetting to call `node.reset_stream()`**: When `temporal=True`, switching camera feeds or passing unrelated batch images without `reset_stream()` can coast a previous frame's track for up to 3 frames. Use `temporal=False` for independent image batches.
8. **Dilating at native 4K/1080p instead of 640-space**: Always dilate `12 px` in `640`-space BEFORE resizing the mask to `(orig_h, orig_w)` (already handled in `node.py` above).
9. **Thread safety**: Share one `FoureyesLocalizerNode` instance per camera/worker; `node.run()` already guards `detector` + `tracker` with `self._lock`.
10. **Memory cleanup on node unload**: Delete the node and call `gc.collect()` + `torch.mps.empty_cache()` (macOS) or `torch.cuda.empty_cache()` (NVIDIA).

---

## 10. Defense v8 (`v8_fable_91_25fps`) + Defense v10 Anti-Flicker (`V10Stabilizer`) Upgrade

- **Fastest ANE-safe Fable (`v8_fable`)**: Copy `src/yolo_patch_forge/defense/detectors/v7_fpn_collapse.py` into `localizers/foureyes/detectors/` alongside the files in Section 3. `v8_fable_91_25fps.pt` (single file, pure RGB, `CollapsedFPN`, SwinV2 FP16-safe `eps=1e-4`, `576px`, `(None, 4.0)` cascade) is **2.72× faster** at p95 than `v6_fable` and **100% CoreML FP16 ANE-safe** (like Haiku!).
- **Drop-in v10 Anti-Flicker (`V10Stabilizer`)**: Copy `v10_motion.py`, `v10_masks.py`, and `v10_stabilizer.py` into `localizers/foureyes/` and replace `TemporalPatchTracker` with `V10Stabilizer` (pure NumPy/OpenCV, `~0.88 ms` p50 @ `640×360`, zero YOLO dependency):
  ```python
  from .v10_stabilizer import V10Stabilizer, V10StabilizerConfig

  stabilizer = V10Stabilizer(V10StabilizerConfig(enabled=True))
  res = stabilizer.update(
      prob_map,
      raw_score,
      thr_5=spec.thr_at_5,
      thr_1=spec.thr_at_1,
      gate="recall",                 # or "strict"
      pixel_threshold=0.15,          # keep constant; never flip 0.15 <-> 0.50
      source_seq=frame_seq,          # monotonic decode counter (prevents duplicate-frame confirmation)
      capture_ms=capture_ms,         # monotonic capture timestamp (ms)
      context_key=f"{model_id}:{gate}",
      frame_rgb=rgb_canvas,          # enables scene-cut resets
      cascade_used_secondary=used_secondary,
  )
  # Use res.flagged, res.alert_confirmed, res.mask (undilated), and res.heatmap_prob.
  ```
